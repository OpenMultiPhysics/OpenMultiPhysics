//! Runtime of `mpm_domain` components: locates and drives the CubeCL GPU `omp-mpm` helper
//! (or the in-process pure-Rust Rayon CPU fallback), synchronizes coupled Chrono rigid-body
//! poses/velocities and reaction wrenches, and publishes result channels via [`Probe::Vt`].

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use ::mpm::cpu::MpmCpuEngine;
use ::mpm::materials::{MaterialKind, MeshSdfGrid, MpmParams, RigidBodyKind, RigidBodyState, SolverMode};
use super::{CHANNELS, KIND, MpmDomainParams};

#[inline]
fn material_from_choice(choice: &str) -> MaterialKind {
    if choice.starts_with("Snow") {
        MaterialKind::Snow
    } else if choice.starts_with("Soft") {
        MaterialKind::SoftSolid
    } else if choice.starts_with("Viscous") {
        MaterialKind::Viscous
    } else {
        MaterialKind::Sand
    }
}

#[inline]
fn material_protocol_str(mat: MaterialKind) -> &'static str {
    match mat {
        MaterialKind::Sand => "sand",
        MaterialKind::Snow => "snow",
        MaterialKind::SoftSolid => "soft_solid",
        MaterialKind::Viscous => "viscous",
    }
}

#[inline]
fn solver_mode_from_choice(choice: &str) -> SolverMode {
    if choice.eq_ignore_ascii_case("Implicit") { SolverMode::Implicit } else { SolverMode::Explicit }
}

#[inline]
fn solver_mode_protocol_str(mode: SolverMode) -> &'static str {
    match mode {
        SolverMode::Explicit => "explicit",
        SolverMode::Implicit => "implicit",
    }
}

#[inline]
fn rigid_kind_protocol_str(kind: RigidBodyKind) -> &'static str {
    match kind {
        RigidBodyKind::Box => "box",
        RigidBodyKind::Sphere => "sphere",
        RigidBodyKind::Cylinder => "cylinder",
        RigidBodyKind::Ellipsoid => "ellipsoid",
        RigidBodyKind::MeshSdf => "mesh_sdf",
        RigidBodyKind::Plane => "plane",
    }
}
use crate::assemble::{Ctx, Probe, Target, Visual};
use crate::chrono::{FrameRef, Sim};
use crate::hydroelastic::sdf::SparseVoxelSdf;
use crate::model::{Project, base64_decode};
use crate::params::P;
use crate::scene::TriSurf;

const T_CMD: Duration = Duration::from_secs(120);
const T_STEP: Duration = Duration::from_secs(3600);
/// Upper cap on particle count streamed per domain in `Snapshot::particles`.
pub const MAX_SNAPSHOT_PARTICLES: usize = 20_000;

/// Folders searched for the standalone `omp-mpm` executable (`OMP_MPM_DIR`, `lib/mpm`,
/// package roots, and workspace `target/{dist,release,debug}`).
pub fn mpm_search_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os("OMP_MPM_DIR")
        && !d.is_empty()
    {
        v.push(PathBuf::from(d));
    }
    for r in crate::platform::roots() {
        v.push(r.join("lib").join("mpm"));
        v.push(r.clone());
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/dist")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/release")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/debug")));
    v
}

/// Path of the standalone `omp-mpm` executable, if present.
pub fn locate_mpm_standalone() -> Option<PathBuf> {
    let file = if cfg!(windows) { "omp-mpm.exe" } else { "omp-mpm" };
    mpm_search_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
}

/// Path of the `omp-mpm` executable (or the unified `omp-gpu` fallback), if present.
pub fn locate_mpm() -> Option<PathBuf> {
    locate_mpm_standalone().or_else(crate::cfd::helper::locate_gpu)
}

fn resolve_mpm_cmd() -> Option<(PathBuf, Option<&'static str>)> {
    if let Some(path) = locate_mpm_standalone() {
        return Some((path, None));
    }
    crate::cfd::helper::locate_gpu().map(|path| (path, Some("mpm")))
}

enum HelperMsg {
    Line(String),
    Eof,
}

trait HelperReply {
    fn ok(&self) -> bool;
    fn error(&self) -> Option<&str>;
}

#[derive(Deserialize)]
struct ReplyStatus {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Serialize)]
struct HelloReq {
    cmd: &'static str,
}

#[derive(Deserialize)]
struct HelloReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
}

impl HelperReply for HelloReply {
    fn ok(&self) -> bool {
        self.ok
    }
    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

#[derive(Serialize)]
struct InitParamsReq {
    material: &'static str,
    box_min: [f64; 3],
    box_max: [f64; 3],
    seed_min: [f64; 3],
    seed_max: [f64; 3],
    dx: f64,
    rho: f64,
    young: f64,
    nu: f64,
    friction_angle: f64,
    hardening: f64,
    viscosity: f64,
    wall_friction: f64,
    side_wall_friction: f64,
    ppc: usize,
    cfl: f64,
    gravity: [f64; 3],
    init_vel: [f64; 3],
    solver_mode: &'static str,
}

#[derive(Serialize)]
struct MeshSdfReq<'a> {
    origin: [f64; 3],
    h: f64,
    dims: [usize; 3],
    values: &'a [f32],
}

#[derive(Serialize)]
struct InitReq<'a> {
    cmd: &'static str,
    backend: &'static str,
    device: i32,
    params: InitParamsReq,
    mesh_sdfs: Vec<MeshSdfReq<'a>>,
}

#[derive(Deserialize)]
struct InitReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    runtime: String,
    #[serde(default)]
    device_backend: String,
    #[serde(default)]
    device_name: String,
    #[serde(default)]
    particle_count: usize,
    #[serde(default)]
    total_mass: f64,
    #[serde(default)]
    kinetic_energy: f64,
    #[serde(default)]
    com: Option<[f64; 3]>,
    #[serde(default)]
    max_speed: f64,
    #[serde(default)]
    bbox_min: Option<[f64; 3]>,
    #[serde(default)]
    bbox_max: Option<[f64; 3]>,
    #[serde(default)]
    mean_pressure: f64,
    #[serde(default)]
    max_plastic_strain: f64,
    #[serde(default)]
    mean_density: f64,
}

impl HelperReply for InitReply {
    fn ok(&self) -> bool {
        self.ok
    }
    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

#[derive(Serialize)]
struct StepBodyReq {
    id: i32,
    kind: &'static str,
    pos: [f64; 3],
    quat: [f64; 4],
    vel: [f64; 3],
    angvel: [f64; 3],
    dims: [f64; 3],
    offset: [f64; 3],
    mu: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    mesh_sdf_id: Option<u32>,
}

#[derive(Serialize)]
struct StepReq<'a> {
    cmd: &'static str,
    dt: f64,
    include_particles: bool,
    bodies: &'a [StepBodyReq],
}

#[derive(Deserialize)]
struct WrenchReply {
    #[serde(default)]
    force: [f64; 3],
    #[serde(default)]
    torque: [f64; 3],
}

#[derive(Deserialize)]
struct StepReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    substeps: u32,
    #[serde(default)]
    particle_count: usize,
    #[serde(default)]
    total_mass: f64,
    #[serde(default)]
    kinetic_energy: f64,
    #[serde(default)]
    com: [f64; 3],
    #[serde(default)]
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
    #[serde(default)]
    wrenches: Vec<WrenchReply>,
    #[serde(default)]
    gpu_busy_secs: Option<f64>,
}

impl HelperReply for StepReply {
    fn ok(&self) -> bool {
        self.ok
    }
    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

#[derive(Serialize)]
struct GetParticlesReq {
    cmd: &'static str,
    max_particles: usize,
}

#[derive(Deserialize)]
struct GetParticlesReply {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    positions_b64: Option<String>,
    #[serde(default)]
    particles: Option<Vec<[f32; 3]>>,
    #[serde(default)]
    positions: Option<Vec<[f32; 3]>>,
}

impl HelperReply for GetParticlesReply {
    fn ok(&self) -> bool {
        self.ok
    }
    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

struct MpmHelper {
    child: Child,
    stdin: std::io::BufWriter<ChildStdin>,
    rx: Receiver<HelperMsg>,
    stderr: Arc<Mutex<Vec<String>>>,
    dead: bool,
}

impl MpmHelper {
    fn spawn() -> Result<(Self, HelloReply), String> {
        let (path, subcmd) = resolve_mpm_cmd().ok_or_else(|| {
            let dirs: Vec<String> = mpm_search_dirs()
                .into_iter()
                .chain(crate::cfd::helper::gpu_search_dirs())
                .map(|d| d.display().to_string())
                .collect();
            format!(
                "the omp-mpm / omp-gpu helper executable was not found (build it with cargo build --release -p omp-gpu, or set OMP_GPU_DIR / OMP_MPM_DIR). Searched: {}",
                dirs.join("; ")
            )
        })?;
        let mut h = Self::spawn_path(&path, subcmd)?;
        let hello: HelloReply = h.call(&HelloReq { cmd: "hello" }, Duration::from_secs(30))?;
        Ok((h, hello))
    }

    fn spawn_path(path: &Path, subcmd: Option<&str>) -> Result<Self, String> {
        let mut cmd = Command::new(path);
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
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))?;
        let stdin = std::io::BufWriter::new(child.stdin.take().ok_or("omp-mpm stdin")?);
        let mut stdout = BufReader::new(child.stdout.take().ok_or("omp-mpm stdout")?);
        let err = child.stderr.take().ok_or("omp-mpm stderr")?;
        let stderr = Arc::new(Mutex::new(Vec::<String>::new()));
        let err_log = stderr.clone();
        std::thread::Builder::new()
            .name("omp-mpm-stderr".into())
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
            .name("omp-mpm-stdout".into())
            .spawn(move || {
                let mut line = String::new();
                loop {
                    line.clear();
                    match stdout.read_line(&mut line) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(HelperMsg::Eof);
                            return;
                        }
                        Ok(_) => {
                            let trimmed = line.trim();
                            if !trimmed.is_empty() && tx.send(HelperMsg::Line(trimmed.to_string())).is_err() {
                                return;
                            }
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;

        Ok(Self { child, stdin, rx, stderr, dead: false })
    }

    fn take_console(&self) -> Vec<String> {
        self.stderr.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
    }

    fn fail(&mut self, what: &str) -> String {
        self.dead = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
        let detail = self.stderr.lock().map(|v| v[v.len().saturating_sub(6)..].join(" | ")).unwrap_or_default();
        if detail.is_empty() { format!("omp-mpm {what}") } else { format!("omp-mpm {what}: {detail}") }
    }

    fn send_req<Req: Serialize>(&mut self, req: &Req) -> Result<(), String> {
        if self.dead {
            return Err("omp-mpm helper is not running".into());
        }
        let line = serde_json::to_string(req).map_err(|e| e.to_string())?;
        if writeln!(self.stdin, "{line}").is_err() || self.stdin.flush().is_err() {
            return Err(self.fail("stopped"));
        }
        Ok(())
    }

    fn recv_reply<Resp: for<'de> Deserialize<'de> + HelperReply>(&mut self, timeout: Duration) -> Result<Resp, String> {
        if self.dead {
            return Err("omp-mpm helper is not running".into());
        }
        match self.rx.recv_timeout(timeout) {
            Ok(HelperMsg::Line(resp)) => match serde_json::from_str::<Resp>(&resp) {
                Ok(v) if v.ok() => Ok(v),
                Ok(v) => Err(format!("omp-mpm: {}", v.error().unwrap_or("unknown helper error"))),
                Err(parse_err) => {
                    if let Ok(st) = serde_json::from_str::<ReplyStatus>(&resp)
                        && !st.ok
                    {
                        return Err(format!("omp-mpm: {}", st.error.as_deref().unwrap_or("unknown helper error")));
                    }
                    Err(format!("omp-mpm invalid JSON reply '{resp}': {parse_err}"))
                }
            },
            Ok(HelperMsg::Eof) | Err(RecvTimeoutError::Disconnected) => Err(self.fail("ended unexpectedly")),
            Err(RecvTimeoutError::Timeout) => Err(self.fail(&format!("timed out after {} s", timeout.as_secs()))),
        }
    }

    fn call<Req: Serialize, Resp: for<'de> Deserialize<'de> + HelperReply>(
        &mut self,
        req: &Req,
        timeout: Duration,
    ) -> Result<Resp, String> {
        self.send_req(req)?;
        self.recv_reply(timeout)
    }
}

impl Drop for MpmHelper {
    fn drop(&mut self) {
        if !self.dead {
            let _ = writeln!(self.stdin, "{{\"cmd\":\"quit\"}}");
            let _ = self.stdin.flush();
            for _ in 0..20 {
                if let Ok(Some(_)) = self.child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

enum DomainBackend {
    Helper(MpmHelper),
    CpuFallback(MpmCpuEngine),
}

struct CoupledBody {
    name: String,
    chrono_id: i32,
    body_idx: usize,
    kind: RigidBodyKind,
    dims: [f64; 3],
    offset: [f64; 3],
    mu: f64,
    mesh_sdf: Option<Arc<MeshSdfGrid>>,
    mesh_sdf_id: Option<u32>,
}

struct MpmDomainItem {
    comp_id: u32,
    name: String,
    material: MaterialKind,
    particle_radius: f64,
    backend: DomainBackend,
    is_gpu: bool,
    gpu_busy_secs: Option<f64>,
    bodies: Vec<CoupledBody>,
    /// Persistent per-body kinematic scratch reused in-place each step (zero per-step
    /// `Vec` allocations or `MeshSdfGrid` clones; SDF grids are registered once at init).
    kin_buf: Vec<RigidBodyState>,
    /// Persistent helper RPC body payload reused in-place each step.
    bodies_req_buf: Vec<StepBodyReq>,
    /// Attached `ThermalNet` external exchange index (`None` when `heat` interface is unwired).
    heat_ext: Option<usize>,
    /// Linear thermal modulus/yield coefficient α_T [1/K] (0 = temperature-independent).
    temp_tc: f64,
    /// Most recently sampled thermal-node temperature [K] (293.15 K when unwired).
    temp_k: f64,
    /// Last step's mechanical-to-thermal dissipation power [W].
    last_diss_w: f64,
    base: usize,
}

/// Unified runtime managing all `mpm_domain` components and two-way Chrono body loads.
pub struct MpmRt {
    domains: Vec<MpmDomainItem>,
    body_ids: Vec<i32>,
    /// Dense body-load Chrono function handles indexed parallel to `body_ids`.
    body_loads: Vec<Option<[i32; 6]>>,
    /// Persistent dense kinematic snapshot buffer indexed parallel to `body_ids`.
    body_states: Vec<[f64; 16]>,
    /// Persistent dense reaction wrench accumulator `(force_w, torque_w)` indexed parallel to `body_ids`.
    accum: Vec<([f64; 3], [f64; 3])>,
    out: Vec<f64>,
    pub buf: Arc<Mutex<Vec<f64>>>,
    warnings: Vec<String>,
}

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]
}

/// Samples a closed `TriSurf` mesh into a regular body-local `MeshSdfGrid` using
/// `SparseVoxelSdf` (BVH + generalized winding numbers).
fn sample_tri_surf_sdf(surf: &TriSurf, dx_fallback: f64) -> Result<MeshSdfGrid, String> {
    if surf.verts.is_empty() || surf.tris.is_empty() {
        return Err("empty triangle surface".into());
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for pt in &surf.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(f64::from(pt[k]));
            hi[k] = hi[k].max(f64::from(pt[k]));
        }
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-6);
    let target_h = (0.2 * dx_fallback.max(1e-3)).max(span / 64.0);
    let res = (span / target_h).ceil().clamp(32.0, 64.0) as usize;
    let vg = SparseVoxelSdf::from_tri_surf(surf, res, None)?;
    let h = vg.voxel_size().max(1e-6);
    let pad = 2.0 * h;
    let origin = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
    let mut dims = [0usize; 3];
    for k in 0..3 {
        dims[k] = (((hi[k] - origin[k]) / h).ceil() as usize + 3).clamp(4, 96);
    }
    let total = dims[0] * dims[1] * dims[2];
    let mut values = Vec::with_capacity(total);
    for i in 0..dims[0] {
        let x = origin[0] + (i as f64) * h;
        for j in 0..dims[1] {
            let y = origin[1] + (j as f64) * h;
            for k in 0..dims[2] {
                let z = origin[2] + (k as f64) * h;
                values.push(vg.eval([x, y, z]) as f32);
            }
        }
    }
    Ok(MeshSdfGrid { origin, h, dims, values })
}

fn resolve_body(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    targets: &HashMap<(u32, String), Target>,
    name: &str,
    dx_fallback: f64,
) -> Result<CoupledBody, String> {
    let trimmed = name.trim();
    let comp = project
        .components
        .iter()
        .find(|o| o.name == trimmed)
        .ok_or_else(|| format!("coupled body '{trimmed}' not found"))?;

    let mut bid = None;
    if let Some(Target::Body(id)) = targets.get(&(comp.id, "frame".to_string())) {
        bid = Some(*id);
    } else if let Some(Target::Body(id)) = targets.get(&(comp.id, "chassis".to_string())) {
        bid = Some(*id);
    } else {
        for ((cid, _), t) in targets {
            if *cid == comp.id
                && let Target::Body(id) = t
            {
                bid = Some(*id);
                break;
            }
        }
    }
    if bid.is_none() {
        for v in &cx.visuals {
            if let Visual::Body { id, comp: vc, .. } = v
                && *vc == comp.id
            {
                bid = Some(*id);
                break;
            }
        }
    }
    let chrono_id = bid.ok_or_else(|| format!("coupled component '{trimmed}' does not map to a Chrono rigid body"))?;

    let mut kind = RigidBodyKind::Sphere;
    let mut dims = [0.5 * dx_fallback, 0.0, 0.0];
    let mut offset = [0.0; 3];
    let mut mesh_sdf: Option<Arc<MeshSdfGrid>> = None;
    let mut matched_visual = false;
    for v in &cx.visuals {
        if let Visual::Body { id, shape, dims: vdims, offset: voff, surf, .. } = v
            && *id == chrono_id
        {
            matched_visual = true;
            offset = *voff;
            match *shape {
                0 => {
                    kind = RigidBodyKind::Box;
                    dims = [0.5 * vdims[0], 0.5 * vdims[1], 0.5 * vdims[2]];
                }
                1 => {
                    kind = RigidBodyKind::Sphere;
                    dims = [vdims[0], 0.0, 0.0];
                }
                2 => {
                    kind = RigidBodyKind::Cylinder;
                    dims = [vdims[0], 0.5 * vdims[1], vdims[2]];
                }
                3 => {
                    kind = RigidBodyKind::Ellipsoid;
                    dims = *vdims;
                }
                4 => {
                    if let Some(s) = surf.as_ref()
                        && !s.verts.is_empty()
                    {
                        if !s.tris.is_empty()
                            && let Ok(grid) = sample_tri_surf_sdf(s, dx_fallback)
                        {
                            kind = RigidBodyKind::MeshSdf;
                            dims = [0.0; 3];
                            mesh_sdf = Some(Arc::new(grid));
                        } else {
                            let mut lo = [f64::INFINITY; 3];
                            let mut hi = [f64::NEG_INFINITY; 3];
                            for pt in &s.verts {
                                for k in 0..3 {
                                    lo[k] = lo[k].min(f64::from(pt[k]));
                                    hi[k] = hi[k].max(f64::from(pt[k]));
                                }
                            }
                            kind = RigidBodyKind::Box;
                            dims = [
                                0.5 * (hi[0] - lo[0]).max(dx_fallback),
                                0.5 * (hi[1] - lo[1]).max(dx_fallback),
                                0.5 * (hi[2] - lo[2]).max(dx_fallback),
                            ];
                            for k in 0..3 {
                                offset[k] += 0.5 * (lo[k] + hi[k]);
                            }
                        }
                    } else {
                        kind = RigidBodyKind::Box;
                        dims = [
                            0.5 * vdims[0].max(dx_fallback),
                            0.5 * vdims[1].max(dx_fallback),
                            0.5 * vdims[2].max(dx_fallback),
                        ];
                    }
                }
                _ => {}
            }
            break;
        }
    }

    if !matched_visual && comp.kind == "floor" {
        let floor_h = cx
            .visuals
            .iter()
            .find_map(|v| match v {
                Visual::Floor { height, .. } => Some(*height),
                _ => None,
            })
            .unwrap_or(0.0);
        let s = cx.sim.body_get(chrono_id);
        kind = RigidBodyKind::Plane;
        dims = [0.0, 0.0, 1.0];
        offset = [0.0, 0.0, floor_h - s[2]];
    }

    let pv = P { comp, project, case };
    let mu = pv.num("friction").unwrap_or(0.5).max(0.0);

    Ok(CoupledBody {
        name: comp.name.clone(),
        chrono_id,
        body_idx: 0,
        kind,
        dims,
        offset,
        mu,
        mesh_sdf,
        mesh_sdf_id: None,
    })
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

/// Builds the `MpmRt` runtime for all `mpm_domain` components; returns `Ok(None)` if none exist.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    _mech_interfaces: &HashMap<(u32, String), FrameRef>,
    targets: &HashMap<(u32, String), Target>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<MpmRt>, String> {
    let comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == KIND).collect();
    if comps.is_empty() {
        return Ok(None);
    }

    let mut domains = Vec::with_capacity(comps.len());
    let mut body_set = BTreeSet::new();
    let mut body_loads = HashMap::new();
    let mut out = Vec::new();
    let mut reg_channels = Vec::new();
    let mut warnings = Vec::new();

    for c in comps {
        let p = P { comp: c, project, case };
        let ctx_err = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };

        let mp = MpmDomainParams::try_read(&p).map_err(ctx_err)?;
        let mat = material_from_choice(&mp.material);
        let solver_mode = solver_mode_from_choice(&mp.solver_mode);
        let cfg = MpmParams {
            material: mat,
            box_min: mp.box_min,
            box_max: mp.box_max,
            seed_min: mp.seed_min,
            seed_max: mp.seed_max,
            dx: mp.dx,
            rho: mp.rho,
            young: mp.young,
            nu: mp.nu,
            friction_angle: mp.friction_angle,
            hardening: mp.hardening,
            viscosity: mp.viscosity,
            wall_friction: mp.wall_friction,
            side_wall_friction: mp.side_wall_friction,
            ppc: mp.ppc.max(1) as usize,
            cfl: mp.cfl,
            gravity: project.study.gravity,
            init_vel: mp.init_vel,
            solver_mode,
        };
        let sub_per_axis = (cfg.ppc.max(1) as f64).cbrt().round().max(1.0);
        let particle_radius = (0.45 * cfg.dx / sub_per_axis).max(0.002);

        let mut bodies = Vec::new();
        let mut seen_names = HashSet::new();
        let mut seen_ids = HashSet::new();
        let mut next_sdf_id = 0u32;
        for raw in mp.coupled_bodies.split(';') {
            let bname = raw.trim();
            if bname.is_empty() || !seen_names.insert(bname.to_string()) {
                continue;
            }
            let mut cb = resolve_body(cx, project, case, targets, bname, cfg.dx).map_err(ctx_err)?;
            if !seen_ids.insert(cb.chrono_id) {
                warnings.push(format!("{}: duplicate coupled body '{}' ignored", c.name, bname));
                continue;
            }
            if cb.mesh_sdf.is_some() {
                cb.mesh_sdf_id = Some(next_sdf_id);
                next_sdf_id += 1;
            }
            body_set.insert(cb.chrono_id);
            ensure_body_loads(cx, &mut body_loads, cb.chrono_id).map_err(ctx_err)?;
            bodies.push(cb);
        }

        let heat_ext = if let Some(th) = thermal.as_mut() { th.ext_attach(c.id, "heat")? } else { None };
        let temp_tc = mp.temp_tc;
        let temp_k = if let (Some(th), Some(ei)) = (thermal.as_ref(), heat_ext) { th.ext_temp(ei) } else { 293.15 };
        let init_temp_scale = (1.0 + temp_tc * (temp_k - 293.15)).clamp(0.05, 10.0);

        let backend_choice = mp.backend;
        // When the optional `heat` interface is wired, run in-process Rayon CPU so plastic,
        // viscous, and contact dissipation power [W] and temperature-dependent softening close
        // deterministically with the lumped thermal network.
        let want_helper = heat_ext.is_none() && !backend_choice.eq_ignore_ascii_case("CPU");
        let require_gpu = heat_ext.is_none() && backend_choice.eq_ignore_ascii_case("GPU");

        let (backend, is_gpu, init_stats, backend_desc) = if want_helper {
            match MpmHelper::spawn() {
                Ok((mut helper, _hello)) => {
                    let mesh_sdfs: Vec<MeshSdfReq<'_>> = bodies
                        .iter()
                        .filter_map(|cb| {
                            cb.mesh_sdf.as_ref().map(|g| MeshSdfReq {
                                origin: g.origin,
                                h: g.h,
                                dims: g.dims,
                                values: &g.values,
                            })
                        })
                        .collect();
                    let req = InitReq {
                        cmd: "init",
                        backend: if require_gpu { "gpu" } else { "auto" },
                        device: -1,
                        params: InitParamsReq {
                            material: material_protocol_str(cfg.material),
                            box_min: cfg.box_min,
                            box_max: cfg.box_max,
                            seed_min: cfg.seed_min,
                            seed_max: cfg.seed_max,
                            dx: cfg.dx,
                            rho: cfg.rho,
                            young: cfg.young,
                            nu: cfg.nu,
                            friction_angle: cfg.friction_angle,
                            hardening: cfg.hardening,
                            viscosity: cfg.viscosity,
                            wall_friction: cfg.wall_friction,
                            side_wall_friction: cfg.side_wall_friction,
                            ppc: cfg.ppc,
                            cfl: cfg.cfl,
                            gravity: cfg.gravity,
                            init_vel: cfg.init_vel,
                            solver_mode: solver_mode_protocol_str(cfg.solver_mode),
                        },
                        mesh_sdfs,
                    };
                    match helper.call::<_, InitReply>(&req, T_CMD) {
                        Ok(reply) => {
                            let dev = if reply.device_name.is_empty() { "unknown" } else { reply.device_name.as_str() };
                            let rt = if reply.runtime.is_empty() { "cpu" } else { reply.runtime.as_str() };
                            let db =
                                if reply.device_backend.is_empty() { "cpu" } else { reply.device_backend.as_str() };
                            let is_gpu = !rt.eq_ignore_ascii_case("cpu") && !db.eq_ignore_ascii_case("cpu");
                            let desc = format!("{rt}/{db} ({dev})");
                            let com = reply.com.unwrap_or([
                                0.5 * (cfg.seed_min[0] + cfg.seed_max[0]),
                                0.5 * (cfg.seed_min[1] + cfg.seed_max[1]),
                                0.5 * (cfg.seed_min[2] + cfg.seed_max[2]),
                            ]);
                            let bmin = reply.bbox_min.unwrap_or([
                                cfg.seed_min[0].max(cfg.box_min[0]),
                                cfg.seed_min[1].max(cfg.box_min[1]),
                                cfg.seed_min[2].max(cfg.box_min[2]),
                            ]);
                            let bmax = reply.bbox_max.unwrap_or([
                                cfg.seed_max[0].min(cfg.box_max[0]),
                                cfg.seed_max[1].min(cfg.box_max[1]),
                                cfg.seed_max[2].min(cfg.box_max[2]),
                            ]);
                            let mut init_ch = vec![0.0; CHANNELS.len()];
                            init_ch[0] = reply.particle_count as f64;
                            init_ch[1] = reply.total_mass;
                            init_ch[2] = reply.kinetic_energy;
                            init_ch[3] = com[0];
                            init_ch[4] = com[1];
                            init_ch[5] = com[2];
                            init_ch[6] = reply.max_speed;
                            init_ch[10] = bmin[0];
                            init_ch[11] = bmax[0];
                            init_ch[12] = bmin[1];
                            init_ch[13] = bmax[1];
                            init_ch[14] = bmin[2];
                            init_ch[15] = bmax[2];
                            init_ch[20] = reply.mean_pressure;
                            init_ch[21] = reply.max_plastic_strain;
                            init_ch[22] = reply.mean_density;
                            init_ch[23] = 0.0;
                            init_ch[24] = temp_k;
                            (DomainBackend::Helper(helper), is_gpu, init_ch, desc)
                        }
                        Err(e) => {
                            if require_gpu {
                                return Err(ctx_err(e));
                            }
                            warnings.push(format!("{}: {e}; using Rayon CPU fallback", c.name));
                            let mut cpu = MpmCpuEngine::new(cfg).map_err(ctx_err)?;
                            let sdfs: Vec<MeshSdfGrid> =
                                bodies.iter().filter_map(|cb| cb.mesh_sdf.as_deref().cloned()).collect();
                            if !sdfs.is_empty() {
                                cpu.register_mesh_sdfs(sdfs).map_err(ctx_err)?;
                            }
                            cpu.set_temp_scale(init_temp_scale);
                            let st = cpu.stats(0);
                            let init_ch = vec![
                                st.particle_count as f64,
                                st.total_mass,
                                st.kinetic_energy,
                                st.com[0],
                                st.com[1],
                                st.com[2],
                                st.max_speed,
                                0.0,
                                0.0,
                                0.0,
                                st.bbox_min[0],
                                st.bbox_max[0],
                                st.bbox_min[1],
                                st.bbox_max[1],
                                st.bbox_min[2],
                                st.bbox_max[2],
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                st.mean_pressure,
                                st.max_plastic_strain,
                                st.mean_density,
                                0.0,
                                temp_k,
                            ];
                            (DomainBackend::CpuFallback(cpu), false, init_ch, "in-process Rayon CPU fallback".into())
                        }
                    }
                }
                Err(e) => {
                    if require_gpu {
                        return Err(ctx_err(e));
                    }
                    warnings.push(format!("{}: {e}; using in-process Rayon CPU fallback", c.name));
                    let mut cpu = MpmCpuEngine::new(cfg).map_err(ctx_err)?;
                    let sdfs: Vec<MeshSdfGrid> =
                        bodies.iter().filter_map(|cb| cb.mesh_sdf.as_deref().cloned()).collect();
                    if !sdfs.is_empty() {
                        cpu.register_mesh_sdfs(sdfs).map_err(ctx_err)?;
                    }
                    cpu.set_temp_scale(init_temp_scale);
                    let st = cpu.stats(0);
                    let init_ch = vec![
                        st.particle_count as f64,
                        st.total_mass,
                        st.kinetic_energy,
                        st.com[0],
                        st.com[1],
                        st.com[2],
                        st.max_speed,
                        0.0,
                        0.0,
                        0.0,
                        st.bbox_min[0],
                        st.bbox_max[0],
                        st.bbox_min[1],
                        st.bbox_max[1],
                        st.bbox_min[2],
                        st.bbox_max[2],
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        st.mean_pressure,
                        st.max_plastic_strain,
                        st.mean_density,
                        0.0,
                        temp_k,
                    ];
                    (DomainBackend::CpuFallback(cpu), false, init_ch, "in-process Rayon CPU fallback".into())
                }
            }
        } else {
            let mut cpu = MpmCpuEngine::new(cfg).map_err(ctx_err)?;
            let sdfs: Vec<MeshSdfGrid> = bodies.iter().filter_map(|cb| cb.mesh_sdf.as_deref().cloned()).collect();
            if !sdfs.is_empty() {
                cpu.register_mesh_sdfs(sdfs).map_err(ctx_err)?;
            }
            cpu.set_temp_scale(init_temp_scale);
            let st = cpu.stats(0);
            let init_ch = vec![
                st.particle_count as f64,
                st.total_mass,
                st.kinetic_energy,
                st.com[0],
                st.com[1],
                st.com[2],
                st.max_speed,
                0.0,
                0.0,
                0.0,
                st.bbox_min[0],
                st.bbox_max[0],
                st.bbox_min[1],
                st.bbox_max[1],
                st.bbox_min[2],
                st.bbox_max[2],
                0.0,
                0.0,
                0.0,
                0.0,
                st.mean_pressure,
                st.max_plastic_strain,
                st.mean_density,
                0.0,
                temp_k,
            ];
            let desc = if heat_ext.is_some() {
                "in-process Rayon CPU (thermal coupled)".into()
            } else {
                "in-process Rayon CPU".into()
            };
            (DomainBackend::CpuFallback(cpu), false, init_ch, desc)
        };

        let base = out.len();
        out.extend(init_stats);
        let body_names: Vec<String> = bodies.iter().map(|b| b.name.clone()).collect();
        out.resize(base + CHANNELS.len() + 6 * body_names.len(), 0.0);
        reg_channels.push((c.name.clone(), base, body_names));

        cx.log.push(format!(
            "mpm: {} ({}, {} particles, {} coupled body(ies), backend: {})",
            c.name,
            p.choice("material"),
            out[base] as usize,
            bodies.len(),
            backend_desc
        ));

        let kin_buf: Vec<RigidBodyState> = bodies
            .iter()
            .map(|cb| RigidBodyState {
                id: cb.chrono_id,
                kind: cb.kind,
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0; 3],
                angvel: [0.0; 3],
                dims: cb.dims,
                offset: cb.offset,
                mu: cb.mu,
                mesh_sdf: None,
                mesh_sdf_id: cb.mesh_sdf_id,
            })
            .collect();
        let bodies_req_buf: Vec<StepBodyReq> = bodies
            .iter()
            .map(|cb| StepBodyReq {
                id: cb.chrono_id,
                kind: rigid_kind_protocol_str(cb.kind),
                pos: [0.0; 3],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.0; 3],
                angvel: [0.0; 3],
                dims: cb.dims,
                offset: cb.offset,
                mu: cb.mu,
                mesh_sdf_id: cb.mesh_sdf_id,
            })
            .collect();

        domains.push(MpmDomainItem {
            comp_id: c.id,
            name: c.name.clone(),
            material: mat,
            particle_radius,
            backend,
            is_gpu,
            gpu_busy_secs: None,
            bodies,
            kin_buf,
            bodies_req_buf,
            heat_ext,
            temp_tc,
            temp_k,
            last_diss_w: 0.0,
            base,
        });
    }

    let body_ids: Vec<i32> = body_set.into_iter().collect();
    let body_index: HashMap<i32, usize> = body_ids.iter().enumerate().map(|(idx, &bid)| (bid, idx)).collect();
    for dom in &mut domains {
        for cb in &mut dom.bodies {
            cb.body_idx = body_index[&cb.chrono_id];
        }
    }
    let body_loads_dense: Vec<Option<[i32; 6]>> = body_ids.iter().map(|bid| body_loads.get(bid).copied()).collect();
    let nb = body_ids.len();

    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, base, body_names) in reg_channels {
        for (i, (cname, unit)) in CHANNELS.iter().enumerate() {
            cx.ch(&name, cname, unit, Probe::Vt(buf.clone(), base + i));
        }
        for (bi, bname) in body_names.iter().enumerate() {
            let off = base + CHANNELS.len() + 6 * bi;
            cx.ch(&name, &format!("{bname} force x"), "N", Probe::Vt(buf.clone(), off));
            cx.ch(&name, &format!("{bname} force y"), "N", Probe::Vt(buf.clone(), off + 1));
            cx.ch(&name, &format!("{bname} force z"), "N", Probe::Vt(buf.clone(), off + 2));
            cx.ch(&name, &format!("{bname} torque x"), "N·m", Probe::Vt(buf.clone(), off + 3));
            cx.ch(&name, &format!("{bname} torque y"), "N·m", Probe::Vt(buf.clone(), off + 4));
            cx.ch(&name, &format!("{bname} torque z"), "N·m", Probe::Vt(buf.clone(), off + 5));
        }
    }

    Ok(Some(MpmRt {
        domains,
        body_ids,
        body_loads: body_loads_dense,
        body_states: vec![[0.0; 16]; nb],
        accum: vec![([0.0; 3], [0.0; 3]); nb],
        out,
        buf,
        warnings,
    }))
}

/// In-flight MPM step whose GPU helper requests have been dispatched and whose replies and
/// rigid-body reaction wrenches will be collected by [`MpmRt::finish_step`].
pub(crate) struct MpmPendingStep {
    dt: f64,
    dispatched_helpers: Vec<usize>,
}

impl MpmRt {
    /// Returns `true` when at least one MPM domain has its optional `heat` interface wired.
    pub fn has_thermal_coupling(&self) -> bool {
        self.domains.iter().any(|d| d.heat_ext.is_some())
    }

    /// Reads current lumped thermal node temperatures into all thermally-coupled MPM domains
    /// and updates temperature-dependent elastic modulus / yield stress (`temp_tc`).
    pub fn sync_thermal_before(&mut self, thermal: &crate::thermal_net::Runtime) {
        for dom in &mut self.domains {
            let Some(ei) = dom.heat_ext else { continue };
            let t_k = thermal.ext_temp(ei);
            dom.temp_k = t_k;
            if let DomainBackend::CpuFallback(cpu) = &mut dom.backend {
                let scale = (1.0 + dom.temp_tc * (t_k - 293.15)).clamp(0.05, 10.0);
                cpu.set_temp_scale(scale);
            }
        }
    }

    /// Exports each thermally-coupled MPM domain's step-averaged dissipation power [W] into its
    /// wired thermal node (`ext_set(ei, 0.0, T_k, -P_diss)` where negative `q` enters the node).
    pub fn push_heat_to_thermal(&self, thermal: &mut crate::thermal_net::Runtime) {
        for dom in &self.domains {
            let Some(ei) = dom.heat_ext else { continue };
            let p_w = if dom.last_diss_w.is_finite() { dom.last_diss_w.max(0.0) } else { 0.0 };
            thermal.ext_set(ei, 0.0, dom.temp_k, -p_w);
        }
    }

    /// Returns `(total_diss_w, pairs[(ext_idx, diss_w)])` across all thermally-coupled MPM domains.
    pub fn thermal_heat_summary(&self) -> (f64, Vec<(usize, f64)>) {
        let mut tot = 0.0;
        let mut pairs = Vec::new();
        for dom in &self.domains {
            if let Some(ei) = dom.heat_ext {
                let p_w = if dom.last_diss_w.is_finite() { dom.last_diss_w.max(0.0) } else { 0.0 };
                tot += p_w;
                pairs.push((ei, p_w));
            }
        }
        (tot, pairs)
    }

    /// Returns `true` when at least one MPM domain is backed by an out-of-process GPU helper
    /// whose step can overlap with CPU domain work.
    pub(crate) fn has_gpu_helper(&self) -> bool {
        !self.has_thermal_coupling() && self.domains.iter().any(|d| matches!(d.backend, DomainBackend::Helper(_)))
    }

    /// Snapshots coupled Chrono body kinematics and dispatches non-blocking step requests to all
    /// helper-backed MPM domains. Call [`Self::finish_step`] (or [`Self::cancel_step`] on error)
    /// to collect replies and apply body reaction wrenches.
    pub(crate) fn begin_step(&mut self, sim: &mut Sim, dt: f64) -> Result<MpmPendingStep, String> {
        for (slot, &bid) in self.body_states.iter_mut().zip(&self.body_ids) {
            *slot = sim.body_get(bid);
        }
        self.accum.fill(([0.0; 3], [0.0; 3]));

        let mut dispatched_helpers = Vec::new();
        let mut send_err: Option<String> = None;
        for (di, dom) in self.domains.iter_mut().enumerate() {
            for (kin, cb) in dom.kin_buf.iter_mut().zip(&dom.bodies) {
                let s = self.body_states[cb.body_idx];
                kin.pos = [s[0], s[1], s[2]];
                kin.quat = [s[3], s[4], s[5], s[6]];
                kin.vel = [s[7], s[8], s[9]];
                kin.angvel = [s[10], s[11], s[12]];
            }
            if let DomainBackend::Helper(helper) = &mut dom.backend {
                for (req_b, kin) in dom.bodies_req_buf.iter_mut().zip(&dom.kin_buf) {
                    req_b.pos = kin.pos;
                    req_b.quat = kin.quat;
                    req_b.vel = kin.vel;
                    req_b.angvel = kin.angvel;
                }
                let req = StepReq { cmd: "step", dt, include_particles: false, bodies: &dom.bodies_req_buf };
                if let Err(e) = helper.send_req(&req) {
                    send_err = Some(format!("{}: {e}", dom.name));
                    break;
                }
                dispatched_helpers.push(di);
            }
        }
        if let Some(msg) = send_err {
            self.cancel_step(MpmPendingStep { dt, dispatched_helpers });
            return Err(msg);
        }
        Ok(MpmPendingStep { dt, dispatched_helpers })
    }

    /// Collects replies from all dispatched helper-backed MPM domains, advances any CPU-fallback
    /// domains, and applies reaction wrenches to Chrono in deterministic domain order.
    pub(crate) fn finish_step(&mut self, sim: &mut Sim, pending: MpmPendingStep) -> Result<(), String> {
        let MpmPendingStep { dt, dispatched_helpers } = pending;
        let mut first_err: Option<String> = None;

        for (di, dom) in self.domains.iter_mut().enumerate() {
            let mut rigid_f_sum = [0.0_f64; 3];
            let mut rigid_t_sum = [0.0_f64; 3];
            let body_ch_base = dom.base + CHANNELS.len();
            match &mut dom.backend {
                DomainBackend::CpuFallback(cpu) => {
                    if first_err.is_some() {
                        continue;
                    }
                    let (st, wrenches) = match cpu.step_macro(dt, &dom.kin_buf) {
                        Ok(res) => res,
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(format!("{}: {e}", dom.name));
                            }
                            continue;
                        }
                    };
                    for (bi, (cb, w)) in dom.bodies.iter().zip(wrenches.iter()).enumerate() {
                        let (f, tq) = (w.force, w.torque);
                        for k in 0..3 {
                            rigid_f_sum[k] += f[k];
                            rigid_t_sum[k] += tq[k];
                            self.out[body_ch_base + 6 * bi + k] = f[k];
                            self.out[body_ch_base + 6 * bi + 3 + k] = tq[k];
                        }
                        let entry = &mut self.accum[cb.body_idx];
                        for k in 0..3 {
                            entry.0[k] += f[k];
                            entry.1[k] += tq[k];
                        }
                    }
                    let o = &mut self.out[dom.base..dom.base + CHANNELS.len()];
                    o[0] = st.particle_count as f64;
                    o[1] = st.total_mass;
                    o[2] = st.kinetic_energy;
                    o[3] = st.com[0];
                    o[4] = st.com[1];
                    o[5] = st.com[2];
                    o[6] = st.max_speed;
                    o[7] = rigid_f_sum[0];
                    o[8] = rigid_f_sum[1];
                    o[9] = rigid_f_sum[2];
                    o[10] = st.bbox_min[0];
                    o[11] = st.bbox_max[0];
                    o[12] = st.bbox_min[1];
                    o[13] = st.bbox_max[1];
                    o[14] = st.bbox_min[2];
                    o[15] = st.bbox_max[2];
                    o[16] = rigid_t_sum[0];
                    o[17] = rigid_t_sum[1];
                    o[18] = rigid_t_sum[2];
                    o[19] = f64::from(st.substeps);
                    o[20] = st.mean_pressure;
                    o[21] = st.max_plastic_strain;
                    o[22] = st.mean_density;
                    dom.last_diss_w = st.dissipation_power;
                    o[23] = dom.last_diss_w;
                    o[24] = dom.temp_k;
                }
                DomainBackend::Helper(helper) => {
                    if !dispatched_helpers.contains(&di) {
                        continue;
                    }
                    let rep: StepReply = match helper.recv_reply(T_STEP) {
                        Ok(r) => r,
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(format!("{}: {e}", dom.name));
                            }
                            continue;
                        }
                    };
                    if first_err.is_some() {
                        continue;
                    }
                    if let Some(secs) = rep.gpu_busy_secs
                        && secs.is_finite()
                        && secs >= 0.0
                    {
                        dom.gpu_busy_secs = Some(dom.gpu_busy_secs.unwrap_or(0.0) + secs);
                    }
                    for (bi, wv) in rep.wrenches.iter().enumerate() {
                        let Some(cb) = dom.bodies.get(bi) else { continue };
                        let f = wv.force;
                        let tq = wv.torque;
                        for k in 0..3 {
                            rigid_f_sum[k] += f[k];
                            rigid_t_sum[k] += tq[k];
                            self.out[body_ch_base + 6 * bi + k] = f[k];
                            self.out[body_ch_base + 6 * bi + 3 + k] = tq[k];
                        }
                        let entry = &mut self.accum[cb.body_idx];
                        for k in 0..3 {
                            entry.0[k] += f[k];
                            entry.1[k] += tq[k];
                        }
                    }
                    let o = &mut self.out[dom.base..dom.base + CHANNELS.len()];
                    o[0] = rep.particle_count as f64;
                    o[1] = rep.total_mass;
                    o[2] = rep.kinetic_energy;
                    o[3] = rep.com[0];
                    o[4] = rep.com[1];
                    o[5] = rep.com[2];
                    o[6] = rep.max_speed;
                    o[7] = rigid_f_sum[0];
                    o[8] = rigid_f_sum[1];
                    o[9] = rigid_f_sum[2];
                    o[10] = rep.bbox_min[0];
                    o[11] = rep.bbox_max[0];
                    o[12] = rep.bbox_min[1];
                    o[13] = rep.bbox_max[1];
                    o[14] = rep.bbox_min[2];
                    o[15] = rep.bbox_max[2];
                    o[16] = rigid_t_sum[0];
                    o[17] = rigid_t_sum[1];
                    o[18] = rigid_t_sum[2];
                    o[19] = f64::from(rep.substeps);
                    o[20] = rep.mean_pressure;
                    o[21] = rep.max_plastic_strain;
                    o[22] = rep.mean_density;
                    dom.last_diss_w = 0.0;
                    o[23] = 0.0;
                    o[24] = dom.temp_k;
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }

        // Push body reaction wrenches into Chrono local-frame accumulators
        for (bidx, fns_opt) in self.body_loads.iter().enumerate() {
            let Some(fns) = fns_opt else { continue };
            let s = self.body_states[bidx];
            let q_inv = qconj([s[3], s[4], s[5], s[6]]);
            let (fw, tw) = self.accum[bidx];
            let fl = qrot(q_inv, fw);
            let tl = qrot(q_inv, tw);
            for k in 0..3 {
                sim.function_set_const(fns[k], if fl[k].is_finite() { fl[k] } else { 0.0 });
                sim.function_set_const(fns[3 + k], if tl[k].is_finite() { tl[k] } else { 0.0 });
            }
        }

        if let Ok(mut b) = self.buf.lock() {
            b.clone_from(&self.out);
        }
        Ok(())
    }

    /// Drains replies from all dispatched helper-backed MPM domains without applying wrenches,
    /// keeping the helper pipes synchronized when the enclosing co-simulation step aborts early.
    pub(crate) fn cancel_step(&mut self, pending: MpmPendingStep) {
        for di in pending.dispatched_helpers {
            if let Some(dom) = self.domains.get_mut(di)
                && let DomainBackend::Helper(helper) = &mut dom.backend
            {
                let _ = helper.recv_reply::<StepReply>(T_STEP);
            }
        }
    }

    /// Advances all MPM domains across `dt` [s] and pushes two-way rigid-body reaction wrenches
    /// into Chrono's local-frame body-load accumulators before the Chrono mechanical step.
    pub fn step(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        let pending = self.begin_step(sim, dt)?;
        self.finish_step(sim, pending)
    }

    /// Returns `(gpu_active, reported_gpu_busy_secs)` across all MPM domains.
    /// When a GPU helper is active without reporting per-step GPU timing telemetry,
    /// returns `(true, None)` so callers can report `active (timing not reported)`.
    pub fn gpu_telemetry(&self) -> (bool, Option<f64>) {
        let mut any_gpu = false;
        let mut all_timed = true;
        let mut total = 0.0;
        for d in &self.domains {
            if d.is_gpu {
                any_gpu = true;
                match d.gpu_busy_secs {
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

    /// Number of MPM particle clouds managed by this runtime (one per `mpm_domain`).
    pub fn cloud_count(&self) -> usize {
        self.domains.len()
    }

    /// Emits `Visual::Particles` descriptors for all MPM domains indexed sequentially from
    /// `cloud_base` (sand tan `[214, 182, 122]`, snow `[235, 242, 250]`, elastomer `[85, 165, 215]`).
    pub fn visuals(&self, cloud_base: usize) -> Vec<Visual> {
        self.domains
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let color = match d.material {
                    MaterialKind::Sand => [214, 182, 122],
                    MaterialKind::Snow => [235, 242, 250],
                    MaterialKind::SoftSolid => [85, 165, 215],
                    MaterialKind::Viscous => [64, 156, 214],
                };
                Visual::Particles {
                    comp: d.comp_id,
                    cloud: cloud_base + i,
                    radius: d.particle_radius,
                    color,
                    name: d.name.clone(),
                }
            })
            .collect()
    }

    /// Streams current 3D particle positions `[[x, y, z], ...]` for each MPM domain
    /// (deterministically downsampled to at most `MAX_SNAPSHOT_PARTICLES` = 20,000 per domain)
    /// to append onto `Snapshot::particles`.
    pub fn particle_snapshots(&mut self) -> Vec<Vec<[f32; 3]>> {
        let mut out = Vec::with_capacity(self.domains.len());
        for dom in &mut self.domains {
            let pts = match &mut dom.backend {
                DomainBackend::CpuFallback(cpu) => cpu.export_positions(MAX_SNAPSHOT_PARTICLES).0,
                DomainBackend::Helper(helper) => {
                    let req = GetParticlesReq { cmd: "get_particles", max_particles: MAX_SNAPSHOT_PARTICLES };
                    match helper.call::<_, GetParticlesReply>(&req, T_CMD) {
                        Ok(reply) => {
                            if let Some(b64) = reply.positions_b64 {
                                match base64_decode(&b64) {
                                    Some(bytes) => {
                                        let mut pts = Vec::with_capacity(bytes.len() / 12);
                                        for c in bytes.chunks_exact(12) {
                                            pts.push([
                                                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                                                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                                                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                                            ]);
                                        }
                                        pts
                                    }
                                    None => {
                                        self.warnings
                                            .push(format!("{}: invalid base64 payload in get_particles", dom.name));
                                        Vec::new()
                                    }
                                }
                            } else {
                                reply.particles.or(reply.positions).unwrap_or_default()
                            }
                        }
                        Err(e) => {
                            self.warnings.push(format!("{}: get_particles failed: {e}", dom.name));
                            Vec::new()
                        }
                    }
                }
            };
            out.push(pts);
        }
        out
    }

    /// Consumes accumulated helper warnings / console lines for the run log.
    pub fn take_console(&mut self) -> Vec<String> {
        let mut logs = std::mem::take(&mut self.warnings);
        for d in &self.domains {
            if let DomainBackend::Helper(h) = &d.backend {
                for l in h.take_console() {
                    logs.push(format!("{}: {l}", d.name));
                }
            }
        }
        logs
    }
}

impl crate::assemble::Built {
    /// Advances all MPM continuum domains across `dt` [s], exchanges temperature and dissipation
    /// power with any wired thermal nodes, and pushes reaction wrenches to Chrono.
    pub(crate) fn mpm_step(&mut self, dt: f64) -> Result<(), String> {
        let Some(mut m) = self.domains.take_typed::<MpmRt>() else {
            return Ok(());
        };
        if m.has_thermal_coupling()
            && let Some(th) = self.domains.get_typed::<crate::thermal_net::Runtime>()
        {
            m.sync_thermal_before(th);
        }
        let r = m.step(&mut self.sim, dt);
        if r.is_ok()
            && m.has_thermal_coupling()
            && let Some(th) = self.domains.get_mut_typed::<crate::thermal_net::Runtime>()
        {
            m.push_heat_to_thermal(th);
        }
        self.domains.put_typed(m);
        r
    }
}
