//! Out-of-process external CLI mesher integration (Gmsh, TetGen, and Custom CLI).
//!
//! External meshers are always executed strictly out-of-process via CLI subprocesses
//! and temporary-directory file interchange — no external GPL/LGPL/AGPL meshing library
//! is linked into OpenMultiPhysics.
//!
//! # Workflow
//! 1. Create a unique temporary working directory guarded by an RAII cleanup handle
//!    so all scratch files are removed on success, error, cancellation, or panic.
//! 2. Export the evaluated geometry:
//!    - 3D with OpenCASCADE B-rep or direct CAD import (`.brep`/`.step`/`.stp`/`.iges`/`.igs`):
//!      passed directly to Gmsh (or Custom CLI when configured) to preserve exact analytic
//!      curves and sharp edges.
//!    - 3D/2D surfaces without B-rep: exported as binary STL (`input.stl`, SI meters).
//!    - 1D curves: exported as `.geo` polylines (Gmsh) or Wavefront `.obj` polylines (Custom CLI).
//! 3. Invoke the selected mesher subprocess directly via [`std::process::Command`] (never
//!    through a shell), polling cancellation and enforcing a wall-clock timeout.
//! 4. Parse the resulting volume/shell/line mesh via [`crate::fe::io::read_volume_mesh`],
//!    validate element dimension and family, promote or demote quadratic order, enforce
//!    positive element orientation (Chrono/OMP conventions), and call [`Mesh::finalize`].

use crate::fe::geom::{V3, add, cross, dist, dot, mat_t_vec, norm, rot_matrix, scale, sub};
use crate::fe::io::{is_cad, read_volume_mesh};
use crate::fe::{CANCELLED, ElemShape, Mesh, MeshParams, tet_volume};
use crate::geom::eval::{EvalOutcome, materialize_import_file};
use crate::geom::{GeomDim, GeomOp, GeometryAsset, MeshBackendOverride, MeshSpec};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

/// Default argument template for custom CLI meshers (compatible with Gmsh CLI).
pub const DEFAULT_CUSTOM_ARGS: &str =
    "{input} -3 -clmax {size} -clmin {min_size} -order {order} -format msh2 -o {output}";

/// Default output file extension for custom CLI meshers.
pub const DEFAULT_CUSTOM_OUTPUT_EXT: &str = ".msh";

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const MESH_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_CAPTURED_OUTPUT_BYTES: usize = 256 * 1024;

/// Meshing backend selected in process-wide Preferences (`OMP_MESHER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExternalMesherKind {
    #[default]
    BuiltIn,
    Gmsh,
    TetGen,
    Custom,
}

impl ExternalMesherKind {
    pub const ALL: [Self; 4] = [Self::BuiltIn, Self::Gmsh, Self::TetGen, Self::Custom];

    pub fn label(self) -> &'static str {
        match self {
            Self::BuiltIn => "Built-in (OMP)",
            Self::Gmsh => "Gmsh",
            Self::TetGen => "TetGen",
            Self::Custom => "Custom CLI",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        let k: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
        match k.as_str() {
            "builtin" | "omp" | "internal" | "default" => Some(Self::BuiltIn),
            "gmsh" => Some(Self::Gmsh),
            "tetgen" => Some(Self::TetGen),
            "custom" | "cli" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Process-wide external mesher preferences applied when not overridden by environment
/// variables (`OMP_MESHER`, `OMP_GMSH_PATH`, `OMP_TETGEN_PATH`, `OMP_MESHER_PATH`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct MesherSettings {
    /// Active meshing backend.
    pub backend: ExternalMesherKind,
    /// Optional explicit path to the `gmsh` executable (empty = auto-detect).
    pub gmsh_path: String,
    /// Optional explicit path to the `tetgen` executable (empty = auto-detect).
    pub tetgen_path: String,
    /// Path or command name for a custom CLI mesher.
    pub custom_path: String,
    /// Argument template for the custom CLI mesher supporting `{input}`, `{output}`,
    /// `{size}`, `{min_size}`, `{growth}`, `{order}`, `{dim}`, `{crease}`, `{shape}`.
    pub custom_args: String,
    /// Output mesh extension produced by the custom CLI mesher (e.g. `.msh`, `.vtk`, `.vtu`, `.inp`, `.ele`).
    pub custom_output_ext: String,
    /// Optional extra CLI flags appended to Gmsh / TetGen / Custom invocations.
    pub extra_args: String,
    /// When `true`, fall back to the built-in OMP mesher with a warning if the external mesher fails.
    pub fallback_to_builtin: bool,
}

impl Default for MesherSettings {
    fn default() -> Self {
        Self {
            backend: ExternalMesherKind::BuiltIn,
            gmsh_path: String::new(),
            tetgen_path: String::new(),
            custom_path: String::new(),
            custom_args: DEFAULT_CUSTOM_ARGS.to_string(),
            custom_output_ext: DEFAULT_CUSTOM_OUTPUT_EXT.to_string(),
            extra_args: String::new(),
            fallback_to_builtin: false,
        }
    }
}

fn mesher_settings_lock() -> &'static RwLock<MesherSettings> {
    static LOCK: OnceLock<RwLock<MesherSettings>> = OnceLock::new();
    LOCK.get_or_init(|| RwLock::new(MesherSettings::default()))
}

/// Returns the active process-wide external mesher preferences (before environment overrides).
pub fn mesher_settings() -> MesherSettings {
    mesher_settings_lock().read().map(|g| g.clone()).unwrap_or_default()
}

/// Updates the active process-wide external mesher preferences immediately.
pub fn set_mesher_settings(next: MesherSettings) {
    if let Ok(mut g) = mesher_settings_lock().write() {
        *g = next;
    }
}

/// Returns the effective [`MesherSettings`] after applying environment variable overrides:
/// - `OMP_MESHER` (`builtin` | `gmsh` | `tetgen` | `custom`)
/// - `OMP_GMSH_PATH`
/// - `OMP_TETGEN_PATH`
/// - `OMP_MESHER_PATH`
pub fn effective_mesher_settings() -> MesherSettings {
    let mut cfg = mesher_settings();
    if let Some(raw) = omp_env::value("OMP_MESHER")
        && let Some(kind) = ExternalMesherKind::from_str_opt(&raw)
    {
        cfg.backend = kind;
    }
    let generic_path = omp_env::value("OMP_MESHER_PATH").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let gmsh_env = omp_env::value("OMP_GMSH_PATH").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let tetgen_env = omp_env::value("OMP_TETGEN_PATH").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());

    if let Some(p) = gmsh_env {
        cfg.gmsh_path = p;
    } else if cfg.backend == ExternalMesherKind::Gmsh
        && let Some(ref p) = generic_path
    {
        cfg.gmsh_path = p.clone();
    }
    if let Some(p) = tetgen_env {
        cfg.tetgen_path = p;
    } else if cfg.backend == ExternalMesherKind::TetGen
        && let Some(ref p) = generic_path
    {
        cfg.tetgen_path = p.clone();
    }
    if let Some(p) = generic_path {
        cfg.custom_path = p;
    }
    cfg
}

/// Resolves whether meshing for `override_mode` should invoke an external backend (`Ok(Some(kind))`)
/// or the built-in OMP mesher (`Ok(None)`).
pub fn active_external_backend(override_mode: MeshBackendOverride) -> Result<Option<ExternalMesherKind>, String> {
    let settings = effective_mesher_settings();
    resolve_effective_backend(override_mode, &settings)
}

fn resolve_effective_backend(
    override_mode: MeshBackendOverride,
    settings: &MesherSettings,
) -> Result<Option<ExternalMesherKind>, String> {
    match override_mode {
        MeshBackendOverride::BuiltIn => Ok(None),
        MeshBackendOverride::Default => match settings.backend {
            ExternalMesherKind::BuiltIn => Ok(None),
            other => Ok(Some(other)),
        },
        MeshBackendOverride::External => match settings.backend {
            ExternalMesherKind::BuiltIn => {
                if detect_executable(ExternalMesherKind::Gmsh, &settings.gmsh_path).is_some() {
                    Ok(Some(ExternalMesherKind::Gmsh))
                } else if detect_executable(ExternalMesherKind::TetGen, &settings.tetgen_path).is_some() {
                    Ok(Some(ExternalMesherKind::TetGen))
                } else if !settings.custom_path.trim().is_empty()
                    && detect_executable(ExternalMesherKind::Custom, &settings.custom_path).is_some()
                {
                    Ok(Some(ExternalMesherKind::Custom))
                } else {
                    Err(
                        "per-asset mesher backend is set to 'External mesher', but Preferences is set to Built-in and neither Gmsh nor TetGen was found on PATH; configure an external mesher in Preferences"
                            .to_string(),
                    )
                }
            }
            other => Ok(Some(other)),
        },
    }
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(PRIME);
    }
    *h ^= 0xff;
    *h = h.wrapping_mul(PRIME);
}

fn configured_path_for(kind: ExternalMesherKind, settings: &MesherSettings) -> &str {
    match kind {
        ExternalMesherKind::BuiltIn => "",
        ExternalMesherKind::Gmsh => &settings.gmsh_path,
        ExternalMesherKind::TetGen => &settings.tetgen_path,
        ExternalMesherKind::Custom => &settings.custom_path,
    }
}

/// Deterministic 64-bit fingerprint of the effective mesher backend and configuration for
/// `override_mode`. Included in mesh cache keys so changing mesher preferences or paths
/// invalidates cached meshes immediately.
pub fn settings_fingerprint(override_mode: MeshBackendOverride) -> u64 {
    let settings = effective_mesher_settings();
    settings_fingerprint_with(override_mode, &settings)
}

fn settings_fingerprint_with(override_mode: MeshBackendOverride, settings: &MesherSettings) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let effective = resolve_effective_backend(override_mode, settings).ok().flatten();
    let tag: u8 = match effective {
        None => 0,
        Some(ExternalMesherKind::BuiltIn) => 0,
        Some(ExternalMesherKind::Gmsh) => 1,
        Some(ExternalMesherKind::TetGen) => 2,
        Some(ExternalMesherKind::Custom) => 3,
    };
    fnv1a_update(&mut h, &[tag]);
    if tag == 0 {
        // Distinguish explicit External-override error state (when no mesher detected) from BuiltIn.
        let is_ext_err = matches!(override_mode, MeshBackendOverride::External);
        fnv1a_update(&mut h, &[u8::from(is_ext_err), u8::from(settings.fallback_to_builtin)]);
        return h;
    }
    let kind = effective.unwrap();
    let cfg_path = configured_path_for(kind, settings);
    fnv1a_update(&mut h, cfg_path.trim().as_bytes());
    if let Some(resolved) = detect_executable(kind, cfg_path) {
        fnv1a_update(&mut h, resolved.to_string_lossy().as_bytes());
    }
    fnv1a_update(&mut h, settings.custom_args.as_bytes());
    fnv1a_update(&mut h, settings.custom_output_ext.as_bytes());
    fnv1a_update(&mut h, settings.extra_args.as_bytes());
    fnv1a_update(&mut h, &[u8::from(settings.fallback_to_builtin)]);
    h
}

// ------------------------------------------------------------------ executable detection & probing

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\"))
        && let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

fn is_executable_file(p: &Path) -> bool {
    if !p.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(p).map(|m| m.permissions().mode() & 0o111 != 0).unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn search_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
        #[cfg(windows)]
        {
            if Path::new(name).extension().is_none() {
                for ext in [".exe", ".cmd", ".bat"] {
                    let cand_ext = dir.join(format!("{name}{ext}"));
                    if is_executable_file(&cand_ext) {
                        return Some(cand_ext);
                    }
                }
            }
        }
    }
    None
}

fn resolve_candidate(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let has_sep = trimmed.contains('/') || trimmed.contains('\\') || trimmed.starts_with('~');
    if has_sep {
        let p = expand_tilde(trimmed);
        if is_executable_file(&p) {
            return Some(p);
        }
        #[cfg(windows)]
        {
            if p.extension().is_none() {
                for ext in ["exe", "cmd", "bat"] {
                    let pe = p.with_extension(ext);
                    if is_executable_file(&pe) {
                        return Some(pe);
                    }
                }
            }
        }
        return None;
    }
    search_in_path(trimmed)
}

/// Locates the executable for `kind`, checking `configured_path` first (when non-empty),
/// then environment variable overrides (`OMP_GMSH_PATH` / `OMP_TETGEN_PATH` / `OMP_MESHER_PATH`),
/// then `PATH`, and finally common macOS / Linux / Windows installation paths.
pub fn detect_executable(kind: ExternalMesherKind, configured_path: &str) -> Option<PathBuf> {
    if kind == ExternalMesherKind::BuiltIn {
        return None;
    }
    let cfg = configured_path.trim();
    if !cfg.is_empty() {
        return resolve_candidate(cfg);
    }

    let env_names: &[&str] = match kind {
        ExternalMesherKind::BuiltIn => return None,
        ExternalMesherKind::Gmsh => &["OMP_GMSH_PATH", "OMP_MESHER_PATH"],
        ExternalMesherKind::TetGen => &["OMP_TETGEN_PATH", "OMP_MESHER_PATH"],
        ExternalMesherKind::Custom => &["OMP_MESHER_PATH"],
    };
    for env_name in env_names {
        if let Some(env_val) = omp_env::value(env_name)
            && !env_val.trim().is_empty()
        {
            return resolve_candidate(&env_val);
        }
    }

    match kind {
        ExternalMesherKind::BuiltIn | ExternalMesherKind::Custom => None,
        ExternalMesherKind::Gmsh => {
            if let Some(p) = search_in_path("gmsh") {
                return Some(p);
            }
            let candidates: &[&str] = &[
                "/opt/homebrew/bin/gmsh",
                "/usr/local/bin/gmsh",
                "/Applications/Gmsh.app/Contents/MacOS/gmsh",
                "~/Applications/Gmsh.app/Contents/MacOS/gmsh",
                "/usr/bin/gmsh",
                "/snap/bin/gmsh",
                r"C:\Program Files\Gmsh\gmsh.exe",
                r"C:\Program Files (x86)\Gmsh\gmsh.exe",
                r"C:\gmsh\gmsh.exe",
            ];
            candidates.iter().find_map(|c| resolve_candidate(c))
        }
        ExternalMesherKind::TetGen => {
            if let Some(p) = search_in_path("tetgen") {
                return Some(p);
            }
            let candidates: &[&str] = &[
                "/opt/homebrew/bin/tetgen",
                "/usr/local/bin/tetgen",
                "/usr/bin/tetgen",
                r"C:\Program Files\TetGen\tetgen.exe",
                r"C:\tetgen\tetgen.exe",
            ];
            candidates.iter().find_map(|c| resolve_candidate(c))
        }
    }
}

fn read_capped<R: Read>(mut reader: R, limit: usize) -> String {
    let mut kept = Vec::new();
    let mut buf = [0u8; 4096];
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        if kept.len() < limit {
            let take = (limit - kept.len()).min(n);
            kept.extend_from_slice(&buf[..take]);
        }
    }
    String::from_utf8_lossy(&kept).into_owned()
}

struct CmdOutput {
    status: ExitStatus,
    stdout: String,
    stderr: String,
}

fn run_command_bounded(
    mut cmd: Command,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<CmdOutput, String> {
    cmd.env_remove("OMP_MULTICALL");
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| format!("failed to launch external mesher: {e}"))?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let out_handle = std::thread::spawn(move || {
        stdout_pipe.map(|p| read_capped(p, MAX_CAPTURED_OUTPUT_BYTES)).unwrap_or_default()
    });
    let err_handle = std::thread::spawn(move || {
        stderr_pipe.map(|p| read_capped(p, MAX_CAPTURED_OUTPUT_BYTES)).unwrap_or_default()
    });

    let start = Instant::now();
    let status = loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = out_handle.join();
            let _ = err_handle.join();
            return Err(CANCELLED.to_string());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(format!("external mesher timed out after {} s", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(format!("failed waiting on external mesher: {e}"));
            }
        }
    };

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Ok(CmdOutput { status, stdout, stderr })
}

fn first_meaningful_line(kind: ExternalMesherKind, stdout: &str, stderr: &str) -> Option<String> {
    let lines = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .filter(|l| !l.is_empty());

    if kind == ExternalMesherKind::TetGen {
        let all: Vec<&str> = lines.collect();
        if let Some(v) = all.iter().find(|l| {
            let lo = l.to_ascii_lowercase();
            lo.contains("version") || lo.contains("tetgen")
        }) {
            return Some((*v).to_string());
        }
        return all.first().map(|s| (*s).to_string());
    }
    lines.into_iter().next().map(str::to_string)
}

/// Probes an external mesher executable by running it with version/help flags under a ~5 s
/// timeout, returning the trimmed first meaningful output line or a clear error message.
pub fn probe_mesher(kind: ExternalMesherKind, configured_path: &str) -> Result<String, String> {
    if kind == ExternalMesherKind::BuiltIn {
        return Ok("Built-in OMP mesher".to_string());
    }
    let exe = detect_executable(kind, configured_path).ok_or_else(|| {
        let cfg = configured_path.trim();
        if !cfg.is_empty() {
            format!("{} executable not found or not executable at '{cfg}'", kind.label())
        } else {
            format!("{} executable not found on PATH or standard install locations", kind.label())
        }
    })?;

    let probe_flags: &[&str] = match kind {
        ExternalMesherKind::BuiltIn => &[],
        ExternalMesherKind::Gmsh => &["--version", "-version"],
        ExternalMesherKind::TetGen => &["-h"],
        ExternalMesherKind::Custom => &["--version", "-version", "-h"],
    };

    let mut last_err = String::new();
    for flag in probe_flags {
        let mut cmd = Command::new(&exe);
        cmd.arg(flag);
        match run_command_bounded(cmd, PROBE_TIMEOUT, None) {
            Ok(out) => {
                if let Some(line) = first_meaningful_line(kind, &out.stdout, &out.stderr) {
                    if out.status.success() || kind == ExternalMesherKind::TetGen {
                        return Ok(line);
                    }
                    last_err = format!("{} exited with {}: {line}", exe.display(), out.status);
                } else if out.status.success() {
                    return Ok(format!("{} (ok)", exe.display()));
                } else {
                    last_err = format!("{} exited with {}", exe.display(), out.status);
                }
            }
            Err(e) => {
                last_err = e;
            }
        }
    }
    Err(if last_err.is_empty() {
        format!("failed to probe {} at '{}'", kind.label(), exe.display())
    } else {
        last_err
    })
}

// ------------------------------------------------------------------ RAII temp work directory

struct TempWorkDir {
    path: PathBuf,
}

impl TempWorkDir {
    fn new() -> Result<Self, String> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("omp_ext_mesh_{pid}_{seq}"));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create temporary external-mesher directory: {e}"))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ------------------------------------------------------------------ CLI argument splitting & placeholders

/// Splits a CLI argument string into tokens, respecting single- and double-quoted segments
/// while preserving Windows-style backslashes inside paths.
pub(crate) fn split_shell_args(input: &str) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                } else {
                    cur.push(c);
                }
            }
            Some('"') => {
                if c == '"' {
                    quote = None;
                } else if c == '\\' {
                    if let Some(&next) = chars.peek()
                        && (next == '"' || next == '\\')
                    {
                        cur.push(chars.next().unwrap());
                    } else {
                        cur.push(c);
                    }
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    in_token = true;
                }
                '\\' => {
                    in_token = true;
                    if let Some(&next) = chars.peek()
                        && (next.is_whitespace() || next == '"' || next == '\'')
                    {
                        cur.push(chars.next().unwrap());
                    } else {
                        cur.push(c);
                    }
                }
                c if c.is_whitespace() => {
                    if in_token {
                        args.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                }
                _ => {
                    cur.push(c);
                    in_token = true;
                }
            },
            Some(_) => unreachable!(),
        }
    }
    if let Some(q) = quote {
        return Err(format!("unclosed quote ({q}) in external mesher arguments"));
    }
    if in_token {
        args.push(cur);
    }
    Ok(args)
}

struct PlaceholderValues {
    input: String,
    output: String,
    size: String,
    min_size: String,
    growth: String,
    order: String,
    dim: String,
    crease: String,
    shape: String,
}

fn format_scalar(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let s = format!("{v:.12}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

fn substitute_token(tok: &str, vals: &PlaceholderValues) -> String {
    tok.replace("{input}", &vals.input)
        .replace("{output}", &vals.output)
        .replace("{size}", &vals.size)
        .replace("{min_size}", &vals.min_size)
        .replace("{growth}", &vals.growth)
        .replace("{order}", &vals.order)
        .replace("{dim}", &vals.dim)
        .replace("{crease}", &vals.crease)
        .replace("{shape}", &vals.shape)
}

fn build_args_from_template(template: &str, vals: &PlaceholderValues) -> Result<Vec<String>, String> {
    // Split template BEFORE substitution so filesystem paths containing spaces remain intact.
    let tokens = split_shell_args(template)?;
    Ok(tokens.into_iter().map(|t| substitute_token(&t, vals)).collect())
}

// ------------------------------------------------------------------ geometry export helpers

fn write_binary_stl(path: &Path, verts: &[V3], tris: &[[u32; 3]]) -> Result<(), String> {
    if tris.is_empty() || verts.is_empty() {
        return Err("evaluated geometry has no surface triangles to export for external mesher".to_string());
    }
    let mut out = Vec::with_capacity(84 + 50 * tris.len());
    let mut header = [0u8; 80];
    let label = b"OpenMultiPhysics External Mesher Input STL";
    header[..label.len()].copy_from_slice(label);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());

    for t in tris {
        let p0 = verts.get(t[0] as usize).copied().ok_or("surface triangle vertex index out of range")?;
        let p1 = verts.get(t[1] as usize).copied().ok_or("surface triangle vertex index out of range")?;
        let p2 = verts.get(t[2] as usize).copied().ok_or("surface triangle vertex index out of range")?;
        let cr = cross(sub(p1, p0), sub(p2, p0));
        let len = norm(cr);
        let n = if len > 1e-30 { scale(cr, 1.0 / len) } else { [0.0, 0.0, 1.0] };
        for c in n {
            out.extend_from_slice(&(c as f32).to_le_bytes());
        }
        for p in [p0, p1, p2] {
            for c in p {
                out.extend_from_slice(&(c as f32).to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    std::fs::write(path, &out).map_err(|e| format!("failed to write STL input '{}': {e}", path.display()))
}

fn write_1d_obj(path: &Path, curves: &[Vec<V3>]) -> Result<(), String> {
    if curves.is_empty() {
        return Err("1D geometry has no curves to export for external mesher".to_string());
    }
    let mut text = String::new();
    let mut next_v = 1usize;
    for pts in curves {
        if pts.len() < 2 {
            continue;
        }
        let start_v = next_v;
        for p in pts {
            let _ = writeln!(&mut text, "v {:.15e} {:.15e} {:.15e}", p[0], p[1], p[2]);
            next_v += 1;
        }
        let _ = write!(&mut text, "l");
        for idx in start_v..next_v {
            let _ = write!(&mut text, " {idx}");
        }
        text.push('\n');
    }
    if next_v == 1 {
        return Err("1D geometry curves have fewer than 2 points".to_string());
    }
    std::fs::write(path, text).map_err(|e| format!("failed to write 1D OBJ input '{}': {e}", path.display()))
}

/// Checks if an exact CAD B-rep file is available for 3D geometry (either from OCCT evaluation
/// or from a single unmodified CAD `SurfaceImport`).
fn find_direct_cad_input(asset: &GeometryAsset, outcome: &EvalOutcome) -> Option<PathBuf> {
    if asset.dim != GeomDim::D3 {
        return None;
    }
    if let Some(ref p) = outcome.brep_path {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let enabled: Vec<_> = asset.features.iter().filter(|f| f.enabled).collect();
    if enabled.len() == 1
        && let GeomOp::SurfaceImport { src } = &enabled[0].shape
        && (src.scale - 1.0).abs() <= 1e-12
        && src.offset.iter().all(|&c| c.abs() <= 1e-12)
        && let Ok(mat_path) = materialize_import_file(src)
        && is_cad(&mat_path)
    {
        let pb = PathBuf::from(&mat_path);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn copy_cad_into_workdir(src: &Path, work_dir: &Path) -> Result<String, String> {
    let ext = src
        .extension()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("brep");
    let fname = format!("input.{ext}");
    let dst = work_dir.join(&fname);
    std::fs::copy(src, &dst)
        .map_err(|e| format!("failed to stage CAD input '{}' for external mesher: {e}", src.display()))?;
    Ok(fname)
}

fn write_gmsh_1d_geo(path: &Path, curves: &[Vec<V3>], min_size: f64, max_size: f64, order: usize) -> Result<(), String> {
    if curves.is_empty() {
        return Err("1D geometry has no curves to mesh with Gmsh".to_string());
    }
    let mut geo = String::new();
    let mut pt_map: HashMap<[i64; 3], usize> = HashMap::new();
    let mut next_pt = 1usize;
    let mut next_line = 1usize;
    let tol_inv = 1e9;

    for pts in curves {
        if pts.len() < 2 {
            continue;
        }
        let mut ids = Vec::with_capacity(pts.len());
        for &p in pts {
            let key = [
                (p[0] * tol_inv).round() as i64,
                (p[1] * tol_inv).round() as i64,
                (p[2] * tol_inv).round() as i64,
            ];
            let id = *pt_map.entry(key).or_insert_with(|| {
                let id = next_pt;
                next_pt += 1;
                let _ = writeln!(
                    &mut geo,
                    "Point({id}) = {{{:.15e}, {:.15e}, {:.15e}, {:.15e}}};",
                    p[0], p[1], p[2], max_size
                );
                id
            });
            ids.push(id);
        }
        for w in ids.windows(2) {
            if w[0] != w[1] {
                let _ = writeln!(&mut geo, "Line({next_line}) = {{{}, {}}};", w[0], w[1]);
                next_line += 1;
            }
        }
    }
    if next_line == 1 {
        return Err("1D geometry curves produced no non-degenerate segments for Gmsh".to_string());
    }
    let _ = writeln!(&mut geo, "Mesh.MeshSizeMin = {:.15e};", min_size);
    let _ = writeln!(&mut geo, "Mesh.MeshSizeMax = {:.15e};", max_size);
    let _ = writeln!(&mut geo, "Mesh.ElementOrder = {order};");
    let _ = writeln!(&mut geo, "Mesh.MshFileVersion = 2.2;");

    std::fs::write(path, geo).map_err(|e| format!("failed to write Gmsh 1D script: {e}"))
}

// ------------------------------------------------------------------ backend runners

fn format_process_failure(tool: &str, out: &CmdOutput) -> String {
    let detail = out
        .stderr
        .lines()
        .chain(out.stdout.lines())
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(6)
        .collect::<Vec<_>>()
        .join(" | ");
    if detail.is_empty() {
        format!("{tool} failed with exit status {}", out.status)
    } else {
        format!("{tool} failed ({}): {detail}", out.status)
    }
}

fn run_gmsh(
    exe: &Path,
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    spec: &MeshSpec,
    settings: &MesherSettings,
    work_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<(Mesh, Vec<String>), String> {
    let order: usize = if params.shape == params.shape.linear() { 1 } else { 2 };
    let max_size = params.size.max(1e-9);
    let min_size = params.min_size.max(1e-10).min(max_size);
    let crease = spec.crease_angle.clamp(1.0, 179.0);
    let geo_path = work_dir.join("mesh.geo");
    let out_path = work_dir.join("output.msh");
    let mut warnings = Vec::new();
    let mut used_direct_cad = false;

    let dim_flag = match asset.dim {
        GeomDim::D1 => {
            write_gmsh_1d_geo(&geo_path, &outcome.curves_1d, min_size, max_size, order)?;
            "-1"
        }
        GeomDim::D2 => {
            let stl_path = work_dir.join("input.stl");
            write_binary_stl(&stl_path, &outcome.preview.verts, &outcome.preview.tris)?;
            let mut geo = String::new();
            let _ = writeln!(&mut geo, "Merge \"input.stl\";");
            let _ = writeln!(&mut geo, "Angle = {:.6};", crease);
            let _ = writeln!(&mut geo, "ClassifySurfaces{{Angle * Pi / 180, 1, 1, Pi}};");
            let _ = writeln!(&mut geo, "CreateGeometry;");
            let _ = writeln!(&mut geo, "Mesh.MeshSizeMin = {:.15e};", min_size);
            let _ = writeln!(&mut geo, "Mesh.MeshSizeMax = {:.15e};", max_size);
            let _ = writeln!(&mut geo, "Mesh.ElementOrder = {order};");
            let _ = writeln!(&mut geo, "Mesh.MshFileVersion = 2.2;");
            if params.shape.linear() == ElemShape::Quad4 {
                let _ = writeln!(&mut geo, "Mesh.RecombineAll = 1;");
                let _ = writeln!(&mut geo, "Mesh.SubdivisionAlgorithm = 1;");
            }
            std::fs::write(&geo_path, geo).map_err(|e| format!("failed to write Gmsh 2D script: {e}"))?;
            "-2"
        }
        GeomDim::D3 => {
            let mut geo = String::new();
            if let Some(cad_src) = find_direct_cad_input(asset, outcome) {
                let staged = copy_cad_into_workdir(&cad_src, work_dir)?;
                let _ = writeln!(&mut geo, "SetFactory(\"OpenCASCADE\");");
                let _ = writeln!(&mut geo, "Merge \"{staged}\";");
                used_direct_cad = true;
            } else {
                let stl_path = work_dir.join("input.stl");
                write_binary_stl(&stl_path, &outcome.preview.verts, &outcome.preview.tris)?;
                let _ = writeln!(&mut geo, "Merge \"input.stl\";");
                let _ = writeln!(&mut geo, "Angle = {:.6};", crease);
                let _ = writeln!(&mut geo, "ClassifySurfaces{{Angle * Pi / 180, 1, 1, Pi}};");
                let _ = writeln!(&mut geo, "CreateGeometry;");
                let _ = writeln!(&mut geo, "Surface Loop(1) = Surface{{:}};");
                let _ = writeln!(&mut geo, "Volume(1) = {{1}};");
            }
            let _ = writeln!(&mut geo, "Mesh.MeshSizeMin = {:.15e};", min_size);
            let _ = writeln!(&mut geo, "Mesh.MeshSizeMax = {:.15e};", max_size);
            let _ = writeln!(&mut geo, "Mesh.ElementOrder = {order};");
            let _ = writeln!(&mut geo, "Mesh.MshFileVersion = 2.2;");
            let _ = writeln!(&mut geo, "Mesh.Optimize = 1;");
            if params.shape.linear() == ElemShape::Hex8 {
                let _ = writeln!(&mut geo, "Mesh.RecombineAll = 1;");
                let _ = writeln!(&mut geo, "Mesh.Recombine3DAll = 1;");
                let _ = writeln!(&mut geo, "Mesh.SubdivisionAlgorithm = 2;");
            }
            std::fs::write(&geo_path, geo).map_err(|e| format!("failed to write Gmsh 3D script: {e}"))?;
            "-3"
        }
    };

    if asset.dim == GeomDim::D3 && outcome.regions_3d.len() > 1 && !used_direct_cad {
        warnings.push(
            "Gmsh meshed a multi-region 3D asset from its outer surface triangulation; elements are tagged by centroid region"
                .to_string(),
        );
    }

    let mut cmd = Command::new(exe);
    cmd.current_dir(work_dir);
    cmd.arg("mesh.geo").arg(dim_flag).arg("-format").arg("msh2").arg("-o").arg("output.msh");
    if !settings.extra_args.trim().is_empty() {
        cmd.args(split_shell_args(&settings.extra_args)?);
    }

    let out = run_command_bounded(cmd, MESH_TIMEOUT, cancel)?;
    if !out.status.success() {
        return Err(format_process_failure("Gmsh", &out));
    }
    if !out_path.is_file() {
        return Err("Gmsh succeeded but did not produce output.msh".to_string());
    }
    let mesh = read_volume_mesh(&out_path.to_string_lossy())?;
    Ok((mesh, warnings))
}

fn run_tetgen(
    exe: &Path,
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    settings: &MesherSettings,
    work_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<(Mesh, Vec<String>), String> {
    if asset.dim != GeomDim::D3 || params.shape.linear() != ElemShape::Tet4 {
        return Err(format!(
            "TetGen only supports 3D tetrahedral meshes (Tet4 / Tet10), not {:?} in {:?}",
            params.shape, asset.dim
        ));
    }
    let stl_path = work_dir.join("input.stl");
    write_binary_stl(&stl_path, &outcome.preview.verts, &outcome.preview.tris)?;

    // Regular tetrahedron of edge length h has volume h^3 / (6 * sqrt(2)) ≈ 0.11785 * h^3.
    let max_vol = (0.118 * params.size.max(1e-6).powi(3)).max(1e-18);
    let mut cmd = Command::new(exe);
    cmd.current_dir(work_dir);
    cmd.arg(format!("-pq1.4a{max_vol:.12e}"));
    if !settings.extra_args.trim().is_empty() {
        cmd.args(split_shell_args(&settings.extra_args)?);
    }
    cmd.arg("input.stl");

    let out = run_command_bounded(cmd, MESH_TIMEOUT, cancel)?;
    if !out.status.success() {
        return Err(format_process_failure("TetGen", &out));
    }
    let ele_path = work_dir.join("input.1.ele");
    let node_path = work_dir.join("input.1.node");
    if !ele_path.is_file() || !node_path.is_file() {
        return Err("TetGen succeeded but did not produce input.1.node / input.1.ele".to_string());
    }
    let mesh = read_volume_mesh(&ele_path.to_string_lossy())?;
    let mut warnings = Vec::new();
    if outcome.regions_3d.len() > 1 {
        warnings.push(
            "TetGen meshed a multi-region 3D asset from its outer surface triangulation; elements are tagged by centroid region"
                .to_string(),
        );
    }
    Ok((mesh, warnings))
}

fn run_custom(
    exe: &Path,
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    spec: &MeshSpec,
    settings: &MesherSettings,
    work_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<(Mesh, Vec<String>), String> {
    let args_lo = settings.custom_args.to_ascii_lowercase();
    let wants_cad = args_lo.contains("brep") || args_lo.contains("step") || args_lo.contains("stp");

    let input_path = match asset.dim {
        GeomDim::D1 => {
            let p = work_dir.join("input.obj");
            write_1d_obj(&p, &outcome.curves_1d)?;
            p
        }
        GeomDim::D2 => {
            let p = work_dir.join("input.stl");
            write_binary_stl(&p, &outcome.preview.verts, &outcome.preview.tris)?;
            p
        }
        GeomDim::D3 => {
            if wants_cad && let Some(cad_src) = find_direct_cad_input(asset, outcome) {
                let staged = copy_cad_into_workdir(&cad_src, work_dir)?;
                work_dir.join(staged)
            } else {
                let p = work_dir.join("input.stl");
                write_binary_stl(&p, &outcome.preview.verts, &outcome.preview.tris)?;
                p
            }
        }
    };

    let raw_ext = settings.custom_output_ext.trim();
    let ext = if raw_ext.is_empty() {
        DEFAULT_CUSTOM_OUTPUT_EXT.to_string()
    } else if raw_ext.starts_with('.') {
        raw_ext.to_string()
    } else {
        format!(".{raw_ext}")
    };
    let output_path = work_dir.join(format!("output{ext}"));

    let vals = PlaceholderValues {
        input: input_path.to_string_lossy().into_owned(),
        output: output_path.to_string_lossy().into_owned(),
        size: format_scalar(params.size),
        min_size: format_scalar(params.min_size),
        growth: format_scalar(params.growth),
        order: if params.shape == params.shape.linear() { "1" } else { "2" }.to_string(),
        dim: match asset.dim {
            GeomDim::D1 => "1",
            GeomDim::D2 => "2",
            GeomDim::D3 => "3",
        }
        .to_string(),
        crease: format_scalar(spec.crease_angle),
        shape: format!("{:?}", params.shape),
    };

    let mut args = build_args_from_template(&settings.custom_args, &vals)?;
    if !settings.extra_args.trim().is_empty() {
        args.extend(build_args_from_template(&settings.extra_args, &vals)?);
    }

    let mut cmd = Command::new(exe);
    cmd.current_dir(work_dir);
    cmd.args(&args);

    let out = run_command_bounded(cmd, MESH_TIMEOUT, cancel)?;
    if !out.status.success() {
        return Err(format_process_failure("Custom CLI mesher", &out));
    }
    if !output_path.is_file() {
        return Err(format!(
            "Custom CLI mesher succeeded but did not create expected output file '{}'",
            output_path.display()
        ));
    }
    let mesh = read_volume_mesh(&output_path.to_string_lossy())?;
    Ok((mesh, Vec::new()))
}

// ------------------------------------------------------------------ post-processing & orientation

fn orient_mesh_elements(m: &mut Mesh, plane_normal: Option<V3>) {
    let lin = m.shape.linear();
    match lin {
        ElemShape::Tet4 => {
            for e in m.elems.iter_mut() {
                if e.len() < 4 {
                    continue;
                }
                let v = tet_volume(
                    m.nodes[e[0] as usize],
                    m.nodes[e[1] as usize],
                    m.nodes[e[2] as usize],
                    m.nodes[e[3] as usize],
                );
                if v < 0.0 {
                    e.swap(1, 2);
                    if m.shape == ElemShape::Tet10 && e.len() >= 10 {
                        // Chrono Tet10 edges: 01(4), 12(5), 20(6), 03(7), 13(8), 23(9)
                        e.swap(4, 6);
                        e.swap(8, 9);
                    }
                }
            }
        }
        ElemShape::Hex8 => {
            for e in m.elems.iter_mut() {
                if e.len() < 8 {
                    continue;
                }
                let v = tet_volume(
                    m.nodes[e[0] as usize],
                    m.nodes[e[1] as usize],
                    m.nodes[e[3] as usize],
                    m.nodes[e[4] as usize],
                );
                if v < 0.0 {
                    if m.shape == ElemShape::Hex20 && e.len() >= 20 {
                        let old = e.clone();
                        let corner = [0, 3, 2, 1, 4, 7, 6, 5];
                        for k in 0..8 {
                            e[k] = old[corner[k]];
                        }
                        let edge = [3, 2, 1, 0, 7, 6, 5, 4, 8, 11, 10, 9];
                        for k in 0..12 {
                            e[8 + k] = old[8 + edge[k]];
                        }
                    } else {
                        e.swap(1, 3);
                        e.swap(5, 7);
                    }
                }
            }
        }
        ElemShape::Tri3 => {
            if let Some(pn) = plane_normal {
                for e in m.elems.iter_mut() {
                    if e.len() < 3 {
                        continue;
                    }
                    let n = cross(
                        sub(m.nodes[e[1] as usize], m.nodes[e[0] as usize]),
                        sub(m.nodes[e[2] as usize], m.nodes[e[0] as usize]),
                    );
                    if dot(n, pn) < 0.0 {
                        e.swap(1, 2);
                        if m.shape == ElemShape::Tri6 && e.len() >= 6 {
                            // Tri6 edges: 01(3), 12(4), 20(5)
                            e.swap(3, 5);
                        }
                    }
                }
            }
        }
        ElemShape::Quad4 => {
            if let Some(pn) = plane_normal {
                for e in m.elems.iter_mut() {
                    if e.len() < 4 {
                        continue;
                    }
                    let n = cross(
                        sub(m.nodes[e[2] as usize], m.nodes[e[0] as usize]),
                        sub(m.nodes[e[3] as usize], m.nodes[e[1] as usize]),
                    );
                    if dot(n, pn) < 0.0 {
                        e.swap(1, 3);
                        if m.shape == ElemShape::Quad8 && e.len() >= 8 {
                            // Quad8 edges: 01(4), 12(5), 23(6), 30(7)
                            e.swap(4, 7);
                            e.swap(5, 6);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn convert_and_finalize_external_mesh(
    mut m: Mesh,
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    target: ElemShape,
    extra_warnings: Vec<String>,
) -> Result<Mesh, String> {
    if m.elems.is_empty() {
        return Err("external mesher produced zero elements".to_string());
    }
    if m.shape.dim() != target.dim() {
        return Err(format!(
            "external mesher produced {}D {:?} elements, but {}D {:?} elements were requested",
            m.shape.dim(),
            m.shape,
            target.dim(),
            target
        ));
    }
    if m.shape.linear() != target.linear() {
        return Err(format!(
            "external mesher produced {:?} elements, which cannot be converted to requested {:?}",
            m.shape, target
        ));
    }
    if m.shape != target {
        if target == target.linear() {
            let nc = target.n_nodes();
            for e in m.elems.iter_mut() {
                e.truncate(nc);
            }
            m.shape = target;
            m.compact();
        } else {
            m.to_quadratic(target, &|_| None);
        }
    }

    let plane_n = if asset.dim == GeomDim::D2 { Some(asset.plane.normal()) } else { None };
    orient_mesh_elements(&mut m, plane_n);
    m.finalize();
    assign_regions(&mut m, asset, outcome);
    m.warnings.extend(extra_warnings);
    Ok(m)
}

fn assign_regions(m: &mut Mesh, asset: &GeometryAsset, outcome: &EvalOutcome) {
    let n_elems = m.elems.len();
    match asset.dim {
        GeomDim::D3 => {
            if outcome.regions_3d.len() > 1 {
                let nc = m.shape.n_corners();
                let mut regs = Vec::with_capacity(n_elems);
                for e in &m.elems {
                    let mut c = [0.0; 3];
                    for &ni in &e[..nc.min(e.len())] {
                        c = add(c, m.nodes[ni as usize]);
                    }
                    c = scale(c, 1.0 / (nc.min(e.len()).max(1) as f64));
                    let rid = outcome
                        .regions_3d
                        .iter()
                        .min_by(|a, b| {
                            a.1.sdf(c)
                                .partial_cmp(&b.1.sdf(c))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(id, _)| *id)
                        .unwrap_or(0);
                    regs.push(rid);
                }
                m.elem_region = regs;
            } else {
                let rid = outcome.regions_3d.first().map(|r| r.0).unwrap_or(0);
                m.elem_region = vec![rid; n_elems];
            }
        }
        GeomDim::D2 => {
            if outcome.regions_2d.len() > 1 {
                let rot = rot_matrix(asset.plane.rot);
                let nc = m.shape.n_corners();
                let mut regs = Vec::with_capacity(n_elems);
                for e in &m.elems {
                    let mut c = [0.0; 3];
                    for &ni in &e[..nc.min(e.len())] {
                        c = add(c, m.nodes[ni as usize]);
                    }
                    c = scale(c, 1.0 / (nc.min(e.len()).max(1) as f64));
                    let local = mat_t_vec(rot, sub(c, asset.plane.origin));
                    let uv = [local[0], local[1]];
                    let rid = outcome
                        .regions_2d
                        .iter()
                        .min_by(|a, b| {
                            a.1.sdf(uv)
                                .partial_cmp(&b.1.sdf(uv))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(id, _)| *id)
                        .unwrap_or(0);
                    regs.push(rid);
                }
                m.elem_region = regs;
            } else {
                let rid = outcome.regions_2d.first().map(|r| r.0).unwrap_or(0);
                m.elem_region = vec![rid; n_elems];
            }
        }
        GeomDim::D1 => {
            if outcome.curves_1d.len() > 1 && outcome.curve_regions_1d.len() == outcome.curves_1d.len() {
                let mut regs = Vec::with_capacity(n_elems);
                for e in &m.elems {
                    let mid = scale(add(m.nodes[e[0] as usize], m.nodes[e[1] as usize]), 0.5);
                    let mut best_r = 0u32;
                    let mut best_d = f64::INFINITY;
                    for (ci, pts) in outcome.curves_1d.iter().enumerate() {
                        let r = outcome.curve_regions_1d[ci];
                        for w in pts.windows(2) {
                            let ab = sub(w[1], w[0]);
                            let l2 = dot(ab, ab);
                            let d = if l2 < 1e-30 {
                                dist(mid, w[0])
                            } else {
                                let t = (dot(sub(mid, w[0]), ab) / l2).clamp(0.0, 1.0);
                                dist(mid, add(w[0], scale(ab, t)))
                            };
                            if d < best_d {
                                best_d = d;
                                best_r = r;
                            }
                        }
                    }
                    regs.push(best_r);
                }
                m.elem_region = regs;
            } else {
                let rid = outcome.curve_regions_1d.first().copied().unwrap_or(0);
                m.elem_region = vec![rid; n_elems];
            }
        }
    }
}

/// Runs the active out-of-process external mesher for `asset` and `outcome`, returning a
/// finalized [`Mesh`] matching `params.shape`.
pub fn run_external_mesher(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    spec: &MeshSpec,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    let settings = effective_mesher_settings();
    run_external_mesher_with_settings(asset, outcome, params, spec, &settings, cancel)
}

fn run_external_mesher_with_settings(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    spec: &MeshSpec,
    settings: &MesherSettings,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CANCELLED.to_string());
    }
    let Some(kind) = resolve_effective_backend(spec.backend, settings)? else {
        return Err("external mesher requested while effective backend is Built-in".to_string());
    };
    let cfg_path = configured_path_for(kind, settings);
    let exe = detect_executable(kind, cfg_path).ok_or_else(|| {
        if !cfg_path.trim().is_empty() {
            format!("{} executable not found at '{}'", kind.label(), cfg_path.trim())
        } else {
            format!(
                "{} executable not found on PATH or standard install locations; configure its path in Preferences",
                kind.label()
            )
        }
    })?;

    let work_dir = TempWorkDir::new()?;
    let (raw_mesh, extra_warnings) = match kind {
        ExternalMesherKind::BuiltIn => unreachable!(),
        ExternalMesherKind::Gmsh => run_gmsh(&exe, asset, outcome, params, spec, settings, work_dir.path(), cancel)?,
        ExternalMesherKind::TetGen => run_tetgen(&exe, asset, outcome, params, settings, work_dir.path(), cancel)?,
        ExternalMesherKind::Custom => run_custom(&exe, asset, outcome, params, spec, settings, work_dir.path(), cancel)?,
    };

    convert_and_finalize_external_mesh(raw_mesh, asset, outcome, params.shape, extra_warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::PreviewMesh;

    #[test]
    fn split_shell_args_handles_quotes_spaces_and_windows_paths() {
        let args = split_shell_args(r#"-o "path with spaces/out.msh" -clmax '0.05' C:\Tools\mesh.exe --flag"#).unwrap();
        assert_eq!(args, vec!["-o", "path with spaces/out.msh", "-clmax", "0.05", r"C:\Tools\mesh.exe", "--flag"]);
        assert!(split_shell_args(r#"-o "unterminated"#).is_err());
    }

    #[test]
    fn placeholder_substitution_preserves_spaces_in_paths() {
        let vals = PlaceholderValues {
            input: "/tmp/dir with spaces/input.stl".to_string(),
            output: "/tmp/dir with spaces/output.msh".to_string(),
            size: "0.05".to_string(),
            min_size: "0.01".to_string(),
            growth: "1.4".to_string(),
            order: "2".to_string(),
            dim: "3".to_string(),
            crease: "35".to_string(),
            shape: "Tet10".to_string(),
        };
        let args = build_args_from_template(
            "{input} -d {dim} -s {size} -m {min_size} -g {growth} -ord {order} -c {crease} -t {shape} -o {output}",
            &vals,
        )
        .unwrap();
        assert_eq!(
            args,
            vec![
                "/tmp/dir with spaces/input.stl",
                "-d",
                "3",
                "-s",
                "0.05",
                "-m",
                "0.01",
                "-g",
                "1.4",
                "-ord",
                "2",
                "-c",
                "35",
                "-t",
                "Tet10",
                "-o",
                "/tmp/dir with spaces/output.msh",
            ]
        );
    }

    #[test]
    fn settings_fingerprint_tracks_backend_and_options() {
        let s_builtin = MesherSettings::default();
        let mut s_gmsh_a = MesherSettings {
            backend: ExternalMesherKind::Gmsh,
            gmsh_path: "/opt/bin/gmsh-a".to_string(),
            ..Default::default()
        };
        let s_gmsh_b = MesherSettings {
            backend: ExternalMesherKind::Gmsh,
            gmsh_path: "/opt/bin/gmsh-b".to_string(),
            ..Default::default()
        };
        let fp_builtin = settings_fingerprint_with(MeshBackendOverride::Default, &s_builtin);
        let fp_a = settings_fingerprint_with(MeshBackendOverride::Default, &s_gmsh_a);
        let fp_b = settings_fingerprint_with(MeshBackendOverride::Default, &s_gmsh_b);
        assert_ne!(fp_builtin, fp_a);
        assert_ne!(fp_a, fp_b);

        // Per-asset BuiltIn override ignores external backend changes.
        assert_eq!(
            settings_fingerprint_with(MeshBackendOverride::BuiltIn, &s_gmsh_a),
            settings_fingerprint_with(MeshBackendOverride::BuiltIn, &s_gmsh_b)
        );

        // Changing extra_args or fallback_to_builtin invalidates fingerprint.
        s_gmsh_a.extra_args = "-algo frontal".to_string();
        let fp_extra = settings_fingerprint_with(MeshBackendOverride::Default, &s_gmsh_a);
        assert_ne!(fp_a, fp_extra);
        s_gmsh_a.fallback_to_builtin = true;
        let fp_fb = settings_fingerprint_with(MeshBackendOverride::Default, &s_gmsh_a);
        assert_ne!(fp_extra, fp_fb);
    }

    #[test]
    fn custom_cli_mock_mesher_end_to_end_and_orientation_fix() {
        let dir = TempWorkDir::new().unwrap();
        let script_path = if cfg!(windows) { dir.path().join("mock_mesher.cmd") } else { dir.path().join("mock_mesher.sh") };

        // Emit a valid Gmsh v2.2 mesh with one inverted tetrahedron (nodes 1 & 2 swapped)
        // to verify end-to-end subprocess execution, .msh parsing, orientation repair, and Tet10 promotion.
        let msh_body = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0.0 0.0 0.0
2 0.0 1.0 0.0
3 1.0 0.0 0.0
4 0.0 0.0 1.0
$EndNodes
$Elements
1
1 4 2 0 1 1 2 3 4
$EndElements
";

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let script = format!("#!/bin/sh\nout=\"$2\"\ncat << 'EOF' > \"$out\"\n{msh_body}EOF\n");
            std::fs::write(&script_path, script).unwrap();
            let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&script_path, perms).unwrap();
        }
        #[cfg(windows)]
        {
            let mut script = String::from("@echo off\r\nset OUT=%~2\r\n(\r\n");
            for line in msh_body.lines() {
                script.push_str(&format!("echo {line}\r\n"));
            }
            script.push_str(") > \"%OUT%\"\r\n");
            std::fs::write(&script_path, script).unwrap();
        }

        let asset = GeometryAsset { dim: GeomDim::D3, ..Default::default() };
        let outcome = EvalOutcome {
            preview: PreviewMesh {
                verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                tris: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
                ..Default::default()
            },
            ..Default::default()
        };
        let settings = MesherSettings {
            backend: ExternalMesherKind::Custom,
            custom_path: script_path.to_string_lossy().into_owned(),
            custom_args: "{input} {output} {size} {order}".to_string(),
            custom_output_ext: ".msh".to_string(),
            ..Default::default()
        };

        // Test Tet4 with positive volume repair
        let spec4 = MeshSpec { shape: ElemShape::Tet4, ..Default::default() };
        let params4 = MeshParams { shape: ElemShape::Tet4, size: 0.5, min_size: 0.1, growth: 1.4 };
        let m4 = run_external_mesher_with_settings(&asset, &outcome, &params4, &spec4, &settings, None).unwrap();
        assert_eq!(m4.shape, ElemShape::Tet4);
        assert_eq!(m4.elems.len(), 1);
        assert_eq!(m4.nodes.len(), 4);
        let e = &m4.elems[0];
        let vol = tet_volume(
            m4.nodes[e[0] as usize],
            m4.nodes[e[1] as usize],
            m4.nodes[e[2] as usize],
            m4.nodes[e[3] as usize],
        );
        assert!((vol - 1.0 / 6.0).abs() < 1e-12, "expected positive volume 1/6, got {vol}");

        // Test Tet10 quadratic promotion
        let spec10 = MeshSpec { shape: ElemShape::Tet10, ..Default::default() };
        let params10 = MeshParams { shape: ElemShape::Tet10, size: 0.5, min_size: 0.1, growth: 1.4 };
        let m10 = run_external_mesher_with_settings(&asset, &outcome, &params10, &spec10, &settings, None).unwrap();
        assert_eq!(m10.shape, ElemShape::Tet10);
        assert_eq!(m10.elems.len(), 1);
        assert_eq!(m10.nodes.len(), 10);
        assert_eq!(m10.bfaces.len(), 4);
    }
}
