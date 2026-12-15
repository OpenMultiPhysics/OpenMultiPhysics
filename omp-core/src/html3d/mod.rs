//! Interactive HTML5 3D viewer (`OMP3D v1`) exporter.
//!
//! Exports any OpenMultiPhysics [`CaseResult`] into a single self-contained `.html` file
//! carrying a compressed binary payload (`gzip` + base64) and JSON manifest covering every
//! 3D visual and result quantity supported by the application's 3D viewer:
//!
//! * Rigid & CAD bodies (`Visual::Body`, shapes `0..=5`, smooth `TriSurf` normals, PBR
//!   materials with embedded texture maps as data URLs, plus CFD immersed bodies/rotors/disks).
//! * Finite-element meshes (`Visual::Mesh`: 3D solids, 2D shells, and 1D beams/cables/trusses)
//!   with all available scalar fields (`stress`, `temp`, `efield`, `plastic`, `scalar`, `fsi_p`)
//!   plus live displacement computed from per-frame node positions.
//! * Floors, static heightfield terrains, deformable SCM soil terrains, links (rods, actuators,
//!   springs), joints, mechanism glyphs, markers, particle clouds, valvetrains, force/moment
//!   arrows, and contact forces.
//! * CFD 2D/3D lattice Boltzmann planes, downsampled 3D volumes, subdomains, and Lagrangian
//!   particles (`CaseResult::cfd`).
//! * Magnetics 3D tetrahedral domains (all 12 fields + harmonic imaginary parts + coils + probes),
//!   2D planar/axisymmetric domains (all 10 fields + harmonic imaginary parts + rotor/mover motion),
//!   and 3D-anchored magnetic actuators (`CaseResult::mag_3d`, `CaseResult::mag`).
//! * Multi-dimensional rocket nozzle finite-volume fields (`CaseResult::nozzle_fields`).
//! * WBM / harmonic complex 3D fields (`CaseResult::fields`).
//! * Structural & buckling modes (`CaseResult::modes`) and frequency-domain harmonic response
//!   amplitudes (`CaseResult::harmonics`).
//!
//! # Viewer Modes
//!
//! * [`HtmlViewerMode::Interactive`] (default) — Three.js PBR WebGL2 viewport with lazy
//!   MuTracer path-tracing upgrade and an offline WebGL2 fallback when CDN scripts are
//!   unavailable.
//! * [`HtmlViewerMode::RayTraced`] — Interactive viewer configured to enter MuTracer
//!   progressive path tracing automatically on open.
//! * [`HtmlViewerMode::Offline`] — Delegates directly to [`crate::gltf_export::export_glb_to_html`]
//!   with zero external URLs.

mod pack;
mod pack_domains;

use crate::gltf_export::{Colormap, GlbOptions, export_case_to_glb, export_glb_to_html, write_atomic};
use crate::materials::MaterialAppearance;
use crate::model::base64_encode;
use crate::run::CaseResult;
use flate2::Compression;
use flate2::write::GzEncoder;
use serde::Serialize;
use serde_json::{Value as JsonValue, json};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

const VIEWER_CSS: &str = include_str!("viewer.css");
const VIEWER_JS: &str = include_str!("viewer.js");
const VIEWER_RT_JS: &str = include_str!("viewer_rt.js");

/// Rendering mode of the exported HTML 3D viewer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HtmlViewerMode {
    /// Interactive Three.js WebGL2 viewport with lazy MuTracer path-tracing toggle and offline fallback.
    #[default]
    Interactive,
    /// Interactive viewer that automatically enters MuTracer path tracing on open.
    RayTraced,
    /// Zero-CDN offline WebGL2 glTF viewer (`crate::gltf_export::export_glb_to_html`).
    Offline,
}

impl HtmlViewerMode {
    /// Parses a viewer mode string (`"interactive"`, `"raytraced"`, `"offline"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interactive" | "web" | "three" | "default" => Some(Self::Interactive),
            "raytraced" | "raytrace" | "rt" | "pathtrace" | "pathtraced" => Some(Self::RayTraced),
            "offline" | "glb" | "static" => Some(Self::Offline),
            _ => None,
        }
    }

    /// Canonical mode string embedded in `#omp-config`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::RayTraced => "raytraced",
            Self::Offline => "offline",
        }
    }
}

/// Descriptor for one exportable result quantity inside a [`CaseResult`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Html3dQuantity {
    /// Canonical selection key (e.g. `"fe:stress"`, `"fe:temp"`, `"fe:disp"`, `"cfd:speed"`,
    /// `"mag3d:b_mag"`, `"mag2d:az"`, `"nozzle:mach"`, `"wbm:spl"`, `"modes"`, `"harmonics"`, etc.).
    pub key: String,
    /// Human-readable label shown in UI/CLI (e.g. `"Von Mises stress"`, `"Speed |u|"`).
    pub label: String,
    /// Domain/category group (e.g. `"FE Mesh"`, `"CFD"`, `"Magnetics 3D"`, `"Magnetics 2D"`,
    /// `"Nozzle"`, `"Acoustics (WBM)"`, `"Modal / Harmonic"`, `"Time-series"`).
    pub group: String,
    /// Physical unit string (may be empty).
    pub unit: String,
}

/// Enumerates all exportable result quantities present in `res`, in stable display order.
pub fn available_quantities(res: &CaseResult) -> Vec<Html3dQuantity> {
    pack::available_quantities(res)
}

fn norm_qty_token(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == ':' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

/// Resolves user-supplied quantity tokens (exact canonical keys such as `"fe:stress"`,
/// `"cfd:speed"`, `"mag3d:b_mag"`, domain wildcards such as `"cfd:*"` or `"fe"`, or short field
/// names such as `"stress"`, `"speed"`, `"bMag"`) case-insensitively against
/// [`available_quantities`].
///
/// Passing an empty slice or `["none"]` returns an empty allow-list (geometry/animation only).
pub fn resolve_quantities(res: &CaseResult, specs: &[String]) -> Result<HashSet<String>, String> {
    let avail = available_quantities(res);
    let mut selected: HashSet<String> = HashSet::new();
    let mut saw_any_non_empty = false;

    for raw in specs {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        saw_any_non_empty = true;
        if tok.eq_ignore_ascii_case("none") || tok.eq_ignore_ascii_case("geometry") {
            continue;
        }
        if tok == "*" || tok.eq_ignore_ascii_case("all") {
            for q in &avail {
                selected.insert(q.key.clone());
            }
            continue;
        }

        let tok_lower = tok.to_ascii_lowercase();
        let tok_norm = norm_qty_token(tok);

        // Domain prefix wildcard: e.g. "cfd:*", "fe:*", "mag3d:*", or bare domain name "cfd", "fe"
        if let Some(prefix) = tok_lower.strip_suffix(":*") {
            let mut matched = false;
            let pfx = format!("{prefix}:");
            for q in &avail {
                if q.key.to_ascii_lowercase().starts_with(&pfx) {
                    selected.insert(q.key.clone());
                    matched = true;
                }
            }
            if matched {
                continue;
            }
        }

        let mut matched = false;
        // 1. Exact key match (case-insensitive or punctuation/underscore-normalized)
        for q in &avail {
            if q.key.eq_ignore_ascii_case(tok) || norm_qty_token(&q.key) == tok_norm {
                selected.insert(q.key.clone());
                matched = true;
            }
        }
        if matched {
            continue;
        }

        // 2. Short field name match (part after ':' in key) or exact label match
        for q in &avail {
            let short = q.key.rsplit_once(':').map(|(_, s)| s).unwrap_or(&q.key);
            if short.eq_ignore_ascii_case(tok)
                || norm_qty_token(short) == tok_norm
                || q.label.eq_ignore_ascii_case(tok)
            {
                selected.insert(q.key.clone());
                matched = true;
            }
        }
        if matched {
            continue;
        }

        // 3. Domain group prefix (e.g. "cfd", "fe", "mag3d", "mag2d", "nozzle", "wbm", "arrows")
        let pfx = format!("{tok_lower}:");
        for q in &avail {
            if q.key.to_ascii_lowercase().starts_with(&pfx) {
                selected.insert(q.key.clone());
                matched = true;
            }
        }
        if !matched {
            if avail.is_empty() {
                return Err(format!(
                    "unknown result quantity '{tok}' (this case has no selectable field quantities; omit quantity filter for geometry only)"
                ));
            }
            let keys = avail
                .iter()
                .map(|q| q.key.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "unknown result quantity '{tok}' (available: {keys})"
            ));
        }
    }

    let _ = saw_any_non_empty;
    Ok(selected)
}

/// Export configuration for [`export_case_to_html3d`] and [`export_html3d_file`].
#[derive(Clone, Debug)]
pub struct Html3dOptions {
    /// Viewer rendering mode (default: [`HtmlViewerMode::Interactive`]).
    pub mode: HtmlViewerMode,
    /// Embed multi-frame animation data when available (default: `true`).
    pub animate: bool,
    /// Maximum frames exported for structural/mechanical/magnetics/nozzle timelines (default: `60`).
    pub max_frames: usize,
    /// Maximum frames exported for CFD domains (default: `24`).
    pub max_cfd_frames: usize,
    /// Maximum grid cells along any axis for 3D CFD volumes; larger volumes are box-downsampled (default: `96`).
    pub max_vol_dim: usize,
    /// Initial FE deformation amplification scale (default: `1.0`).
    pub displacement_scale: f32,
    /// Default scientific colormap (`"default"`, `"viridis"`, `"turbo"`, `"diverging"`, `"phase"`).
    pub colormap: String,
    /// Optional initial scalar field key to activate on load.
    pub initial_field: Option<String>,
    /// Optional allow-list of quantity keys (from [`available_quantities`]) to embed in the HTML output.
    /// `None` (default) includes all available result quantities.
    pub include_quantities: Option<HashSet<String>>,
    /// Start viewer in dark theme when `true`, light theme when `false` (default: `true`).
    pub dark: bool,
    /// PBR material appearances keyed by `Component::id`.
    pub appearances: HashMap<u32, MaterialAppearance>,
    /// Base directory used to resolve relative texture map paths.
    pub texture_dir: Option<PathBuf>,
    /// Restrict texture resolution strictly inside `texture_dir` (recommended for tool/MCP calls).
    pub confine_textures: bool,
}

impl Default for Html3dOptions {
    fn default() -> Self {
        Self {
            mode: HtmlViewerMode::Interactive,
            animate: true,
            max_frames: 60,
            max_cfd_frames: 24,
            max_vol_dim: 96,
            displacement_scale: 1.0,
            colormap: "default".into(),
            initial_field: None,
            include_quantities: None,
            dark: true,
            appearances: HashMap::new(),
            texture_dir: None,
            confine_textures: false,
        }
    }
}

impl Html3dOptions {
    /// Returns `true` when quantity `key` is included by [`Self::include_quantities`].
    pub fn includes_quantity(&self, key: &str) -> bool {
        match &self.include_quantities {
            None => true,
            Some(set) => set.contains(key),
        }
    }

    /// Converts legacy [`GlbOptions`] into [`Html3dOptions`] with the requested [`HtmlViewerMode`].
    pub fn from_glb_options(opts: &GlbOptions, mode: HtmlViewerMode) -> Self {
        let colormap = match opts.colormap {
            Colormap::Turbo => "turbo",
            Colormap::Viridis => "viridis",
            Colormap::Coolwarm => "diverging",
            Colormap::Plasma => "turbo",
        };
        Self {
            mode,
            animate: opts.animate,
            max_frames: opts.max_frames.max(2),
            displacement_scale: if opts.displacement_scale.is_finite() {
                opts.displacement_scale
            } else {
                1.0
            },
            colormap: colormap.into(),
            appearances: opts.appearances.clone(),
            texture_dir: opts.texture_dir.clone(),
            confine_textures: opts.confine_textures,
            ..Default::default()
        }
    }

    fn to_glb_options(&self) -> GlbOptions {
        let colormap = match self.colormap.trim().to_ascii_lowercase().as_str() {
            "viridis" => Colormap::Viridis,
            "diverging" | "coolwarm" => Colormap::Coolwarm,
            "plasma" => Colormap::Plasma,
            _ => Colormap::Turbo,
        };
        GlbOptions {
            frame: None,
            animate: self.animate,
            max_frames: self.max_frames.max(2),
            displacement_scale: if self.displacement_scale.is_finite() {
                self.displacement_scale
            } else {
                1.0
            },
            colormap,
            include_bodies: true,
            include_fe: true,
            appearances: self.appearances.clone(),
            texture_dir: self.texture_dir.clone(),
            confine_textures: self.confine_textures,
        }
    }
}

// --------------------------------------------------------------------------- Binary Packer

/// 4-byte aligned typed binary packer for `OMP3D v1` manifest buffer references (`BinRef`).
pub(crate) struct BinPacker {
    buf: Vec<u8>,
}

impl BinPacker {
    pub(crate) fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    fn align4(&mut self) {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    pub(crate) fn push_f32(&mut self, data: &[f32]) -> JsonValue {
        self.align4();
        let o = self.buf.len();
        self.buf.reserve(data.len() * 4);
        for &v in data {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        json!({ "o": o, "n": data.len(), "t": "f32" })
    }

    pub(crate) fn push_u32(&mut self, data: &[u32]) -> JsonValue {
        self.align4();
        let o = self.buf.len();
        self.buf.reserve(data.len() * 4);
        for &v in data {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        json!({ "o": o, "n": data.len(), "t": "u32" })
    }

    #[allow(dead_code)]
    pub(crate) fn push_u16(&mut self, data: &[u16]) -> JsonValue {
        self.align4();
        let o = self.buf.len();
        self.buf.reserve(data.len() * 2);
        for &v in data {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        json!({ "o": o, "n": data.len(), "t": "u16" })
    }

    pub(crate) fn push_u8(&mut self, data: &[u8]) -> JsonValue {
        self.align4();
        let o = self.buf.len();
        self.buf.extend_from_slice(data);
        json!({ "o": o, "n": data.len(), "t": "u8" })
    }

    /// Quantizes finite values of `data` linearly over `[lo, hi]` into `0..=65535` (`"u16q"`).
    pub(crate) fn push_u16q(&mut self, data: &[f32]) -> JsonValue {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in data {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if !lo.is_finite() {
            lo = 0.0;
            hi = 0.0;
        }
        let span = hi - lo;
        self.align4();
        let o = self.buf.len();
        self.buf.reserve(data.len() * 2);
        for &v in data {
            let q: u16 = if span > 0.0 && v.is_finite() {
                (((v - lo) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16
            } else {
                0
            };
            self.buf.extend_from_slice(&q.to_le_bytes());
        }
        json!({
            "o": o,
            "n": data.len(),
            "t": "u16q",
            "lo": lo as f64,
            "hi": hi as f64,
        })
    }

    /// Packs an already-quantized [`crate::cfd::viz::QField`] directly as `"u16q"` without re-quantizing.
    pub(crate) fn push_qfield(&mut self, qf: &crate::cfd::viz::QField) -> JsonValue {
        self.align4();
        let o = self.buf.len();
        self.buf.reserve(qf.q.len() * 2);
        for &q in &qf.q {
            self.buf.extend_from_slice(&q.to_le_bytes());
        }
        let lo = if qf.lo.is_finite() { qf.lo as f64 } else { 0.0 };
        let hi = if qf.hi.is_finite() { qf.hi as f64 } else { lo };
        json!({
            "o": o,
            "n": qf.q.len(),
            "t": "u16q",
            "lo": lo,
            "hi": hi,
        })
    }

    /// Compresses the accumulated binary buffer with fast gzip and encodes it as base64.
    pub(crate) fn finish_gzip_base64(self) -> Result<String, String> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&self.buf)
            .map_err(|e| format!("gzip compression failed: {e}"))?;
        let gz = enc
            .finish()
            .map_err(|e| format!("gzip finalization failed: {e}"))?;
        Ok(base64_encode(&gz))
    }
}

// --------------------------------------------------------------------------- Public export API

/// Fast check returning `true` if `r` contains any 3D geometry or field results that can be
/// exported to the interactive HTML 3D viewer.
pub fn has_exportable_3d(r: &CaseResult) -> bool {
    if !r.visuals.is_empty()
        && (!r.frames.is_empty()
            || r.modes.iter().any(|m| !m.frames.is_empty())
            || !r.harmonics.is_empty())
    {
        return true;
    }
    if r.cfd
        .as_ref()
        .is_some_and(|c| c.domains.iter().any(|d| !d.frames.is_empty()))
    {
        return true;
    }
    if r.mag_3d
        .as_ref()
        .is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty() && !d.verts.is_empty()))
    {
        return true;
    }
    if r.mag.as_ref().is_some_and(|m| {
        m.domains
            .iter()
            .any(|d| !d.frames.is_empty() && !d.nodes.is_empty())
            || m.devices
                .iter()
                .any(|d| d.anchor_3d.is_some() && !d.frames.is_empty())
    }) {
        return true;
    }
    if r.nozzle_fields
        .iter()
        .any(|f| !f.frames.is_empty() && !f.fields.is_empty() && f.ni > 0 && f.nj > 0)
    {
        return true;
    }
    if r.fields.iter().any(|f| {
        !f.verts.is_empty() && (!f.tris.is_empty() || !f.lines.is_empty() || !f.points.is_empty())
    }) {
        return true;
    }
    false
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Typed `#omp-config` payload embedded in the HTML 3D viewer document.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Html3dConfig<'a> {
    mode: &'static str,
    default_theme: &'static str,
    title: &'a str,
    colormap: &'a str,
    initial_field: Option<&'a str>,
    displacement_scale: f32,
    disclaimer: &'static str,
}

/// Escapes `</` as `<\/` so embedded JSON payloads cannot prematurely terminate a `<script>` tag.
fn safe_script_json<T: Serialize>(val: &T) -> Result<String, String> {
    let raw = serde_json::to_string(val).map_err(|e| format!("JSON serialization failed: {e}"))?;
    Ok(raw.replace("</", "<\\/"))
}

/// Produces a filtered copy of `res` honoring `opts.include_quantities` for `HtmlViewerMode::Offline`
/// (`crate::gltf_export::export_case_to_glb`).
fn filter_case_for_offline(res: &CaseResult, opts: &Html3dOptions) -> (CaseResult, GlbOptions) {
    let mut glb_opts = opts.to_glb_options();
    let mut filtered = res.clone();

    if !opts.includes_quantity("fe:stress") {
        for snap in &mut filtered.frames {
            snap.stress.clear();
        }
    }
    if !opts.includes_quantity("fe:efield") {
        for snap in &mut filtered.frames {
            snap.efield.clear();
        }
    }
    if !opts.includes_quantity("fe:scalar") {
        for snap in &mut filtered.frames {
            snap.field.clear();
        }
    }
    if !opts.includes_quantity("fe:temp") {
        // `gltf_export` treats any `NodeSrc::Mp` mesh as temperature-colored; move excluded
        // multiphysics node coordinates into `snap.nodes` so geometry stays intact without temp color.
        let mut mp_remap: HashMap<usize, Vec<i32>> = HashMap::new();
        for vis in &mut filtered.visuals {
            if let crate::assemble::Visual::Mesh { src, nodes, scalar, .. } = vis
                && let crate::assemble::NodeSrc::Mp(m) = *src
                && !*scalar
            {
                let remap = mp_remap.entry(m).or_insert_with(|| {
                    let count = filtered
                        .frames
                        .iter()
                        .filter_map(|s| s.mp.get(m).map(|v| v.len()))
                        .max()
                        .unwrap_or(0);
                    let base = filtered
                        .frames
                        .iter()
                        .map(|s| s.nodes.len())
                        .max()
                        .unwrap_or(0);
                    for snap in &mut filtered.frames {
                        if snap.nodes.len() < base {
                            snap.nodes.resize(base, [0.0; 3]);
                        }
                        for idx in 0..count {
                            let p = snap
                                .mp
                                .get(m)
                                .and_then(|v| v.get(idx))
                                .map(|q| [q[0], q[1], q[2]])
                                .unwrap_or([0.0; 3]);
                            snap.nodes.push(p);
                        }
                    }
                    (0..count).map(|i| (base + i) as i32).collect()
                });
                let new_nodes: Vec<i32> = nodes
                    .iter()
                    .map(|&id| remap.get(id.max(0) as usize).copied().unwrap_or(0))
                    .collect();
                *src = crate::assemble::NodeSrc::Global;
                *nodes = std::sync::Arc::new(new_nodes);
            }
        }
    }
    if !opts.includes_quantity("fe:disp") {
        glb_opts.animate = false;
        glb_opts.displacement_scale = 0.0;
        // Keep undeformed frame-0 coordinates so gltf_export does not compute a displacement colormap.
        if let Some(first_nodes) = filtered.frames.first().map(|s| s.nodes.clone()) {
            for snap in filtered.frames.iter_mut().skip(1) {
                snap.nodes = first_nodes.clone();
            }
        }
        if let Some(first_mp) = filtered.frames.first().map(|s| s.mp.clone()) {
            for snap in filtered.frames.iter_mut().skip(1) {
                for (m, mp_vec) in snap.mp.iter_mut().enumerate() {
                    if let Some(ref0) = first_mp.get(m) {
                        for (k, p) in mp_vec.iter_mut().enumerate() {
                            if let Some(p0) = ref0.get(k) {
                                p[0] = p0[0];
                                p[1] = p0[1];
                                p[2] = p0[2];
                            }
                        }
                    }
                }
            }
        }
    }
    if !opts.includes_quantity("modes") && filtered.frames.is_empty() {
        // Keep only frame 0 of mode 0 for undeformed geometry if no transient/static frames exist.
        if let Some(mut m0) = std::mem::take(&mut filtered.modes).into_iter().next() {
            m0.frames.truncate(1);
            filtered.modes = vec![m0];
        }
        glb_opts.animate = false;
    }

    (filtered, glb_opts)
}

/// Validates `opts.initial_field` against `opts.include_quantities` and `res`: returns `None` if
/// the requested initial field was filtered out so the viewer auto-selects the first included field.
fn resolve_initial_field(res: &CaseResult, opts: &Html3dOptions) -> Option<String> {
    let raw = opts.initial_field.as_deref()?.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.eq_ignore_ascii_case("none") || raw.eq_ignore_ascii_case("auto") {
        return Some(raw.to_ascii_lowercase());
    }
    let avail = available_quantities(res);
    let raw_norm = norm_qty_token(raw);
    for q in &avail {
        let short = q.key.rsplit_once(':').map(|(_, s)| s).unwrap_or(&q.key);
        if q.key.eq_ignore_ascii_case(raw)
            || norm_qty_token(&q.key) == raw_norm
            || short.eq_ignore_ascii_case(raw)
            || norm_qty_token(short) == raw_norm
        {
            if opts.includes_quantity(&q.key) {
                return Some(q.key.clone());
            } else {
                return None;
            }
        }
    }
    // Unrecognized custom key: only forward when no allow-list is active.
    if opts.include_quantities.is_none() {
        Some(raw.to_string())
    } else {
        None
    }
}

/// Exports `res` to a self-contained interactive HTML 3D viewer string (`OMP3D v1`).
pub fn export_case_to_html3d(
    title: &str,
    res: &CaseResult,
    opts: &Html3dOptions,
) -> Result<String, String> {
    if opts.mode == HtmlViewerMode::Offline {
        let glb = if opts.include_quantities.is_some() {
            let (filtered, glb_opts) = filter_case_for_offline(res, opts);
            export_case_to_glb(&filtered, &glb_opts)?
        } else {
            let glb_opts = opts.to_glb_options();
            export_case_to_glb(res, &glb_opts)?
        };
        return Ok(export_glb_to_html(title, &glb));
    }

    if !has_exportable_3d(res) {
        return Err("no exportable 3D visuals or field results found in case result".into());
    }

    let (manifest, bin) = pack::build_manifest(title, res, opts)?;
    let bin_b64 = bin.finish_gzip_base64()?;

    let theme = if opts.dark { "dark" } else { "light" };
    let initial_field = resolve_initial_field(res, opts);
    let config = Html3dConfig {
        mode: opts.mode.as_str(),
        default_theme: theme,
        title,
        colormap: &opts.colormap,
        initial_field: initial_field.as_deref(),
        displacement_scale: if opts.displacement_scale.is_finite() { opts.displacement_scale } else { 1.0 },
        disclaimer: crate::attest::DISCLAIMER,
    };

    let config_json = safe_script_json(&config)?;
    let manifest_json = safe_script_json(&manifest)?;
    let safe_title = html_escape(title);

    let mut html = String::with_capacity(
        VIEWER_CSS.len()
            + VIEWER_RT_JS.len()
            + VIEWER_JS.len()
            + config_json.len()
            + manifest_json.len()
            + bin_b64.len()
            + 2048,
    );
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\" data-theme=\"");
    html.push_str(theme);
    html.push_str("\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>");
    html.push_str(&safe_title);
    html.push_str(" — OpenMultiPhysics 3D Viewer</title>\n<style>\n");
    html.push_str(VIEWER_CSS);
    html.push_str(
        "\n</style>\n<script type=\"importmap\">\n{\n  \"imports\": {\n    \"three\": \"https://cdn.jsdelivr.net/npm/three@0.175.0/build/three.module.js\",\n    \"three/addons/\": \"https://cdn.jsdelivr.net/npm/three@0.175.0/examples/jsm/\"\n  }\n}\n</script>\n</head>\n<body>\n<div id=\"omp-root\"></div>\n<script id=\"omp-config\" type=\"application/json\">",
    );
    html.push_str(&config_json);
    html.push_str("</script>\n<script id=\"omp-manifest\" type=\"application/json\">");
    html.push_str(&manifest_json);
    html.push_str("</script>\n<script id=\"omp-bin\" type=\"text/plain\">");
    html.push_str(&bin_b64);
    html.push_str("</script>\n<script type=\"module\">\n");
    html.push_str(VIEWER_RT_JS);
    html.push('\n');
    html.push_str(VIEWER_JS);
    html.push_str("\n</script>\n</body>\n</html>\n");

    Ok(html)
}

/// Exports `res` to an HTML 3D viewer file at `path` (atomic write), returning bytes written.
pub fn export_html3d_file(
    path: &Path,
    title: &str,
    res: &CaseResult,
    opts: &Html3dOptions,
) -> Result<usize, String> {
    let html = export_case_to_html3d(title, res, opts)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    write_atomic(path, html.as_bytes())?;
    Ok(html.len())
}
