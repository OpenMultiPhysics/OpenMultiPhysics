//! OpenUSD (`.usda`, text) export of animated scenes and `UsdPhysics` rigid-body mechanisms,
//! written in pure Rust (no C++ OpenUSD SDK dependency).
//!
//! Two export modes are supported:
//! 1. **Visual animated scene** ([`export_usda`] / [`export_usda_with`]): every selected frame of
//!    a [`StillSource`] goes through the same extraction as `omp-cli render` ([`render_still_with`]
//!    with a backend that keeps the extracted world-space [`RenderScene`] instead of drawing it),
//!    so the file holds what the images show: rigid bodies, CAD surfaces, FE meshes (deformed,
//!    colored by the field), analytic spheres, line segments and the CFD domain outlines.
//! 2. **OpenUSD `UsdPhysics` schema** ([`write_usd_physics_usda`] / [`export_usd_physics_project`],
//!    or embedded alongside visual geometry via [`UsdOptions::physics_project`]): exports an OMP
//!    [`crate::model::Project`] directly to `PhysicsScene`, `PhysicsRigidBodyAPI`, `PhysicsMassAPI`,
//!    `PhysicsCollisionAPI`, `PhysicsMaterialAPI`, `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`,
//!    `PhysicsSphericalJoint`, `PhysicsFixedJoint`, `PhysicsDistanceJoint`, and `PhysicsDriveAPI`.
//!
//! # `UsdPhysics` conventions and unit conversions
//!
//! * Stage units: `upAxis = "Z"`, `metersPerUnit = 1` [m], `kilogramsPerUnit = 1` [kg].
//! * Gravity: `g_vec = physics:gravityDirection * physics:gravityMagnitude` [m/s²].
//! * Body pose: `xformOp:translate = p_w` [m], `xformOp:orient = q_w = (w, x, y, z)` from OMP
//!   Cardan Euler XYZ degrees `q = q_z * q_y * q_x` ([`crate::assemble::euler_quat`]).
//! * Velocities: `physics:velocity = v_w` [m/s], `physics:angularVelocity = ω_w * (180/π)` [deg/s]
//!   (OpenUSD `UsdPhysics` specifies angular velocities, angular limits, and angular drive targets
//!   in degrees).
//! * Inertia tensor: symmetric body inertia matrix `J = [[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz],
//!   [Ixz, Iyz, Izz]]` [kg·m²] is diagonalized via Jacobi eigendecomposition `J = R diag(I_p) R^T`
//!   with `det(R) = +1`, written as `physics:diagonalInertia = I_p` and `physics:principalAxes = q(R)`.
//! * Joint frames: given world joint origin `p_w` and world joint frame quaternion `q_j` whose local
//!   `physics:axis` (`"X"|"Y"|"Z"`) aligns with the joint axis `u_w`, the local frames on body `k`
//!   (with world pose `(p_k, q_k)`, or identity for ground) satisfy:
//!   `localPos_k = q_k^{-1} (p_w - p_k)`, `localRot_k = q_k^{-1} q_j`.
//!
//! # Layout of the visual file
//!
//! ```text
//! #usda 1.0   upAxis = "Z" (the world of the model is Z up), metersPerUnit = 1 (SI), timeCodesPerSecond = fps
//! /World (Xform)
//!   /World/Looks      one UsdShade Material per drawn group (UsdPreviewSurface)
//!   /World/Geometry   one UsdGeomMesh per group of triangles of a component, UsdGeomSphere / UsdGeomPoints for analytic
//!                     spheres, UsdGeomBasisCurves for line segments
//!   /World/Camera     UsdGeomCamera of the request (time-sampled when it changes between frames)
//!   /World/Lights     a dome light and a distant light (delete them to light the scene your own way)
//! ```
//!
//! # Time
//!
//! The time code of a selected frame is its position in the selection (0, 1, 2, ...). `timeCodesPerSecond` (and
//! `framesPerSecond`) is the frame rate of the selection when the frame times are evenly spaced (within 1 %), else 24; the
//! true frame times [s] are stored in the layer's `customLayerData` (`frameTimes`). A single frame is written without time
//! samples.
//!
//! # Geometry
//!
//! The renderer's scene is a triangle soup in world space and exposes no body transforms, so moving geometry is written as
//! time-sampled `points` (and `normals`), not as `xformOp:transform` samples. The topology of a mesh is fixed: vertices
//! are welded when the corners sit at the same place with the same normal and color in the first frame and keep
//! sharing their position in every other frame (partition refinement over the frames), so a rigid body stays a closed mesh. A
//! group whose triangle count changes between frames is written unwelded with time-sampled topology.
//!
//! * Colors: `primvars:displayColor` (linear sRGB, `constant` when the group has one color, else `vertex`) and
//!   `primvars:displayOpacity` when the colors carry alpha. Where a field colors the surface the scalar itself is written as
//!   `primvars:field` (real units of the legend, see the mesh's `customData`).
//! * Materials: `UsdPreviewSurface` with `diffuseColor`, `metallic`, `roughness`, `opacity`, `ior`, `emissiveColor` from the
//!   component's [`MaterialAppearance`] where [`UsdOptions::appearances`] has one, else from what the renderer used (the
//!   triangle's color and metallic / roughness). `UsdPreviewSurface` has no transmission: a clear material
//!   (`transmission` > 0) gets `opacity = 1 - 0.85 * transmission` and keeps `transmission` and `ior` in the material's
//!   `customData`. Texture maps become `UsdUVTexture` shaders (files copied into `textures/` next to the `.usda`) with
//!   `primvars:st` box-projected from the first frame (tile size `uv_scale`).
//! * Camera: `focalLength` 50 with the apertures that give the field of view of the render camera, looking along -Z with +Y up
//!   as USD cameras do. Orthographic cameras use the window size (USD counts apertures in tenths of a scene unit).
//!
//! Limits: CFD volumes, liquid surfaces and the magnetics field display of the source are not part of the scene the exporter
//! sees (they are drawn by the path tracer only) and are reported as a warning.

use crate::assemble::Visual;
use crate::gltf_export::{load_glb_image, srgb_to_linear};
use crate::materials::{MaterialAppearance, UvMode, resolve_texture, resolve_texture_within};
use crate::render::export::{
    BackendImage, FrameSel, StillBackend, StillExtra, StillOutputs, StillRequest, StillSource, render_still_with,
};
use crate::render::project::Cam;
use crate::render::scene::RenderScene;
use ecolor::Color32;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const USD_STREAM_BUF_CAPACITY: usize = 64 * 1024;
static USD_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Buffered atomic streaming writer for `.usda` files: writes through a 64 KiB `BufWriter<File>`
/// to a sibling temporary path and renames onto `dest` on [`Self::finish`], removing the temporary
/// file automatically if an error occurs before commit.
struct AtomicTextWriter {
    dest: PathBuf,
    tmp: PathBuf,
    inner: Option<std::io::BufWriter<std::fs::File>>,
    bytes: usize,
    err: Option<std::io::Error>,
    committed: bool,
}

impl AtomicTextWriter {
    fn create(dest: &Path) -> Result<Self, String> {
        let dir = dest
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let stem = dest.file_name().and_then(|s| s.to_str()).unwrap_or("scene.usda");
        let seq = USD_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{stem}.tmp.{}.{seq}", std::process::id()));
        let file = std::fs::File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
        Ok(Self {
            dest: dest.to_path_buf(),
            tmp,
            inner: Some(std::io::BufWriter::with_capacity(USD_STREAM_BUF_CAPACITY, file)),
            bytes: 0,
            err: None,
            committed: false,
        })
    }

    fn bytes_written(&self) -> usize {
        self.bytes
    }

    fn finish(mut self) -> Result<usize, String> {
        if let Some(e) = self.err.take() {
            return Err(format!("cannot write {}: {e}", self.dest.display()));
        }
        if let Some(mut w) = self.inner.take() {
            w.flush().map_err(|e| format!("cannot flush {}: {e}", self.dest.display()))?;
        }
        #[cfg(windows)]
        let _ = std::fs::remove_file(&self.dest);
        std::fs::rename(&self.tmp, &self.dest).map_err(|e| format!("cannot rename to {}: {e}", self.dest.display()))?;
        self.committed = true;
        Ok(self.bytes)
    }
}

impl std::fmt::Write for AtomicTextWriter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.err.is_some() {
            return Err(std::fmt::Error);
        }
        if let Some(w) = self.inner.as_mut() {
            if let Err(e) = w.write_all(s.as_bytes()) {
                self.err = Some(e);
                return Err(std::fmt::Error);
            }
            self.bytes += s.len();
        }
        Ok(())
    }
}

impl Drop for AtomicTextWriter {
    fn drop(&mut self) {
        self.inner.take();
        if !self.committed {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Size above which the export warns (estimated bytes of the `.usda`).
const WARN_BYTES: f64 = 2.0 * 1024.0 * 1024.0 * 1024.0;
/// Size above which the export stops: the text of a time-sampled attribute is built in memory.
const MAX_BYTES: f64 = 12.0 * 1024.0 * 1024.0 * 1024.0;
/// Frames kept in memory between the two passes (bytes of extracted corners).
const CACHE_BYTES: usize = 768 * 1024 * 1024;
/// A group of at most this many spheres of constant count becomes `UsdGeomSphere` prims, else one `UsdGeomPoints`.
const MAX_SPHERE_PRIMS: usize = 16;

/// Registers USDZ scene/physics export callbacks with `omp_core::demo_registry`.
pub fn register() {
    omp_core::demo_registry::register_usdz_hooks(omp_core::demo_registry::UsdzHooks {
        scene_export: |project, res| {
            let scratch = std::env::temp_dir().join(format!(
                "omp_usdz_stage_{}_{}",
                std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
            ));
            let _ = std::fs::create_dir_all(&scratch);
            let usda_path = scratch.join("scene.usda");
            let mut archive_entries: Vec<(String, Vec<u8>)> = Vec::new();
            let mut prim_count = 0usize;
            let mut warnings: Vec<String> = Vec::new();
            let build_res = (|| -> Result<(), String> {
                let src =
                    crate::render::export::StillSource::from_result(&project.name, res)?.with_materials(project, None);
                let req = crate::render::export::StillRequest { width: 640, height: 480, ..Default::default() };
                let opts = UsdOptions {
                    appearances: crate::materials::component_appearances(project),
                    physics_project: Some(project.clone()),
                    ..Default::default()
                };
                let rep = export_usda_with(
                    &src,
                    &crate::render::export::FrameSel::All,
                    &req,
                    &usda_path,
                    &opts,
                    &mut |_, _| true,
                )?;
                prim_count = rep.prims;
                warnings.extend(rep.warnings);
                let usda_bytes =
                    std::fs::read(&usda_path).map_err(|e| format!("cannot read staged scene.usda: {e}"))?;
                archive_entries.push(("scene.usda".to_string(), usda_bytes));
                for extra in rep.files.into_iter().skip(1) {
                    if let Ok(rel) = extra.strip_prefix(&scratch)
                        && let Ok(bytes) = std::fs::read(&extra)
                    {
                        let rel_name = rel.to_string_lossy().replace('\\', "/");
                        archive_entries.push((rel_name, bytes));
                    }
                }
                Ok(())
            })();
            let _ = std::fs::remove_dir_all(&scratch);
            build_res?;
            Ok((prim_count, warnings, archive_entries))
        },
        physics_usda: write_usd_physics_usda,
    });
}

/// What an export wrote.
#[derive(Clone, Debug, Default)]
pub struct UsdReport {
    /// the `.usda` first, then the copied textures
    pub files: Vec<PathBuf>,
    /// prims defined (all types)
    pub prims: usize,
    /// time samples written (over all attributes)
    pub time_samples: usize,
    /// everything that was not as asked
    pub warnings: Vec<String>,
}

/// Options of [`export_usda_with`].
#[derive(Clone, Debug)]
pub struct UsdOptions {
    /// frame rate of the time codes (None: from the frame times, else 24)
    pub fps: Option<f64>,
    /// material appearances by `Component::id` ([`crate::materials::component_appearances`])
    pub appearances: HashMap<u32, MaterialAppearance>,
    /// folder of the model, for relative texture paths
    pub texture_dir: Option<PathBuf>,
    /// accept only texture files inside `texture_dir` ([`resolve_texture_within`]); for paths that come from tool calls
    pub confine_textures: bool,
    /// write the dome and the distant light
    pub lights: bool,
    /// stop above this estimated size [bytes]
    pub max_bytes: f64,
    /// optionally emit OpenUSD `UsdPhysics` prims (`/World/PhysicsScene`, `/World/Physics/...`)
    /// from this project alongside the visual geometry
    pub physics_project: Option<crate::model::Project>,
}

impl Default for UsdOptions {
    fn default() -> Self {
        UsdOptions {
            fps: None,
            appearances: HashMap::new(),
            texture_dir: None,
            confine_textures: false,
            lights: true,
            max_bytes: MAX_BYTES,
            physics_project: None,
        }
    }
}

// --------------------------------------------------------------------------- text helpers

/// A valid USD prim name from any text.
fn ident(s: &str) -> String {
    let mut o: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if o.is_empty() || o.as_bytes()[0].is_ascii_digit() {
        o.insert(0, '_');
    }
    o
}

/// Unique prim names among siblings.
#[derive(Default)]
struct Names(HashSet<String>);

impl Names {
    fn unique(&mut self, base: &str) -> String {
        let b = ident(base);
        let mut n = b.clone();
        let mut k = 2;
        while !self.0.insert(n.clone()) {
            n = format!("{b}_{k}");
            k += 1;
        }
        n
    }
}

/// A USD string literal with the escapes the format needs.
fn usd_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn push_f32(o: &mut String, x: f32) {
    let x = if x.is_finite() { x } else { 0.0 };
    let _ = write!(o, "{x}");
}

fn push_f64(o: &mut String, x: f64) {
    let x = if x.is_finite() { x } else { 0.0 };
    let _ = write!(o, "{x}");
}

fn v3_list(v: &[[f32; 3]]) -> String {
    let mut o = String::with_capacity(v.len() * 30 + 2);
    o.push('[');
    for (i, p) in v.iter().enumerate() {
        if i > 0 {
            o.push_str(", ");
        }
        o.push('(');
        for (k, c) in p.iter().enumerate() {
            if k > 0 {
                o.push_str(", ");
            }
            push_f32(&mut o, *c);
        }
        o.push(')');
    }
    o.push(']');
    o
}

fn v2_list(v: &[[f32; 2]]) -> String {
    let mut o = String::with_capacity(v.len() * 20 + 2);
    o.push('[');
    for (i, p) in v.iter().enumerate() {
        if i > 0 {
            o.push_str(", ");
        }
        o.push('(');
        push_f32(&mut o, p[0]);
        o.push_str(", ");
        push_f32(&mut o, p[1]);
        o.push(')');
    }
    o.push(']');
    o
}

fn f_list(v: &[f32]) -> String {
    let mut o = String::with_capacity(v.len() * 10 + 2);
    o.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            o.push_str(", ");
        }
        push_f32(&mut o, *x);
    }
    o.push(']');
    o
}

fn i_list(v: impl Iterator<Item = u32>) -> String {
    let (lo, hi) = v.size_hint();
    let est = hi.unwrap_or(lo);
    let mut o = String::with_capacity(est.saturating_mul(7).saturating_add(2));
    o.push('[');
    for (i, x) in v.enumerate() {
        if i > 0 {
            o.push_str(", ");
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
    o
}

fn d3(p: [f64; 3]) -> String {
    let mut o = String::from("(");
    for (k, c) in p.iter().enumerate() {
        if k > 0 {
            o.push_str(", ");
        }
        push_f64(&mut o, *c);
    }
    o.push(')');
    o
}

fn c3(c: [f32; 3]) -> String {
    let mut o = String::from("(");
    for (k, x) in c.iter().enumerate() {
        if k > 0 {
            o.push_str(", ");
        }
        push_f32(&mut o, *x);
    }
    o.push(')');
    o
}

/// Linear color of an sRGB byte triple.
fn lin3(c: [u8; 4]) -> [f32; 3] {
    [srgb_to_linear(c[0] as f32 / 255.0), srgb_to_linear(c[1] as f32 / 255.0), srgb_to_linear(c[2] as f32 / 255.0)]
}

fn matrix_text(m: &[[f64; 4]; 4]) -> String {
    let row = |r: &[f64; 4]| {
        let mut o = String::from("(");
        for (k, c) in r.iter().enumerate() {
            if k > 0 {
                o.push_str(", ");
            }
            push_f64(&mut o, *c);
        }
        o.push(')');
        o
    };
    format!("( {}, {}, {}, {} )", row(&m[0]), row(&m[1]), row(&m[2]), row(&m[3]))
}

/// The values of one attribute over the frames: written as one default value when they never change, else as time samples.
struct Series {
    first: String,
    frames: Vec<String>,
    same: bool,
    n: usize,
}

impl Series {
    fn new() -> Self {
        Series { first: String::new(), frames: Vec::new(), same: true, n: 0 }
    }

    fn push(&mut self, s: String) {
        if self.n == 0 {
            self.first = s;
        } else if self.same {
            if s != self.first {
                self.same = false;
                self.frames = vec![self.first.clone(); self.n];
                self.frames.push(s);
            }
        } else {
            self.frames.push(s);
        }
        self.n += 1;
    }

    /// Writes `decl` (type and name, e.g. `point3f[] points`) with its metadata lines; returns the time samples written.
    fn emit<W: std::fmt::Write>(&self, out: &mut W, ind: &str, decl: &str, meta: &[&str]) -> usize {
        if self.n == 0 {
            return 0;
        }
        let meta_text = |out: &mut W| {
            if !meta.is_empty() {
                let _ = out.write_str(" (\n");
                for m in meta {
                    let _ = writeln!(out, "{ind}    {m}");
                }
                let _ = write!(out, "{ind})");
            }
        };
        if self.same {
            let _ = write!(out, "{ind}{decl} = {}", self.first);
            meta_text(out);
            let _ = out.write_char('\n');
            return 0;
        }
        if !meta.is_empty() {
            let _ = write!(out, "{ind}{decl}");
            meta_text(out);
            let _ = out.write_char('\n');
        }
        let _ = writeln!(out, "{ind}{decl}.timeSamples = {{");
        for (k, v) in self.frames.iter().enumerate() {
            let _ = writeln!(out, "{ind}    {k}: {v},");
        }
        let _ = writeln!(out, "{ind}}}");
        self.frames.len()
    }
}

// --------------------------------------------------------------------------- extraction

/// Group of triangles that become one mesh: a component, drawn blended or not, shaded or with final colors.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
struct GKey {
    comp: u32,
    /// bit 0: alpha blended, bit 1: final colors (not shaded)
    flags: u8,
}

/// Corners (three per triangle, in order) of the triangles of a group.
#[derive(Default)]
struct Corners {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    col: Vec<[u8; 4]>,
    /// field value normalized to the legend (NaN: not colormapped)
    val: Vec<f32>,
}

struct TriSet {
    c: Corners,
    mat: Option<(f32, f32)>,
}

struct SphereD {
    c: [f64; 3],
    r: f64,
    col: [u8; 4],
}

struct SegD {
    a: [f32; 3],
    b: [f32; 3],
    half: f32,
    rgba: [u8; 4],
}

#[derive(Clone)]
struct CamD {
    /// camera-to-world, USD row convention (rows: right, up, backward, eye)
    m: [[f64; 4]; 4],
    eye: [f64; 3],
    fwd: [f64; 3],
    ortho: bool,
    w: f64,
    h: f64,
    focal: f64,
    ortho_scale: f64,
    /// direction towards the light
    light: [f64; 3],
}

struct FrameData {
    cam: CamD,
    tris: BTreeMap<GKey, TriSet>,
    spheres: BTreeMap<u32, Vec<SphereD>>,
    segs: BTreeMap<u32, Vec<SegD>>,
    legend: Option<(String, f32, f32)>,
}

impl FrameData {
    fn bytes(&self) -> usize {
        self.tris.values().map(|t| t.c.pos.len() * 32).sum::<usize>()
            + self.spheres.values().map(|s| s.len() * 48).sum::<usize>()
            + self.segs.values().map(|s| s.len() * 48).sum::<usize>()
    }
}

fn norm3(v: [f32; 3]) -> Option<[f32; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l > 1e-12 && l.is_finite()).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    norm3([e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]])
        .unwrap_or([0.0, 0.0, 1.0])
}

/// Camera and light of a frame.
fn cam_data(cam: &Cam, light: [f64; 3]) -> CamD {
    let b = [-cam.f[0], -cam.f[1], -cam.f[2]];
    CamD {
        m: [
            [cam.r[0], cam.r[1], cam.r[2], 0.0],
            [cam.u[0], cam.u[1], cam.u[2], 0.0],
            [b[0], b[1], b[2], 0.0],
            [cam.eye[0], cam.eye[1], cam.eye[2], 1.0],
        ],
        eye: cam.eye,
        fwd: cam.f,
        ortho: cam.ortho,
        w: cam.view.width() as f64,
        h: cam.view.height() as f64,
        focal: cam.focal,
        ortho_scale: cam.ortho_scale,
        light,
    }
}

/// Whether a segment belongs to the ground grid or the axes that every extraction draws first (not part of the model).
fn is_ground_seg(s: &crate::render::scene::WorldSeg) -> bool {
    const AXES: [[u8; 4]; 3] = [[220, 70, 70, 255], [70, 190, 70, 255], [80, 120, 230, 255]];
    s.id == u32::MAX && (s.rgba[3] <= 40 || AXES.contains(&s.rgba))
}

/// Keeps the world-space scene of a still instead of drawing it.
struct Capture {
    out: RefCell<Option<FrameData>>,
}

impl StillBackend for Capture {
    fn name(&self) -> &'static str {
        "usd_capture"
    }

    fn render_with(
        &self,
        scene: &RenderScene,
        cam: &Cam,
        _bg: Color32,
        _req: &StillRequest,
        _want: &StillOutputs,
    ) -> Result<BackendImage, String> {
        let mut tris: BTreeMap<GKey, TriSet> = BTreeMap::new();
        for t in &scene.tris {
            let key = GKey { comp: t.comp, flags: (t.blend as u8) | (u8::from(!t.shade) << 1) };
            let set = tris.entry(key).or_insert_with(|| TriSet { c: Corners::default(), mat: t.mat });
            let p: [[f32; 3]; 3] = [0, 1, 2].map(|k| [t.v[k][0] as f32, t.v[k][1] as f32, t.v[k][2] as f32]);
            let fnrm = face_normal(p[0], p[1], p[2]);
            for k in 0..3 {
                set.c.pos.push(p[k]);
                let n = if t.shade {
                    norm3([t.n[k][0] as f32, t.n[k][1] as f32, t.n[k][2] as f32]).unwrap_or(fnrm)
                } else {
                    fnrm
                };
                set.c.nrm.push(n);
                set.c.col.push(t.col[k].to_srgba_unmultiplied());
                set.c.val.push(t.val[k]);
            }
        }
        let mut spheres: BTreeMap<u32, Vec<SphereD>> = BTreeMap::new();
        for s in &scene.spheres {
            spheres.entry(s.comp).or_default().push(SphereD {
                c: s.center,
                r: s.radius,
                col: s.colors[0].to_srgba_unmultiplied(),
            });
        }
        let skip = scene.segs.iter().take_while(|s| is_ground_seg(s)).count();
        let mut segs: BTreeMap<u32, Vec<SegD>> = BTreeMap::new();
        for s in scene.segs.iter().skip(skip) {
            segs.entry(s.id).or_default().push(SegD {
                a: [s.a[0] as f32, s.a[1] as f32, s.a[2] as f32],
                b: [s.b[0] as f32, s.b[1] as f32, s.b[2] as f32],
                half: s.half,
                rgba: s.rgba,
            });
        }
        let legend = scene.legend.map(|(l, a, b)| (l.to_string(), a, b));
        *self.out.borrow_mut() = Some(FrameData { cam: cam_data(cam, scene.light), tris, spheres, segs, legend });
        Ok(BackendImage {
            rgba: Vec::new(),
            project_ms: 0.0,
            raster_ms: 0.0,
            spp: 1,
            info: None,
            extra: StillExtra::default(),
        })
    }
}

/// The scene of frame `frame` of `src` as the renderer extracts it for `req`.
fn capture(src: &StillSource, req: &StillRequest, frame: usize) -> Result<FrameData, String> {
    let cap = Capture { out: RefCell::new(None) };
    let mut r = req.clone();
    r.frame = Some(frame);
    render_still_with(&cap, src, &r, &StillOutputs::default())?;
    cap.out.into_inner().ok_or_else(|| "the scene of the frame was not extracted".to_string())
}

// --------------------------------------------------------------------------- welding plan (pass 1)

fn bits(x: f32) -> u32 {
    (x + 0.0).to_bits()
}

fn pos_bits(p: [f32; 3]) -> [u32; 3] {
    [bits(p[0]), bits(p[1]), bits(p[2])]
}

/// What the first pass learns about a group of triangles over the frames.
struct Plan {
    n_corners: usize,
    /// vertex id of every corner (welded over all frames so far); empty for a dynamic group
    class: Vec<u32>,
    /// number of distinct equivalence classes currently in `class` (early-exits `refine` once every corner is unique)
    n_classes: usize,
    dynamic: bool,
    present: usize,
    col_uniform: bool,
    alpha_uniform: bool,
    any_alpha: bool,
    has_field: bool,
    first_col: [u8; 4],
}

impl Plan {
    fn new(c: &Corners) -> Plan {
        let mut ids: HashMap<[u32; 7], u32> = HashMap::with_capacity(c.pos.len() / 2 + 1);
        let class: Vec<u32> = (0..c.pos.len())
            .map(|i| {
                let (p, n) = (pos_bits(c.pos[i]), pos_bits(c.nrm[i]));
                let key = [p[0], p[1], p[2], n[0], n[1], n[2], u32::from_le_bytes(c.col[i])];
                let next = ids.len() as u32;
                *ids.entry(key).or_insert(next)
            })
            .collect();
        let n_classes = ids.len();
        Plan {
            n_corners: c.pos.len(),
            class,
            n_classes,
            dynamic: false,
            present: 0,
            col_uniform: true,
            alpha_uniform: true,
            any_alpha: false,
            has_field: false,
            first_col: c.col.first().copied().unwrap_or([200, 200, 200, 255]),
        }
    }

    /// Splits the vertices whose corners moved apart in this frame.
    fn refine(&mut self, c: &Corners) {
        if self.n_classes >= self.class.len() {
            return;
        }
        let mut ids: HashMap<(u32, [u32; 3]), u32> =
            HashMap::with_capacity(self.n_classes.max(self.class.len() / 2) + 1);
        for (i, cl) in self.class.iter_mut().enumerate() {
            let next = ids.len() as u32;
            *cl = *ids.entry((*cl, pos_bits(c.pos[i]))).or_insert(next);
        }
        self.n_classes = ids.len();
    }

    fn colors(&mut self, c: &Corners) {
        for col in &c.col {
            if *col != self.first_col {
                self.col_uniform = false;
            }
            if col[3] != self.first_col[3] {
                self.alpha_uniform = false;
            }
            if col[3] < 255 {
                self.any_alpha = true;
            }
        }
        if c.val.iter().any(|v| !v.is_nan()) {
            self.has_field = true;
        }
    }
}

/// Vertices of a welded group: the vertex of each corner and the first corner of each vertex.
struct Welded {
    vert_of_corner: Vec<u32>,
    rep: Vec<u32>,
}

fn weld(class: Vec<u32>) -> Welded {
    let mut rep: Vec<u32> = Vec::new();
    for (c, &cl) in class.iter().enumerate() {
        if cl as usize == rep.len() {
            rep.push(c as u32);
        }
    }
    Welded { vert_of_corner: class, rep }
}

// --------------------------------------------------------------------------- materials

/// Texture files of a material (paths relative to the `.usda`).
#[derive(Default, Clone)]
struct TexPaths {
    base: Option<String>,
    normal: Option<String>,
    rough_metal: Option<String>,
    opacity: Option<String>,
}

#[derive(Clone)]
struct MatDesc {
    name: String,
    /// linear diffuse color (used when `vertex_color` is false)
    diffuse: [f32; 3],
    vertex_color: bool,
    opacity: f32,
    opacity_from_primvar: bool,
    metallic: f32,
    roughness: f32,
    ior: f32,
    emissive: [f32; 3],
    transmission: f32,
    tex: TexPaths,
}

/// Copies the textures next to the `.usda` and keeps their names unique. The files this run created are removed again when the
/// copier is dropped before [`TexCopier::keep`] is set (an export that failed or was cancelled leaves nothing behind).
struct TexCopier {
    dir: PathBuf,
    base_dir: Option<PathBuf>,
    confine: bool,
    done: HashMap<PathBuf, Option<String>>,
    used: HashSet<String>,
    /// every texture file of the scene
    files: Vec<PathBuf>,
    /// the ones this run created (not overwritten ones)
    created: Vec<PathBuf>,
    warnings: Vec<String>,
    keep: bool,
}

impl Drop for TexCopier {
    fn drop(&mut self) {
        if !self.keep {
            for f in &self.created {
                let _ = std::fs::remove_file(f);
            }
            if !self.created.is_empty() {
                // only succeeds when the folder is empty
                let _ = std::fs::remove_dir(self.dir.join("textures"));
            }
        }
    }
}

impl TexCopier {
    /// The path (relative to the `.usda`) of the texture file `path` of a material, copied into `textures/`.
    fn copy(&mut self, path: &str) -> Option<String> {
        let found = if self.confine {
            resolve_texture_within(path, self.base_dir.as_deref())
        } else {
            resolve_texture(path, self.base_dir.as_deref())
        };
        let Some(file) = found else {
            let hint = if self.confine {
                "textures must lie inside the model folder"
            } else {
                "relative paths are taken from the model folder"
            };
            let msg = format!("texture '{path}' not found ({hint}): material exported without it");
            if !self.warnings.contains(&msg) {
                self.warnings.push(msg);
            }
            return None;
        };
        if let Some(r) = self.done.get(&file) {
            return r.clone();
        }
        let res = (|| -> Result<String, String> {
            let img = load_glb_image(&file)?;
            let ext = if img.mime == "image/jpeg" { "jpg" } else { "png" };
            let stem =
                ident(&file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "texture".into()));
            let mut name = format!("{stem}.{ext}");
            let mut k = 2;
            while !self.used.insert(name.clone()) {
                name = format!("{stem}_{k}.{ext}");
                k += 1;
            }
            let tdir = self.dir.join("textures");
            std::fs::create_dir_all(&tdir).map_err(|e| format!("cannot create {}: {e}", tdir.display()))?;
            let dest = tdir.join(&name);
            let existed = dest.exists();
            if let Err(e) = std::fs::write(&dest, &img.bytes) {
                let _ = std::fs::remove_file(&dest);
                return Err(format!("cannot write {}: {e}", dest.display()));
            }
            if !existed {
                self.created.push(dest.clone());
            }
            self.files.push(dest);
            Ok(format!("./textures/{name}"))
        })();
        match res {
            Ok(r) => {
                self.done.insert(file, Some(r.clone()));
                Some(r)
            }
            Err(e) => {
                self.warnings.push(format!("{e}: material exported without it"));
                self.done.insert(file, None);
                None
            }
        }
    }
}

/// The material of a group: what the renderer drew with, overridden by the component's appearance.
fn material_for(
    name: &str,
    comp: u32,
    first_col: [u8; 4],
    vertex_color: bool,
    alpha_from_primvar: bool,
    tri_mat: Option<(f32, f32)>,
    opts: &UsdOptions,
    tex: &mut TexCopier,
) -> MatDesc {
    let (metallic, roughness) = tri_mat.unwrap_or((0.0, 0.7));
    let mut m = MatDesc {
        name: name.to_string(),
        diffuse: lin3(first_col),
        vertex_color,
        opacity: first_col[3] as f32 / 255.0,
        opacity_from_primvar: alpha_from_primvar,
        metallic,
        roughness,
        ior: 1.5,
        emissive: [0.0; 3],
        transmission: 0.0,
        tex: TexPaths::default(),
    };
    if let Some(app) = opts.appearances.get(&comp) {
        m.metallic = app.metallic;
        m.roughness = app.roughness;
        m.ior = app.ior;
        m.transmission = app.transmission.clamp(0.0, 1.0);
        let strength = app.emissive_strength.max(0.0);
        m.emissive = lin3([app.emissive[0], app.emissive[1], app.emissive[2], 255]).map(|c| c * strength);
        if !vertex_color {
            m.diffuse = lin3(app.color);
            m.opacity = app.opacity.clamp(0.0, 1.0).min(app.color[3] as f32 / 255.0);
            m.tex.base = app.maps.base_color.as_deref().and_then(|p| tex.copy(p));
            m.tex.opacity = app.maps.opacity.as_deref().and_then(|p| tex.copy(p));
        }
        m.tex.normal = app.maps.normal.as_deref().and_then(|p| tex.copy(p));
        m.tex.rough_metal = app.maps.roughness_metallic.as_deref().and_then(|p| tex.copy(p));
        if m.transmission > 0.0 {
            // UsdPreviewSurface cannot refract: a clear material is mostly see-through
            m.opacity = 1.0 - 0.85 * m.transmission;
            m.opacity_from_primvar = false;
        }
    }
    m
}

impl MatDesc {
    fn textured(&self) -> bool {
        self.tex.base.is_some()
            || self.tex.normal.is_some()
            || self.tex.rough_metal.is_some()
            || self.tex.opacity.is_some()
    }

    fn write<W: std::fmt::Write>(&self, out: &mut W, prims: &mut usize) {
        let p = format!("/World/Looks/{}", self.name);
        let _ = writeln!(out, "        def Material \"{}\"", self.name);
        *prims += 1;
        if self.transmission > 0.0 {
            let mut t = String::new();
            push_f32(&mut t, self.transmission);
            let mut i = String::new();
            push_f32(&mut i, self.ior);
            let _ = writeln!(
                out,
                "        (\n            customData = {{\n                double transmission = {t}\n                double ior = {i}\n            }}\n        )"
            );
        }
        let _ = out.write_str("        {\n");
        let _ = writeln!(out, "            token outputs:surface.connect = <{p}/Surface.outputs:surface>");
        let ind = "            ";
        let _ = writeln!(out, "{ind}def Shader \"Surface\"\n{ind}{{");
        *prims += 1;
        let i2 = "                ";
        let _ = writeln!(out, "{i2}uniform token info:id = \"UsdPreviewSurface\"");
        let uv_reader = self.textured();
        if self.tex.base.is_some() {
            let _ = writeln!(out, "{i2}color3f inputs:diffuseColor.connect = <{p}/BaseColorTex.outputs:rgb>");
        } else if self.vertex_color {
            let _ = writeln!(out, "{i2}color3f inputs:diffuseColor.connect = <{p}/ColorReader.outputs:result>");
        } else {
            let _ = writeln!(out, "{i2}color3f inputs:diffuseColor = {}", c3(self.diffuse));
        }
        if self.tex.rough_metal.is_some() {
            let _ = writeln!(out, "{i2}float inputs:metallic.connect = <{p}/RoughMetalTex.outputs:b>");
            let _ = writeln!(out, "{i2}float inputs:roughness.connect = <{p}/RoughMetalTex.outputs:g>");
        } else {
            let mut s = String::new();
            push_f32(&mut s, self.metallic.clamp(0.0, 1.0));
            let _ = writeln!(out, "{i2}float inputs:metallic = {s}");
            let mut s = String::new();
            push_f32(&mut s, self.roughness.clamp(0.0, 1.0));
            let _ = writeln!(out, "{i2}float inputs:roughness = {s}");
        }
        if self.tex.opacity.is_some() {
            let _ = writeln!(out, "{i2}float inputs:opacity.connect = <{p}/OpacityTex.outputs:r>");
        } else if self.opacity_from_primvar {
            let _ = writeln!(out, "{i2}float inputs:opacity.connect = <{p}/OpacityReader.outputs:result>");
        } else {
            let mut s = String::new();
            push_f32(&mut s, self.opacity.clamp(0.0, 1.0));
            let _ = writeln!(out, "{i2}float inputs:opacity = {s}");
        }
        if self.tex.normal.is_some() {
            let _ = writeln!(out, "{i2}normal3f inputs:normal.connect = <{p}/NormalTex.outputs:rgb>");
        }
        let mut s = String::new();
        push_f32(&mut s, self.ior.max(1.0));
        let _ = writeln!(out, "{i2}float inputs:ior = {s}");
        let _ = writeln!(out, "{i2}color3f inputs:emissiveColor = {}", c3(self.emissive));
        let _ = writeln!(out, "{i2}token outputs:surface");
        let _ = writeln!(out, "{ind}}}");
        if self.vertex_color && self.tex.base.is_none() {
            let _ = writeln!(out, "{ind}def Shader \"ColorReader\"\n{ind}{{");
            let _ = writeln!(
                out,
                "{i2}uniform token info:id = \"UsdPrimvarReader_float3\"\n{i2}string inputs:varname = \"displayColor\"\n{i2}float3 inputs:fallback = (0.8, 0.8, 0.8)\n{i2}float3 outputs:result\n{ind}}}"
            );
            *prims += 1;
        }
        if self.opacity_from_primvar && self.tex.opacity.is_none() {
            let _ = writeln!(out, "{ind}def Shader \"OpacityReader\"\n{ind}{{");
            let _ = writeln!(
                out,
                "{i2}uniform token info:id = \"UsdPrimvarReader_float\"\n{i2}string inputs:varname = \"displayOpacity\"\n{i2}float inputs:fallback = 1\n{i2}float outputs:result\n{ind}}}"
            );
            *prims += 1;
        }
        if uv_reader {
            let _ = writeln!(out, "{ind}def Shader \"StReader\"\n{ind}{{");
            let _ = writeln!(
                out,
                "{i2}uniform token info:id = \"UsdPrimvarReader_float2\"\n{i2}string inputs:varname = \"st\"\n{i2}float2 inputs:fallback = (0, 0)\n{i2}float2 outputs:result\n{ind}}}"
            );
            *prims += 1;
        }
        let tex_shader = |out: &mut W,
                          prims: &mut usize,
                          name: &str,
                          file: &str,
                          space: &str,
                          extra: &str,
                          outs: &str| {
            let _ = writeln!(out, "{ind}def Shader \"{name}\"\n{ind}{{");
            let _ = writeln!(out, "{i2}uniform token info:id = \"UsdUVTexture\"\n{i2}asset inputs:file = @{file}@");
            let _ = writeln!(out, "{i2}float2 inputs:st.connect = <{p}/StReader.outputs:result>");
            let _ = writeln!(
                out,
                "{i2}token inputs:sourceColorSpace = \"{space}\"\n{i2}token inputs:wrapS = \"repeat\"\n{i2}token inputs:wrapT = \"repeat\""
            );
            let _ = out.write_str(extra);
            let _ = out.write_str(outs);
            let _ = writeln!(out, "{ind}}}");
            *prims += 1;
        };
        if let Some(f) = &self.tex.base {
            tex_shader(out, prims, "BaseColorTex", f, "sRGB", "", &format!("{i2}float3 outputs:rgb\n"));
        }
        if let Some(f) = &self.tex.rough_metal {
            tex_shader(
                out,
                prims,
                "RoughMetalTex",
                f,
                "raw",
                "",
                &format!("{i2}float outputs:g\n{i2}float outputs:b\n"),
            );
        }
        if let Some(f) = &self.tex.normal {
            let extra = format!("{i2}float4 inputs:scale = (2, 2, 2, 1)\n{i2}float4 inputs:bias = (-1, -1, -1, 0)\n");
            tex_shader(out, prims, "NormalTex", f, "raw", &extra, &format!("{i2}float3 outputs:rgb\n"));
        }
        if let Some(f) = &self.tex.opacity {
            tex_shader(out, prims, "OpacityTex", f, "raw", "", &format!("{i2}float outputs:r\n"));
        }
        let _ = out.write_str("        }\n");
    }
}

// --------------------------------------------------------------------------- group states (pass 2)

/// Box projection of one corner: the two coordinates other than the dominant axis of the face normal, in tiles of `scale`.
fn box_uv(p: [f32; 3], axis: usize, neg: bool, scale: f32) -> [f32; 2] {
    let (u, v) = match axis {
        0 => (p[1], p[2]),
        1 => (p[0], p[2]),
        _ => (p[0], p[1]),
    };
    let u = if neg { -u } else { u };
    [u / scale, v / scale]
}

struct MeshState {
    key: GKey,
    name: String,
    plan: Plan,
    welded: Option<Welded>,
    counts: Series,
    indices: Series,
    points: Series,
    normals: Series,
    colors: Series,
    opacity: Series,
    field: Series,
    extent: Series,
    uv: Option<String>,
    field_label: Option<String>,
    mat: Option<MatDesc>,
}

struct SphereState {
    comp: u32,
    name: String,
    /// `UsdGeomSphere` prims (one per sphere) or one `UsdGeomPoints`
    as_prims: bool,
    count: usize,
    positions: Vec<Series>,
    radii: Vec<Series>,
    points: Series,
    widths: Series,
    extent: Series,
    col: [u8; 4],
    mat: Option<MatDesc>,
}

/// Animated particle cloud (`Visual::Particles`, e.g. `mpm_domain` / `particle_cloud`)
/// exported directly as an OpenUSD `UsdGeomPoints` (`def Points "<name>"`) prim.
struct ParticleState {
    cloud: usize,
    name: String,
    radius: f32,
    col: [u8; 4],
    points: Series,
    extent: Series,
    mat: Option<MatDesc>,
}

struct SegState {
    id: u32,
    name: String,
    points: Series,
    counts: Series,
    width: Option<f32>,
    col: [u8; 4],
}

fn extent_of(p: &[[f32; 3]]) -> String {
    extent_of_points(p, 0.0)
}

fn extent_of_points(p: &[[f32; 3]], pad: f32) -> String {
    if p.is_empty() {
        return v3_list(&[[0.0; 3], [0.0; 3]]);
    }
    let pad = if pad.is_finite() && pad > 0.0 { pad } else { 0.0 };
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for q in p {
        for k in 0..3 {
            if q[k].is_finite() {
                lo[k] = lo[k].min(q[k] - pad);
                hi[k] = hi[k].max(q[k] + pad);
            }
        }
    }
    for k in 0..3 {
        if !lo[k].is_finite() {
            lo[k] = 0.0;
            hi[k] = 0.0;
        }
    }
    v3_list(&[lo, hi])
}

fn gather<T: Copy>(v: &[T], rep: &[u32]) -> Vec<T> {
    rep.iter().map(|&c| v[c as usize]).collect()
}

/// A readable group name: the component of the visual with that id, else `comp<id>`.
fn group_name(comps: &HashMap<u32, String>, key: GKey, suffix: &str) -> String {
    let base = if key.comp == u32::MAX {
        "Overlay".to_string()
    } else {
        comps.get(&key.comp).cloned().unwrap_or_else(|| format!("comp{}", key.comp))
    };
    let mut n = base;
    if key.flags & 1 != 0 {
        n.push_str("_blend");
    }
    if key.flags & 2 != 0 {
        n.push_str("_surface");
    }
    n.push_str(suffix);
    n
}

fn comp_names(src: &StillSource) -> HashMap<u32, String> {
    let mut m = HashMap::new();
    for v in &src.visuals {
        match v {
            Visual::Body { comp, name, .. }
            | Visual::Mesh { comp, name, .. }
            | Visual::Particles { comp, name, .. } => {
                m.entry(*comp).or_insert_with(|| name.clone());
            }
            _ => {}
        }
    }
    m
}

// --------------------------------------------------------------------------- export

/// Writes the frames `frames` of `src` as an animated `.usda` scene (see the module documentation), with the default options.
/// `progress(done, total)` returns false to cancel. The request supplies the camera and the image size (aspect) and what the
/// extraction needs (`mag3d`).
pub fn export_usda(
    src: &StillSource,
    frames: &FrameSel,
    req: &StillRequest,
    out: &Path,
    progress: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<UsdReport, String> {
    export_usda_with(src, frames, req, out, &UsdOptions::default(), progress)
}

/// As [`export_usda`] with options (frame rate, appearances, textures, lights).
pub fn export_usda_with(
    src: &StillSource,
    frames: &FrameSel,
    req: &StillRequest,
    out: &Path,
    opts: &UsdOptions,
    progress: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<UsdReport, String> {
    let sel = frames.resolve(src.frame_count())?;
    let nf = sel.len();
    if req.width == 0 || req.height == 0 {
        return Err("image size must be positive".to_string());
    }
    if out.as_os_str().is_empty() {
        return Err("no output file".to_string());
    }
    let out_dir: PathBuf = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| d.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let total = 2 * nf + 1;
    let cancelled = || "export cancelled".to_string();
    let mut report = UsdReport::default();
    for w in &src.warnings {
        report.warnings.push(w.clone());
    }
    if src.has_cfd() {
        report.warnings.push(
            "CFD volumes, liquid surfaces and domain outlines drawn by the path tracer are not exported".to_string(),
        );
    }
    if src.mag_3d.is_some() {
        report
            .warnings
            .push("3D magnetics field displays are exported only as far as the raster scene draws them".to_string());
    }

    // Components with `Visual::Particles` are exported directly from `Snapshot.particles` as
    // `UsdGeomPoints` (`def Points`), bypassing raster sphere/octahedron culling and tessellation.
    let mut particle_comps: HashSet<u32> = HashSet::new();
    let mut non_particle_comps: HashSet<u32> = HashSet::new();
    for v in &src.visuals {
        match v {
            Visual::Particles { comp, .. } => {
                particle_comps.insert(*comp);
            }
            Visual::Body { comp, .. } | Visual::Mesh { comp, .. } | Visual::Valvetrain { comp, .. } => {
                non_particle_comps.insert(*comp);
            }
            _ => {}
        }
    }
    let particle_only_comps: HashSet<u32> = particle_comps.difference(&non_particle_comps).copied().collect();

    // ---- pass 1: topology and welding over all frames
    let mut plans: BTreeMap<GKey, Plan> = BTreeMap::new();
    let mut sphere_counts: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut seg_ids: BTreeMap<u32, ()> = BTreeMap::new();
    let mut cams: Vec<CamD> = Vec::with_capacity(nf);
    let mut cache: Vec<Option<FrameData>> = Vec::with_capacity(nf);
    let mut cache_bytes = 0usize;
    for (k, &fi) in sel.iter().enumerate() {
        if !progress(k, total) {
            return Err(cancelled());
        }
        let fd = capture(src, req, fi)?;
        for (key, ts) in &fd.tris {
            if particle_only_comps.contains(&key.comp) {
                continue;
            }
            match plans.get_mut(key) {
                None => {
                    let mut p = Plan::new(&ts.c);
                    p.present = 1;
                    p.colors(&ts.c);
                    plans.insert(*key, p);
                }
                Some(p) => {
                    p.present += 1;
                    if ts.c.pos.len() != p.n_corners {
                        p.dynamic = true;
                        p.class = Vec::new();
                    } else if !p.dynamic {
                        p.refine(&ts.c);
                    }
                    p.colors(&ts.c);
                }
            }
        }
        for (comp, s) in &fd.spheres {
            if particle_comps.contains(comp) {
                continue;
            }
            sphere_counts.entry(*comp).or_insert_with(|| vec![0; nf])[k] = s.len();
        }
        for id in fd.segs.keys() {
            seg_ids.insert(*id, ());
        }
        cams.push(fd.cam.clone());
        let b = fd.bytes();
        if cache_bytes + b <= CACHE_BYTES {
            cache_bytes += b;
            cache.push(Some(fd));
        } else {
            cache.push(None);
        }
    }

    // ---- time: time code = position in the selection
    let times: Vec<f64> = sel.iter().map(|&i| src.frames[i].t).collect();
    let mut fps = 24.0;
    if let Some(f) = opts.fps {
        if f.is_finite() && f > 0.0 {
            fps = f;
        } else {
            report.warnings.push(format!("fps {f} is not a positive number: 24 is used"));
        }
    } else if nf >= 2 {
        let dts: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        let mut sorted = dts.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];
        if med > 0.0 && dts.iter().all(|d| (d - med).abs() <= 0.01 * med) && (1.0..=1000.0).contains(&(1.0 / med)) {
            fps = 1.0 / med;
        } else {
            report.warnings.push("the frame times are not evenly spaced (or not a rate between 1 and 1000 per second): the time codes are the frame numbers at 24 per second, the real times are in customLayerData frameTimes".to_string());
        }
    }

    // ---- the plan: states of every group
    let comps = comp_names(src);
    let mut geo_names = Names::default();
    let mut mat_names = Names::default();
    let mut tex = TexCopier {
        dir: out_dir.clone(),
        base_dir: opts.texture_dir.clone(),
        confine: opts.confine_textures,
        done: HashMap::new(),
        used: HashSet::new(),
        files: Vec::new(),
        created: Vec::new(),
        warnings: Vec::new(),
        keep: false,
    };
    let mut est_bytes = 0.0f64;
    let mut meshes: Vec<MeshState> = Vec::new();
    for (key, mut plan) in plans {
        plan.dynamic |= plan.present != nf;
        let welded = if plan.dynamic { None } else { Some(weld(std::mem::take(&mut plan.class))) };
        let n_vert = welded.as_ref().map_or(plan.n_corners, |w| w.rep.len());
        let per_frame = n_vert as f64 * if plan.col_uniform { 62.0 } else { 90.0 };
        est_bytes += per_frame * (nf.max(1) as f64) + plan.n_corners as f64 * 8.0;
        let name = geo_names.unique(&group_name(&comps, key, ""));
        meshes.push(MeshState {
            key,
            name,
            plan,
            welded,
            counts: Series::new(),
            indices: Series::new(),
            points: Series::new(),
            normals: Series::new(),
            colors: Series::new(),
            opacity: Series::new(),
            field: Series::new(),
            extent: Series::new(),
            uv: None,
            field_label: None,
            mat: None,
        });
    }
    let mut spheres: Vec<SphereState> = Vec::new();
    for (comp, counts) in &sphere_counts {
        let n0 = counts[0];
        let constant = n0 > 0 && counts.iter().all(|&c| c == n0);
        let as_prims = constant && n0 <= MAX_SPHERE_PRIMS;
        let key = GKey { comp: *comp, flags: 0 };
        let name = geo_names.unique(&format!("{}_spheres", group_name(&comps, key, "")));
        est_bytes += counts.iter().sum::<usize>() as f64 * 70.0;
        spheres.push(SphereState {
            comp: *comp,
            name,
            as_prims,
            count: if as_prims { n0 } else { 0 },
            positions: if as_prims { (0..n0).map(|_| Series::new()).collect() } else { Vec::new() },
            radii: if as_prims { (0..n0).map(|_| Series::new()).collect() } else { Vec::new() },
            points: Series::new(),
            widths: Series::new(),
            extent: Series::new(),
            col: [200, 200, 200, 255],
            mat: None,
        });
    }
    let mut particles: Vec<ParticleState> = Vec::new();
    for v in &src.visuals {
        let Visual::Particles { comp, cloud, radius, color, name } = v else { continue };
        let base = if name.trim().is_empty() { format!("comp{comp}_particles") } else { name.clone() };
        let pname = geo_names.unique(&base);
        let total_pts: usize = sel.iter().map(|&fi| src.frames[fi].particles.get(*cloud).map_or(0, Vec::len)).sum();
        est_bytes += total_pts as f64 * 48.0;
        let col = [color[0], color[1], color[2], 255];
        let mat = material_for(&mat_names.unique(&pname), *comp, col, false, false, None, opts, &mut tex);
        particles.push(ParticleState {
            cloud: *cloud,
            name: pname,
            radius: (*radius as f32).max(1e-6),
            col,
            points: Series::new(),
            extent: Series::new(),
            mat: Some(mat),
        });
    }
    let mut segs: Vec<SegState> = Vec::new();
    for id in seg_ids.keys() {
        let key = GKey { comp: *id, flags: 0 };
        let name = geo_names.unique(&format!("{}_lines", group_name(&comps, key, "")));
        segs.push(SegState {
            id: *id,
            name,
            points: Series::new(),
            counts: Series::new(),
            width: None,
            col: [60, 60, 60, 255],
        });
    }
    if est_bytes > opts.max_bytes {
        return Err(format!(
            "the estimated size of the .usda is {:.1} GB, above the limit of {:.1} GB: export fewer frames (--frames first:last:step) or a smaller model",
            est_bytes / 1e9,
            opts.max_bytes / 1e9
        ));
    }
    if est_bytes > WARN_BYTES {
        report.warnings.push(format!(
            "the .usda will be about {:.1} GB: consider fewer frames (--frames first:last:step)",
            est_bytes / 1e9
        ));
    }

    // ---- pass 2: the values of every attribute of every frame
    let cam0 = cams[0].clone();
    for k in 0..nf {
        if !progress(nf + k, total) {
            return Err(cancelled());
        }
        let fd = match cache[k].take() {
            Some(fd) => fd,
            None => capture(src, req, sel[k])?,
        };
        for ms in meshes.iter_mut() {
            let empty = Corners::default();
            let ts = fd.tris.get(&ms.key);
            let c = ts.map_or(&empty, |t| &t.c);
            let n_corner = c.pos.len();
            if ms.welded.is_some() && n_corner != ms.plan.n_corners {
                return Err("the scene changed between the two passes of the export (a non-deterministic extraction)"
                    .to_string());
            }
            if ms.mat.is_none()
                && let Some(t) = ts
            {
                let vertex_color = !ms.plan.col_uniform || ms.plan.has_field;
                let alpha_primvar = !ms.plan.alpha_uniform;
                ms.mat = Some(material_for(
                    &mat_names.unique(&ms.name),
                    ms.key.comp,
                    ms.plan.first_col,
                    vertex_color,
                    alpha_primvar,
                    t.mat,
                    opts,
                    &mut tex,
                ));
                ms.field_label = fd.legend.as_ref().filter(|_| ms.plan.has_field).map(|l| {
                    if l.0 == "\u{1}field" {
                        if src.field_name.is_empty() { "field".to_string() } else { src.field_name.clone() }
                    } else {
                        l.0.clone()
                    }
                });
            }
            let (lo, hi) = fd.legend.as_ref().map_or((0.0, 1.0), |l| (l.1, l.2));
            let rep: Option<&[u32]> = ms.welded.as_ref().map(|w| w.rep.as_slice());
            // topology
            match &ms.welded {
                Some(w) => {
                    if k == 0 {
                        ms.counts.push(i_list(std::iter::repeat_n(3u32, n_corner / 3)));
                        ms.indices.push(i_list(w.vert_of_corner.iter().copied()));
                    }
                }
                None => {
                    ms.counts.push(i_list(std::iter::repeat_n(3u32, n_corner / 3)));
                    ms.indices.push(i_list(0..n_corner as u32));
                }
            }
            let pts: Vec<[f32; 3]> = rep.map_or_else(|| c.pos.clone(), |r| gather(&c.pos, r));
            let nrm: Vec<[f32; 3]> = rep.map_or_else(|| c.nrm.clone(), |r| gather(&c.nrm, r));
            ms.extent.push(extent_of(&pts));
            ms.points.push(v3_list(&pts));
            ms.normals.push(v3_list(&nrm));
            if !ms.plan.col_uniform || ms.plan.has_field {
                let col: Vec<[u8; 4]> = rep.map_or_else(|| c.col.clone(), |r| gather(&c.col, r));
                let lin: Vec<[f32; 3]> = col.iter().map(|&c| lin3(c)).collect();
                ms.colors.push(v3_list(&lin));
                if !ms.plan.alpha_uniform {
                    let a: Vec<f32> = col.iter().map(|c| c[3] as f32 / 255.0).collect();
                    ms.opacity.push(f_list(&a));
                }
            } else if k == 0 {
                ms.colors.push(v3_list(&[lin3(ms.plan.first_col)]));
            }
            if ms.plan.has_field {
                let val: Vec<f32> = rep.map_or_else(|| c.val.clone(), |r| gather(&c.val, r));
                let real: Vec<f32> = val.iter().map(|v| if v.is_nan() { lo } else { lo + v * (hi - lo) }).collect();
                ms.field.push(f_list(&real));
            }
            // texture coordinates: box projection of the first frame, per corner
            if ms.uv.is_none() && k == 0 && ms.welded.is_some() {
                let mat_has_tex = ms.mat.as_ref().is_some_and(|m| m.textured());
                if mat_has_tex {
                    let (mode, scale) =
                        opts.appearances.get(&ms.key.comp).map_or((UvMode::Auto, 0.1), |a| (a.uv_mode, a.uv_scale));
                    if mode == UvMode::Uv {
                        report.warnings.push(format!(
                            "'{}': uv_mode is Uv but the scene has no texture coordinates: the textures are not mapped",
                            ms.name
                        ));
                    } else {
                        let scale = if scale.is_finite() && scale > 1e-6 { scale } else { 0.1 };
                        let mut uv: Vec<[f32; 2]> = Vec::with_capacity(n_corner);
                        for t in 0..n_corner / 3 {
                            let (a, b, cc) = (c.pos[3 * t], c.pos[3 * t + 1], c.pos[3 * t + 2]);
                            let n = face_normal_raw(a, b, cc);
                            let ax = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
                                0
                            } else if n[1].abs() >= n[2].abs() {
                                1
                            } else {
                                2
                            };
                            for p in [a, b, cc] {
                                uv.push(box_uv(p, ax, n[ax] < 0.0, scale));
                            }
                        }
                        ms.uv = Some(v2_list(&uv));
                    }
                }
            }
        }
        for ss in spheres.iter_mut() {
            let list = fd.spheres.get(&ss.comp);
            if ss.mat.is_none()
                && let Some(l) = list
                && let Some(s0) = l.first()
            {
                ss.col = s0.col;
                ss.mat = Some(material_for(
                    &mat_names.unique(&ss.name),
                    ss.comp,
                    s0.col,
                    false,
                    false,
                    None,
                    opts,
                    &mut tex,
                ));
            }
            if ss.as_prims {
                for (i, (ps, rs)) in ss.positions.iter_mut().zip(ss.radii.iter_mut()).enumerate() {
                    let s = list.and_then(|l| l.get(i));
                    ps.push(d3(s.map_or([0.0; 3], |s| s.c)));
                    let mut r = String::new();
                    push_f64(&mut r, s.map_or(0.0, |s| s.r));
                    rs.push(r);
                }
            } else {
                let pts: Vec<[f32; 3]> = list.map_or_else(Vec::new, |l| {
                    l.iter().map(|s| [s.c[0] as f32, s.c[1] as f32, s.c[2] as f32]).collect()
                });
                let w: Vec<f32> = list.map_or_else(Vec::new, |l| l.iter().map(|s| 2.0 * s.r as f32).collect());
                let max_r = list.map_or(0.0f32, |l| l.iter().map(|s| s.r as f32).fold(0.0f32, f32::max));
                ss.points.push(v3_list(&pts));
                ss.widths.push(f_list(&w));
                ss.extent.push(extent_of_points(&pts, max_r));
            }
        }
        let snap = &src.frames[sel[k]];
        for ps in particles.iter_mut() {
            let pts = snap.particles.get(ps.cloud).map(|v| v.as_slice()).unwrap_or(&[]);
            ps.points.push(v3_list(pts));
            ps.extent.push(extent_of_points(pts, ps.radius));
        }
        for sg in segs.iter_mut() {
            let list = fd.segs.get(&sg.id).map(|l| l.as_slice()).unwrap_or(&[]);
            let mut pts: Vec<[f32; 3]> = Vec::with_capacity(list.len() * 2);
            for s in list {
                pts.push(s.a);
                pts.push(s.b);
            }
            sg.points.push(v3_list(&pts));
            sg.counts.push(i_list(std::iter::repeat_n(2u32, list.len())));
            if sg.width.is_none()
                && let Some(s0) = list.first()
            {
                sg.col = s0.rgba;
                // the stroke width of the viewer (points) at the depth of the first segments, in meters
                let cam = &fd.cam;
                let mean_half = list.iter().map(|s| s.half as f64).sum::<f64>() / list.len() as f64;
                let depth = list
                    .iter()
                    .take(64)
                    .map(|s| {
                        let m = [
                            (s.a[0] + s.b[0]) as f64 * 0.5,
                            (s.a[1] + s.b[1]) as f64 * 0.5,
                            (s.a[2] + s.b[2]) as f64 * 0.5,
                        ];
                        ((m[0] - cam.eye[0]) * cam.fwd[0]
                            + (m[1] - cam.eye[1]) * cam.fwd[1]
                            + (m[2] - cam.eye[2]) * cam.fwd[2])
                            .max(1e-6)
                    })
                    .sum::<f64>()
                    / list.len().min(64) as f64;
                let w = if cam.ortho {
                    2.0 * mean_half / cam.ortho_scale.max(1e-9)
                } else {
                    2.0 * mean_half * depth / cam.focal.max(1e-9)
                };
                sg.width = Some(w.max(1e-6) as f32);
            }
        }
    }
    if !progress(2 * nf, total) {
        return Err(cancelled());
    }

    // ---- write (streamed directly to a buffered sibling temp file, then atomically renamed)
    let mut samples = 0usize;
    let mut prims = 0usize;
    let far = cam_far(&cam0, &meshes).max(100.0);
    let mut text = AtomicTextWriter::create(out)?;
    let _ = text.write_str("#usda 1.0\n(\n");
    let _ = text.write_str("    defaultPrim = \"World\"\n    metersPerUnit = 1\n");
    if opts.physics_project.is_some() {
        let _ = text.write_str("    kilogramsPerUnit = 1\n");
    }
    let _ = text.write_str("    upAxis = \"Z\"\n");
    let mut f = String::new();
    push_f64(&mut f, fps);
    let _ = writeln!(text, "    timeCodesPerSecond = {f}\n    framesPerSecond = {f}");
    let _ = writeln!(text, "    startTimeCode = 0\n    endTimeCode = {}", nf.saturating_sub(1));
    let _ = writeln!(text, "    doc = {}", usd_str(&format!("OpenMultiPhysics scene '{}': {} frame(s)", src.name, nf)));
    let _ = text.write_str("    customLayerData = {\n");
    let _ = writeln!(text, "        string generator = {}", usd_str(&format!("OpenMultiPhysics {}", crate::VERSION)));
    let _ = writeln!(text, "        string source = {}", usd_str(&src.name));
    let mut ft = String::from("[");
    for (i, t) in times.iter().enumerate() {
        if i > 0 {
            ft.push_str(", ");
        }
        push_f64(&mut ft, *t);
    }
    ft.push(']');
    let _ = writeln!(text, "        double[] frameTimes = {ft}");
    let _ = text.write_str("    }\n)\n\n");
    let _ = text.write_str("def Xform \"World\"\n{\n");
    prims += 1;

    // materials
    let _ = text.write_str("    def Scope \"Looks\"\n    {\n");
    prims += 1;
    for ms in &meshes {
        if let Some(m) = &ms.mat {
            m.write(&mut text, &mut prims);
        }
    }
    for ss in &spheres {
        if let Some(m) = &ss.mat {
            m.write(&mut text, &mut prims);
        }
    }
    for ps in &particles {
        if let Some(m) = &ps.mat {
            m.write(&mut text, &mut prims);
        }
    }
    let _ = text.write_str("    }\n\n");

    // geometry (consumed per prim so large time-sampled attribute buffers are freed as soon as streamed)
    let _ = text.write_str("    def Xform \"Geometry\"\n    {\n");
    prims += 1;
    let i1 = "        ";
    let i2 = "            ";
    for ms in meshes {
        let Some(mat) = &ms.mat else { continue };
        let _ = writeln!(text, "{i1}def Mesh \"{}\" (", ms.name);
        if let Some(label) = &ms.field_label {
            let _ = writeln!(text, "{i2}customData = {{\n{i2}    string field = {}\n{i2}}}", usd_str(label));
        }
        let _ = writeln!(text, "{i2}prepend apiSchemas = [\"MaterialBindingAPI\"]\n{i1})\n{i1}{{");
        prims += 1;
        samples += ms.counts.emit(&mut text, i2, "int[] faceVertexCounts", &[]);
        samples += ms.indices.emit(&mut text, i2, "int[] faceVertexIndices", &[]);
        samples += ms.points.emit(&mut text, i2, "point3f[] points", &[]);
        samples += ms.extent.emit(&mut text, i2, "float3[] extent", &[]);
        samples += ms.normals.emit(&mut text, i2, "normal3f[] normals", &["interpolation = \"vertex\""]);
        let colors_vertex = !ms.plan.col_uniform || ms.plan.has_field;
        let interp = if colors_vertex { "interpolation = \"vertex\"" } else { "interpolation = \"constant\"" };
        samples += ms.colors.emit(&mut text, i2, "color3f[] primvars:displayColor", &[interp]);
        if ms.plan.any_alpha {
            if ms.plan.alpha_uniform {
                let mut a = String::new();
                push_f32(&mut a, ms.plan.first_col[3] as f32 / 255.0);
                let _ = writeln!(
                    text,
                    "{i2}float[] primvars:displayOpacity = [{a}] (\n{i2}    interpolation = \"constant\"\n{i2})"
                );
            } else {
                samples +=
                    ms.opacity.emit(&mut text, i2, "float[] primvars:displayOpacity", &["interpolation = \"vertex\""]);
            }
        }
        if ms.plan.has_field {
            samples += ms.field.emit(&mut text, i2, "float[] primvars:field", &["interpolation = \"vertex\""]);
        }
        if let Some(uv) = &ms.uv {
            let _ =
                writeln!(text, "{i2}texCoord2f[] primvars:st = {uv} (\n{i2}    interpolation = \"faceVarying\"\n{i2})");
        }
        let _ = writeln!(text, "{i2}uniform token subdivisionScheme = \"none\"\n{i2}uniform bool doubleSided = true");
        let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
        let _ = writeln!(text, "{i1}}}");
    }
    for ss in spheres {
        let Some(mat) = &ss.mat else { continue };
        let col = c3(lin3(ss.col));
        if ss.as_prims {
            for i in 0..ss.count {
                let _ = writeln!(
                    text,
                    "{i1}def Sphere \"{}_{}\" (\n{i2}prepend apiSchemas = [\"MaterialBindingAPI\"]\n{i1})\n{i1}{{",
                    ss.name, i
                );
                prims += 1;
                samples += ss.radii[i].emit(&mut text, i2, "double radius", &[]);
                samples += ss.positions[i].emit(&mut text, i2, "double3 xformOp:translate", &[]);
                let _ = writeln!(text, "{i2}uniform token[] xformOpOrder = [\"xformOp:translate\"]");
                let _ = writeln!(text, "{i2}color3f[] primvars:displayColor = [{col}]");
                let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
                let _ = writeln!(text, "{i1}}}");
            }
        } else {
            let _ = writeln!(
                text,
                "{i1}def Points \"{}\" (\n{i2}prepend apiSchemas = [\"MaterialBindingAPI\"]\n{i1})\n{i1}{{",
                ss.name
            );
            prims += 1;
            samples += ss.points.emit(&mut text, i2, "point3f[] points", &[]);
            samples += ss.extent.emit(&mut text, i2, "float3[] extent", &[]);
            samples += ss.widths.emit(&mut text, i2, "float[] widths", &[]);
            let _ = writeln!(
                text,
                "{i2}color3f[] primvars:displayColor = [{col}] (\n{i2}    interpolation = \"constant\"\n{i2})"
            );
            let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
            let _ = writeln!(text, "{i1}}}");
        }
    }
    for ps in particles {
        let Some(mat) = &ps.mat else { continue };
        let col = c3(lin3(ps.col));
        let _ = writeln!(
            text,
            "{i1}def Points \"{}\" (\n{i2}prepend apiSchemas = [\"MaterialBindingAPI\"]\n{i1})\n{i1}{{",
            ps.name
        );
        prims += 1;
        samples += ps.points.emit(&mut text, i2, "point3f[] points", &[]);
        samples += ps.extent.emit(&mut text, i2, "float3[] extent", &[]);
        let mut w = String::new();
        push_f32(&mut w, 2.0 * ps.radius);
        let _ = writeln!(text, "{i2}float[] widths = [{w}] (\n{i2}    interpolation = \"constant\"\n{i2})");
        let _ = writeln!(
            text,
            "{i2}color3f[] primvars:displayColor = [{col}] (\n{i2}    interpolation = \"constant\"\n{i2})"
        );
        let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
        let _ = writeln!(text, "{i1}}}");
    }
    for sg in segs {
        let _ = writeln!(text, "{i1}def BasisCurves \"{}\"\n{i1}{{", sg.name);
        prims += 1;
        let _ = writeln!(text, "{i2}uniform token type = \"linear\"\n{i2}uniform token wrap = \"nonperiodic\"");
        samples += sg.counts.emit(&mut text, i2, "int[] curveVertexCounts", &[]);
        samples += sg.points.emit(&mut text, i2, "point3f[] points", &[]);
        let mut w = String::new();
        push_f32(&mut w, sg.width.unwrap_or(0.002));
        let _ = writeln!(text, "{i2}float[] widths = [{w}] (\n{i2}    interpolation = \"constant\"\n{i2})");
        let _ = writeln!(
            text,
            "{i2}color3f[] primvars:displayColor = [{}] (\n{i2}    interpolation = \"constant\"\n{i2})",
            c3(lin3(sg.col))
        );
        let _ = writeln!(text, "{i1}}}");
    }
    let _ = text.write_str("    }\n\n");

    // camera
    {
        let mut ser = Series::new();
        for c in &cams {
            ser.push(matrix_text(&c.m));
        }
        let _ = writeln!(text, "    def Camera \"Camera\"\n    {{");
        prims += 1;
        let c0 = &cam0;
        if c0.ortho {
            // an orthographic window: the apertures are the width and height of the view in tenths of a scene unit (meters)
            let scale = c0.ortho_scale.max(1e-9);
            let mut a = String::new();
            push_f64(&mut a, c0.w / scale * 10.0);
            let mut b = String::new();
            push_f64(&mut b, c0.h / scale * 10.0);
            let _ = writeln!(
                text,
                "{i1}token projection = \"orthographic\"\n{i1}float horizontalAperture = {a}\n{i1}float verticalAperture = {b}"
            );
        } else {
            // the sensor ratio gives the field of view: aperture / focal length = view size / focal length in pixels
            let focal = 50.0;
            let mut a = String::new();
            push_f64(&mut a, focal * c0.w / c0.focal.max(1e-9));
            let mut b = String::new();
            push_f64(&mut b, focal * c0.h / c0.focal.max(1e-9));
            let _ = writeln!(
                text,
                "{i1}token projection = \"perspective\"\n{i1}float focalLength = {focal}\n{i1}float horizontalAperture = {a}\n{i1}float verticalAperture = {b}"
            );
        }
        let mut fz = String::new();
        push_f64(&mut fz, far);
        let _ = writeln!(text, "{i1}float2 clippingRange = (0.01, {fz})");
        samples += ser.emit(&mut text, i1, "matrix4d xformOp:transform", &[]);
        let _ = writeln!(text, "{i1}uniform token[] xformOpOrder = [\"xformOp:transform\"]\n    }}");
    }

    // lights
    if opts.lights {
        let l = cam0.light;
        let z = [l[0], l[1], l[2]];
        let hint = if z[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let x = {
            let c = [hint[1] * z[2] - hint[2] * z[1], hint[2] * z[0] - hint[0] * z[2], hint[0] * z[1] - hint[1] * z[0]];
            let n = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
            [c[0] / n, c[1] / n, c[2] / n]
        };
        let y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
        let m = [[x[0], x[1], x[2], 0.0], [y[0], y[1], y[2], 0.0], [z[0], z[1], z[2], 0.0], [0.0, 0.0, 0.0, 1.0]];
        let _ = writeln!(text, "\n    def Xform \"Lights\"\n    {{");
        prims += 1;
        let _ = writeln!(
            text,
            "{i1}def DomeLight \"Dome\"\n{i1}{{\n{i2}float inputs:intensity = 0.6\n{i2}color3f inputs:color = (1, 1, 1)\n{i1}}}"
        );
        let _ = writeln!(
            text,
            "{i1}def DistantLight \"Sun\"\n{i1}{{\n{i2}float inputs:intensity = 3\n{i2}float inputs:angle = 0.53\n{i2}color3f inputs:color = (1, 0.98, 0.95)\n{i2}matrix4d xformOp:transform = {}\n{i2}uniform token[] xformOpOrder = [\"xformOp:transform\"]\n{i1}}}",
            matrix_text(&m)
        );
        prims += 2;
        let _ = text.write_str("    }\n");
    }
    if let Some(ref proj) = opts.physics_project {
        let _ = text.write_char('\n');
        append_usd_physics_prims(proj, &mut text, &mut prims, &mut report.warnings)?;
    }
    let _ = text.write_str("}\n");

    let written_bytes = text.bytes_written();
    if (written_bytes as f64) > WARN_BYTES {
        report.warnings.push(format!("the .usda is {:.1} GB", written_bytes as f64 / 1e9));
    }
    text.finish()?;
    tex.keep = true;
    report.files.push(out.to_path_buf());
    report.files.extend(std::mem::take(&mut tex.files));
    for w in std::mem::take(&mut tex.warnings) {
        if !report.warnings.contains(&w) {
            report.warnings.push(w);
        }
    }
    report.prims = prims;
    report.time_samples = samples;
    progress(total, total);
    Ok(report)
}

fn face_normal_raw(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]
}

/// Far clipping distance: three times the distance from the eye to the farthest point of the first frame (at least 100 m).
fn cam_far(cam: &CamD, meshes: &[MeshState]) -> f64 {
    let mut far = 0.0f64;
    for ms in meshes {
        // the first sample of the points: the bounding box corners of its extent are enough
        let ext = ms.extent.frames.first().unwrap_or(&ms.extent.first);
        let nums: Vec<f64> = ext
            .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E'))
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        if nums.len() == 6 {
            for corner in 0..8 {
                let p = [
                    nums[if corner & 1 == 0 { 0 } else { 3 }],
                    nums[if corner & 2 == 0 { 1 } else { 4 }],
                    nums[if corner & 4 == 0 { 2 } else { 5 }],
                ];
                let d =
                    ((p[0] - cam.eye[0]).powi(2) + (p[1] - cam.eye[1]).powi(2) + (p[2] - cam.eye[2]).powi(2)).sqrt();
                far = far.max(d);
            }
        }
    }
    far * 3.0
}

// --------------------------------------------------------------------------- structural check

/// What [`check_usda`] found.
#[derive(Clone, Debug, Default)]
pub struct UsdCheck {
    pub prims: usize,
    pub meshes: usize,
    pub materials: usize,
    pub errors: Vec<String>,
}

fn valid_ident(s: &str) -> bool {
    let mut ch = s.chars();
    matches!(ch.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && ch.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The numbers of the text inside the first `[ ... ]` of `s` (no nesting needed: tuples are flattened).
fn nums_in(s: &str) -> Vec<f64> {
    s.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
        .filter_map(|t| t.parse::<f64>().ok())
        .collect()
}

/// Array values of an attribute as the writer lays them out: either `decl = [..]` on one line or `decl.timeSamples = {` and one
/// `k: [..],` line per sample. Returns (default value, samples).
#[derive(Default, Debug)]
struct AttrVals {
    default: Option<String>,
    samples: Vec<(i64, String)>,
}

impl AttrVals {
    fn value(&self, k: usize) -> Option<&String> {
        if self.samples.is_empty() { self.default.as_ref() } else { self.samples.get(k).map(|s| &s.1) }
    }
}

/// Minimal structural check of a `.usda` text written by this module: balanced braces, brackets and parentheses outside
/// strings and comments; every `def` with a type and a valid name, unique among its siblings; for every mesh `faceVertexCounts`
/// sum equal to the number of `faceVertexIndices`, `points` (and `normals`) count equal to the highest index + 1 (per time
/// sample), time-sampled attributes with `frames` samples; every `material:binding` target defined.
pub fn check_usda(text: &str, frames: usize) -> UsdCheck {
    let mut res = UsdCheck::default();
    // ---- balance, outside strings, asset paths and comments
    let mut stack: Vec<char> = Vec::new();
    {
        let b: Vec<char> = text.chars().collect();
        let (mut i, mut line) = (0usize, 1usize);
        let mut errs = 0;
        while i < b.len() {
            let c = b[i];
            match c {
                '\n' => line += 1,
                '#' => {
                    while i < b.len() && b[i] != '\n' {
                        i += 1;
                    }
                    continue;
                }
                '"' => {
                    i += 1;
                    while i < b.len() && b[i] != '"' {
                        if b[i] == '\\' {
                            i += 1;
                        }
                        if i < b.len() && b[i] == '\n' {
                            line += 1;
                        }
                        i += 1;
                    }
                }
                '@' => {
                    i += 1;
                    while i < b.len() && b[i] != '@' {
                        i += 1;
                    }
                }
                '{' | '[' | '(' => stack.push(c),
                '}' | ']' | ')' => {
                    let want = match c {
                        '}' => '{',
                        ']' => '[',
                        _ => '(',
                    };
                    if stack.pop() != Some(want) && errs < 5 {
                        res.errors.push(format!("line {line}: unbalanced '{c}'"));
                        errs += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if !stack.is_empty() {
            res.errors.push(format!("{} unclosed bracket(s) at the end of the file", stack.len()));
        }
    }
    if !text.starts_with("#usda 1.0") {
        res.errors.push("the file does not start with '#usda 1.0'".to_string());
    }
    // ---- prims
    struct Open {
        path: String,
        ty: String,
        attrs: BTreeMap<String, AttrVals>,
    }
    let mut open: Vec<Open> = Vec::new();
    let mut pending: Option<(String, String)> = None;
    let mut defined: HashSet<String> = HashSet::new();
    let mut materials: HashSet<String> = HashSet::new();
    let mut bindings: Vec<(String, String)> = Vec::new();
    let mut collecting: Option<String> = None;
    // depth of dictionaries (`customData = {`) inside the metadata or the body of the current prim
    let mut dict_depth = 0i32;
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.trim();
        let ln = ln + 1;
        if let Some(attr) = &collecting {
            if line == "}" {
                collecting = None;
                continue;
            }
            // `k: [ ... ],`
            if let Some((k, v)) = line.split_once(':')
                && let Ok(kk) = k.trim().parse::<i64>()
                && let Some(o) = open.last_mut()
            {
                o.attrs.entry(attr.clone()).or_default().samples.push((kk, v.trim().trim_end_matches(',').to_string()));
            }
            continue;
        }
        let is_prim_line = ["def ", "over ", "class "].iter().any(|k| line.starts_with(k));
        if is_prim_line && !line.contains(" = ") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            match (line.find('"'), line.rfind('"')) {
                (Some(a), Some(b)) if b > a => {
                    let name = &line[a + 1..b];
                    let ty = if toks.len() >= 3 && !toks[1].starts_with('"') { toks[1] } else { "" };
                    if ty.is_empty() {
                        res.errors.push(format!("line {ln}: prim \"{name}\" has no type"));
                    }
                    if !valid_ident(name) {
                        res.errors.push(format!("line {ln}: '{name}' is not a valid prim name"));
                    }
                    pending = Some((ty.to_string(), name.to_string()));
                }
                _ => res.errors.push(format!("line {ln}: prim line without a quoted name: {line}")),
            }
            continue;
        }
        if line == "{" && pending.is_some() {
            let (ty, name) = pending.take().unwrap_or_default();
            let parent = open.last().map(|o| o.path.clone()).unwrap_or_default();
            let path = format!("{parent}/{name}");
            if !defined.insert(path.clone()) {
                res.errors.push(format!("line {ln}: duplicate prim {path}"));
            }
            res.prims += 1;
            if ty == "Material" {
                materials.insert(path.clone());
                res.materials += 1;
            }
            if ty == "Mesh" {
                res.meshes += 1;
            }
            open.push(Open { path, ty, attrs: BTreeMap::new() });
            dict_depth = 0;
            continue;
        }
        if let Some(ix) = line.find(".timeSamples = {") {
            let decl = &line[..ix];
            collecting = Some(decl.rsplit(' ').next().unwrap_or(decl).to_string());
            continue;
        }
        if line.ends_with('{') && line != "{" {
            dict_depth += 1;
            continue;
        }
        if line == "}" {
            if dict_depth > 0 {
                dict_depth -= 1;
            } else if let Some(o) = open.pop() {
                if o.ty == "Mesh" {
                    check_mesh(&o.path, &o.attrs, frames, &mut res.errors);
                } else if o.ty == "Points" {
                    check_points(&o.path, &o.attrs, frames, &mut res.errors);
                }
            }
            continue;
        }
        let Some(o) = open.last_mut() else { continue };
        if let Some(rest) = line.strip_prefix("rel material:binding = <")
            && let Some(target) = rest.strip_suffix('>')
        {
            bindings.push((o.path.clone(), target.to_string()));
            continue;
        }
        if let Some((decl, val)) = line.split_once(" = ")
            && let Some(name) = decl.rsplit(' ').next()
        {
            let v = val.trim();
            // the metadata of the attribute may open on the same line: `[...] (`
            let v = v.strip_suffix(" (").unwrap_or(v);
            o.attrs.entry(name.to_string()).or_default().default = Some(v.to_string());
        }
    }
    for (from, target) in bindings {
        if !materials.contains(&target) {
            res.errors.push(format!("{from}: material:binding target {target} is not a defined Material"));
        }
    }
    res
}

fn check_mesh(path: &str, a: &BTreeMap<String, AttrVals>, frames: usize, errors: &mut Vec<String>) {
    let get = |n: &str| a.get(n);
    let (Some(counts), Some(indices), Some(points)) =
        (get("faceVertexCounts"), get("faceVertexIndices"), get("points"))
    else {
        errors.push(format!("{path}: a Mesh needs faceVertexCounts, faceVertexIndices and points"));
        return;
    };
    for (n, at) in [("points", points), ("faceVertexCounts", counts), ("faceVertexIndices", indices)] {
        if !at.samples.is_empty() && frames > 1 && at.samples.len() != frames {
            errors.push(format!("{path}: {n} has {} time samples, the export has {frames} frames", at.samples.len()));
        }
    }
    let n_frames = [points, counts, indices].iter().map(|x| x.samples.len()).max().unwrap_or(0).max(1);
    for k in 0..n_frames {
        let (Some(c), Some(i), Some(p)) = (counts.value(k), indices.value(k), points.value(k)) else {
            errors.push(format!("{path}: sample {k} is missing"));
            continue;
        };
        let inn = nums_in(i);
        let sum: f64 = nums_in(c).iter().sum();
        if (sum - inn.len() as f64).abs() > 0.5 {
            errors.push(format!("{path}: sample {k}: faceVertexCounts sum {sum} != {} faceVertexIndices", inn.len()));
        }
        let np = p.matches('(').count();
        let reach = inn.iter().cloned().fold(-1.0f64, f64::max) + 1.0;
        if reach as usize != np {
            errors.push(format!("{path}: sample {k}: the indices reach {reach} vertices, there are {np} points"));
        }
        if let Some(nrm) = get("normals").and_then(|n| n.value(k))
            && nrm.matches('(').count() != np
        {
            errors.push(format!("{path}: sample {k}: {} normals for {np} points", nrm.matches('(').count()));
        }
    }
}

fn check_points(path: &str, a: &BTreeMap<String, AttrVals>, frames: usize, errors: &mut Vec<String>) {
    let Some(points) = a.get("points") else {
        errors.push(format!("{path}: a Points prim needs a points attribute"));
        return;
    };
    for (n, at) in [("points", Some(points)), ("widths", a.get("widths")), ("extent", a.get("extent"))] {
        if let Some(at) = at
            && !at.samples.is_empty()
            && frames > 1
            && at.samples.len() != frames
        {
            errors.push(format!("{path}: {n} has {} time samples, the export has {frames} frames", at.samples.len()));
        }
    }
    let n_frames = [Some(points), a.get("widths"), a.get("extent")]
        .into_iter()
        .flatten()
        .map(|x| x.samples.len())
        .max()
        .unwrap_or(0)
        .max(1);
    for k in 0..n_frames {
        let Some(p) = points.value(k) else {
            errors.push(format!("{path}: sample {k}: missing points value"));
            continue;
        };
        let np = p.matches('(').count();
        if let Some(w) = a.get("widths").and_then(|w| w.value(k)) {
            let nw = nums_in(w).len();
            if nw != np && nw != 1 {
                errors.push(format!("{path}: sample {k}: {nw} widths for {np} points"));
            }
        }
        if let Some(ext) = a.get("extent").and_then(|e| e.value(k))
            && ext.matches('(').count() != 2
        {
            errors.push(format!("{path}: sample {k}: extent must have 2 bounds, found {}", ext.matches('(').count()));
        }
    }
}

// --------------------------------------------------------------------------- self-check

/// Writes a small synthetic animated scene (a box and a sphere moving, a deforming FE patch, a textured material) into `out_dir`,
/// reads the file back with [`check_usda`] and, when `usdcat` is on the path, with the USD reader. The JSON holds `ok`, the file,
/// the counts and the errors.
pub fn check(out_dir: &Path) -> serde_json::Value {
    use crate::assemble::{NodeSrc, TriSurf};
    use crate::run::Snapshot;
    use std::sync::Arc;
    let fail = |e: String| serde_json::json!({ "ok": false, "errors": [e] });
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        return fail(format!("cannot create {}: {e}", out_dir.display()));
    }
    // a texture to map onto the box
    let tex = out_dir.join("check_checker.png");
    {
        use image::{ExtendedColorType, ImageEncoder};
        let mut px = Vec::new();
        for y in 0..8u8 {
            for x in 0..8u8 {
                let v = if (x / 2 + y / 2) % 2 == 0 { 230 } else { 40 };
                px.extend_from_slice(&[v, v, 255 - v, 255]);
            }
        }
        let mut png = Vec::new();
        if let Err(e) = image::codecs::png::PngEncoder::new(&mut png).write_image(&px, 8, 8, ExtendedColorType::Rgba8) {
            return fail(format!("cannot encode the test texture: {e}"));
        }
        if let Err(e) = std::fs::write(&tex, &png) {
            return fail(format!("cannot write the test texture: {e}"));
        }
    }
    let visuals = vec![
        Visual::Body {
            id: 0,
            comp: 1,
            shape: 0,
            dims: [0.2, 0.1, 0.05],
            offset: [0.0; 3],
            color: [200, 120, 60],
            name: "box".into(),
            surf: None,
        },
        Visual::Body {
            id: 1,
            comp: 2,
            shape: 1,
            dims: [0.05, 0.0, 0.0],
            offset: [0.0; 3],
            color: [60, 120, 200],
            name: "ball".into(),
            surf: None,
        },
        Visual::Body {
            id: 2,
            comp: 4,
            shape: 4,
            dims: [0.1; 3],
            offset: [0.0; 3],
            color: [120, 200, 120],
            name: "wedge".into(),
            surf: Some(Arc::new(TriSurf {
                verts: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
                tris: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
            })),
        },
        Visual::Mesh {
            comp: 3,
            src: NodeSrc::Global,
            nodes: Arc::new(vec![0, 1, 2, 3]),
            tris: Arc::new(vec![[0, 1, 2], [0, 2, 3]]),
            tri_elem: Arc::new(vec![0, 1]),
            lines: Arc::new(vec![]),
            color: [180, 180, 190],
            name: "patch".into(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        },
    ];
    let frames: Vec<Snapshot> = (0..3)
        .map(|k| {
            let t = 0.1 * k as f64;
            let s = 0.05 * k as f32;
            Snapshot {
                t,
                bodies: vec![
                    [0.3 * t, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.4, 0.05 + 0.2 * t, 1.0, 0.0, 0.0, 0.0],
                    [-0.3, 0.0, 0.0, (0.2 * k as f64).cos(), 0.0, 0.0, (0.2 * k as f64).sin()],
                ],
                nodes: vec![[0.5, -0.2, 0.0], [0.8, -0.2, 0.0], [0.8, 0.1, s], [0.5, 0.1, s]],
                ..Default::default()
            }
        })
        .collect();
    let src = StillSource {
        name: "usd-check".into(),
        visuals,
        frames,
        field_name: String::new(),
        has_results: true,
        mag_3d: None,
        cfd: None,
        warnings: vec![],
        appearances: Default::default(),
        base_dir: None,
        extra_surfaces: None,
    };
    let mut appearances = HashMap::new();
    appearances.insert(
        1,
        MaterialAppearance {
            color: [255, 255, 255, 255],
            metallic: 0.1,
            roughness: 0.4,
            maps: crate::materials::TextureMaps { base_color: Some("check_checker.png".into()), ..Default::default() },
            ..Default::default()
        },
    );
    appearances.insert(
        2,
        MaterialAppearance {
            color: [180, 220, 240, 255],
            metallic: 0.0,
            roughness: 0.02,
            transmission: 1.0,
            ior: 1.5,
            opacity: 0.45,
            emissive: [10, 20, 30],
            emissive_strength: 2.0,
            ..Default::default()
        },
    );
    let opts = UsdOptions { appearances, texture_dir: Some(out_dir.to_path_buf()), ..Default::default() };
    let out = out_dir.join("check.usda");
    let req = StillRequest { width: 640, height: 360, ..Default::default() };
    let report = match export_usda_with(&src, &FrameSel::All, &req, &out, &opts, &mut |_, _| true) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    let text = match std::fs::read_to_string(&out) {
        Ok(t) => t,
        Err(e) => return fail(format!("cannot read back {}: {e}", out.display())),
    };
    let mut chk = check_usda(&text, 3);
    if report.prims != chk.prims {
        chk.errors.push(format!("the export counted {} prims, the checker found {}", report.prims, chk.prims));
    }
    // the box moves: its points must be time sampled with one sample per frame
    let sampled = text.matches(".timeSamples = {").count();
    if sampled == 0 {
        chk.errors.push("no time samples were written for a moving scene".to_string());
    }
    if report.time_samples < 3 {
        chk.errors.push(format!("only {} time samples written", report.time_samples));
    }
    // the USD reader, when this machine has one
    let usd_tool = std::process::Command::new("usdcat").arg(&out).output().ok().map(|o| {
        let err = String::from_utf8_lossy(&o.stderr);
        let ok = o.status.success() && !err.contains("Failed to open");
        serde_json::json!({ "tool": "usdcat", "ok": ok, "message": err.lines().take(3).collect::<Vec<_>>().join(" | ") })
    });
    if let Some(t) = &usd_tool
        && t["ok"] == false
    {
        chk.errors.push(format!("usdcat could not read the file: {}", t["message"]));
    }
    // the OpenUSD usdchecker validator, when this machine has one (its registration warnings on stderr are ignored)
    let usd_checker = std::process::Command::new("usdchecker").arg(&out).output().ok().map(|o| {
        let so = String::from_utf8_lossy(&o.stdout);
        let ok = so.contains("Success!") && !so.contains("Failed!");
        serde_json::json!({ "tool": "usdchecker", "ok": ok, "message": so.lines().filter(|l| !l.trim().is_empty()).take(6).collect::<Vec<_>>().join(" | ") })
    });
    if let Some(t) = &usd_checker
        && t["ok"] == false
    {
        chk.errors.push(format!("usdchecker: {}", t["message"]));
    }
    serde_json::json!({
        "ok": chk.errors.is_empty(),
        "file": out.display().to_string(),
        "bytes": text.len(),
        "frames": 3,
        "prims": report.prims,
        "prims_checked": chk.prims,
        "meshes": chk.meshes,
        "materials": chk.materials,
        "time_samples": report.time_samples,
        "files": report.files.iter().map(|f| f.display().to_string()).collect::<Vec<_>>(),
        "warnings": report.warnings,
        "errors": chk.errors,
        "usd_reader": usd_tool,
        "usd_checker": usd_checker,
    })
}

// --------------------------------------------------------------------------- UsdPhysics export

/// Pure-Rust OpenUSD `UsdPhysics` exporter for an OMP [`crate::model::Project`].
///
/// Emits valid ASCII `.usda` conforming to the open OpenUSD `UsdPhysics` specification with zero
/// C++ OpenUSD SDK dependency:
/// * `PhysicsScene` (`physics:gravityDirection`, `physics:gravityMagnitude`)
/// * Rigid bodies (`body`, `floor`, `ground`) as `Xform` prims with `PhysicsRigidBodyAPI`,
///   `PhysicsMassAPI`, and child collider prims (`Cube`, `Sphere`, `Cylinder`, `Mesh`) carrying
///   `PhysicsCollisionAPI` and `PhysicsMaterialAPI`
/// * Joints (`revolute`, `prismatic`, `spherical`, `fixed_joint`, `distance`) and driven joints
///   (`motor_rot`, `motor_lin`) as `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint`,
///   `PhysicsSphericalJoint`, `PhysicsFixedJoint`, `PhysicsDistanceJoint` with optional
///   `PhysicsDriveAPI:angular` / `PhysicsDriveAPI:linear`.
pub fn write_usd_physics_usda(project: &crate::model::Project) -> Result<String, String> {
    let mut text = String::with_capacity(8192);
    let _report = write_usd_physics_to(&mut text, project)?;
    Ok(text)
}

/// Exports an OMP [`crate::model::Project`] directly to an ASCII `.usda` file carrying the
/// OpenUSD `UsdPhysics` scene description (streamed through a buffered sibling temp file, then atomically renamed).
pub fn export_usd_physics_project(project: &crate::model::Project, out: &Path) -> Result<UsdReport, String> {
    if out.as_os_str().is_empty() {
        return Err("no output file".to_string());
    }
    let out_dir: PathBuf = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .map(|d| d.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let mut w = AtomicTextWriter::create(out)?;
    let mut report = write_usd_physics_to(&mut w, project)?;
    w.finish()?;
    report.files.push(out.to_path_buf());
    Ok(report)
}

fn write_usd_physics_to<W: std::fmt::Write>(text: &mut W, project: &crate::model::Project) -> Result<UsdReport, String> {
    let mut report = UsdReport::default();
    let _ = text.write_str("#usda 1.0\n(\n");
    let _ = text.write_str("    defaultPrim = \"World\"\n    metersPerUnit = 1\n    kilogramsPerUnit = 1\n    upAxis = \"Z\"\n");
    let _ = writeln!(text, "    doc = {}", usd_str(&format!("OpenMultiPhysics UsdPhysics scene '{}'", project.name)));
    let _ = text.write_str("    customLayerData = {\n");
    let _ = writeln!(text, "        string generator = {}", usd_str(&format!("OpenMultiPhysics {}", crate::VERSION)));
    let _ = writeln!(text, "        string source = {}", usd_str(&project.name));
    let _ = text.write_str("    }\n)\n\n");
    let _ = text.write_str("def Xform \"World\"\n{\n");
    report.prims += 1;
    append_usd_physics_prims(project, text, &mut report.prims, &mut report.warnings)?;
    let _ = text.write_str("}\n");
    Ok(report)
}

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn qnorm(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if !(n > 1e-15 && n.is_finite()) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let s = if q[0] < 0.0 { -1.0 / n } else { 1.0 / n };
    [q[0] * s, q[1] * s, q[2] * s, q[3] * s]
}

fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn v3_unit(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(a);
    if n > 1e-12 && n.is_finite() { [a[0] / n, a[1] / n, a[2] / n] } else { fallback }
}

fn q4_text(q: [f64; 4]) -> String {
    let q = qnorm(q);
    let mut o = String::from("(");
    for (k, c) in q.iter().enumerate() {
        if k > 0 {
            o.push_str(", ");
        }
        push_f64(&mut o, *c);
    }
    o.push(')');
    o
}

/// Converts a proper 3x3 rotation matrix `r[row][col]` (`det(r) = +1`) into a unit quaternion `[w, x, y, z]`.
fn mat3_to_quat(r: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).sqrt();
        [0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    } else if r[0][0] >= r[1][1] && r[0][0] >= r[2][2] {
        let s = 2.0 * (1.0 + r[0][0] - r[1][1] - r[2][2]).max(1e-30).sqrt();
        [(r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    } else if r[1][1] >= r[2][2] {
        let s = 2.0 * (1.0 + r[1][1] - r[0][0] - r[2][2]).max(1e-30).sqrt();
        [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s]
    } else {
        let s = 2.0 * (1.0 + r[2][2] - r[0][0] - r[1][1]).max(1e-30).sqrt();
        [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s]
    };
    qnorm(q)
}

/// Constructs a unit quaternion whose local +Z axis equals the unit vector `u`.
fn quat_from_z_axis(u: [f64; 3]) -> [f64; 4] {
    let z = v3_unit(u, [0.0, 0.0, 1.0]);
    let hint = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let y = v3_unit(v3_cross(z, hint), [0.0, 1.0, 0.0]);
    let x = v3_unit(v3_cross(y, z), [1.0, 0.0, 0.0]);
    let r = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
    mat3_to_quat(r)
}

/// Symmetric 3x3 Jacobi eigendecomposition of inertia tensor `J = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]`
/// into `(diagonalInertia, principalAxes)` such that `J = R(q) * diag(I_p) * R(q)^T`.
fn diagonalize_inertia(diag: [f64; 3], off: [f64; 3]) -> ([f64; 3], [f64; 4]) {
    if off[0].abs().max(off[1].abs()).max(off[2].abs()) < 1e-15 {
        return (diag, [1.0, 0.0, 0.0, 0.0]);
    }
    let mut a = [[diag[0], off[0], off[1]], [off[0], diag[1], off[2]], [off[1], off[2], diag[2]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (p, q) =
            pairs.into_iter().max_by(|&(i, j), &(k, l)| a[i][j].abs().total_cmp(&a[k][l].abs())).unwrap_or((0, 1));
        let apq = a[p][q];
        if apq.abs() < 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
        let t =
            if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    // Enforce det(V) = +1 so V is a proper rotation matrix
    let det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
        + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    if det < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }
    ([a[0][0].max(1e-12), a[1][1].max(1e-12), a[2][2].max(1e-12)], mat3_to_quat(v))
}

fn eval_param_num(proj: &crate::model::Project, comp: &crate::model::Component, key: &str) -> f64 {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Num(v)) => v,
        Some(crate::model::Value::Int(i)) => i as f64,
        Some(crate::model::Value::Param(s)) => {
            proj.eval_attr_with_assets(&s, 0, &crate::model::attr_unit(&comp.kind, key)).unwrap_or(0.0)
        }
        _ => 0.0,
    }
}

fn eval_param_vec3(proj: &crate::model::Project, comp: &crate::model::Component, key: &str) -> [f64; 3] {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Vec3(v)) => v,
        Some(crate::model::Value::Param(s)) => {
            let unit = crate::model::attr_unit(&comp.kind, key);
            let parts: Vec<&str> = s.split(';').collect();
            if parts.len() == 3 {
                [
                    proj.eval_attr_with_assets(parts[0], 0, &unit).unwrap_or(0.0),
                    proj.eval_attr_with_assets(parts[1], 0, &unit).unwrap_or(0.0),
                    proj.eval_attr_with_assets(parts[2], 0, &unit).unwrap_or(0.0),
                ]
            } else {
                [0.0; 3]
            }
        }
        _ => [0.0; 3],
    }
}

fn eval_param_bool(comp: &crate::model::Component, key: &str) -> bool {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    matches!(val, Some(crate::model::Value::Bool(true)))
}

fn eval_param_choice(comp: &crate::model::Component, key: &str) -> String {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s,
        _ => String::new(),
    }
}

fn eval_param_fn(proj: &crate::model::Project, comp: &crate::model::Component, key: &str) -> crate::model::FnSpec {
    let val = comp
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&comp.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()));
    match val {
        Some(crate::model::Value::Func(f)) => proj.resolve_fn_fields(comp, key, &f, 0).unwrap_or(f),
        _ => crate::model::FnSpec::Const { v: 0.0 },
    }
}

#[derive(Clone, Debug)]
enum ColliderShape {
    Cube { center: [f64; 3], size: [f64; 3], rot: [f64; 4] },
    Sphere { center: [f64; 3], radius: f64 },
    Cylinder { center: [f64; 3], radius: f64, height: f64, axis: &'static str, rot: [f64; 4] },
    Ellipsoid { center: [f64; 3], semi: [f64; 3], rot: [f64; 4] },
    Mesh { verts: Vec<[f32; 3]>, tris: Vec<[u32; 3]> },
}

impl ColliderShape {
    /// Analytical `(volume [m³], unit-density diagonal inertia [m⁵], centroid [m], principal axes quat)` for primitives.
    fn unit_mass_props(&self) -> Option<(f64, [f64; 3], [f64; 3], [f64; 4])> {
        use std::f64::consts::PI;
        match self {
            ColliderShape::Cube { center, size, rot } => {
                let vol = size[0].abs() * size[1].abs() * size[2].abs();
                if vol <= 0.0 {
                    return None;
                }
                let i = [
                    vol * (size[1] * size[1] + size[2] * size[2]) / 12.0,
                    vol * (size[0] * size[0] + size[2] * size[2]) / 12.0,
                    vol * (size[0] * size[0] + size[1] * size[1]) / 12.0,
                ];
                Some((vol, i, *center, *rot))
            }
            ColliderShape::Sphere { center, radius } => {
                let r = radius.abs();
                let vol = (4.0 / 3.0) * PI * r * r * r;
                if vol <= 0.0 {
                    return None;
                }
                let i0 = 0.4 * vol * r * r;
                Some((vol, [i0, i0, i0], *center, [1.0, 0.0, 0.0, 0.0]))
            }
            ColliderShape::Cylinder { center, radius, height, axis, rot } => {
                let r = radius.abs();
                let h = height.abs();
                let vol = PI * r * r * h;
                if vol <= 0.0 {
                    return None;
                }
                let iax = 0.5 * vol * r * r;
                let iperp = vol * (3.0 * r * r + h * h) / 12.0;
                let i = match *axis {
                    "X" => [iax, iperp, iperp],
                    "Y" => [iperp, iax, iperp],
                    _ => [iperp, iperp, iax],
                };
                Some((vol, i, *center, *rot))
            }
            ColliderShape::Ellipsoid { center, semi, rot } => {
                let (a, b, c) = (semi[0].abs(), semi[1].abs(), semi[2].abs());
                let vol = (4.0 / 3.0) * PI * a * b * c;
                if vol <= 0.0 {
                    return None;
                }
                let i = [0.2 * vol * (b * b + c * c), 0.2 * vol * (a * a + c * c), 0.2 * vol * (a * a + b * b)];
                Some((vol, i, *center, *rot))
            }
            ColliderShape::Mesh { .. } => None,
        }
    }
}

struct PhysicsBodyExport {
    prim_path: String,
    pos: [f64; 3],
    quat: [f64; 4],
    lo: [f64; 3],
    hi: [f64; 3],
}

fn world_aabb(
    pos: [f64; 3],
    quat: [f64; 4],
    local_center: [f64; 3],
    local_rot: [f64; 4],
    half: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let c_w = v3_add(pos, crate::assemble::qrot(quat, local_center));
    let q_tot = qnorm(crate::assemble::qmul(quat, local_rot));
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                let p = v3_add(c_w, crate::assemble::qrot(q_tot, [sx * half[0], sy * half[1], sz * half[2]]));
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
    }
    (lo, hi)
}

fn collider_world_aabb(pos: [f64; 3], quat: [f64; 4], shape: Option<&ColliderShape>) -> ([f64; 3], [f64; 3]) {
    let Some(shape) = shape else {
        return (pos, pos);
    };
    match shape {
        ColliderShape::Cube { center, size, rot } => world_aabb(pos, quat, *center, *rot, v3_scale(*size, 0.5)),
        ColliderShape::Sphere { center, radius } => {
            let c_w = v3_add(pos, crate::assemble::qrot(quat, *center));
            let r = radius.abs();
            (v3_sub(c_w, [r; 3]), v3_add(c_w, [r; 3]))
        }
        ColliderShape::Cylinder { center, radius, height, axis, rot } => {
            let half = match *axis {
                "X" => [0.5 * height.abs(), radius.abs(), radius.abs()],
                "Y" => [radius.abs(), 0.5 * height.abs(), radius.abs()],
                _ => [radius.abs(), radius.abs(), 0.5 * height.abs()],
            };
            world_aabb(pos, quat, *center, *rot, half)
        }
        ColliderShape::Ellipsoid { center, semi, rot } => {
            world_aabb(pos, quat, *center, *rot, [semi[0].abs(), semi[1].abs(), semi[2].abs()])
        }
        ColliderShape::Mesh { verts, .. } => {
            if verts.is_empty() {
                return (pos, pos);
            }
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for v in verts {
                let p = v3_add(pos, crate::assemble::qrot(quat, [v[0] as f64, v[1] as f64, v[2] as f64]));
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            (lo, hi)
        }
    }
}

fn write_collider_prim<W: std::fmt::Write>(
    out: &mut W,
    ind: &str,
    shape: &ColliderShape,
    collide: bool,
    friction: f64,
    restitution: f64,
    prims: &mut usize,
) {
    let i2 = format!("{ind}    ");
    let ty = match shape {
        ColliderShape::Cube { .. } => "Cube",
        ColliderShape::Sphere { .. } | ColliderShape::Ellipsoid { .. } => "Sphere",
        ColliderShape::Cylinder { .. } => "Cylinder",
        ColliderShape::Mesh { .. } => "Mesh",
    };
    let _ = writeln!(out, "{ind}def {ty} \"Collider\" (");
    let _ = writeln!(out, "{i2}prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMaterialAPI\"]");
    let _ = writeln!(out, "{ind})\n{ind}{{");
    *prims += 1;

    let mut ops: Vec<&'static str> = Vec::new();
    match shape {
        ColliderShape::Cube { center, size, rot } => {
            let _ = writeln!(out, "{i2}double size = 1");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
            let q = qnorm(*rot);
            if (q[0] - 1.0).abs() > 1e-12 || v3_norm([q[1], q[2], q[3]]) > 1e-12 {
                let _ = writeln!(out, "{i2}quatf xformOp:orient = {}", q4_text(q));
                ops.push("xformOp:orient");
            }
            let _ = writeln!(out, "{i2}float3 xformOp:scale = {}", d3(*size));
            ops.push("xformOp:scale");
        }
        ColliderShape::Sphere { center, radius } => {
            let mut r = String::new();
            push_f64(&mut r, *radius);
            let _ = writeln!(out, "{i2}double radius = {r}");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
        }
        ColliderShape::Cylinder { center, radius, height, axis, rot } => {
            let mut r = String::new();
            push_f64(&mut r, *radius);
            let mut h = String::new();
            push_f64(&mut h, *height);
            let _ = writeln!(out, "{i2}double radius = {r}");
            let _ = writeln!(out, "{i2}double height = {h}");
            let _ = writeln!(out, "{i2}uniform token axis = \"{axis}\"");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
            let q = qnorm(*rot);
            if (q[0] - 1.0).abs() > 1e-12 || v3_norm([q[1], q[2], q[3]]) > 1e-12 {
                let _ = writeln!(out, "{i2}quatf xformOp:orient = {}", q4_text(q));
                ops.push("xformOp:orient");
            }
        }
        ColliderShape::Ellipsoid { center, semi, rot } => {
            let _ = writeln!(out, "{i2}double radius = 1");
            if v3_norm(*center) > 1e-12 {
                let _ = writeln!(out, "{i2}double3 xformOp:translate = {}", d3(*center));
                ops.push("xformOp:translate");
            }
            let q = qnorm(*rot);
            if (q[0] - 1.0).abs() > 1e-12 || v3_norm([q[1], q[2], q[3]]) > 1e-12 {
                let _ = writeln!(out, "{i2}quatf xformOp:orient = {}", q4_text(q));
                ops.push("xformOp:orient");
            }
            let _ = writeln!(out, "{i2}float3 xformOp:scale = {}", d3(*semi));
            ops.push("xformOp:scale");
        }
        ColliderShape::Mesh { verts, tris } => {
            let counts = i_list(std::iter::repeat_n(3u32, tris.len()));
            let indices = i_list(tris.iter().flat_map(|t| t.iter().copied()));
            let _ = writeln!(out, "{i2}int[] faceVertexCounts = {counts}");
            let _ = writeln!(out, "{i2}int[] faceVertexIndices = {indices}");
            let _ = writeln!(out, "{i2}point3f[] points = {}", v3_list(verts));
            let _ = writeln!(out, "{i2}float3[] extent = {}", extent_of(verts));
            let _ = writeln!(out, "{i2}uniform token subdivisionScheme = \"none\"");
            let _ = writeln!(out, "{i2}uniform token physics:approximation = \"convexHull\"");
        }
    }
    if !ops.is_empty() {
        let list: Vec<String> = ops.iter().map(|s| format!("\"{s}\"")).collect();
        let _ = writeln!(out, "{i2}uniform token[] xformOpOrder = [{}]", list.join(", "));
    }
    let _ = writeln!(out, "{i2}bool physics:collisionEnabled = {}", if collide { "true" } else { "false" });
    let mut fr = String::new();
    push_f64(&mut fr, friction.max(0.0));
    let mut re = String::new();
    push_f64(&mut re, restitution.clamp(0.0, 1.0));
    let _ = writeln!(out, "{i2}float physics:staticFriction = {fr}");
    let _ = writeln!(out, "{i2}float physics:dynamicFriction = {fr}");
    let _ = writeln!(out, "{i2}float physics:restitution = {re}");
    let _ = writeln!(out, "{ind}}}");
}

/// Finds the connected rigid-body component ID (`body`, `floor`, `ground`) reachable from `(comp_id, iface)`
/// over `project.connections`.
fn find_connected_body(
    project: &crate::model::Project,
    bodies: &HashMap<u32, PhysicsBodyExport>,
    comp_id: u32,
    iface: &str,
) -> Option<u32> {
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut stack: Vec<(u32, String)> = vec![(comp_id, iface.to_string())];
    while let Some((cid, iname)) = stack.pop() {
        if !visited.insert((cid, iname.clone())) {
            continue;
        }
        if cid != comp_id && bodies.contains_key(&cid) {
            return Some(cid);
        }
        for cn in &project.connections {
            if cn.a.comp == cid && cn.a.interface == iname {
                stack.push((cn.b.comp, cn.b.interface.clone()));
            } else if cn.b.comp == cid && cn.b.interface == iname {
                stack.push((cn.a.comp, cn.a.interface.clone()));
            }
        }
    }
    None
}

/// Resolves world-space joint origin and axis identically to `crate::assemble::resolve_location`.
fn resolve_joint_pose(
    project: &crate::model::Project,
    comp: &crate::model::Component,
    b0: Option<&PhysicsBodyExport>,
    b1: Option<&PhysicsBodyExport>,
    default_axis: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let (p0, q0) = b0.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
    let (p1, q1) = b1.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
    let mode = eval_param_choice(comp, "loc_mode");
    let pos = match mode.as_str() {
        "Absolute" => eval_param_vec3(project, comp, "pos"),
        "Relative to A" => v3_add(p0, crate::assemble::qrot(q0, eval_param_vec3(project, comp, "offset"))),
        "Relative to B" => v3_add(p1, crate::assemble::qrot(q1, eval_param_vec3(project, comp, "offset"))),
        _ => match (b0, b1) {
            (None, None) => [0.0; 3],
            (None, Some(b)) => b.pos,
            (Some(a), None) => a.pos,
            (Some(a), Some(b)) => {
                let mut p = [0.0; 3];
                for k in 0..3 {
                    let lo = a.lo[k].max(b.lo[k]);
                    let hi = a.hi[k].min(b.hi[k]);
                    p[k] = if lo <= hi {
                        0.5 * (lo + hi)
                    } else if a.hi[k] < b.lo[k] {
                        0.5 * (a.hi[k] + b.lo[k])
                    } else {
                        0.5 * (b.hi[k] + a.lo[k])
                    };
                }
                p
            }
        },
    };
    let axis = if comp.params.contains_key("axis")
        || crate::library::def(&comp.kind).and_then(|d| d.param("axis")).is_some()
    {
        let ax = eval_param_vec3(project, comp, "axis");
        let v = match eval_param_choice(comp, "axis_mode").as_str() {
            "In A frame" => crate::assemble::qrot(q0, ax),
            "In B frame" => crate::assemble::qrot(q1, ax),
            _ => ax,
        };
        v3_unit(v, default_axis)
    } else {
        default_axis
    };
    (pos, axis)
}

/// Chooses the `UsdPhysics` joint axis token (`"X"|"Y"|"Z"`) and world-frame joint quaternion `q_j`
/// such that `qrot(q_j, basis(token)) == u_w`.
fn joint_axis_frame(u_w: [f64; 3]) -> (&'static str, [f64; 4]) {
    let u = v3_unit(u_w, [0.0, 0.0, 1.0]);
    if (u[0] - 1.0).abs() < 1e-6 && u[1].abs() < 1e-6 && u[2].abs() < 1e-6 {
        ("X", [1.0, 0.0, 0.0, 0.0])
    } else if u[0].abs() < 1e-6 && (u[1] - 1.0).abs() < 1e-6 && u[2].abs() < 1e-6 {
        ("Y", [1.0, 0.0, 0.0, 0.0])
    } else if u[0].abs() < 1e-6 && u[1].abs() < 1e-6 && (u[2] - 1.0).abs() < 1e-6 {
        ("Z", [1.0, 0.0, 0.0, 0.0])
    } else {
        ("Z", quat_from_z_axis(u))
    }
}

/// Appends `/World/PhysicsScene` and `/World/Physics/{Bodies, Joints}` inside an open `/World` prim.
fn append_usd_physics_prims<W: std::fmt::Write>(
    project: &crate::model::Project,
    out: &mut W,
    prims: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let rooted = project.rooted();
    let proj = rooted.resolve_choice_params(0);
    let env = crate::geom::eval::case_env(&proj.cases, 0);

    // ---- PhysicsScene
    let g = proj.study.gravity;
    let g_mag = v3_norm(g);
    let g_dir = if g_mag > 1e-12 { v3_scale(g, 1.0 / g_mag) } else { [0.0, 0.0, -1.0] };
    let mut g_mag_s = String::new();
    push_f64(&mut g_mag_s, g_mag);
    let _ = writeln!(out, "    def PhysicsScene \"PhysicsScene\"\n    {{");
    let _ = writeln!(out, "        vector3f physics:gravityDirection = {}", d3(g_dir));
    let _ = writeln!(out, "        float physics:gravityMagnitude = {g_mag_s}");
    let _ = writeln!(out, "    }}\n");
    *prims += 1;

    // ---- Physics root
    let _ = writeln!(out, "    def Xform \"Physics\"\n    {{");
    *prims += 1;

    // ---- Bodies
    let _ = writeln!(out, "        def Xform \"Bodies\"\n        {{");
    *prims += 1;
    let mut body_names = Names::default();
    let mut body_map: HashMap<u32, PhysicsBodyExport> = HashMap::new();

    for comp in &proj.components {
        match comp.kind.as_str() {
            "ground" => {
                let pname = body_names.unique(&comp.name);
                let path = format!("/World/Physics/Bodies/{pname}");
                let _ = writeln!(out, "            def Xform \"{pname}\" (");
                let _ = writeln!(out, "                prepend apiSchemas = [\"PhysicsRigidBodyAPI\"]");
                let _ = writeln!(
                    out,
                    "                customData = {{\n                    string omp:kind = \"ground\"\n                }}"
                );
                let _ = writeln!(out, "            )\n            {{");
                let _ = writeln!(out, "                double3 xformOp:translate = (0, 0, 0)");
                let _ = writeln!(out, "                quatf xformOp:orient = (1, 0, 0, 0)");
                let _ = writeln!(
                    out,
                    "                uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
                );
                let _ = writeln!(out, "                bool physics:rigidBodyEnabled = true");
                let _ = writeln!(out, "                bool physics:kinematicEnabled = true");
                let _ = writeln!(out, "            }}");
                *prims += 1;
                body_map.insert(
                    comp.id,
                    PhysicsBodyExport {
                        prim_path: path,
                        pos: [0.0; 3],
                        quat: [1.0, 0.0, 0.0, 0.0],
                        lo: [0.0; 3],
                        hi: [0.0; 3],
                    },
                );
            }
            "floor" => {
                let pname = body_names.unique(&comp.name);
                let path = format!("/World/Physics/Bodies/{pname}");
                let friction = eval_param_num(&proj, comp, "friction");
                let restitution = eval_param_num(&proj, comp, "restitution");
                let (mut center, mut size, mut rot_deg) = ([0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]);
                if let Some(gr) = &comp.geom
                    && let Some(asset) = proj.geometry(gr.asset_id)
                    && let Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { center: c, size: sz, rot_deg: r })) =
                        asset.single_primitive(&env)
                {
                    center = c;
                    size = sz;
                    rot_deg = r;
                }
                let quat = crate::assemble::euler_quat(rot_deg);
                let _ = writeln!(out, "            def Xform \"{pname}\" (");
                let _ = writeln!(out, "                prepend apiSchemas = [\"PhysicsRigidBodyAPI\"]");
                let _ = writeln!(
                    out,
                    "                customData = {{\n                    string omp:kind = \"floor\"\n                }}"
                );
                let _ = writeln!(out, "            )\n            {{");
                let _ = writeln!(out, "                double3 xformOp:translate = {}", d3(center));
                let _ = writeln!(out, "                quatf xformOp:orient = {}", q4_text(quat));
                let _ = writeln!(
                    out,
                    "                uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
                );
                let _ = writeln!(out, "                bool physics:rigidBodyEnabled = true");
                let _ = writeln!(out, "                bool physics:kinematicEnabled = true");
                let shape = ColliderShape::Cube { center: [0.0; 3], size, rot: [1.0, 0.0, 0.0, 0.0] };
                write_collider_prim(out, "                ", &shape, true, friction, restitution, prims);
                let _ = writeln!(out, "            }}");
                *prims += 1;
                let (lo, hi) = world_aabb(center, quat, [0.0; 3], [1.0, 0.0, 0.0, 0.0], v3_scale(size, 0.5));
                body_map.insert(comp.id, PhysicsBodyExport { prim_path: path, pos: center, quat, lo, hi });
            }
            "body" => {
                let pname = body_names.unique(&comp.name);
                let path = format!("/World/Physics/Bodies/{pname}");
                let pos = eval_param_vec3(&proj, comp, "pos");
                let rot_deg = eval_param_vec3(&proj, comp, "rot");
                let quat = crate::assemble::euler_quat(rot_deg);
                let fixed = eval_param_bool(comp, "fixed");
                let vel = eval_param_vec3(&proj, comp, "vel");
                let angvel_rad = eval_param_vec3(&proj, comp, "angvel");
                // OpenUSD UsdPhysics specifies physics:angularVelocity in deg/s
                let angvel_deg = [angvel_rad[0].to_degrees(), angvel_rad[1].to_degrees(), angvel_rad[2].to_degrees()];
                let collide = eval_param_bool(comp, "collide");
                let friction = eval_param_num(&proj, comp, "friction");
                let restitution = eval_param_num(&proj, comp, "restitution");
                let mass_mode = eval_param_choice(comp, "mass_mode");

                // Extract collider shape & optional mesh mass properties from bound GeometryAsset
                let mut collider: Option<ColliderShape> = None;
                let mut mesh_unit_props: Option<(f64, [f64; 6], [f64; 3])> = None;
                if mass_mode != "Point mass"
                    && let Some(gr) = &comp.geom
                    && let Some(asset) = proj.geometry(gr.asset_id)
                {
                    if asset.dim == crate::geom::GeomDim::D3 {
                        if let Ok(Some(prim)) = asset.single_primitive(&env) {
                            match prim {
                                crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg: r } => {
                                    collider =
                                        Some(ColliderShape::Cube { center, size, rot: crate::assemble::euler_quat(r) });
                                }
                                crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius } => {
                                    collider = Some(ColliderShape::Sphere { center, radius });
                                }
                                crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius } => {
                                    let mid = v3_scale(v3_add(a, b), 0.5);
                                    let d = v3_sub(b, a);
                                    let h = v3_norm(d);
                                    if h > 1e-12 {
                                        let u = v3_scale(d, 1.0 / h);
                                        let (axis, rot) = joint_axis_frame(u);
                                        collider =
                                            Some(ColliderShape::Cylinder { center: mid, radius, height: h, axis, rot });
                                    }
                                }
                                crate::geom::eval::EvaluatedPrimitive::Ellipsoid { center, semi, rot_deg: r } => {
                                    collider = Some(ColliderShape::Ellipsoid {
                                        center,
                                        semi,
                                        rot: crate::assemble::euler_quat(r),
                                    });
                                }
                                _ => {}
                            }
                        }
                        if collider.is_none() {
                            match crate::geom::eval::eval_asset_cached(asset, &env, Some(&proj.geometries)) {
                                Ok(outcome)
                                    if !outcome.preview.verts.is_empty() && !outcome.preview.tris.is_empty() =>
                                {
                                    if let Some(mp) = crate::geom::sync::derive_mass_props(&outcome.preview, 1.0) {
                                        mesh_unit_props = Some((mp.volume, mp.inertia, mp.centroid));
                                    }
                                    let verts = outcome
                                        .preview
                                        .verts
                                        .iter()
                                        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                                        .collect();
                                    collider = Some(ColliderShape::Mesh { verts, tris: outcome.preview.tris.clone() });
                                }
                                Ok(_) => warnings.push(format!(
                                    "'{}': geometry produced no mesh for UsdPhysics collider",
                                    comp.name
                                )),
                                Err(e) => warnings.push(format!("'{}': geometry evaluation failed ({e})", comp.name)),
                            }
                        }
                    }
                }

                // Resolve mass, diagonal inertia, principal axes, COM, and optional density
                let mut density_opt: Option<f64> = None;
                let mut com = [0.0; 3];
                let (mass, diag_i, principal_q) = match mass_mode.as_str() {
                    "From density" => {
                        let rho = eval_param_num(&proj, comp, "density").max(1e-9);
                        density_opt = Some(rho);
                        if let Some((vol, i_u, c, q)) = collider.as_ref().and_then(ColliderShape::unit_mass_props) {
                            com = c;
                            (rho * vol, v3_scale(i_u, rho), q)
                        } else if let Some((vol, i6, c)) = mesh_unit_props {
                            com = c;
                            let (d, q) = diagonalize_inertia(
                                [i6[0] * rho, i6[1] * rho, i6[2] * rho],
                                [i6[3] * rho, i6[4] * rho, i6[5] * rho],
                            );
                            (rho * vol, d, q)
                        } else {
                            let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                            (m, [1e-2, 1e-2, 1e-2], [1.0, 0.0, 0.0, 0.0])
                        }
                    }
                    "Given mass (scaled inertia)" => {
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        if let Some((vol, i_u, c, q)) = collider.as_ref().and_then(ColliderShape::unit_mass_props) {
                            com = c;
                            (m, v3_scale(i_u, m / vol), q)
                        } else if let Some((vol, i6, c)) = mesh_unit_props {
                            com = c;
                            let sc = m / vol;
                            let (d, q) = diagonalize_inertia(
                                [i6[0] * sc, i6[1] * sc, i6[2] * sc],
                                [i6[3] * sc, i6[4] * sc, i6[5] * sc],
                            );
                            (m, d, q)
                        } else {
                            (m, [1e-2, 1e-2, 1e-2], [1.0, 0.0, 0.0, 0.0])
                        }
                    }
                    "Given mass and inertia" => {
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        let i1 = eval_param_vec3(&proj, comp, "inertia");
                        let i2 = eval_param_vec3(&proj, comp, "inertia_xy");
                        let (d, q) = diagonalize_inertia(i1, i2);
                        (m, d, q)
                    }
                    "Given mass, COM and inertia" => {
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        com = eval_param_vec3(&proj, comp, "com");
                        let i1 = eval_param_vec3(&proj, comp, "inertia");
                        let i2 = eval_param_vec3(&proj, comp, "inertia_xy");
                        let (d, q) = diagonalize_inertia(i1, i2);
                        (m, d, q)
                    }
                    _ => {
                        // Point mass
                        let m = eval_param_num(&proj, comp, "mass").max(1e-9);
                        (m, [1e-3, 1e-3, 1e-3], [1.0, 0.0, 0.0, 0.0])
                    }
                };

                let _ = writeln!(out, "            def Xform \"{pname}\" (");
                let _ =
                    writeln!(out, "                prepend apiSchemas = [\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"]");
                let _ = writeln!(out, "            )\n            {{");
                let _ = writeln!(out, "                double3 xformOp:translate = {}", d3(pos));
                let _ = writeln!(out, "                quatf xformOp:orient = {}", q4_text(quat));
                let _ = writeln!(
                    out,
                    "                uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
                );
                let _ = writeln!(out, "                bool physics:rigidBodyEnabled = true");
                let _ = writeln!(
                    out,
                    "                bool physics:kinematicEnabled = {}",
                    if fixed { "true" } else { "false" }
                );
                let _ = writeln!(out, "                vector3f physics:velocity = {}", d3(vel));
                let _ = writeln!(out, "                vector3f physics:angularVelocity = {}", d3(angvel_deg));
                let mut m_s = String::new();
                push_f64(&mut m_s, mass);
                let _ = writeln!(out, "                float physics:mass = {m_s}");
                if let Some(rho) = density_opt {
                    let mut r_s = String::new();
                    push_f64(&mut r_s, rho);
                    let _ = writeln!(out, "                float physics:density = {r_s}");
                }
                let _ = writeln!(out, "                float3 physics:diagonalInertia = {}", d3(diag_i));
                if v3_norm(com) > 1e-12 {
                    let _ = writeln!(out, "                point3f physics:centerOfMass = {}", d3(com));
                }
                let pq = qnorm(principal_q);
                if (pq[0] - 1.0).abs() > 1e-9 || v3_norm([pq[1], pq[2], pq[3]]) > 1e-9 {
                    let _ = writeln!(out, "                quatf physics:principalAxes = {}", q4_text(pq));
                }
                if let Some(ref shape) = collider {
                    write_collider_prim(out, "                ", shape, collide, friction, restitution, prims);
                }
                let _ = writeln!(out, "            }}");
                *prims += 1;

                let (lo, hi) = collider_world_aabb(pos, quat, collider.as_ref());
                body_map.insert(comp.id, PhysicsBodyExport { prim_path: path, pos, quat, lo, hi });
            }
            _ => {}
        }
    }
    let _ = writeln!(out, "        }}\n");

    // ---- Joints
    let _ = writeln!(out, "        def Scope \"Joints\"\n        {{");
    *prims += 1;
    let mut joint_names = Names::default();
    let i1 = "            ";
    let i2 = "                ";

    // Per OpenUSD UsdPhysics specification:
    //   physics:body0 = parent / reference body (OMP `B`, `stator`, `guide`; omitted for world)
    //   physics:body1 = child / moving body (OMP `A`, `rotor`, `slider`)
    for comp in &proj.components {
        match comp.kind.as_str() {
            "revolute" | "prismatic" | "spherical" | "fixed_joint" => {
                let ba_id = find_connected_body(&proj, &body_map, comp.id, "A");
                let bb_id = find_connected_body(&proj, &body_map, comp.id, "B");
                let ba = ba_id.and_then(|id| body_map.get(&id));
                let bb = bb_id.and_then(|id| body_map.get(&id));
                let (pos_w, axis_w) = resolve_joint_pose(&proj, comp, ba, bb, [0.0, 0.0, 1.0]);
                let (axis_tok, q_joint) = if matches!(comp.kind.as_str(), "revolute" | "prismatic") {
                    joint_axis_frame(axis_w)
                } else {
                    ("Z", [1.0, 0.0, 0.0, 0.0])
                };
                let (b0, b1) = (bb, ba);
                let (p0, q0) = b0.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (p1, q1) = b1.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let local_pos0 = crate::assemble::qrot(qconj(q0), v3_sub(pos_w, p0));
                let local_pos1 = crate::assemble::qrot(qconj(q1), v3_sub(pos_w, p1));
                let local_rot0 = qnorm(crate::assemble::qmul(qconj(q0), q_joint));
                let local_rot1 = qnorm(crate::assemble::qmul(qconj(q1), q_joint));
                let usd_ty = match comp.kind.as_str() {
                    "revolute" => "PhysicsRevoluteJoint",
                    "prismatic" => "PhysicsPrismaticJoint",
                    "spherical" => "PhysicsSphericalJoint",
                    _ => "PhysicsFixedJoint",
                };
                let jname = joint_names.unique(&comp.name);
                let _ = writeln!(out, "{i1}def {usd_ty} \"{jname}\"\n{i1}{{");
                *prims += 1;
                let _ = writeln!(out, "{i2}bool physics:jointEnabled = true");
                if let Some(b) = b0 {
                    let _ = writeln!(out, "{i2}rel physics:body0 = <{}>", b.prim_path);
                }
                if let Some(b) = b1 {
                    let _ = writeln!(out, "{i2}rel physics:body1 = <{}>", b.prim_path);
                }
                let _ = writeln!(out, "{i2}point3f physics:localPos0 = {}", d3(local_pos0));
                let _ = writeln!(out, "{i2}quatf physics:localRot0 = {}", q4_text(local_rot0));
                let _ = writeln!(out, "{i2}point3f physics:localPos1 = {}", d3(local_pos1));
                let _ = writeln!(out, "{i2}quatf physics:localRot1 = {}", q4_text(local_rot1));
                if matches!(comp.kind.as_str(), "revolute" | "prismatic" | "spherical") {
                    let _ = writeln!(out, "{i2}uniform token physics:axis = \"{axis_tok}\"");
                }
                if matches!(comp.kind.as_str(), "revolute" | "prismatic") && eval_param_bool(comp, "limits") {
                    let lo = eval_param_num(&proj, comp, "lim_min");
                    let hi = eval_param_num(&proj, comp, "lim_max");
                    // UsdPhysics revolute limits are in degrees; prismatic limits are in meters
                    let (lo_u, hi_u) =
                        if comp.kind == "revolute" { (lo.to_degrees(), hi.to_degrees()) } else { (lo, hi) };
                    let mut lo_s = String::new();
                    push_f64(&mut lo_s, lo_u);
                    let mut hi_s = String::new();
                    push_f64(&mut hi_s, hi_u);
                    let _ = writeln!(out, "{i2}float physics:lowerLimit = {lo_s}");
                    let _ = writeln!(out, "{i2}float physics:upperLimit = {hi_s}");
                }
                let _ = writeln!(out, "{i1}}}");
            }
            "distance" => {
                let ba_id = find_connected_body(&proj, &body_map, comp.id, "A");
                let bb_id = find_connected_body(&proj, &body_map, comp.id, "B");
                let ba = ba_id.and_then(|id| body_map.get(&id));
                let bb = bb_id.and_then(|id| body_map.get(&id));
                let (pa_b, qa_b) = ba.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (pb_b, qb_b) = bb.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (pa_w, pb_w) = match eval_param_choice(comp, "pt_mode").as_str() {
                    "Relative to parts" => (
                        v3_add(pa_b, crate::assemble::qrot(qa_b, eval_param_vec3(&proj, comp, "pa"))),
                        v3_add(pb_b, crate::assemble::qrot(qb_b, eval_param_vec3(&proj, comp, "pb"))),
                    ),
                    "Part origins" => (pa_b, pb_b),
                    _ => (eval_param_vec3(&proj, comp, "pa"), eval_param_vec3(&proj, comp, "pb")),
                };
                // body0 <-> B (point pb_w), body1 <-> A (point pa_w)
                let (b0, b1) = (bb, ba);
                let local_pos0 = crate::assemble::qrot(qconj(qb_b), v3_sub(pb_w, pb_b));
                let local_pos1 = crate::assemble::qrot(qconj(qa_b), v3_sub(pa_w, pa_b));
                let dist = v3_norm(v3_sub(pb_w, pa_w));
                let mut dist_s = String::new();
                push_f64(&mut dist_s, dist);
                let jname = joint_names.unique(&comp.name);
                let _ = writeln!(out, "{i1}def PhysicsDistanceJoint \"{jname}\"\n{i1}{{");
                *prims += 1;
                let _ = writeln!(out, "{i2}bool physics:jointEnabled = true");
                if let Some(b) = b0 {
                    let _ = writeln!(out, "{i2}rel physics:body0 = <{}>", b.prim_path);
                }
                if let Some(b) = b1 {
                    let _ = writeln!(out, "{i2}rel physics:body1 = <{}>", b.prim_path);
                }
                let _ = writeln!(out, "{i2}point3f physics:localPos0 = {}", d3(local_pos0));
                let _ = writeln!(out, "{i2}quatf physics:localRot0 = (1, 0, 0, 0)");
                let _ = writeln!(out, "{i2}point3f physics:localPos1 = {}", d3(local_pos1));
                let _ = writeln!(out, "{i2}quatf physics:localRot1 = (1, 0, 0, 0)");
                let _ = writeln!(out, "{i2}float physics:minDistance = {dist_s}");
                let _ = writeln!(out, "{i2}float physics:maxDistance = {dist_s}");
                let _ = writeln!(out, "{i1}}}");
            }
            "motor_rot" | "motor_lin" => {
                let is_rot = comp.kind == "motor_rot";
                let (if_a, if_b, def_ax) =
                    if is_rot { ("rotor", "stator", [0.0, 0.0, 1.0]) } else { ("slider", "guide", [1.0, 0.0, 0.0]) };
                let ba_id = find_connected_body(&proj, &body_map, comp.id, if_a);
                let bb_id = find_connected_body(&proj, &body_map, comp.id, if_b);
                let ba = ba_id.and_then(|id| body_map.get(&id));
                let bb = bb_id.and_then(|id| body_map.get(&id));
                let (pos_w, axis_w) = resolve_joint_pose(&proj, comp, ba, bb, def_ax);
                let (axis_tok, q_joint) = joint_axis_frame(axis_w);
                // body0 <-> stator/guide (parent/reference), body1 <-> rotor/slider (child/moving)
                let (b0, b1) = (bb, ba);
                let (p0, q0) = b0.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let (p1, q1) = b1.map_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]), |b| (b.pos, b.quat));
                let local_pos0 = crate::assemble::qrot(qconj(q0), v3_sub(pos_w, p0));
                let local_pos1 = crate::assemble::qrot(qconj(q1), v3_sub(pos_w, p1));
                let local_rot0 = qnorm(crate::assemble::qmul(qconj(q0), q_joint));
                let local_rot1 = qnorm(crate::assemble::qmul(qconj(q1), q_joint));

                let mode = eval_param_choice(comp, "mode");
                let fspec = eval_param_fn(&proj, comp, "fn");
                if !matches!(fspec, crate::model::FnSpec::Const { .. }) {
                    warnings.push(format!(
                        "'{}': time-varying motor setpoint exported as initial t = 0 target in PhysicsDriveAPI",
                        comp.name
                    ));
                }
                let v0 = fspec.eval(0.0);
                // UsdPhysics angular drive targetPosition/targetVelocity are in deg / deg/s; linear in m / m/s
                let (stiff, damp, tpos, tvel, max_f) = match (is_rot, mode.as_str()) {
                    (true, "Angle") => (1e4, 1e2, v0.to_degrees(), 0.0, 1e6),
                    (true, "Speed") => (0.0, 1e3, 0.0, v0.to_degrees(), 1e6),
                    (true, _) => (0.0, 0.0, 0.0, 0.0, v0.abs()),
                    (false, "Position") => (1e5, 1e3, v0, 0.0, 1e6),
                    (false, "Speed") => (0.0, 1e4, 0.0, v0, 1e6),
                    (false, _) => (0.0, 0.0, 0.0, 0.0, v0.abs()),
                };
                let (usd_ty, drive_ns) =
                    if is_rot { ("PhysicsRevoluteJoint", "angular") } else { ("PhysicsPrismaticJoint", "linear") };
                let jname = joint_names.unique(&comp.name);
                let _ = writeln!(out, "{i1}def {usd_ty} \"{jname}\" (");
                let _ = writeln!(out, "{i2}prepend apiSchemas = [\"PhysicsDriveAPI:{drive_ns}\"]");
                if matches!(mode.as_str(), "Torque" | "Force") {
                    let mut v0_s = String::new();
                    push_f64(&mut v0_s, v0);
                    let _ = writeln!(
                        out,
                        "{i2}customData = {{\n{i2}    string omp:motorMode = {}\n{i2}    double omp:motorValue = {v0_s}\n{i2}}}",
                        usd_str(&mode)
                    );
                }
                let _ = writeln!(out, "{i1})\n{i1}{{");
                *prims += 1;
                let _ = writeln!(out, "{i2}bool physics:jointEnabled = true");
                if let Some(b) = b0 {
                    let _ = writeln!(out, "{i2}rel physics:body0 = <{}>", b.prim_path);
                }
                if let Some(b) = b1 {
                    let _ = writeln!(out, "{i2}rel physics:body1 = <{}>", b.prim_path);
                }
                let _ = writeln!(out, "{i2}point3f physics:localPos0 = {}", d3(local_pos0));
                let _ = writeln!(out, "{i2}quatf physics:localRot0 = {}", q4_text(local_rot0));
                let _ = writeln!(out, "{i2}point3f physics:localPos1 = {}", d3(local_pos1));
                let _ = writeln!(out, "{i2}quatf physics:localRot1 = {}", q4_text(local_rot1));
                let _ = writeln!(out, "{i2}uniform token physics:axis = \"{axis_tok}\"");
                let _ = writeln!(out, "{i2}uniform token drive:{drive_ns}:physics:type = \"force\"");
                let fmt_val = |x: f64| {
                    let mut s = String::new();
                    push_f64(&mut s, x);
                    s
                };
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:stiffness = {}", fmt_val(stiff));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:damping = {}", fmt_val(damp));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:targetPosition = {}", fmt_val(tpos));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:targetVelocity = {}", fmt_val(tvel));
                let _ = writeln!(out, "{i2}float drive:{drive_ns}:physics:maxForce = {}", fmt_val(max_f));
                let _ = writeln!(out, "{i1}}}");
            }
            _ => {}
        }
    }
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifiers_and_strings_are_valid_usd() {
        assert_eq!(ident("1st body"), "_1st_body");
        assert_eq!(ident(""), "_");
        let mut n = Names::default();
        assert_eq!(n.unique("a b"), "a_b");
        assert_eq!(n.unique("a b"), "a_b_2");
        assert_eq!(usd_str("a\"b\\c\nd"), "\"a\\\"b\\\\c\\nd\"");
    }

    #[test]
    fn series_writes_a_default_value_when_nothing_changes() {
        let mut s = Series::new();
        s.push("[1]".into());
        s.push("[1]".into());
        let mut o = String::new();
        assert_eq!(s.emit(&mut o, "", "int[] a", &[]), 0);
        assert_eq!(o, "int[] a = [1]\n");
        s.push("[2]".into());
        let mut o = String::new();
        assert_eq!(s.emit(&mut o, "", "int[] a", &[]), 3);
        assert!(o.contains("int[] a.timeSamples = {") && o.contains("2: [2],"));
    }

    #[test]
    fn checker_finds_a_mesh_with_wrong_counts() {
        let good = "#usda 1.0\n(\n)\ndef Xform \"World\"\n{\n    def Mesh \"m\"\n    {\n        int[] faceVertexCounts = [3]\n        int[] faceVertexIndices = [0, 1, 2]\n        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    }\n}\n";
        assert!(check_usda(good, 1).errors.is_empty(), "{:?}", check_usda(good, 1).errors);
        let bad = good.replace("[3]", "[4]");
        assert!(!check_usda(&bad, 1).errors.is_empty());
        let unbalanced = good.replace("}\n}\n", "}\n");
        assert!(!check_usda(&unbalanced, 1).errors.is_empty());
    }

    #[test]
    fn usd_physics_export_passes_structural_check() {
        use crate::model::{FnSpec, Project, Value};
        let mut proj = Project::default();
        proj.name = "pendulum".into();
        proj.study.gravity = [0.0, 0.0, -9.81];
        let b = proj.add("body", [0.0, 0.0]);
        proj.rename(b, "PendulumArm");
        proj.set(b, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(b, "mass", Value::Num(2.5));
        proj.set(b, "inertia", Value::Vec3([0.05, 0.08, 0.04]));
        proj.set(b, "pos", Value::Vec3([0.0, 0.0, -0.5]));
        proj.set(b, "collide", Value::Bool(true));
        let j = proj.add("revolute", [120.0, 0.0]);
        proj.rename(j, "Pivot");
        proj.set(j, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j, "pos", Value::Vec3([0.0, 0.0, 0.0]));
        proj.set(j, "axis", Value::Vec3([0.0, 1.0, 0.0]));
        proj.set(j, "limits", Value::Bool(true));
        proj.set(j, "lim_min", Value::Num(-std::f64::consts::FRAC_PI_2));
        proj.set(j, "lim_max", Value::Num(std::f64::consts::FRAC_PI_2));
        proj.connect((j, "A"), (b, "frame"));
        let m = proj.add("motor_rot", [240.0, 0.0]);
        proj.rename(m, "Drive");
        proj.set(m, "mode", Value::Choice("Speed".into()));
        proj.set(m, "fn", Value::Func(FnSpec::Const { v: 1.5 }));
        proj.connect((m, "rotor"), (b, "frame"));

        let text = write_usd_physics_usda(&proj).expect("usd physics export");
        let chk = check_usda(&text, 1);
        assert!(chk.errors.is_empty(), "check_usda errors: {:?}\n{text}", chk.errors);
        assert!(text.contains("def PhysicsScene \"PhysicsScene\""));
        assert!(text.contains("PhysicsRigidBodyAPI"));
        assert!(text.contains("PhysicsMassAPI"));
        assert!(text.contains("PhysicsCollisionAPI"));
        assert!(text.contains("PhysicsMaterialAPI"));
        assert!(text.contains("def PhysicsRevoluteJoint \"Pivot\""));
        assert!(text.contains("rel physics:body1 = </World/Physics/Bodies/PendulumArm>"));
        assert!(!text.contains("rel physics:body0 = </World/Physics/Bodies/PendulumArm>"));
        assert!(text.contains("PhysicsDriveAPI:angular"));
    }

    #[test]
    fn collider_world_aabb_transforms_local_center_and_rotation() {
        // Box of size (2, 0.2, 0.2) offset by local center (1, 0, 0), rotated +90 deg about Z in body frame.
        let rot_z90 = crate::assemble::euler_quat([0.0, 0.0, 90.0]);
        let shape = ColliderShape::Cube { center: [1.0, 0.0, 0.0], size: [2.0, 0.2, 0.2], rot: rot_z90 };
        let (lo, hi) = collider_world_aabb([0.0, 2.0, 0.0], [1.0, 0.0, 0.0, 0.0], Some(&shape));
        // Local box center is at (1, 2, 0) world; rotated +90 deg about Z swaps X/Y extents -> half (0.1, 1.0, 0.1).
        assert!((lo[0] - 0.9).abs() < 1e-9 && (hi[0] - 1.1).abs() < 1e-9, "x: {lo:?}..{hi:?}");
        assert!((lo[1] - 1.0).abs() < 1e-9 && (hi[1] - 3.0).abs() < 1e-9, "y: {lo:?}..{hi:?}");
        assert!((lo[2] - (-0.1)).abs() < 1e-9 && (hi[2] - 0.1).abs() < 1e-9, "z: {lo:?}..{hi:?}");
    }

    #[test]
    fn visual_particles_exports_animated_points_prim_and_passes_check_usda() {
        use crate::run::Snapshot;

        let visuals = vec![Visual::Particles {
            comp: 10,
            cloud: 0,
            radius: 0.015,
            color: [210, 160, 80],
            name: "SandCloud".into(),
        }];
        let frames: Vec<Snapshot> = (0..3)
            .map(|k| {
                let z = 0.25 - 0.04 * (k as f32);
                Snapshot {
                    t: 0.05 * (k as f64),
                    particles: vec![vec![
                        [-0.02, 0.0, z],
                        [0.02, 0.0, z],
                        [0.0, 0.02, z + 0.03],
                        [0.0, -0.02, z + 0.03],
                    ]],
                    ..Default::default()
                }
            })
            .collect();
        let src = StillSource {
            name: "particles-usd-test".into(),
            visuals,
            frames,
            field_name: String::new(),
            has_results: true,
            mag_3d: None,
            cfd: None,
            warnings: vec![],
            appearances: Default::default(),
            base_dir: None,
            extra_surfaces: None,
        };

        let out_dir = std::env::temp_dir().join(format!("omp_usd_particles_test_{}", std::process::id()));
        let out = out_dir.join("particles.usda");
        let req = StillRequest { width: 320, height: 240, ..Default::default() };
        let report = export_usda_with(&src, &FrameSel::All, &req, &out, &UsdOptions::default(), &mut |_, _| true)
            .expect("export particle cloud usda");
        let text = std::fs::read_to_string(&out).expect("read exported usda");
        let _ = std::fs::remove_dir_all(&out_dir);

        let chk = check_usda(&text, 3);
        assert!(chk.errors.is_empty(), "check_usda errors: {:?}\n{text}", chk.errors);
        assert_eq!(report.prims, chk.prims, "reported prim count must match checker");
        assert!(text.contains("def Points \"SandCloud\""), "missing Points prim:\n{text}");
        assert!(text.contains("point3f[] points.timeSamples = {"), "missing animated points.timeSamples:\n{text}");
        assert!(
            text.contains("float[] widths = [0.03] (\n                interpolation = \"constant\""),
            "missing constant widths:\n{text}"
        );
        assert!(text.contains("float3[] extent.timeSamples = {"), "missing animated extent:\n{text}");
        assert!(text.contains("color3f[] primvars:displayColor"), "missing displayColor:\n{text}");
    }

    #[test]
    fn roundtrip_pendulum_preserves_bodies_joints_limits_and_gravity() {
        use crate::geom::convert::sphere;
        use crate::geom::eval::{EvaluatedPrimitive, case_env};
        use crate::model::{Project, Value};
        use crate::usd_import::import_usd_physics_str;

        let get_num = |p: &Project, name: &str, key: &str| -> f64 {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Num(v)) => *v,
                other => panic!("{name}.{key} expected Num, got {other:?}"),
            }
        };
        let get_vec3 = |p: &Project, name: &str, key: &str| -> [f64; 3] {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Vec3(v)) => *v,
                other => panic!("{name}.{key} expected Vec3, got {other:?}"),
            }
        };
        let get_bool = |p: &Project, name: &str, key: &str| -> bool {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Bool(b)) => *b,
                other => panic!("{name}.{key} expected Bool, got {other:?}"),
            }
        };
        let assert_v3_close = |a: [f64; 3], b: [f64; 3], tol: f64, label: &str| {
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() <= tol, "{label}[{i}]: got {}, expected {}", a[i], b[i]);
            }
        };

        let mut proj = Project::default();
        proj.name = "Pendulum".into();
        proj.study.gravity = [0.0, 0.0, -9.80665];

        let floor = proj.add("floor", [0.0, 0.0]);
        proj.rename(floor, "Floor");
        proj.set(floor, "friction", Value::Num(0.6));
        proj.set(floor, "restitution", Value::Num(0.25));

        let bob = proj.add("body", [180.0, 0.0]);
        proj.rename(bob, "Bob");
        let sph = sphere("BobSphere", [0.0; 3], 0.12);
        let old_gid = proj.comp(bob).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        let aid = proj.add_geometry(sph);
        proj.bind_geometry(bob, aid, None, None);
        if let Some(old) = old_gid {
            proj.geometries.retain(|g| g.id != old);
        }
        proj.set(bob, "mass_mode", Value::Choice("Given mass, COM and inertia".into()));
        proj.set(bob, "mass", Value::Num(3.2));
        proj.set(bob, "com", Value::Vec3([0.0, 0.0, -0.02]));
        proj.set(bob, "inertia", Value::Vec3([0.04, 0.05, 0.03]));
        proj.set(bob, "inertia_xy", Value::Vec3([0.002, -0.001, 0.003]));
        proj.set(bob, "pos", Value::Vec3([0.5, 0.0, 0.8]));
        proj.set(bob, "rot", Value::Vec3([10.0, -15.0, 25.0]));
        proj.set(bob, "vel", Value::Vec3([0.2, -0.1, 0.0]));
        proj.set(bob, "angvel", Value::Vec3([0.0, 1.25, 0.0]));
        proj.set(bob, "collide", Value::Bool(true));
        proj.set(bob, "friction", Value::Num(0.35));
        proj.set(bob, "restitution", Value::Num(0.7));

        let pivot = proj.add("revolute", [180.0, 160.0]);
        proj.rename(pivot, "Pivot");
        proj.set(pivot, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(pivot, "pos", Value::Vec3([0.0, 0.0, 0.8]));
        proj.set(pivot, "axis", Value::Vec3([0.0, 1.0, 0.0]));
        proj.set(pivot, "limits", Value::Bool(true));
        proj.set(pivot, "lim_min", Value::Num(-1.0472));
        proj.set(pivot, "lim_max", Value::Num(1.0472));
        proj.connect((pivot, "A"), (bob, "frame"));

        let usda = write_usd_physics_usda(&proj).expect("export pendulum");
        let rt = import_usd_physics_str(&usda).expect("import pendulum");

        assert_eq!(rt.name, "Pendulum");
        assert_v3_close(rt.study.gravity, [0.0, 0.0, -9.80665], 1e-6, "gravity");

        let f_comp = rt.components.iter().find(|c| c.name == "Floor").expect("Floor");
        assert_eq!(f_comp.kind, "floor");
        assert!((get_num(&rt, "Floor", "friction") - 0.6).abs() < 1e-6);
        assert!((get_num(&rt, "Floor", "restitution") - 0.25).abs() < 1e-6);

        assert!((get_num(&rt, "Bob", "mass") - 3.2).abs() < 1e-6);
        assert_v3_close(get_vec3(&rt, "Bob", "com"), [0.0, 0.0, -0.02], 1e-6, "Bob.com");
        assert_v3_close(get_vec3(&rt, "Bob", "inertia"), [0.04, 0.05, 0.03], 1e-5, "Bob.inertia");
        assert_v3_close(get_vec3(&rt, "Bob", "inertia_xy"), [0.002, -0.001, 0.003], 1e-5, "Bob.inertia_xy");
        assert_v3_close(get_vec3(&rt, "Bob", "pos"), [0.5, 0.0, 0.8], 1e-6, "Bob.pos");
        assert_v3_close(get_vec3(&rt, "Bob", "rot"), [10.0, -15.0, 25.0], 1e-4, "Bob.rot");
        assert_v3_close(get_vec3(&rt, "Bob", "vel"), [0.2, -0.1, 0.0], 1e-6, "Bob.vel");
        assert_v3_close(get_vec3(&rt, "Bob", "angvel"), [0.0, 1.25, 0.0], 1e-6, "Bob.angvel");
        assert!(get_bool(&rt, "Bob", "collide"));
        assert!((get_num(&rt, "Bob", "friction") - 0.35).abs() < 1e-6);
        assert!((get_num(&rt, "Bob", "restitution") - 0.7).abs() < 1e-6);

        let bob_c = rt.components.iter().find(|c| c.name == "Bob").unwrap();
        let asset = rt.geometry(bob_c.geom.as_ref().unwrap().asset_id).unwrap();
        let env = case_env(&rt.cases, 0);
        match asset.single_primitive(&env).unwrap() {
            Some(EvaluatedPrimitive::Sphere { radius, .. }) => assert!((radius - 0.12).abs() < 1e-6),
            other => panic!("expected Sphere primitive, got {other:?}"),
        }

        let piv = rt.components.iter().find(|c| c.name == "Pivot").expect("Pivot");
        assert_eq!(piv.kind, "revolute");
        assert_v3_close(get_vec3(&rt, "Pivot", "pos"), [0.0, 0.0, 0.8], 1e-6, "Pivot.pos");
        assert_v3_close(get_vec3(&rt, "Pivot", "axis"), [0.0, 1.0, 0.0], 1e-6, "Pivot.axis");
        assert!(get_bool(&rt, "Pivot", "limits"));
        assert!((get_num(&rt, "Pivot", "lim_min") - (-1.0472)).abs() < 1e-5);
        assert!((get_num(&rt, "Pivot", "lim_max") - 1.0472).abs() < 1e-5);
        assert!(
            rt.connections
                .iter()
                .any(|cn| (cn.a.comp == piv.id && cn.b.comp == bob_c.id)
                    || (cn.b.comp == piv.id && cn.a.comp == bob_c.id))
        );
    }

    #[test]
    fn roundtrip_two_link_robot_arm_with_drives_and_joints() {
        use crate::geom::convert::cylinder;
        use crate::model::{FnSpec, Project, Value};
        use crate::usd_import::import_usd_physics_str;

        let get_num = |p: &Project, name: &str, key: &str| -> f64 {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Num(v)) => *v,
                other => panic!("{name}.{key} expected Num, got {other:?}"),
            }
        };
        let get_vec3 = |p: &Project, name: &str, key: &str| -> [f64; 3] {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Vec3(v)) => *v,
                other => panic!("{name}.{key} expected Vec3, got {other:?}"),
            }
        };
        let get_bool = |p: &Project, name: &str, key: &str| -> bool {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Bool(b)) => *b,
                other => panic!("{name}.{key} expected Bool, got {other:?}"),
            }
        };
        let get_choice = |p: &Project, name: &str, key: &str| -> String {
            let c = p.components.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("missing comp '{name}'"));
            match c.params.get(key) {
                Some(Value::Choice(s)) => s.clone(),
                other => panic!("{name}.{key} expected Choice, got {other:?}"),
            }
        };
        let assert_v3_close = |a: [f64; 3], b: [f64; 3], tol: f64, label: &str| {
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() <= tol, "{label}[{i}]: got {}, expected {}", a[i], b[i]);
            }
        };

        let mut proj = Project::default();
        proj.name = "TwoLinkArm".into();
        proj.study.gravity = [0.0, 0.0, -9.81];

        let base = proj.add("body", [0.0, 0.0]);
        proj.rename(base, "Base");
        proj.set(base, "fixed", Value::Bool(true));
        proj.set(base, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(base, "mass", Value::Num(10.0));
        proj.set(base, "inertia", Value::Vec3([0.2, 0.2, 0.2]));
        proj.set(base, "pos", Value::Vec3([0.0, 0.0, 0.05]));

        let l1 = proj.add("body", [180.0, 0.0]);
        proj.rename(l1, "Link1");
        let cyl = cylinder("Link1Cyl", [-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], 0.03);
        let old1 = proj.comp(l1).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        let aid1 = proj.add_geometry(cyl);
        proj.bind_geometry(l1, aid1, None, None);
        if let Some(old) = old1 {
            proj.geometries.retain(|g| g.id != old);
        }
        proj.set(l1, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(l1, "mass", Value::Num(1.5));
        proj.set(l1, "inertia", Value::Vec3([0.01, 0.035, 0.035]));
        proj.set(l1, "pos", Value::Vec3([0.25, 0.0, 0.1]));

        let l2 = proj.add("body", [360.0, 0.0]);
        proj.rename(l2, "Link2");
        proj.set(l2, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(l2, "mass", Value::Num(1.0));
        proj.set(l2, "inertia", Value::Vec3([0.008, 0.02, 0.02]));
        proj.set(l2, "pos", Value::Vec3([0.75, 0.0, 0.1]));

        let ee = proj.add("body", [540.0, 0.0]);
        proj.rename(ee, "EndEffector");
        proj.set(ee, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(ee, "mass", Value::Num(0.4));
        proj.set(ee, "inertia", Value::Vec3([0.002, 0.002, 0.002]));
        proj.set(ee, "pos", Value::Vec3([1.0, 0.0, 0.1]));

        let finger = proj.add("body", [720.0, 0.0]);
        proj.rename(finger, "GripperFinger");
        proj.set(finger, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(finger, "mass", Value::Num(0.15));
        proj.set(finger, "inertia", Value::Vec3([0.001, 0.001, 0.001]));
        proj.set(finger, "pos", Value::Vec3([1.0, 0.05, 0.1]));

        let j1 = proj.add("motor_rot", [90.0, 180.0]);
        proj.rename(j1, "ShoulderDrive");
        proj.set(j1, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j1, "pos", Value::Vec3([0.0, 0.0, 0.1]));
        proj.set(j1, "axis", Value::Vec3([0.0, 0.0, 1.0]));
        proj.set(j1, "mode", Value::Choice("Angle".into()));
        proj.set(j1, "fn", Value::Func(FnSpec::Const { v: 0.75 }));
        proj.connect((j1, "rotor"), (l1, "frame"));
        proj.connect((j1, "stator"), (base, "frame"));

        let j2 = proj.add("motor_rot", [270.0, 180.0]);
        proj.rename(j2, "ElbowDrive");
        proj.set(j2, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j2, "pos", Value::Vec3([0.5, 0.0, 0.1]));
        proj.set(j2, "axis", Value::Vec3([0.0, 0.0, 1.0]));
        proj.set(j2, "mode", Value::Choice("Speed".into()));
        proj.set(j2, "fn", Value::Func(FnSpec::Const { v: -1.2 }));
        proj.connect((j2, "rotor"), (l2, "frame"));
        proj.connect((j2, "stator"), (l1, "frame"));

        let j3 = proj.add("fixed_joint", [450.0, 180.0]);
        proj.rename(j3, "WristWeld");
        proj.set(j3, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j3, "pos", Value::Vec3([0.95, 0.0, 0.1]));
        proj.connect((j3, "A"), (ee, "frame"));
        proj.connect((j3, "B"), (l2, "frame"));

        let j4 = proj.add("motor_lin", [630.0, 180.0]);
        proj.rename(j4, "GripperDrive");
        proj.set(j4, "loc_mode", Value::Choice("Absolute".into()));
        proj.set(j4, "pos", Value::Vec3([1.0, 0.0, 0.1]));
        proj.set(j4, "axis", Value::Vec3([0.0, 1.0, 0.0]));
        proj.set(j4, "mode", Value::Choice("Position".into()));
        proj.set(j4, "fn", Value::Func(FnSpec::Const { v: 0.03 }));
        proj.connect((j4, "slider"), (finger, "frame"));
        proj.connect((j4, "guide"), (ee, "frame"));

        let tie = proj.add("distance", [270.0, 320.0]);
        proj.rename(tie, "TieRod");
        proj.set(tie, "pt_mode", Value::Choice("Absolute".into()));
        proj.set(tie, "pa", Value::Vec3([0.0, 0.1, 0.05]));
        proj.set(tie, "pb", Value::Vec3([0.75, 0.1, 0.1]));
        proj.connect((tie, "A"), (base, "frame"));
        proj.connect((tie, "B"), (l2, "frame"));

        let usda = write_usd_physics_usda(&proj).expect("export 2-link arm");
        let rt = import_usd_physics_str(&usda).expect("import 2-link arm");

        assert!(get_bool(&rt, "Base", "fixed"));
        assert!(!get_bool(&rt, "Link1", "fixed"));
        assert!((get_num(&rt, "Link1", "mass") - 1.5).abs() < 1e-6);
        assert!((get_num(&rt, "Link2", "mass") - 1.0).abs() < 1e-6);
        assert_v3_close(get_vec3(&rt, "Link1", "pos"), [0.25, 0.0, 0.1], 1e-6, "Link1.pos");
        assert_v3_close(get_vec3(&rt, "Link2", "pos"), [0.75, 0.0, 0.1], 1e-6, "Link2.pos");

        let s_comp = rt.components.iter().find(|c| c.name == "ShoulderDrive").expect("ShoulderDrive");
        let base_c = rt.components.iter().find(|c| c.name == "Base").expect("Base");
        let l1_c = rt.components.iter().find(|c| c.name == "Link1").expect("Link1");
        assert!(
            rt.connections
                .iter()
                .any(|cn| (cn.a.comp == s_comp.id && cn.a.interface == "rotor" && cn.b.comp == l1_c.id)
                    || (cn.b.comp == s_comp.id && cn.b.interface == "rotor" && cn.a.comp == l1_c.id))
        );
        assert!(
            rt.connections
                .iter()
                .any(|cn| (cn.a.comp == s_comp.id && cn.a.interface == "stator" && cn.b.comp == base_c.id)
                    || (cn.b.comp == s_comp.id && cn.b.interface == "stator" && cn.a.comp == base_c.id))
        );
        assert_eq!(s_comp.kind, "motor_rot");
        assert_eq!(get_choice(&rt, "ShoulderDrive", "mode"), "Angle");
        assert_v3_close(get_vec3(&rt, "ShoulderDrive", "pos"), [0.0, 0.0, 0.1], 1e-6, "Shoulder.pos");
        assert_v3_close(get_vec3(&rt, "ShoulderDrive", "axis"), [0.0, 0.0, 1.0], 1e-6, "Shoulder.axis");
        if let Some(Value::Func(f)) = s_comp.params.get("fn") {
            assert!((f.eval(0.0) - 0.75).abs() < 1e-5, "got {}", f.eval(0.0));
        } else {
            panic!("missing fn on ShoulderDrive");
        }

        let e_comp = rt.components.iter().find(|c| c.name == "ElbowDrive").expect("ElbowDrive");
        assert_eq!(e_comp.kind, "motor_rot");
        assert_eq!(get_choice(&rt, "ElbowDrive", "mode"), "Speed");
        if let Some(Value::Func(f)) = e_comp.params.get("fn") {
            assert!((f.eval(0.0) - (-1.2)).abs() < 1e-5, "got {}", f.eval(0.0));
        } else {
            panic!("missing fn on ElbowDrive");
        }

        let w_comp = rt.components.iter().find(|c| c.name == "WristWeld").expect("WristWeld");
        assert_eq!(w_comp.kind, "fixed_joint");
        assert_v3_close(get_vec3(&rt, "WristWeld", "pos"), [0.95, 0.0, 0.1], 1e-6, "Wrist.pos");

        let g_comp = rt.components.iter().find(|c| c.name == "GripperDrive").expect("GripperDrive");
        assert_eq!(g_comp.kind, "motor_lin");
        assert_eq!(get_choice(&rt, "GripperDrive", "mode"), "Position");
        assert_v3_close(get_vec3(&rt, "GripperDrive", "axis"), [0.0, 1.0, 0.0], 1e-6, "Gripper.axis");
        if let Some(Value::Func(f)) = g_comp.params.get("fn") {
            assert!((f.eval(0.0) - 0.03).abs() < 1e-5);
        } else {
            panic!("missing fn on GripperDrive");
        }

        let t_comp = rt.components.iter().find(|c| c.name == "TieRod").expect("TieRod");
        assert_eq!(t_comp.kind, "distance");
        assert_v3_close(get_vec3(&rt, "TieRod", "pa"), [0.0, 0.1, 0.05], 1e-6, "TieRod.pa");
        assert_v3_close(get_vec3(&rt, "TieRod", "pb"), [0.75, 0.1, 0.1], 1e-6, "TieRod.pb");
    }

    #[test]
    fn usdz_export_is_64_byte_aligned_and_roundtrips_through_importer() {
        use crate::model::{Project, Value};
        crate::init_runtime();

        let mut proj = Project::default();
        proj.name = "UsdzExportBox".into();
        let b = proj.add("body", [0.0, 0.0]);
        proj.rename(b, "AlloyBlock");
        proj.set(b, "pos", Value::Vec3([0.1, 0.2, 0.3]));
        proj.set(b, "mass_mode", Value::Choice("Given mass and inertia".into()));
        proj.set(b, "mass", Value::Num(3.5));
        proj.set(b, "inertia", Value::Vec3([0.02, 0.03, 0.04]));
        proj.comp_mut(b).unwrap().material = Some("steel_s355".into());

        let (bytes, rep) = crate::export::export_usdz_bytes(&proj, None).expect("export usdz bytes");
        assert!(rep.bytes > 128);
        assert_eq!(rep.entries, 1);

        assert_eq!(&bytes[0..4], &[0x50, 0x4b, 0x03, 0x04]);
        let method = u16::from_le_bytes([bytes[8], bytes[9]]);
        assert_eq!(method, 0, "USDZ entries must be uncompressed Stored (method 0)");
        let name_len = u16::from_le_bytes([bytes[26], bytes[27]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
        assert_eq!((30 + name_len + extra_len) % 64, 0, "USDZ payload must be 64-byte aligned");

        let rt = crate::usd_import::import_usdz_bytes(&bytes).expect("import exported usdz");
        let blk = rt.components.iter().find(|c| c.name == "AlloyBlock").expect("AlloyBlock");
        assert_eq!(blk.params.get("mass"), Some(&Value::Num(3.5)));
        assert!(blk.material.is_some(), "expected UsdPreviewSurface material round-trip");
    }
}
