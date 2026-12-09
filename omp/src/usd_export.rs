//! OpenUSD (`.usda`, text) export of animated scenes, written in pure Rust (no USD library).
//!
//! The scene is the one the renderer draws: every selected frame of a [`StillSource`] goes through the same extraction as
//! `omp-cli render` ([`render_still_with`] with a backend that keeps the extracted world-space [`RenderScene`] instead of
//! drawing it), so the file holds what the images show: rigid bodies, CAD surfaces, FE meshes (deformed, colored by the
//! field), analytic spheres, line segments and the CFD domain outlines.
//!
//! # Layout of the file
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

use crate::gltf_export::{load_glb_image, srgb_to_linear};
use crate::materials::{MaterialAppearance, UvMode, resolve_texture, resolve_texture_within};
use crate::render::export::{BackendImage, FrameSel, StillBackend, StillExtra, StillOutputs, StillRequest, StillSource, render_still_with};
use crate::render::project::Cam;
use crate::render::scene::RenderScene;
use crate::assemble::Visual;
use ecolor::Color32;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Size above which the export warns (estimated bytes of the `.usda`).
const WARN_BYTES: f64 = 2.0 * 1024.0 * 1024.0 * 1024.0;
/// Size above which the export stops: the text of a time-sampled attribute is built in memory.
const MAX_BYTES: f64 = 12.0 * 1024.0 * 1024.0 * 1024.0;
/// Frames kept in memory between the two passes (bytes of extracted corners).
const CACHE_BYTES: usize = 768 * 1024 * 1024;
/// A group of at most this many spheres of constant count becomes `UsdGeomSphere` prims, else one `UsdGeomPoints`.
const MAX_SPHERE_PRIMS: usize = 16;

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
}

impl Default for UsdOptions {
    fn default() -> Self {
        UsdOptions { fps: None, appearances: HashMap::new(), texture_dir: None, confine_textures: false, lights: true, max_bytes: MAX_BYTES }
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
    let mut o = String::from("[");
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
    fn emit(&self, out: &mut String, ind: &str, decl: &str, meta: &[&str]) -> usize {
        if self.n == 0 {
            return 0;
        }
        let meta_text = |out: &mut String| {
            if !meta.is_empty() {
                out.push_str(" (\n");
                for m in meta {
                    let _ = writeln!(out, "{ind}    {m}");
                }
                let _ = write!(out, "{ind})");
            }
        };
        if self.same {
            let _ = write!(out, "{ind}{decl} = {}", self.first);
            meta_text(out);
            out.push('\n');
            return 0;
        }
        if !meta.is_empty() {
            let _ = write!(out, "{ind}{decl}");
            meta_text(out);
            out.push('\n');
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
        self.tris.values().map(|t| t.c.pos.len() * 32).sum::<usize>() + self.spheres.values().map(|s| s.len() * 48).sum::<usize>() + self.segs.values().map(|s| s.len() * 48).sum::<usize>()
    }
}

fn norm3(v: [f32; 3]) -> Option<[f32; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l > 1e-12 && l.is_finite()).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    norm3([e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]).unwrap_or([0.0, 0.0, 1.0])
}

/// Camera and light of a frame.
fn cam_data(cam: &Cam, light: [f64; 3]) -> CamD {
    let b = [-cam.f[0], -cam.f[1], -cam.f[2]];
    CamD {
        m: [[cam.r[0], cam.r[1], cam.r[2], 0.0], [cam.u[0], cam.u[1], cam.u[2], 0.0], [b[0], b[1], b[2], 0.0], [cam.eye[0], cam.eye[1], cam.eye[2], 1.0]],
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

    fn render_with(&self, scene: &RenderScene, cam: &Cam, _bg: Color32, _req: &StillRequest, _want: &StillOutputs) -> Result<BackendImage, String> {
        let mut tris: BTreeMap<GKey, TriSet> = BTreeMap::new();
        for t in &scene.tris {
            let key = GKey { comp: t.comp, flags: (t.blend as u8) | (u8::from(!t.shade) << 1) };
            let set = tris.entry(key).or_insert_with(|| TriSet { c: Corners::default(), mat: t.mat });
            let p: [[f32; 3]; 3] = [0, 1, 2].map(|k| [t.v[k][0] as f32, t.v[k][1] as f32, t.v[k][2] as f32]);
            let fnrm = face_normal(p[0], p[1], p[2]);
            for k in 0..3 {
                set.c.pos.push(p[k]);
                let n = if t.shade { norm3([t.n[k][0] as f32, t.n[k][1] as f32, t.n[k][2] as f32]).unwrap_or(fnrm) } else { fnrm };
                set.c.nrm.push(n);
                set.c.col.push(t.col[k].to_srgba_unmultiplied());
                set.c.val.push(t.val[k]);
            }
        }
        let mut spheres: BTreeMap<u32, Vec<SphereD>> = BTreeMap::new();
        for s in &scene.spheres {
            spheres.entry(s.comp).or_default().push(SphereD { c: s.center, r: s.radius, col: s.colors[0].to_srgba_unmultiplied() });
        }
        let skip = scene.segs.iter().take_while(|s| is_ground_seg(s)).count();
        let mut segs: BTreeMap<u32, Vec<SegD>> = BTreeMap::new();
        for s in scene.segs.iter().skip(skip) {
            segs.entry(s.id).or_default().push(SegD { a: [s.a[0] as f32, s.a[1] as f32, s.a[2] as f32], b: [s.b[0] as f32, s.b[1] as f32, s.b[2] as f32], half: s.half, rgba: s.rgba });
        }
        let legend = scene.legend.map(|(l, a, b)| (l.to_string(), a, b));
        *self.out.borrow_mut() = Some(FrameData { cam: cam_data(cam, scene.light), tris, spheres, segs, legend });
        Ok(BackendImage { rgba: Vec::new(), project_ms: 0.0, raster_ms: 0.0, spp: 1, info: None, extra: StillExtra::default() })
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
        Plan { n_corners: c.pos.len(), class, dynamic: false, present: 0, col_uniform: true, alpha_uniform: true, any_alpha: false, has_field: false, first_col: c.col.first().copied().unwrap_or([200, 200, 200, 255]) }
    }

    /// Splits the vertices whose corners moved apart in this frame.
    fn refine(&mut self, c: &Corners) {
        let mut ids: HashMap<(u32, [u32; 3]), u32> = HashMap::with_capacity(self.class.len() / 2 + 1);
        for (i, cl) in self.class.iter_mut().enumerate() {
            let next = ids.len() as u32;
            *cl = *ids.entry((*cl, pos_bits(c.pos[i]))).or_insert(next);
        }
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
        let found = if self.confine { resolve_texture_within(path, self.base_dir.as_deref()) } else { resolve_texture(path, self.base_dir.as_deref()) };
        let Some(file) = found else {
            let hint = if self.confine { "textures must lie inside the model folder" } else { "relative paths are taken from the model folder" };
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
            let stem = ident(&file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "texture".into()));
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
#[allow(clippy::too_many_arguments)]
fn material_for(name: &str, comp: u32, first_col: [u8; 4], vertex_color: bool, alpha_from_primvar: bool, tri_mat: Option<(f32, f32)>, opts: &UsdOptions, tex: &mut TexCopier) -> MatDesc {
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
        self.tex.base.is_some() || self.tex.normal.is_some() || self.tex.rough_metal.is_some() || self.tex.opacity.is_some()
    }

    fn write(&self, out: &mut String, prims: &mut usize) {
        let p = format!("/World/Looks/{}", self.name);
        let _ = writeln!(out, "        def Material \"{}\"", self.name);
        *prims += 1;
        if self.transmission > 0.0 {
            let mut t = String::new();
            push_f32(&mut t, self.transmission);
            let mut i = String::new();
            push_f32(&mut i, self.ior);
            let _ = writeln!(out, "        (\n            customData = {{\n                double transmission = {t}\n                double ior = {i}\n            }}\n        )");
        }
        out.push_str("        {\n");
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
            let _ = writeln!(out, "{i2}uniform token info:id = \"UsdPrimvarReader_float3\"\n{i2}string inputs:varname = \"displayColor\"\n{i2}float3 inputs:fallback = (0.8, 0.8, 0.8)\n{i2}float3 outputs:result\n{ind}}}");
            *prims += 1;
        }
        if self.opacity_from_primvar && self.tex.opacity.is_none() {
            let _ = writeln!(out, "{ind}def Shader \"OpacityReader\"\n{ind}{{");
            let _ = writeln!(out, "{i2}uniform token info:id = \"UsdPrimvarReader_float\"\n{i2}string inputs:varname = \"displayOpacity\"\n{i2}float inputs:fallback = 1\n{i2}float outputs:result\n{ind}}}");
            *prims += 1;
        }
        if uv_reader {
            let _ = writeln!(out, "{ind}def Shader \"StReader\"\n{ind}{{");
            let _ = writeln!(out, "{i2}uniform token info:id = \"UsdPrimvarReader_float2\"\n{i2}string inputs:varname = \"st\"\n{i2}float2 inputs:fallback = (0, 0)\n{i2}float2 outputs:result\n{ind}}}");
            *prims += 1;
        }
        let tex_shader = |out: &mut String, prims: &mut usize, name: &str, file: &str, space: &str, extra: &str, outs: &str| {
            let _ = writeln!(out, "{ind}def Shader \"{name}\"\n{ind}{{");
            let _ = writeln!(out, "{i2}uniform token info:id = \"UsdUVTexture\"\n{i2}asset inputs:file = @{file}@");
            let _ = writeln!(out, "{i2}float2 inputs:st.connect = <{p}/StReader.outputs:result>");
            let _ = writeln!(out, "{i2}token inputs:sourceColorSpace = \"{space}\"\n{i2}token inputs:wrapS = \"repeat\"\n{i2}token inputs:wrapT = \"repeat\"");
            out.push_str(extra);
            out.push_str(outs);
            let _ = writeln!(out, "{ind}}}");
            *prims += 1;
        };
        if let Some(f) = &self.tex.base {
            tex_shader(out, prims, "BaseColorTex", f, "sRGB", "", &format!("{i2}float3 outputs:rgb\n"));
        }
        if let Some(f) = &self.tex.rough_metal {
            tex_shader(out, prims, "RoughMetalTex", f, "raw", "", &format!("{i2}float outputs:g\n{i2}float outputs:b\n"));
        }
        if let Some(f) = &self.tex.normal {
            let extra = format!("{i2}float4 inputs:scale = (2, 2, 2, 1)\n{i2}float4 inputs:bias = (-1, -1, -1, 0)\n");
            tex_shader(out, prims, "NormalTex", f, "raw", &extra, &format!("{i2}float3 outputs:rgb\n"));
        }
        if let Some(f) = &self.tex.opacity {
            tex_shader(out, prims, "OpacityTex", f, "raw", "", &format!("{i2}float outputs:r\n"));
        }
        out.push_str("        }\n");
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
    col: [u8; 4],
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
    if p.is_empty() {
        return v3_list(&[[0.0; 3], [0.0; 3]]);
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for q in p {
        for k in 0..3 {
            if q[k].is_finite() {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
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
    let base = if key.comp == u32::MAX { "Overlay".to_string() } else { comps.get(&key.comp).cloned().unwrap_or_else(|| format!("comp{}", key.comp)) };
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
            Visual::Body { comp, name, .. } | Visual::Mesh { comp, name, .. } => {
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
pub fn export_usda(src: &StillSource, frames: &FrameSel, req: &StillRequest, out: &Path, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<UsdReport, String> {
    export_usda_with(src, frames, req, out, &UsdOptions::default(), progress)
}

/// As [`export_usda`] with options (frame rate, appearances, textures, lights).
pub fn export_usda_with(src: &StillSource, frames: &FrameSel, req: &StillRequest, out: &Path, opts: &UsdOptions, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<UsdReport, String> {
    let sel = frames.resolve(src.frame_count())?;
    let nf = sel.len();
    if req.width == 0 || req.height == 0 {
        return Err("image size must be positive".to_string());
    }
    if out.as_os_str().is_empty() {
        return Err("no output file".to_string());
    }
    let out_dir: PathBuf = out.parent().filter(|d| !d.as_os_str().is_empty()).map(|d| d.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let total = 2 * nf + 1;
    let cancelled = || "export cancelled".to_string();
    let mut report = UsdReport::default();
    for w in &src.warnings {
        report.warnings.push(w.clone());
    }
    if src.has_cfd() {
        report.warnings.push("CFD volumes, liquid surfaces and domain outlines drawn by the path tracer are not exported".to_string());
    }
    if src.mag_3d.is_some() {
        report.warnings.push("3D magnetics field displays are exported only as far as the raster scene draws them".to_string());
    }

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
    let mut tex = TexCopier { dir: out_dir.clone(), base_dir: opts.texture_dir.clone(), confine: opts.confine_textures, done: HashMap::new(), used: HashSet::new(), files: Vec::new(), created: Vec::new(), warnings: Vec::new(), keep: false };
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
            col: [200, 200, 200, 255],
            mat: None,
        });
    }
    let mut segs: Vec<SegState> = Vec::new();
    for id in seg_ids.keys() {
        let key = GKey { comp: *id, flags: 0 };
        let name = geo_names.unique(&format!("{}_lines", group_name(&comps, key, "")));
        segs.push(SegState { id: *id, name, points: Series::new(), counts: Series::new(), width: None, col: [60, 60, 60, 255] });
    }
    if est_bytes > opts.max_bytes {
        return Err(format!("the estimated size of the .usda is {:.1} GB, above the limit of {:.1} GB: export fewer frames (--frames first:last:step) or a smaller model", est_bytes / 1e9, opts.max_bytes / 1e9));
    }
    if est_bytes > WARN_BYTES {
        report.warnings.push(format!("the .usda will be about {:.1} GB: consider fewer frames (--frames first:last:step)", est_bytes / 1e9));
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
                return Err("the scene changed between the two passes of the export (a non-deterministic extraction)".to_string());
            }
            if ms.mat.is_none()
                && let Some(t) = ts
            {
                let vertex_color = !ms.plan.col_uniform || ms.plan.has_field;
                let alpha_primvar = !ms.plan.alpha_uniform;
                ms.mat = Some(material_for(&mat_names.unique(&ms.name), ms.key.comp, ms.plan.first_col, vertex_color, alpha_primvar, t.mat, opts, &mut tex));
                ms.field_label = fd.legend.as_ref().filter(|_| ms.plan.has_field).map(|l| if l.0 == "\u{1}field" { if src.field_name.is_empty() { "field".to_string() } else { src.field_name.clone() } } else { l.0.clone() });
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
                    let (mode, scale) = opts.appearances.get(&ms.key.comp).map_or((UvMode::Auto, 0.1), |a| (a.uv_mode, a.uv_scale));
                    if mode == UvMode::Uv {
                        report.warnings.push(format!("'{}': uv_mode is Uv but the scene has no texture coordinates: the textures are not mapped", ms.name));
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
                ss.mat = Some(material_for(&mat_names.unique(&ss.name), ss.comp, s0.col, false, false, None, opts, &mut tex));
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
                let pts: Vec<[f32; 3]> = list.map_or_else(Vec::new, |l| l.iter().map(|s| [s.c[0] as f32, s.c[1] as f32, s.c[2] as f32]).collect());
                let w: Vec<f32> = list.map_or_else(Vec::new, |l| l.iter().map(|s| 2.0 * s.r as f32).collect());
                ss.points.push(v3_list(&pts));
                ss.widths.push(f_list(&w));
            }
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
                let depth = list.iter().take(64).map(|s| {
                    let m = [(s.a[0] + s.b[0]) as f64 * 0.5, (s.a[1] + s.b[1]) as f64 * 0.5, (s.a[2] + s.b[2]) as f64 * 0.5];
                    ((m[0] - cam.eye[0]) * cam.fwd[0] + (m[1] - cam.eye[1]) * cam.fwd[1] + (m[2] - cam.eye[2]) * cam.fwd[2]).max(1e-6)
                }).sum::<f64>() / list.len().min(64) as f64;
                let w = if cam.ortho { 2.0 * mean_half / cam.ortho_scale.max(1e-9) } else { 2.0 * mean_half * depth / cam.focal.max(1e-9) };
                sg.width = Some(w.max(1e-6) as f32);
            }
        }
    }
    if !progress(2 * nf, total) {
        return Err(cancelled());
    }

    // ---- write
    let mut samples = 0usize;
    let mut prims = 0usize;
    let mut text = String::with_capacity(1 << 20);
    text.push_str("#usda 1.0\n(\n");
    text.push_str("    defaultPrim = \"World\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n");
    let mut f = String::new();
    push_f64(&mut f, fps);
    let _ = writeln!(text, "    timeCodesPerSecond = {f}\n    framesPerSecond = {f}");
    let _ = writeln!(text, "    startTimeCode = 0\n    endTimeCode = {}", nf.saturating_sub(1));
    let _ = writeln!(text, "    doc = {}", usd_str(&format!("OpenMultiPhysics scene '{}': {} frame(s)", src.name, nf)));
    text.push_str("    customLayerData = {\n");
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
    text.push_str("    }\n)\n\n");
    text.push_str("def Xform \"World\"\n{\n");
    prims += 1;

    // materials
    text.push_str("    def Scope \"Looks\"\n    {\n");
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
    text.push_str("    }\n\n");

    // geometry
    text.push_str("    def Xform \"Geometry\"\n    {\n");
    prims += 1;
    let i1 = "        ";
    let i2 = "            ";
    for ms in &meshes {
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
                let _ = writeln!(text, "{i2}float[] primvars:displayOpacity = [{a}] (\n{i2}    interpolation = \"constant\"\n{i2})");
            } else {
                samples += ms.opacity.emit(&mut text, i2, "float[] primvars:displayOpacity", &["interpolation = \"vertex\""]);
            }
        }
        if ms.plan.has_field {
            samples += ms.field.emit(&mut text, i2, "float[] primvars:field", &["interpolation = \"vertex\""]);
        }
        if let Some(uv) = &ms.uv {
            let _ = writeln!(text, "{i2}texCoord2f[] primvars:st = {uv} (\n{i2}    interpolation = \"faceVarying\"\n{i2})");
        }
        let _ = writeln!(text, "{i2}uniform token subdivisionScheme = \"none\"\n{i2}uniform bool doubleSided = true");
        let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
        let _ = writeln!(text, "{i1}}}");
    }
    for ss in &spheres {
        let Some(mat) = &ss.mat else { continue };
        let col = c3(lin3(ss.col));
        if ss.as_prims {
            for i in 0..ss.count {
                let _ = writeln!(text, "{i1}def Sphere \"{}_{}\" (\n{i2}prepend apiSchemas = [\"MaterialBindingAPI\"]\n{i1})\n{i1}{{", ss.name, i);
                prims += 1;
                samples += ss.radii[i].emit(&mut text, i2, "double radius", &[]);
                samples += ss.positions[i].emit(&mut text, i2, "double3 xformOp:translate", &[]);
                let _ = writeln!(text, "{i2}uniform token[] xformOpOrder = [\"xformOp:translate\"]");
                let _ = writeln!(text, "{i2}color3f[] primvars:displayColor = [{col}]");
                let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
                let _ = writeln!(text, "{i1}}}");
            }
        } else {
            let _ = writeln!(text, "{i1}def Points \"{}\" (\n{i2}prepend apiSchemas = [\"MaterialBindingAPI\"]\n{i1})\n{i1}{{", ss.name);
            prims += 1;
            samples += ss.points.emit(&mut text, i2, "point3f[] points", &[]);
            samples += ss.widths.emit(&mut text, i2, "float[] widths", &[]);
            let _ = writeln!(text, "{i2}color3f[] primvars:displayColor = [{col}] (\n{i2}    interpolation = \"constant\"\n{i2})");
            let _ = writeln!(text, "{i2}rel material:binding = </World/Looks/{}>", mat.name);
            let _ = writeln!(text, "{i1}}}");
        }
    }
    for sg in &segs {
        let _ = writeln!(text, "{i1}def BasisCurves \"{}\"\n{i1}{{", sg.name);
        prims += 1;
        let _ = writeln!(text, "{i2}uniform token type = \"linear\"\n{i2}uniform token wrap = \"nonperiodic\"");
        samples += sg.counts.emit(&mut text, i2, "int[] curveVertexCounts", &[]);
        samples += sg.points.emit(&mut text, i2, "point3f[] points", &[]);
        let mut w = String::new();
        push_f32(&mut w, sg.width.unwrap_or(0.002));
        let _ = writeln!(text, "{i2}float[] widths = [{w}] (\n{i2}    interpolation = \"constant\"\n{i2})");
        let _ = writeln!(text, "{i2}color3f[] primvars:displayColor = [{}] (\n{i2}    interpolation = \"constant\"\n{i2})", c3(lin3(sg.col)));
        let _ = writeln!(text, "{i1}}}");
    }
    text.push_str("    }\n\n");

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
            let _ = writeln!(text, "{i1}token projection = \"orthographic\"\n{i1}float horizontalAperture = {a}\n{i1}float verticalAperture = {b}");
        } else {
            // the sensor ratio gives the field of view: aperture / focal length = view size / focal length in pixels
            let focal = 50.0;
            let mut a = String::new();
            push_f64(&mut a, focal * c0.w / c0.focal.max(1e-9));
            let mut b = String::new();
            push_f64(&mut b, focal * c0.h / c0.focal.max(1e-9));
            let _ = writeln!(text, "{i1}token projection = \"perspective\"\n{i1}float focalLength = {focal}\n{i1}float horizontalAperture = {a}\n{i1}float verticalAperture = {b}");
        }
        let far = cam_far(&cam0, &meshes).max(100.0);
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
        let _ = writeln!(text, "{i1}def DomeLight \"Dome\"\n{i1}{{\n{i2}float inputs:intensity = 0.6\n{i2}color3f inputs:color = (1, 1, 1)\n{i1}}}");
        let _ = writeln!(text, "{i1}def DistantLight \"Sun\"\n{i1}{{\n{i2}float inputs:intensity = 3\n{i2}float inputs:angle = 0.53\n{i2}color3f inputs:color = (1, 0.98, 0.95)\n{i2}matrix4d xformOp:transform = {}\n{i2}uniform token[] xformOpOrder = [\"xformOp:transform\"]\n{i1}}}", matrix_text(&m));
        prims += 2;
        text.push_str("    }\n");
    }
    text.push_str("}\n");

    if (text.len() as f64) > WARN_BYTES {
        report.warnings.push(format!("the .usda is {:.1} GB", text.len() as f64 / 1e9));
    }
    // written under a temporary name and renamed, so a failed write leaves no half file (the textures go with it)
    crate::gltf_export::write_atomic(out, text.as_bytes())?;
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
        let nums: Vec<f64> = ext.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E')).filter_map(|t| t.parse::<f64>().ok()).collect();
        if nums.len() == 6 {
            for corner in 0..8 {
                let p = [nums[if corner & 1 == 0 { 0 } else { 3 }], nums[if corner & 2 == 0 { 1 } else { 4 }], nums[if corner & 4 == 0 { 2 } else { 5 }]];
                let d = ((p[0] - cam.eye[0]).powi(2) + (p[1] - cam.eye[1]).powi(2) + (p[2] - cam.eye[2]).powi(2)).sqrt();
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
    matches!(ch.next(), Some(c) if c.is_ascii_alphabetic() || c == '_') && ch.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The numbers of the text inside the first `[ ... ]` of `s` (no nesting needed: tuples are flattened).
fn nums_in(s: &str) -> Vec<f64> {
    s.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')).filter_map(|t| t.parse::<f64>().ok()).collect()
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
            } else if let Some(o) = open.pop()
                && o.ty == "Mesh"
            {
                check_mesh(&o.path, &o.attrs, frames, &mut res.errors);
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
    let (Some(counts), Some(indices), Some(points)) = (get("faceVertexCounts"), get("faceVertexIndices"), get("points")) else {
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
        Visual::Body { id: 0, comp: 1, shape: 0, dims: [0.2, 0.1, 0.05], offset: [0.0; 3], color: [200, 120, 60], name: "box".into(), surf: None },
        Visual::Body { id: 1, comp: 2, shape: 1, dims: [0.05, 0.0, 0.0], offset: [0.0; 3], color: [60, 120, 200], name: "ball".into(), surf: None },
        Visual::Body {
            id: 2,
            comp: 4,
            shape: 4,
            dims: [0.1; 3],
            offset: [0.0; 3],
            color: [120, 200, 120],
            name: "wedge".into(),
            surf: Some(Arc::new(TriSurf { verts: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], tris: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]] })),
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
                bodies: vec![[0.3 * t, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0], [0.0, 0.4, 0.05 + 0.2 * t, 1.0, 0.0, 0.0, 0.0], [-0.3, 0.0, 0.0, (0.2 * k as f64).cos(), 0.0, 0.0, (0.2 * k as f64).sin()]],
                nodes: vec![[0.5, -0.2, 0.0], [0.8, -0.2, 0.0], [0.8, 0.1, s], [0.5, 0.1, s]],
                ..Default::default()
            }
        })
        .collect();
    let src = StillSource { name: "usd-check".into(), visuals, frames, field_name: String::new(), has_results: true, mag_3d: None, cfd: None, warnings: vec![], appearances: Default::default(), base_dir: None };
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
    appearances.insert(2, MaterialAppearance { color: [180, 220, 240, 255], metallic: 0.0, roughness: 0.02, transmission: 1.0, ior: 1.5, opacity: 0.45, emissive: [10, 20, 30], emissive_strength: 2.0, ..Default::default() });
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
}
