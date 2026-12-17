//! Pure-Rust binary glTF 2.0 (`.glb`) exporter and self-contained offline WebGL2 HTML 3D viewer.
//!
//! * **glTF 2.0 Binary Writer** ([`GlbScene`], [`GlbMesh`], [`GlbMaterial`], [`write_glb`]) —
//!   emits valid `.glb` archives (magic `0x46546C67`, version `2`, 4-byte aligned
//!   `JSON` chunk padded with `0x20` and `BIN` chunk padded with `0x00`) supporting multiple mesh
//!   nodes, `POSITION` (`VEC3` f32 with exact `min`/`max` bounds), smooth `NORMAL` (`VEC3` f32),
//!   linear vertex `COLOR_0` (`VEC4` f32), `INDICES` (`UNSIGNED_INT`), PBR `metallicRoughness`
//!   materials, and morph-target displacement keyframe animations (`targets` + `animations`).
//!   Materials may also carry `KHR_materials_transmission`, `KHR_materials_ior`,
//!   `KHR_materials_emissive_strength` (+ `emissiveFactor`) and embedded base color, normal and
//!   metallic-roughness textures (PNG / JPEG bytes as image buffer views, one repeat sampler,
//!   `TEXCOORD_0` from the mesh or projected box-wise from the positions). Output without any of these
//!   features is unchanged.
//! * **OpenMultiPhysics Case Exporter** ([`build_glb_scene_from_case`], [`export_case_to_glb`],
//!   [`export_glb_file`]) — converts deformed 3D FE meshes (`Visual::Mesh` with von Mises stress,
//!   temperature, scalar field, electric field, or displacement magnitude coloring) and rigid/CAD
//!   bodies (`Visual::Body` boxes, spheres, cylinders, ellipsoids, and `TriSurf` meshes) into a
//!   `.glb` scene with optional frame animation.
//! * **Shareable Offline HTML 3D Viewer** ([`export_glb_to_html`], [`export_scene_to_html`]) —
//!   embeds the base64-encoded `.glb` inside a single self-contained HTML file with a pure-JS
//!   WebGL2 viewer (orbit, pan, zoom, wireframe toggle, play/pause animation scrubber, and scalar
//!   colorbar legend; zero external CDN dependencies).

use crate::assemble::{NodeSrc, Visual};
use crate::materials::{MaterialAppearance, UvMode, resolve_texture, resolve_texture_within};
use crate::model::base64_encode;
use crate::run::{CaseResult, Snapshot};
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// glTF 2.0 constants
const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;
const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;

// --------------------------------------------------------------------------- colormaps

/// Scientific colormaps for scalar field vertex coloring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Colormap {
    #[default]
    Turbo,
    Viridis,
    Coolwarm,
    Plasma,
}

impl Colormap {
    pub fn name(self) -> &'static str {
        self.to_unified().name()
    }

    /// Converts to the unified [`crate::colormap::Colormap`] enum.
    pub fn to_unified(self) -> crate::colormap::Colormap {
        match self {
            Colormap::Turbo => crate::colormap::Colormap::Turbo,
            Colormap::Viridis => crate::colormap::Colormap::Viridis,
            Colormap::Coolwarm => crate::colormap::Colormap::Coolwarm,
            Colormap::Plasma => crate::colormap::Colormap::Plasma,
        }
    }
}

impl From<Colormap> for crate::colormap::Colormap {
    fn from(c: Colormap) -> Self {
        c.to_unified()
    }
}

/// Samples a colormap at normalized parameter `t` in `[0, 1]`, returning sRGB `[r, g, b]` in `[0, 1]`.
pub fn sample_colormap_srgb(cmap: Colormap, t: f32) -> [f32; 3] {
    crate::colormap::eval_srgb(cmap.to_unified(), t as f64)
}

/// Converts an sRGB color channel in `[0, 1]` to linear light space (glTF 2.0 `COLOR_0` convention).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    crate::colormap::srgb_to_linear(c)
}

/// Samples a colormap into linear RGBA `[r, g, b, 1.0]` for glTF 2.0 `COLOR_0` attributes.
pub fn sample_colormap_linear(cmap: Colormap, t: f32) -> [f32; 4] {
    crate::colormap::eval_linear(cmap.to_unified(), t as f64)
}

// --------------------------------------------------------------------------- scene data structures

/// An encoded image of a [`GlbMaterial`] texture (PNG or JPEG bytes, embedded as they are).
#[derive(Clone, Debug, PartialEq)]
pub struct GlbImage {
    pub name: String,
    /// `"image/png"` or `"image/jpeg"`
    pub mime: &'static str,
    pub bytes: Vec<u8>,
}

/// Texture maps of a [`GlbMaterial`] (glTF packing: metallic-roughness has G = roughness, B = metallic).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlbTextures {
    pub base_color: Option<Arc<GlbImage>>,
    pub normal: Option<Arc<GlbImage>>,
    pub metallic_roughness: Option<Arc<GlbImage>>,
}

impl GlbTextures {
    fn any(&self) -> bool {
        self.base_color.is_some() || self.normal.is_some() || self.metallic_roughness.is_some()
    }
}

/// PBR metallic-roughness material properties for a [`GlbMesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlbMaterial {
    pub name: String,
    /// Linear base color factor `[r, g, b, a]` in `[0, 1]`.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub double_sided: bool,
    /// `KHR_materials_transmission` factor in `[0, 1]` (`0`: not written).
    pub transmission: f32,
    /// `KHR_materials_ior` (written when it differs from the glTF default 1.5).
    pub ior: f32,
    /// Linear emissive color `[r, g, b]` in `[0, 1]` (`emissiveFactor`; black: not written).
    pub emissive: [f32; 3],
    /// `KHR_materials_emissive_strength` (written when it differs from 1 and the material is emissive).
    pub emissive_strength: f32,
    /// `alphaMode` is `BLEND` (the base color alpha or the base color texture alpha is coverage).
    pub alpha_blend: bool,
    pub textures: GlbTextures,
    /// where the texture coordinates come from when the mesh has none (see [`UvMode`])
    pub uv_mode: UvMode,
    /// edge of one texture tile of the projected coordinates [m]
    pub uv_scale: f32,
}

impl Default for GlbMaterial {
    fn default() -> Self {
        Self {
            name: "default".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.15,
            roughness: 0.55,
            double_sided: true,
            transmission: 0.0,
            ior: 1.5,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_blend: false,
            textures: GlbTextures::default(),
            uv_mode: UvMode::Auto,
            uv_scale: 0.1,
        }
    }
}

/// One triangle mesh node in a [`GlbScene`].
#[derive(Clone, Debug)]
pub struct GlbMesh {
    pub name: String,
    /// Base-pose vertex positions `[x, y, z]` [m].
    pub positions: Vec<[f32; 3]>,
    /// Optional per-vertex unit normals (auto-computed from triangle faces if empty).
    pub normals: Vec<[f32; 3]>,
    /// Optional linear RGBA vertex colors (`COLOR_0`, must be empty or match `positions.len()`).
    pub colors: Vec<[f32; 4]>,
    /// Triangle index buffer (`3 * n_tris` indices into `positions`).
    pub indices: Vec<u32>,
    /// Optional texture coordinates `TEXCOORD_0` (must be empty or match `positions.len()`); with textures and none given,
    /// they are projected from the positions as the material's [`UvMode`] says.
    pub uvs: Vec<[f32; 2]>,
    pub material: GlbMaterial,
    /// Optional morph-target displacement frames: `morph_frames[k][v] = pos(frame_{k+1}) - pos(frame_0)`.
    /// Each entry must have length `positions.len()`.
    pub morph_frames: Vec<Vec<[f32; 3]>>,
}

/// Complete 3D scene ready for `.glb` serialization and HTML viewer embedding.
#[derive(Clone, Debug, Default)]
pub struct GlbScene {
    pub name: String,
    pub meshes: Vec<GlbMesh>,
    /// Keyframe timestamps [s] (length `1 + morph_frames.len()` when animated).
    pub frame_times: Vec<f32>,
    /// Optional scalar field display label (e.g. `"von Mises Stress [Pa]"`).
    pub scalar_label: Option<String>,
    /// Optional `(min, max)` scalar range for colorbar rendering in the HTML viewer.
    pub scalar_range: Option<(f32, f32)>,
    pub colormap: Colormap,
    /// what could not be exported as asked (a missing or unreadable texture)
    pub warnings: Vec<String>,
}

/// Scalar field selector for FE mesh coloring and custom glTF 2.0 vertex attributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GlbScalarField {
    /// Automatically pick the richest available field (von Mises stress > temperature > electric field > scalar > displacement).
    #[default]
    Auto,
    /// Element-averaged von Mises equivalent stress [Pa].
    VonMisesStress,
    /// Nodal multiphysics temperature [K].
    Temperature,
    /// Element-averaged electric field magnitude |E| [V/m].
    ElectricField,
    /// Nodal scalar field (`Snapshot::field`).
    ScalarField,
    /// Nodal displacement magnitude |u| [m].
    Displacement,
    /// Element-averaged equivalent plastic strain [-].
    PlasticStrain,
}

impl GlbScalarField {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "stress" | "vm" | "von_mises" | "von_mises_stress" => Some(Self::VonMisesStress),
            "temp" | "temperature" | "t" => Some(Self::Temperature),
            "efield" | "e" | "electric_field" => Some(Self::ElectricField),
            "scalar" | "field" => Some(Self::ScalarField),
            "disp" | "displacement" | "u" => Some(Self::Displacement),
            "plastic" | "plastic_strain" | "peeq" => Some(Self::PlasticStrain),
            _ => None,
        }
    }

    pub fn attr_key(self) -> &'static str {
        match self {
            Self::Auto => "_OMP_SCALAR_AUTO",
            Self::VonMisesStress => "_OMP_SCALAR_VON_MISES_STRESS_PA",
            Self::Temperature => "_OMP_SCALAR_TEMPERATURE_K",
            Self::ElectricField => "_OMP_SCALAR_ELECTRIC_FIELD_VM",
            Self::ScalarField => "_OMP_SCALAR_FIELD",
            Self::Displacement => "_OMP_SCALAR_DISPLACEMENT_M",
            Self::PlasticStrain => "_OMP_SCALAR_PLASTIC_STRAIN",
        }
    }
}

/// Extended options for [`build_glb_scene_from_case_ext`], [`export_case_to_glb_ext`], and
/// [`export_glb_file_ext`], adding modal shape index selection and multi-scalar field selection /
/// attachment while preserving [`GlbOptions`] source compatibility.
#[derive(Clone, Debug, Default)]
pub struct GlbExtendedOptions {
    pub base: GlbOptions,
    /// Optional 0-based modal shape index (`0..res.modes.len()`); `None` uses `res.frames` (or mode `0` if modal-only).
    pub mode_index: Option<usize>,
    /// Primary scalar field used to drive vertex `COLOR_0` coloring.
    pub scalar_field: GlbScalarField,
    /// Additional scalar fields attached to each FE primitive as custom glTF 2.0 `SCALAR` attributes (`_OMP_SCALAR_*`).
    pub extra_scalar_fields: Vec<GlbScalarField>,
    /// When `true`, attaches every available scalar field on each FE mesh as a custom glTF 2.0 vertex attribute.
    pub attach_all_scalars: bool,
}

impl From<GlbOptions> for GlbExtendedOptions {
    fn from(base: GlbOptions) -> Self {
        Self { base, ..Default::default() }
    }
}

/// Options for converting an OpenMultiPhysics [`CaseResult`] into a glTF 2.0 `.glb` scene.
#[derive(Clone, Debug)]
pub struct GlbOptions {
    /// Specific snapshot frame index to export for static mode (`None` = last frame).
    pub frame: Option<usize>,
    /// Export morph-target keyframe animation across frames when multiple frames exist.
    pub animate: bool,
    /// Maximum number of animation frames (evenly subsampled when `frames.len() > max_frames`).
    pub max_frames: usize,
    /// Deformation amplification factor relative to frame 0 (`1.0` = true scale).
    pub displacement_scale: f32,
    /// Colormap for scalar fields on FE meshes.
    pub colormap: Colormap,
    /// Include rigid bodies and CAD `TriSurf` shapes (`Visual::Body`).
    pub include_bodies: bool,
    /// Include finite-element meshes (`Visual::Mesh`).
    pub include_fe: bool,
    /// Material appearances by `Component::id` ([`crate::materials::component_appearances`]): base color, metallic, roughness,
    /// transmission, index of refraction, emission and textures of the bodies and parts (empty: the visual colors only).
    pub appearances: HashMap<u32, MaterialAppearance>,
    /// folder of the model, for relative texture paths ([`resolve_texture`])
    pub texture_dir: Option<PathBuf>,
    /// accept only texture files inside `texture_dir` ([`resolve_texture_within`]); for paths that come from tool calls
    pub confine_textures: bool,
}

impl Default for GlbOptions {
    fn default() -> Self {
        Self {
            frame: None,
            animate: false,
            max_frames: 24,
            displacement_scale: 1.0,
            colormap: Colormap::Turbo,
            include_bodies: true,
            include_fe: true,
            appearances: HashMap::new(),
            texture_dir: None,
            confine_textures: false,
        }
    }
}

// --------------------------------------------------------------------------- geometry & normal helpers

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Computes area-weighted smooth vertex normals from positions and triangle indices.
pub fn compute_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        for &idx in &[i0, i1, i2] {
            normals[idx][0] += n[0];
            normals[idx][1] += n[1];
            normals[idx][2] += n[2];
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-12 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 0.0, 1.0];
        }
    }
    normals
}

fn vec3_bounds(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            let v = sanitize_f32(p[k]);
            bmin[k] = bmin[k].min(v);
            bmax[k] = bmax[k].max(v);
        }
    }
    if !bmin[0].is_finite() { ([0.0; 3], [0.0; 3]) } else { (bmin, bmax) }
}

// --------------------------------------------------------------------------- binary glTF 2.0 writer

struct BinBuilder {
    buf: Vec<u8>,
    views: Vec<JsonValue>,
    accessors: Vec<JsonValue>,
}

impl BinBuilder {
    fn new() -> Self {
        Self { buf: Vec::new(), views: Vec::new(), accessors: Vec::new() }
    }

    fn align4(&mut self) {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn push_vec3_f32(&mut self, data: &[[f32; 3]], target: Option<u32>, with_bounds: bool) -> usize {
        self.align4();
        let byte_offset = self.buf.len();
        self.buf.reserve(data.len() * 12);
        for p in data {
            for &c in p {
                self.buf.extend_from_slice(&sanitize_f32(c).to_le_bytes());
            }
        }
        let byte_length = self.buf.len() - byte_offset;
        let view_idx = self.views.len();
        let mut view = json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
        });
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.views.push(view);

        let acc_idx = self.accessors.len();
        let mut acc = json!({
            "bufferView": view_idx,
            "byteOffset": 0,
            "componentType": COMP_FLOAT,
            "count": data.len(),
            "type": "VEC3",
        });
        if with_bounds {
            let (bmin, bmax) = vec3_bounds(data);
            acc["min"] = json!([bmin[0], bmin[1], bmin[2]]);
            acc["max"] = json!([bmax[0], bmax[1], bmax[2]]);
        }
        self.accessors.push(acc);
        acc_idx
    }

    fn push_vec4_f32(&mut self, data: &[[f32; 4]], target: Option<u32>) -> usize {
        self.align4();
        let byte_offset = self.buf.len();
        self.buf.reserve(data.len() * 16);
        for p in data {
            for &c in p {
                self.buf.extend_from_slice(&sanitize_f32(c).to_le_bytes());
            }
        }
        let byte_length = self.buf.len() - byte_offset;
        let view_idx = self.views.len();
        let mut view = json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
        });
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.views.push(view);

        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view_idx,
            "byteOffset": 0,
            "componentType": COMP_FLOAT,
            "count": data.len(),
            "type": "VEC4",
        }));
        acc_idx
    }

    fn push_vec2_f32(&mut self, data: &[[f32; 2]]) -> usize {
        self.align4();
        let byte_offset = self.buf.len();
        self.buf.reserve(data.len() * 8);
        for p in data {
            for &c in p {
                self.buf.extend_from_slice(&sanitize_f32(c).to_le_bytes());
            }
        }
        let byte_length = self.buf.len() - byte_offset;
        let view_idx = self.views.len();
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": TARGET_ARRAY_BUFFER,
        }));
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view_idx,
            "byteOffset": 0,
            "componentType": COMP_FLOAT,
            "count": data.len(),
            "type": "VEC2",
        }));
        acc_idx
    }

    /// Embeds encoded image bytes (a buffer view without `target`); returns the view index.
    fn push_image_bytes(&mut self, bytes: &[u8]) -> usize {
        self.align4();
        let byte_offset = self.buf.len();
        self.buf.extend_from_slice(bytes);
        let view_idx = self.views.len();
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": bytes.len(),
        }));
        view_idx
    }

    fn push_scalar_f32(&mut self, data: &[f32], with_bounds: bool) -> usize {
        self.align4();
        let byte_offset = self.buf.len();
        self.buf.reserve(data.len() * 4);
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in data {
            let v = sanitize_f32(v);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        let byte_length = self.buf.len() - byte_offset;
        let view_idx = self.views.len();
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
        }));

        let acc_idx = self.accessors.len();
        let mut acc = json!({
            "bufferView": view_idx,
            "byteOffset": 0,
            "componentType": COMP_FLOAT,
            "count": data.len(),
            "type": "SCALAR",
        });
        if with_bounds && min_v.is_finite() {
            acc["min"] = json!([min_v]);
            acc["max"] = json!([max_v]);
        }
        self.accessors.push(acc);
        acc_idx
    }

    fn push_indices_u32(&mut self, data: &[u32]) -> usize {
        self.align4();
        let byte_offset = self.buf.len();
        self.buf.reserve(data.len() * 4);
        for &idx in data {
            self.buf.extend_from_slice(&idx.to_le_bytes());
        }
        let byte_length = self.buf.len() - byte_offset;
        let view_idx = self.views.len();
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": TARGET_ELEMENT_ARRAY_BUFFER,
        }));

        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": view_idx,
            "byteOffset": 0,
            "componentType": COMP_UNSIGNED_INT,
            "count": data.len(),
            "type": "SCALAR",
        }));
        acc_idx
    }
}

/// Texture table of a glTF document: images (embedded), textures (all with the one repeat sampler), keyed by the image object.
#[derive(Default)]
struct TexTable {
    images: Vec<JsonValue>,
    textures: Vec<JsonValue>,
    by_image: HashMap<usize, usize>,
}

impl TexTable {
    /// The texture index of `img`, adding its bytes to the binary buffer on first use.
    fn texture(&mut self, bb: &mut BinBuilder, img: &Arc<GlbImage>) -> usize {
        let key = Arc::as_ptr(img) as usize;
        if let Some(&t) = self.by_image.get(&key) {
            return t;
        }
        let view = bb.push_image_bytes(&img.bytes);
        let image_idx = self.images.len();
        self.images.push(json!({ "name": img.name, "mimeType": img.mime, "bufferView": view }));
        let t = self.textures.len();
        self.textures.push(json!({ "sampler": 0, "source": image_idx }));
        self.by_image.insert(key, t);
        t
    }
}

/// Splits the vertices of `mesh` by the dominant axis of the face normal of each triangle and gives them box-projected
/// texture coordinates: the two other coordinates of the base pose divided by `scale` (the mirror image of a face that looks
/// along the negative axis is undone). Normals, colors and morph targets follow the vertices.
fn project_box_uvs_with_src(mesh: &GlbMesh, scale: f32) -> (GlbMesh, Vec<u32>) {
    let scale = if scale.is_finite() && scale > 1e-6 { scale } else { 0.1 };
    let normals = if mesh.normals.len() == mesh.positions.len() {
        mesh.normals.clone()
    } else {
        compute_vertex_normals(&mesh.positions, &mesh.indices)
    };
    let mut remap: HashMap<(u32, u8, bool), u32> = HashMap::new();
    let mut src: Vec<u32> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::with_capacity(mesh.indices.len());
    for tri in mesh.indices.chunks_exact(3) {
        // a triangle that points outside the vertex list has no corners to project: it is dropped
        if tri.iter().any(|&i| i as usize >= mesh.positions.len()) {
            continue;
        }
        let p = |k: usize| mesh.positions[tri[k] as usize];
        let (a, b, c) = (p(0), p(1), p(2));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let ax = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() {
            0
        } else if n[1].abs() >= n[2].abs() {
            1
        } else {
            2
        };
        let neg = n[ax] < 0.0;
        for &vi in tri {
            let idx = *remap.entry((vi, ax as u8, neg)).or_insert_with(|| {
                let q = mesh.positions[vi as usize];
                let (u, v) = match ax {
                    0 => (q[1], q[2]),
                    1 => (q[0], q[2]),
                    _ => (q[0], q[1]),
                };
                let u = if neg { -u } else { u };
                src.push(vi);
                uvs.push([u / scale, v / scale]);
                (src.len() - 1) as u32
            });
            indices.push(idx);
        }
    }
    let take3 = |v: &Vec<[f32; 3]>| -> Vec<[f32; 3]> {
        if v.len() == mesh.positions.len() { src.iter().map(|&i| v[i as usize]).collect() } else { Vec::new() }
    };
    let out_mesh = GlbMesh {
        name: mesh.name.clone(),
        positions: take3(&mesh.positions),
        normals: src.iter().map(|&i| normals[i as usize]).collect(),
        colors: if mesh.colors.len() == mesh.positions.len() {
            src.iter().map(|&i| mesh.colors[i as usize]).collect()
        } else {
            Vec::new()
        },
        indices,
        uvs,
        material: mesh.material.clone(),
        morph_frames: mesh.morph_frames.iter().map(|f| take3(f)).collect(),
    };
    (out_mesh, src)
}

/// The glTF material object of `m`; textures go through `tex`.
fn gltf_material_json(
    m: &GlbMaterial,
    bb: &mut BinBuilder,
    tex: &mut TexTable,
    used: &mut Vec<&'static str>,
) -> JsonValue {
    let mut pbr = json!({
        "baseColorFactor": [
            sanitize_f32(m.base_color[0]),
            sanitize_f32(m.base_color[1]),
            sanitize_f32(m.base_color[2]),
            sanitize_f32(m.base_color[3]),
        ],
        "metallicFactor": sanitize_f32(m.metallic).clamp(0.0, 1.0),
        "roughnessFactor": sanitize_f32(m.roughness).clamp(0.0, 1.0),
    });
    let mut mat = json!({
        "name": m.name,
        "doubleSided": m.double_sided,
    });
    if let Some(img) = &m.textures.base_color {
        pbr["baseColorTexture"] = json!({ "index": tex.texture(bb, img), "texCoord": 0 });
    }
    if let Some(img) = &m.textures.metallic_roughness {
        pbr["metallicRoughnessTexture"] = json!({ "index": tex.texture(bb, img), "texCoord": 0 });
    }
    if let Some(img) = &m.textures.normal {
        mat["normalTexture"] = json!({ "index": tex.texture(bb, img), "texCoord": 0 });
    }
    mat["pbrMetallicRoughness"] = pbr;
    if m.alpha_blend && m.transmission <= 0.0 {
        mat["alphaMode"] = json!("BLEND");
    }
    let em = m.emissive.map(|c| sanitize_f32(c).clamp(0.0, 1.0));
    let emissive = em.iter().any(|&c| c > 0.0);
    if emissive {
        mat["emissiveFactor"] = json!(em);
    }
    let mut ext = serde_json::Map::new();
    let mut note = |name: &'static str| {
        if !used.contains(&name) {
            used.push(name);
        }
    };
    if m.transmission > 0.0 {
        ext.insert(
            "KHR_materials_transmission".into(),
            json!({ "transmissionFactor": sanitize_f32(m.transmission).clamp(0.0, 1.0) }),
        );
        note("KHR_materials_transmission");
    }
    if m.ior.is_finite() && (m.ior - 1.5).abs() > 1e-6 {
        ext.insert("KHR_materials_ior".into(), json!({ "ior": m.ior.max(1.0) }));
        note("KHR_materials_ior");
    }
    if emissive && m.emissive_strength.is_finite() && (m.emissive_strength - 1.0).abs() > 1e-6 {
        ext.insert(
            "KHR_materials_emissive_strength".into(),
            json!({ "emissiveStrength": m.emissive_strength.max(0.0) }),
        );
        note("KHR_materials_emissive_strength");
    }
    if !ext.is_empty() {
        mat["extensions"] = JsonValue::Object(ext);
    }
    mat
}

/// Serializes a [`GlbScene`] into a valid binary glTF 2.0 (`.glb`) byte vector.
pub fn write_glb(scene: &GlbScene) -> Result<Vec<u8>, String> {
    write_glb_with_scalars(scene, &[])
}

/// Serializes a [`GlbScene`] with optional per-mesh custom scalar vertex attributes
/// (`mesh_scalars[mesh_idx] = Vec<(attr_key, label, values)>`, embedded as glTF 2.0 `SCALAR`
/// accessors with `min`/`max` bounds and catalogued in `scenes[0].extras.scalarFields`).
pub fn write_glb_with_scalars(
    scene: &GlbScene,
    mesh_scalars: &[Vec<(String, String, Vec<f32>)>],
) -> Result<Vec<u8>, String> {
    if scene.meshes.is_empty() {
        return Err("cannot write GLB: scene contains no meshes".into());
    }

    let mut bb = BinBuilder::new();
    let mut gltf_meshes: Vec<JsonValue> = Vec::with_capacity(scene.meshes.len());
    let mut gltf_nodes: Vec<JsonValue> = Vec::with_capacity(scene.meshes.len());
    let mut gltf_materials: Vec<JsonValue> = Vec::with_capacity(scene.meshes.len());
    let mut anim_samplers: Vec<JsonValue> = Vec::new();
    let mut anim_channels: Vec<JsonValue> = Vec::new();
    let mut tex = TexTable::default();
    let mut ext_used: Vec<&'static str> = Vec::new();
    let mut scalar_catalog: Vec<JsonValue> = Vec::new();

    // Shared keyframe timestamp accessor if animated
    let time_acc = if scene.frame_times.len() >= 2 && scene.meshes.iter().any(|m| !m.morph_frames.is_empty()) {
        let t0 = scene.frame_times[0];
        let rel_times: Vec<f32> = scene.frame_times.iter().map(|&t| (t - t0).max(0.0)).collect();
        Some(bb.push_scalar_f32(&rel_times, true))
    } else {
        None
    };

    for (mi, mesh) in scene.meshes.iter().enumerate() {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let orig_n_verts = mesh.positions.len();
        // a textured mesh without usable UVs gets box-projected ones (its vertices are split along the projection seams)
        let projected;
        let mut src_remap: Option<Vec<u32>> = None;
        let mesh = {
            let m = &mesh.material;
            let textured = m.textures.any();
            let have_uv = mesh.uvs.len() == mesh.positions.len();
            let project = textured
                && match m.uv_mode {
                    UvMode::Auto => !have_uv,
                    UvMode::Triplanar => true,
                    UvMode::Uv => false,
                };
            if project {
                let (pm, remap) = project_box_uvs_with_src(mesh, m.uv_scale);
                projected = pm;
                src_remap = Some(remap);
                &projected
            } else {
                mesh
            }
        };
        let n_verts = mesh.positions.len();
        if !mesh.colors.is_empty() && mesh.colors.len() != n_verts {
            return Err(format!(
                "mesh '{}': COLOR_0 length ({}) != POSITION length ({n_verts})",
                mesh.name,
                mesh.colors.len()
            ));
        }
        if !mesh.uvs.is_empty() && mesh.uvs.len() != n_verts {
            return Err(format!(
                "mesh '{}': TEXCOORD_0 length ({}) != POSITION length ({n_verts})",
                mesh.name,
                mesh.uvs.len()
            ));
        }

        let normals = if mesh.normals.len() == n_verts {
            mesh.normals.clone()
        } else {
            compute_vertex_normals(&mesh.positions, &mesh.indices)
        };

        let pos_acc = bb.push_vec3_f32(&mesh.positions, Some(TARGET_ARRAY_BUFFER), true);
        let norm_acc = bb.push_vec3_f32(&normals, Some(TARGET_ARRAY_BUFFER), false);
        let idx_acc = bb.push_indices_u32(&mesh.indices);

        let mut attrs = json!({
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
        });
        if !mesh.colors.is_empty() {
            let col_acc = bb.push_vec4_f32(&mesh.colors, Some(TARGET_ARRAY_BUFFER));
            attrs["COLOR_0"] = json!(col_acc);
        }
        if !mesh.uvs.is_empty() {
            let uv_acc = bb.push_vec2_f32(&mesh.uvs);
            attrs["TEXCOORD_0"] = json!(uv_acc);
        }
        if let Some(extras_for_mesh) = mesh_scalars.get(mi) {
            for (attr_key, label, vals) in extras_for_mesh {
                if vals.len() != orig_n_verts {
                    continue;
                }
                let remapped: Vec<f32>;
                let slice: &[f32] = if let Some(ref remap) = src_remap {
                    remapped = remap.iter().map(|&idx| vals[idx as usize]).collect();
                    &remapped
                } else {
                    vals.as_slice()
                };
                let sc_acc = bb.push_scalar_f32(slice, true);
                let key = if attr_key.starts_with('_') { attr_key.clone() } else { format!("_{attr_key}") };
                attrs[&key] = json!(sc_acc);
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in slice {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                scalar_catalog.push(json!({
                    "mesh": if mesh.name.is_empty() { format!("mesh_{mi}") } else { mesh.name.clone() },
                    "attribute": key,
                    "label": label,
                    "accessor": sc_acc,
                    "range": if lo.is_finite() { json!([sanitize_f32(lo), sanitize_f32(hi)]) } else { json!([0.0, 0.0]) },
                }));
            }
        }

        let mat_idx = gltf_materials.len();
        gltf_materials.push(gltf_material_json(&mesh.material, &mut bb, &mut tex, &mut ext_used));

        let mut prim = json!({
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx,
            "mode": 4, // TRIANGLES
        });

        // Morph targets for keyframe displacement animation
        let mut target_jsons: Vec<JsonValue> = Vec::new();
        for frame_deltas in &mesh.morph_frames {
            if frame_deltas.len() == n_verts {
                let t_acc = bb.push_vec3_f32(frame_deltas, Some(TARGET_ARRAY_BUFFER), true);
                target_jsons.push(json!({ "POSITION": t_acc }));
            }
        }

        let mesh_idx = gltf_meshes.len();
        let node_idx = gltf_nodes.len();
        let n_targets = target_jsons.len();
        if !target_jsons.is_empty() {
            prim["targets"] = JsonValue::Array(target_jsons);
        }
        let mut mesh_obj = json!({
            "name": if mesh.name.is_empty() { format!("mesh_{mi}") } else { mesh.name.clone() },
            "primitives": [prim],
        });

        if n_targets > 0 {
            mesh_obj["weights"] = JsonValue::Array(vec![json!(0.0); n_targets]);

            if let Some(t_acc) = time_acc {
                let n_frames = scene.frame_times.len();
                let mut weights_flat = vec![0.0f32; n_frames * n_targets];
                for f in 1..n_frames {
                    let target_k = (f - 1).min(n_targets - 1);
                    weights_flat[f * n_targets + target_k] = 1.0;
                }
                let out_acc = bb.push_scalar_f32(&weights_flat, false);
                let sampler_idx = anim_samplers.len();
                anim_samplers.push(json!({
                    "input": t_acc,
                    "interpolation": "LINEAR",
                    "output": out_acc,
                }));
                anim_channels.push(json!({
                    "sampler": sampler_idx,
                    "target": {
                        "node": node_idx,
                        "path": "weights",
                    }
                }));
            }
        }

        gltf_meshes.push(mesh_obj);
        gltf_nodes.push(json!({
            "name": if mesh.name.is_empty() { format!("node_{mi}") } else { mesh.name.clone() },
            "mesh": mesh_idx,
        }));
    }

    if gltf_meshes.is_empty() {
        return Err("cannot write GLB: all meshes were empty".into());
    }

    bb.align4();
    let bin_len = bb.buf.len();

    let root_nodes: Vec<usize> = (0..gltf_nodes.len()).collect();
    let mut extras = json!({
        "generator": "OpenMultiPhysics",
        "colormap": scene.colormap.name(),
    });
    if let Some(ref lbl) = scene.scalar_label {
        extras["scalarLabel"] = json!(lbl);
    }
    if let Some((lo, hi)) = scene.scalar_range {
        extras["scalarRange"] = json!([sanitize_f32(lo), sanitize_f32(hi)]);
    }
    if !scalar_catalog.is_empty() {
        extras["scalarFields"] = JsonValue::Array(scalar_catalog);
    }

    let mut root = json!({
        "asset": {
            "version": "2.0",
            "generator": "OpenMultiPhysics glTF 2.0 Exporter",
        },
        "scene": 0,
        "scenes": [{
            "name": if scene.name.is_empty() { "OpenMultiPhysics" } else { &scene.name },
            "nodes": root_nodes,
            "extras": extras,
        }],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": bb.accessors,
        "bufferViews": bb.views,
        "buffers": [{
            "byteLength": bin_len,
        }],
    });

    if !tex.textures.is_empty() {
        root["images"] = JsonValue::Array(std::mem::take(&mut tex.images));
        root["textures"] = JsonValue::Array(std::mem::take(&mut tex.textures));
        // one sampler for all: linear filtering with mipmaps, repeat (the tiles of the projected coordinates)
        root["samplers"] = json!([{ "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497 }]);
    }
    if !ext_used.is_empty() {
        root["extensionsUsed"] = json!(ext_used);
    }

    if !anim_channels.is_empty() {
        root["animations"] = json!([{
            "name": "Simulation",
            "samplers": anim_samplers,
            "channels": anim_channels,
        }]);
    }

    let mut json_bytes = serde_json::to_vec(&root).map_err(|e| format!("glTF JSON serialization failed: {e}"))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20); // glTF 2.0 requires space padding for JSON chunk
    }

    let total_len = 12 + 8 + json_bytes.len() + if bin_len > 0 { 8 + bin_len } else { 0 };
    if total_len > u32::MAX as usize {
        return Err("GLB exceeds 4 GiB binary format limit".into());
    }

    let mut out = Vec::with_capacity(total_len);
    // 12-byte GLB header
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    // BIN chunk
    if bin_len > 0 {
        out.extend_from_slice(&(bin_len as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bb.buf);
    }

    Ok(out)
}

// --------------------------------------------------------------------------- CaseResult -> GlbScene

fn fe_node_pos(snap: &Snapshot, src: NodeSrc, nodes: &[i32], local: usize) -> [f32; 3] {
    let id = nodes.get(local).copied().unwrap_or(0).max(0) as usize;
    match src {
        NodeSrc::Global => snap.nodes.get(id).copied().unwrap_or([0.0; 3]),
        NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|p| [p[0], p[1], p[2]]).unwrap_or([0.0; 3]),
    }
}

fn transform_by_body(local: [f32; 3], offset: [f64; 3], pose: [f64; 7]) -> [f32; 3] {
    let px = local[0] as f64 + offset[0];
    let py = local[1] as f64 + offset[1];
    let pz = local[2] as f64 + offset[2];
    let (qw, qx, qy, qz) = (pose[3], pose[4], pose[5], pose[6]);
    // Rotate p by unit quaternion q: p' = p + 2*qw*(q_v x p) + 2*(q_v x (q_v x p))
    let tx = 2.0 * (qy * pz - qz * py);
    let ty = 2.0 * (qz * px - qx * pz);
    let tz = 2.0 * (qx * py - qy * px);
    let rx = px + qw * tx + (qy * tz - qz * ty);
    let ry = py + qw * ty + (qz * tx - qx * tz);
    let rz = pz + qw * tz + (qx * ty - qy * tx);
    [(pose[0] + rx) as f32, (pose[1] + ry) as f32, (pose[2] + rz) as f32]
}

fn tessellate_box(size: [f64; 3]) -> (Vec<[f32; 3]>, Vec<u32>) {
    let hx = (0.5 * size[0]) as f32;
    let hy = (0.5 * size[1]) as f32;
    let hz = (0.5 * size[2]) as f32;
    // 24 vertices (4 per face) for crisp shading
    let verts = vec![
        // +Z
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
        // -Z
        [hx, -hy, -hz],
        [-hx, -hy, -hz],
        [-hx, hy, -hz],
        [hx, hy, -hz],
        // +X
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [hx, hy, hz],
        [hx, -hy, hz],
        // -X
        [-hx, hy, -hz],
        [-hx, -hy, -hz],
        [-hx, -hy, hz],
        [-hx, hy, hz],
        // +Y
        [-hx, hy, -hz],
        [-hx, hy, hz],
        [hx, hy, hz],
        [hx, hy, -hz],
        // -Y
        [hx, -hy, -hz],
        [hx, -hy, hz],
        [-hx, -hy, hz],
        [-hx, -hy, -hz],
    ];
    let mut indices = Vec::with_capacity(36);
    for f in 0..6u32 {
        let b = f * 4;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (verts, indices)
}

fn tessellate_ellipsoid(semi: [f64; 3], rings: usize, segs: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let (rx, ry, rz) = (semi[0] as f32, semi[1] as f32, semi[2] as f32);
    let mut verts = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut indices = Vec::with_capacity(rings * segs * 6);
    for r in 0..=rings {
        let phi = PI * (r as f32) / (rings as f32);
        let sp = phi.sin();
        let cp = phi.cos();
        for s in 0..=segs {
            let theta = 2.0 * PI * (s as f32) / (segs as f32);
            verts.push([rx * sp * theta.cos(), ry * sp * theta.sin(), rz * cp]);
        }
    }
    let stride = (segs + 1) as u32;
    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = r * stride + s;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    (verts, indices)
}

fn tessellate_cylinder(r: f64, len: f64, axis: usize, segs: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let rf = r as f32;
    let hl = (0.5 * len) as f32;
    let map_axis = |u: f32, v: f32, w: f32| -> [f32; 3] {
        match axis {
            0 => [w, u, v],
            1 => [v, w, u],
            _ => [u, v, w],
        }
    };
    let mut verts = Vec::with_capacity(2 * segs + 2);
    let mut indices = Vec::with_capacity(segs * 12);
    for s in 0..segs {
        let th = 2.0 * PI * (s as f32) / (segs as f32);
        let (cu, sv) = (rf * th.cos(), rf * th.sin());
        verts.push(map_axis(cu, sv, -hl));
        verts.push(map_axis(cu, sv, hl));
    }
    let bot_c = verts.len() as u32;
    verts.push(map_axis(0.0, 0.0, -hl));
    let top_c = verts.len() as u32;
    verts.push(map_axis(0.0, 0.0, hl));

    for s in 0..segs as u32 {
        let next = (s + 1) % (segs as u32);
        let b0 = 2 * s;
        let t0 = b0 + 1;
        let b1 = 2 * next;
        let t1 = b1 + 1;
        indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
        indices.extend_from_slice(&[bot_c, b1, b0]);
        indices.extend_from_slice(&[top_c, t0, t1]);
    }
    (verts, indices)
}

fn select_frame_indices(n_frames: usize, opts: &GlbOptions) -> Vec<usize> {
    if n_frames == 0 {
        return Vec::new();
    }
    if !opts.animate || n_frames == 1 {
        let fi = opts.frame.unwrap_or(n_frames - 1).min(n_frames - 1);
        return vec![fi];
    }
    let cap = opts.max_frames.max(2);
    if n_frames <= cap {
        return (0..n_frames).collect();
    }
    let mut out = Vec::with_capacity(cap);
    for i in 0..cap {
        let idx = ((i as f64) * ((n_frames - 1) as f64) / ((cap - 1) as f64)).round() as usize;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

// --------------------------------------------------------------------------- appearances and textures

/// Encodes 8-bit RGBA pixels as PNG.
fn encode_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    use image::{ExtendedColorType, ImageEncoder};
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(rgba, w, h, ExtendedColorType::Rgba8)
        .map_err(|e| format!("cannot encode the texture as PNG: {e}"))?;
    Ok(png)
}

/// Largest side and pixel count of a texture the exporters decode or embed.
const MAX_TEX_SIDE: u32 = 16384;
const MAX_TEX_PIXELS: u64 = 64_000_000;

/// The size of the encoded image `bytes`, read from its header (no decoding); Err when it is not an image, or larger than
/// [`MAX_TEX_SIDE`] per side or [`MAX_TEX_PIXELS`] in all.
fn checked_image_size(bytes: &[u8], what: &str) -> Result<(u32, u32), String> {
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot read {what}: {e}"))?
        .into_dimensions()
        .map_err(|e| format!("cannot read {what}: {e}"))?;
    if w == 0 || h == 0 || w > MAX_TEX_SIDE || h > MAX_TEX_SIDE || (w as u64) * (h as u64) > MAX_TEX_PIXELS {
        return Err(format!(
            "{what} is {w}x{h} px: textures up to {MAX_TEX_SIDE} px per side and {} Mpx are accepted",
            MAX_TEX_PIXELS / 1_000_000
        ));
    }
    Ok((w, h))
}

/// Reads a texture file: PNG and JPEG bytes are embedded as they are, any other format the `image` crate decodes is
/// re-encoded to PNG. The size is checked from the header before anything is decoded.
pub fn load_glb_image(path: &Path) -> Result<GlbImage, String> {
    let what = format!("texture {}", path.display());
    let len = std::fs::metadata(path).map_err(|e| format!("cannot read {what}: {e}"))?.len();
    if len > 512 * 1024 * 1024 {
        return Err(format!("{what} is {} MB: textures up to 512 MB are accepted", len / 1_000_000));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {what}: {e}"))?;
    checked_image_size(&bytes, &what)?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "texture".into());
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(GlbImage { name, mime: "image/png", bytes });
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok(GlbImage { name, mime: "image/jpeg", bytes });
    }
    let img = image::load_from_memory(&bytes).map_err(|e| format!("cannot decode {what}: {e}"))?.to_rgba8();
    Ok(GlbImage { name, mime: "image/png", bytes: encode_png_rgba(img.width(), img.height(), img.as_raw())? })
}

/// Decodes an image file after the size check of [`checked_image_size`].
fn open_checked(path: &Path, what: &str) -> Result<image::RgbaImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {what} {}: {e}", path.display()))?;
    checked_image_size(&bytes, &format!("{what} {}", path.display()))?;
    Ok(image::load_from_memory(&bytes).map_err(|e| format!("cannot decode {what} {}: {e}", path.display()))?.to_rgba8())
}

/// A PNG of the base color map (white without one) with the red channel of the opacity map as alpha (glTF has no separate
/// opacity texture: it is the alpha of the base color texture).
fn base_with_opacity(base: Option<&Path>, opacity: &Path) -> Result<GlbImage, String> {
    let op = open_checked(opacity, "opacity map")?;
    let mut img = match base {
        Some(b) => open_checked(b, "texture")?,
        None => image::RgbaImage::from_pixel(op.width(), op.height(), image::Rgba([255, 255, 255, 255])),
    };
    let op = if op.dimensions() == img.dimensions() {
        op
    } else {
        image::imageops::resize(&op, img.width(), img.height(), image::imageops::FilterType::Triangle)
    };
    for (px, o) in img.pixels_mut().zip(op.pixels()) {
        px.0[3] = o.0[0];
    }
    let name = format!(
        "{}_opacity.png",
        base.and_then(|b| b.file_stem()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "base".into())
    );
    Ok(GlbImage { name, mime: "image/png", bytes: encode_png_rgba(img.width(), img.height(), img.as_raw())? })
}

/// Turns [`MaterialAppearance`]s into glTF materials, loading every texture file once.
struct MaterialBuilder<'a> {
    opts: &'a GlbOptions,
    images: HashMap<String, Option<Arc<GlbImage>>>,
    warnings: Vec<String>,
}

impl<'a> MaterialBuilder<'a> {
    fn new(opts: &'a GlbOptions) -> Self {
        Self { opts, images: HashMap::new(), warnings: Vec::new() }
    }

    fn warn(&mut self, msg: String) {
        if !self.warnings.contains(&msg) {
            self.warnings.push(msg);
        }
    }

    fn resolve(&mut self, path: &str) -> Option<PathBuf> {
        let r = if self.opts.confine_textures {
            resolve_texture_within(path, self.opts.texture_dir.as_deref())
        } else {
            resolve_texture(path, self.opts.texture_dir.as_deref())
        };
        if r.is_none() {
            let hint = if self.opts.confine_textures {
                "textures must lie inside the model folder"
            } else {
                "relative paths are taken from the model folder"
            };
            self.warn(format!("texture '{path}' not found ({hint}): material exported without it"));
        }
        r
    }

    fn image(&mut self, path: &str) -> Option<Arc<GlbImage>> {
        let file = self.resolve(path)?;
        let key = file.display().to_string();
        if let Some(c) = self.images.get(&key) {
            return c.clone();
        }
        let img = match load_glb_image(&file) {
            Ok(i) => Some(Arc::new(i)),
            Err(e) => {
                self.warn(format!("{e}: material exported without it"));
                None
            }
        };
        self.images.insert(key, img.clone());
        img
    }

    /// The base color image, with the opacity map folded into its alpha channel when the material has one.
    fn base_color_image(&mut self, app: &MaterialAppearance) -> Option<Arc<GlbImage>> {
        let Some(op) = app.maps.opacity.as_deref() else {
            return app.maps.base_color.as_deref().and_then(|p| self.image(p));
        };
        let opfile = self.resolve(op);
        let base = app.maps.base_color.as_deref().and_then(|p| self.resolve(p));
        if opfile.is_none() {
            return base.and_then(|_| app.maps.base_color.as_deref().and_then(|p| self.image(p)));
        }
        let opfile = opfile?;
        let key =
            format!("{}+{}", base.as_ref().map(|b| b.display().to_string()).unwrap_or_default(), opfile.display());
        if let Some(c) = self.images.get(&key) {
            return c.clone();
        }
        let img = match base_with_opacity(base.as_deref(), &opfile) {
            Ok(i) => Some(Arc::new(i)),
            Err(e) => {
                self.warn(format!("{e}: material exported without it"));
                None
            }
        };
        self.images.insert(key, img.clone());
        img
    }

    /// Overwrites the look of `m` with the appearance `app`. With `field_colored` the vertex colors of a scalar field stay in
    /// charge (white base color, no base color texture).
    fn apply(&mut self, m: &mut GlbMaterial, app: &MaterialAppearance, field_colored: bool) {
        let lin = |c: u8| srgb_to_linear(c as f32 / 255.0);
        let transmissive = app.transmission > 0.0;
        // a refracting material is not also dimmed by its opacity
        let alpha = if transmissive { 1.0 } else { app.opacity.clamp(0.0, 1.0).min(app.color[3] as f32 / 255.0) };
        if !field_colored {
            m.base_color = [lin(app.color[0]), lin(app.color[1]), lin(app.color[2]), alpha];
        }
        m.metallic = app.metallic;
        m.roughness = app.roughness;
        m.transmission = app.transmission.clamp(0.0, 1.0);
        m.ior = app.ior;
        m.emissive = [lin(app.emissive[0]), lin(app.emissive[1]), lin(app.emissive[2])];
        m.emissive_strength = app.emissive_strength;
        m.uv_mode = app.uv_mode;
        m.uv_scale = app.uv_scale;
        m.alpha_blend = !field_colored && alpha < 0.999;
        if !field_colored {
            m.textures.base_color = self.base_color_image(app);
            if app.maps.opacity.is_some() && m.textures.base_color.is_some() && !transmissive {
                m.alpha_blend = true;
            }
        }
        m.textures.normal = app.maps.normal.as_deref().and_then(|p| self.image(p));
        m.textures.metallic_roughness = app.maps.roughness_metallic.as_deref().and_then(|p| self.image(p));
    }
}

fn eval_fe_scalar_field(
    res: &CaseResult,
    kind: GlbScalarField,
    src: NodeSrc,
    nodes: &[i32],
    tris: &[[u32; 3]],
    tri_elem: &[u32],
    stress: Option<usize>,
    scalar: bool,
    efield: Option<usize>,
    ref_snap: &Snapshot,
    color_snap: &Snapshot,
) -> Option<(GlbScalarField, String, Vec<f32>)> {
    let nv = nodes.len();
    let elem_to_node_avg = |el_vals: &[f32]| -> Vec<f32> {
        let mut sum = vec![0.0f32; nv];
        let mut cnt = vec![0u32; nv];
        for (ti, tri) in tris.iter().enumerate() {
            let elem = tri_elem.get(ti).copied().unwrap_or(ti as u32) as usize;
            if let Some(&sv) = el_vals.get(elem)
                && sv.is_finite()
            {
                for &v in tri {
                    let vi_l = v as usize;
                    if vi_l < nv {
                        sum[vi_l] += sv;
                        cnt[vi_l] += 1;
                    }
                }
            }
        }
        sum.into_iter().zip(cnt).map(|(s, c)| if c > 0 { s / (c as f32) } else { 0.0 }).collect()
    };

    match kind {
        GlbScalarField::VonMisesStress => {
            let si = stress?;
            let el_stress = color_snap.stress.get(si).filter(|v| !v.is_empty())?;
            Some((GlbScalarField::VonMisesStress, "von Mises Stress [Pa]".into(), elem_to_node_avg(el_stress)))
        }
        GlbScalarField::Temperature => {
            let NodeSrc::Mp(m) = src else { return None };
            let mp_nodes = color_snap.mp.get(m).filter(|v| !v.is_empty())?;
            let vals: Vec<f32> = (0..nv)
                .map(|l| {
                    let id = nodes[l].max(0) as usize;
                    mp_nodes.get(id).map(|p| p[3]).unwrap_or(0.0)
                })
                .collect();
            Some((GlbScalarField::Temperature, "Temperature [K]".into(), vals))
        }
        GlbScalarField::ElectricField => {
            let ei = efield?;
            let ef = color_snap.efield.get(ei).filter(|v| !v.is_empty())?;
            Some((GlbScalarField::ElectricField, "Electric Field |E| [V/m]".into(), elem_to_node_avg(ef)))
        }
        GlbScalarField::ScalarField => {
            if !scalar || !matches!(src, NodeSrc::Global) || color_snap.field.is_empty() {
                return None;
            }
            let vals: Vec<f32> = (0..nv)
                .map(|l| {
                    let id = nodes[l].max(0) as usize;
                    color_snap.field.get(id).copied().unwrap_or(0.0)
                })
                .collect();
            let label = if res.field_name.is_empty() { "Scalar Field".into() } else { res.field_name.clone() };
            Some((GlbScalarField::ScalarField, label, vals))
        }
        GlbScalarField::PlasticStrain => {
            let si = stress?;
            let pl = color_snap.plastic.get(si).filter(|v| !v.is_empty())?;
            Some((GlbScalarField::PlasticStrain, "Equivalent Plastic Strain [-]".into(), elem_to_node_avg(pl)))
        }
        GlbScalarField::Displacement => {
            let vals: Vec<f32> = (0..nv)
                .map(|l| {
                    let p = fe_node_pos(color_snap, src, nodes, l);
                    let p0 = fe_node_pos(ref_snap, src, nodes, l);
                    let dx = p[0] - p0[0];
                    let dy = p[1] - p0[1];
                    let dz = p[2] - p0[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .collect();
            vals.iter().any(|&v| v > 1e-12).then_some((
                GlbScalarField::Displacement,
                "Displacement |u| [m]".into(),
                vals,
            ))
        }
        GlbScalarField::Auto => {
            for cand in [
                GlbScalarField::VonMisesStress,
                GlbScalarField::Temperature,
                GlbScalarField::ElectricField,
                GlbScalarField::ScalarField,
                GlbScalarField::Displacement,
            ] {
                if let Some(found) = eval_fe_scalar_field(
                    res, cand, src, nodes, tris, tri_elem, stress, scalar, efield, ref_snap, color_snap,
                ) {
                    return Some(found);
                }
            }
            None
        }
    }
}

/// Converts an OpenMultiPhysics [`CaseResult`] into a [`GlbScene`] plus per-mesh extra custom
/// scalar vertex arrays, honoring `opts.mode_index`, `opts.scalar_field`, and `opts.extra_scalar_fields`.
pub fn build_glb_scene_with_scalars(
    res: &CaseResult,
    ext: &GlbExtendedOptions,
) -> Result<(GlbScene, Vec<Vec<(String, String, Vec<f32>)>>), String> {
    let opts = &ext.base;
    if let Some(mi) = ext.mode_index
        && mi >= res.modes.len()
    {
        return Err(format!("requested mode_index {mi} out of range (case has {} mode(s))", res.modes.len()));
    }

    let n_frames = if let Some(mi) = ext.mode_index {
        res.modes.get(mi).map_or(0, |m| m.frames.len())
    } else {
        let nf = res.frame_count();
        if nf > 0 { nf } else { res.modes.first().map_or(0, |m| m.frames.len()) }
    };
    if n_frames == 0 {
        return Err(match ext.mode_index {
            Some(mi) => format!("mode {mi} contains no 3D frames to export"),
            None => "case result contains no 3D frames to export".into(),
        });
    }

    let load_frame = |fi: usize| -> Result<crate::result_store::FrameRef<'_>, String> {
        if let Some(mi) = ext.mode_index {
            res.modes
                .get(mi)
                .and_then(|m| m.frames.get(fi))
                .map(crate::result_store::FrameRef::Borrowed)
                .ok_or_else(|| format!("mode {mi} frame {fi} unavailable"))
        } else if res.frame_count() > 0 {
            res.frame_at(fi).ok_or_else(|| format!("frame {fi} unavailable"))
        } else {
            res.modes
                .first()
                .and_then(|m| m.frames.get(fi))
                .map(crate::result_store::FrameRef::Borrowed)
                .ok_or_else(|| format!("mode 0 frame {fi} unavailable"))
        }
    };

    let frame_ids = select_frame_indices(n_frames, opts);
    let base_fi = frame_ids[0];
    let color_fi = *frame_ids.last().unwrap_or(&base_fi);
    let ref_snap_ref = load_frame(0)?;
    let color_snap_ref = load_frame(color_fi)?;
    let ref_snap: &Snapshot = &ref_snap_ref;
    let color_snap: &Snapshot = &color_snap_ref;
    let mut loaded_frames: Vec<crate::result_store::FrameRef<'_>> = Vec::with_capacity(frame_ids.len());
    for &fi in &frame_ids {
        loaded_frames.push(load_frame(fi)?);
    }
    let disp_scale = if opts.displacement_scale.is_finite() { opts.displacement_scale } else { 1.0 };

    let mut scene = GlbScene {
        name: res.case_name.clone(),
        meshes: Vec::new(),
        frame_times: loaded_frames.iter().map(|f| f.t as f32).collect(),
        scalar_label: None,
        scalar_range: None,
        colormap: opts.colormap,
        warnings: Vec::new(),
    };
    let mut mats = MaterialBuilder::new(opts);

    // Track global scalar min/max across FE parts for consistent coloring
    let mut global_min = f32::INFINITY;
    let mut global_max = f32::NEG_INFINITY;
    type FeExtraScalars = Vec<(String, String, Vec<f32>)>;
    let mut fe_raw_scalars: Vec<(usize, Option<(String, Vec<f32>)>, FeExtraScalars)> = Vec::new();

    if opts.include_fe {
        for (vi, vis) in res.visuals.iter().enumerate() {
            if let Visual::Mesh { src, nodes, tris, tri_elem, stress, scalar, efield, .. } = vis {
                if nodes.is_empty() || tris.is_empty() {
                    continue;
                }
                let primary = eval_fe_scalar_field(
                    res,
                    ext.scalar_field,
                    *src,
                    nodes,
                    tris,
                    tri_elem,
                    *stress,
                    *scalar,
                    *efield,
                    ref_snap,
                    color_snap,
                );
                let field_info = primary.as_ref().map(|(_, lbl, vals)| (lbl.clone(), vals.clone()));

                let mut extra_fields_for_mesh: FeExtraScalars = Vec::new();
                let requested_extras: Vec<GlbScalarField> = if ext.attach_all_scalars {
                    vec![
                        GlbScalarField::VonMisesStress,
                        GlbScalarField::Temperature,
                        GlbScalarField::ElectricField,
                        GlbScalarField::ScalarField,
                        GlbScalarField::Displacement,
                        GlbScalarField::PlasticStrain,
                    ]
                } else {
                    ext.extra_scalar_fields.clone()
                };
                let mut seen_kinds: Vec<GlbScalarField> = Vec::new();
                for req in requested_extras {
                    if let Some((actual_kind, lbl, vals)) = eval_fe_scalar_field(
                        res, req, *src, nodes, tris, tri_elem, *stress, *scalar, *efield, ref_snap, color_snap,
                    ) && !seen_kinds.contains(&actual_kind)
                    {
                        seen_kinds.push(actual_kind);
                        extra_fields_for_mesh.push((actual_kind.attr_key().to_string(), lbl, vals));
                    }
                }

                if let Some((ref lbl, ref vals)) = field_info {
                    if scene.scalar_label.is_none() {
                        scene.scalar_label = Some(lbl.clone());
                    }
                    for &v in vals {
                        if v.is_finite() {
                            global_min = global_min.min(v);
                            global_max = global_max.max(v);
                        }
                    }
                }
                fe_raw_scalars.push((vi, field_info, extra_fields_for_mesh));
            }
        }
    }

    if global_min.is_finite() && global_max.is_finite() {
        scene.scalar_range = Some((global_min, global_max));
    }

    let mut mesh_scalars: Vec<FeExtraScalars> = Vec::new();

    // Build FE meshes
    for (vi, field_info, extras_for_mesh) in fe_raw_scalars {
        let Visual::Mesh { comp, src, nodes, tris, color, name, .. } = &res.visuals[vi] else {
            continue;
        };
        let nv = nodes.len();
        let pos_at = |slot: usize| -> Vec<[f32; 3]> {
            let snap: &Snapshot = &loaded_frames[slot];
            (0..nv)
                .map(|l| {
                    let p0 = fe_node_pos(ref_snap, *src, nodes, l);
                    let p = fe_node_pos(snap, *src, nodes, l);
                    [
                        p0[0] + disp_scale * (p[0] - p0[0]),
                        p0[1] + disp_scale * (p[1] - p0[1]),
                        p0[2] + disp_scale * (p[2] - p0[2]),
                    ]
                })
                .collect()
        };

        let base_pos = pos_at(0);
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for t in tris.iter() {
            indices.push(t[0]);
            indices.push(t[1]);
            indices.push(t[2]);
        }

        let colors = if let Some((_, vals)) = field_info {
            let span = (global_max - global_min).max(1e-30);
            vals.iter().map(|&v| sample_colormap_linear(opts.colormap, (v - global_min) / span)).collect()
        } else {
            Vec::new()
        };

        let mut morph_frames = Vec::new();
        if loaded_frames.len() >= 2 {
            for slot in 1..loaded_frames.len() {
                let p_f = pos_at(slot);
                let deltas: Vec<[f32; 3]> =
                    p_f.iter().zip(&base_pos).map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]).collect();
                morph_frames.push(deltas);
            }
        }

        let base_color = if !colors.is_empty() {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            [
                srgb_to_linear(color[0] as f32 / 255.0),
                srgb_to_linear(color[1] as f32 / 255.0),
                srgb_to_linear(color[2] as f32 / 255.0),
                1.0,
            ]
        };

        let normals = compute_vertex_normals(&base_pos, &indices);
        let mut material = GlbMaterial {
            name: format!("{name}_mat"),
            base_color,
            metallic: 0.1,
            roughness: 0.55,
            double_sided: true,
            ..Default::default()
        };
        if let Some(app) = opts.appearances.get(comp) {
            mats.apply(&mut material, app, !colors.is_empty());
        }
        scene.meshes.push(GlbMesh {
            name: name.clone(),
            normals,
            positions: base_pos,
            colors,
            indices,
            uvs: Vec::new(),
            material,
            morph_frames,
        });
        mesh_scalars.push(extras_for_mesh);
    }

    // Build rigid / CAD bodies
    if opts.include_bodies {
        for vis in &res.visuals {
            if let Visual::Body { id, comp, shape, dims, offset, color, name, surf, .. } = vis {
                let Some(bid) = usize::try_from(*id).ok() else { continue };
                let Some(&base_pose) = loaded_frames[0].bodies.get(bid) else { continue };

                let (local_verts, indices) = match *shape {
                    0 => tessellate_box(*dims),
                    1 => tessellate_ellipsoid([dims[0], dims[0], dims[0]], 12, 20),
                    2 => tessellate_cylinder(dims[0], dims[1], dims[2].round() as usize, 20),
                    3 => tessellate_ellipsoid(*dims, 12, 20),
                    4 => {
                        let Some(ts) = surf else { continue };
                        if ts.verts.is_empty() || ts.tris.is_empty() {
                            continue;
                        }
                        let idx: Vec<u32> = ts.tris.iter().flat_map(|t| *t).collect();
                        (ts.verts.clone(), idx)
                    }
                    5 => tessellate_ellipsoid([0.02, 0.02, 0.02], 8, 12),
                    _ => continue,
                };

                let base_pos: Vec<[f32; 3]> =
                    local_verts.iter().map(|&v| transform_by_body(v, *offset, base_pose)).collect();

                let mut morph_frames = Vec::new();
                if loaded_frames.len() >= 2 {
                    for slot in 1..loaded_frames.len() {
                        let pose = loaded_frames[slot].bodies.get(bid).copied().unwrap_or(base_pose);
                        let deltas: Vec<[f32; 3]> = local_verts
                            .iter()
                            .zip(&base_pos)
                            .map(|(&lv, &bp)| {
                                let p = transform_by_body(lv, *offset, pose);
                                [p[0] - bp[0], p[1] - bp[1], p[2] - bp[2]]
                            })
                            .collect();
                        morph_frames.push(deltas);
                    }
                }

                let normals = compute_vertex_normals(&base_pos, &indices);
                let mut material = GlbMaterial {
                    name: format!("{name}_mat"),
                    base_color: [
                        srgb_to_linear(color[0] as f32 / 255.0),
                        srgb_to_linear(color[1] as f32 / 255.0),
                        srgb_to_linear(color[2] as f32 / 255.0),
                        1.0,
                    ],
                    metallic: 0.2,
                    roughness: 0.45,
                    double_sided: true,
                    ..Default::default()
                };
                if let Some(app) = opts.appearances.get(comp) {
                    mats.apply(&mut material, app, false);
                }
                scene.meshes.push(GlbMesh {
                    name: name.clone(),
                    normals,
                    positions: base_pos,
                    colors: Vec::new(),
                    indices,
                    uvs: Vec::new(),
                    material,
                    morph_frames,
                });
                mesh_scalars.push(Vec::new());
            }
        }
    }

    if scene.meshes.is_empty() {
        return Err("no exportable 3D FE or body visuals found in case result".into());
    }

    scene.warnings = mats.warnings;
    Ok((scene, mesh_scalars))
}

/// Converts an OpenMultiPhysics [`CaseResult`] into a [`GlbScene`] (deformed FE meshes with
/// vertex-colored scalar fields, rigid/CAD bodies, and optional morph-target animation).
pub fn build_glb_scene_from_case(res: &CaseResult, opts: &GlbOptions) -> Result<GlbScene, String> {
    build_glb_scene_from_case_ext(res, &GlbExtendedOptions::from(opts.clone()))
}

/// Converts a [`CaseResult`] into a [`GlbScene`] using [`GlbExtendedOptions`] (explicit
/// `mode_index` and primary `scalar_field` selection).
pub fn build_glb_scene_from_case_ext(res: &CaseResult, opts: &GlbExtendedOptions) -> Result<GlbScene, String> {
    build_glb_scene_with_scalars(res, opts).map(|(scene, _)| scene)
}

/// Exports a [`CaseResult`] directly to binary glTF 2.0 (`.glb`) bytes.
pub fn export_case_to_glb(res: &CaseResult, opts: &GlbOptions) -> Result<Vec<u8>, String> {
    let scene = build_glb_scene_from_case(res, opts)?;
    write_glb(&scene)
}

/// Exports a [`CaseResult`] to `.glb` bytes using [`GlbExtendedOptions`], supporting explicit
/// `mode_index`, selectable primary `COLOR_0` scalar field, and multiple custom scalar vertex
/// attributes (`_OMP_SCALAR_*`).
pub fn export_case_to_glb_ext(res: &CaseResult, opts: &GlbExtendedOptions) -> Result<Vec<u8>, String> {
    let (scene, mesh_scalars) = build_glb_scene_with_scalars(res, opts)?;
    write_glb_with_scalars(&scene, &mesh_scalars)
}

/// Writes `bytes` to `<path>.partial` and renames it onto `path`, so a failed or interrupted write never leaves a half file under
/// the final name (the partial file is removed on failure).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".partial");
    let tmp = PathBuf::from(tmp);
    let res = std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, path));
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    Ok(())
}

/// Writes a `.glb` file for `res` to `path`, returning bytes written.
pub fn export_glb_file(path: &Path, res: &CaseResult, opts: &GlbOptions) -> Result<usize, String> {
    export_glb_file_ext(path, res, &GlbExtendedOptions::from(opts.clone()))
}

/// Writes a `.glb` file for `res` using [`GlbExtendedOptions`] (`mode_index`, selectable primary
/// scalar field, and multiple attached custom scalar vertex attributes).
pub fn export_glb_file_ext(path: &Path, res: &CaseResult, opts: &GlbExtendedOptions) -> Result<usize, String> {
    let bytes = export_case_to_glb_ext(res, opts)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    write_atomic(path, &bytes)?;
    Ok(bytes.len())
}

// --------------------------------------------------------------------------- Self-contained Offline HTML 3D Viewer

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

/// Generates a completely self-contained offline HTML5 + WebGL2 3D viewer embedding `glb` as base64.
///
/// Supports orbit (left drag), pan (right drag or Shift+drag), zoom (wheel), reset view, wireframe
/// overlay toggle, and morph-target animation playback + scrubber without any external CDN scripts.
pub fn export_glb_to_html(title: &str, glb: &[u8]) -> String {
    let safe_title = html_escape(title);
    let b64 = base64_encode(glb);
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title} — OpenMultiPhysics 3D Viewer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #141820; color: #e6ebf5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  #gl {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  #gl:active {{ cursor: grabbing; }}
  #hud {{ position: fixed; top: 14px; left: 14px; background: rgba(20, 24, 32, 0.84); border: 1px solid rgba(255,255,255,0.12); border-radius: 8px; padding: 10px 14px; backdrop-filter: blur(8px); max-width: 340px; pointer-events: auto; }}
  #hud h1 {{ font-size: 14px; font-weight: 600; margin-bottom: 4px; color: #f5f8ff; }}
  #stats {{ font-size: 11px; color: #9aa6bc; margin-bottom: 8px; }}
  .row {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  button {{ background: #263042; color: #e6ebf5; border: 1px solid rgba(255,255,255,0.15); border-radius: 5px; padding: 4px 9px; font-size: 11px; cursor: pointer; }}
  button:hover {{ background: #33415a; }}
  button.active {{ background: #3b82f6; border-color: #60a5fa; }}
  #anim {{ margin-top: 8px; display: none; flex-direction: column; gap: 5px; }}
  #scrubber {{ width: 100%; accent-color: #3b82f6; }}
  #legend {{ position: fixed; right: 16px; bottom: 16px; background: rgba(20, 24, 32, 0.84); border: 1px solid rgba(255,255,255,0.12); border-radius: 8px; padding: 10px 12px; display: none; min-width: 180px; }}
  #legend-title {{ font-size: 11px; color: #cdd6e6; margin-bottom: 6px; }}
  #legend-bar {{ height: 12px; border-radius: 3px; width: 100%; margin-bottom: 4px; }}
  #legend-vals {{ display: flex; justify-content: space-between; font-size: 10px; color: #9aa6bc; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  #hint {{ position: fixed; left: 14px; bottom: 12px; font-size: 11px; color: rgba(230,235,245,0.55); pointer-events: none; }}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="hud">
  <h1>{safe_title}</h1>
  <div id="stats">Loading embedded glTF 2.0…</div>
  <div class="row">
    <button id="btn-reset">Reset View</button>
    <button id="btn-wire">Wireframe</button>
  </div>
  <div id="anim">
    <div class="row">
      <button id="btn-play">Pause</button>
      <span id="time-label" style="font-size:11px;color:#b8c3d8;">t = 0.000 s</span>
    </div>
    <input id="scrubber" type="range" min="0" max="1000" value="0">
  </div>
</div>
<div id="legend">
  <div id="legend-title"></div>
  <div id="legend-bar"></div>
  <div id="legend-vals"><span id="lmin"></span><span id="lmax"></span></div>
</div>
<div id="hint">Left-drag: orbit · Right-drag / Shift-drag: pan · Scroll: zoom</div>
<script>
(() => {{
  const GLB_B64 = "{b64}";
  function decodeB64(s) {{
    const bin = atob(s);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return arr.buffer;
  }}

  function parseGLB(buf) {{
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x46546C67) throw new Error("Invalid GLB magic");
    let off = 12, json = null, bin = new Uint8Array(0);
    while (off < buf.byteLength) {{
      const len = dv.getUint32(off, true);
      const typ = dv.getUint32(off + 4, true);
      off += 8;
      if (typ === 0x4E4F534A) {{
        json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, off, len)));
      }} else if (typ === 0x004E4942) {{
        bin = new Uint8Array(buf, off, len);
      }}
      off += len;
    }}
    return {{ json, bin }};
  }}

  function readAccessor(glb, idx) {{
    const acc = glb.json.accessors[idx];
    const bv = glb.json.bufferViews[acc.bufferView];
    const byteOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const comps = {{ SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }}[acc.type];
    const total = acc.count * comps;
    if (acc.componentType === 5126) {{
      return new Float32Array(glb.bin.buffer, glb.bin.byteOffset + byteOff, total);
    }} else if (acc.componentType === 5125) {{
      return new Uint32Array(glb.bin.buffer, glb.bin.byteOffset + byteOff, total);
    }} else if (acc.componentType === 5123) {{
      return new Uint16Array(glb.bin.buffer, glb.bin.byteOffset + byteOff, total);
    }}
    throw new Error("Unsupported componentType " + acc.componentType);
  }}

  const glb = parseGLB(decodeB64(GLB_B64));
  const canvas = document.getElementById("gl");
  const gl = canvas.getContext("webgl2", {{ antialias: true }});
  if (!gl) {{ document.getElementById("stats").textContent = "WebGL2 not supported"; return; }}

  const vsSrc = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec3 aNorm;
  layout(location=2) in vec4 aCol;
  uniform mat4 uMvp;
  uniform mat3 uNormMat;
  uniform vec4 uBaseColor;
  uniform float uHasColor;
  out vec3 vNorm;
  out vec4 vCol;
  void main() {{
    gl_Position = uMvp * vec4(aPos, 1.0);
    vNorm = normalize(uNormMat * aNorm);
    vCol = mix(uBaseColor, aCol * uBaseColor, uHasColor);
  }}`;

  const fsSrc = `#version 300 es
  precision highp float;
  in vec3 vNorm;
  in vec4 vCol;
  uniform float uWire;
  out vec4 oCol;
  void main() {{
    if (uWire > 0.5) {{ oCol = vec4(0.08, 0.1, 0.14, 0.75); return; }}
    vec3 n = normalize(vNorm);
    if (!gl_FrontFacing) n = -n;
    vec3 l1 = normalize(vec3(0.55, 0.75, 0.9));
    vec3 l2 = normalize(vec3(-0.7, -0.3, 0.5));
    float d1 = max(dot(n, l1), 0.0);
    float d2 = max(dot(n, l2), 0.0) * 0.35;
    vec3 h = normalize(l1 + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, h), 0.0), 32.0) * 0.18;
    vec3 lin = vCol.rgb * (0.24 + 0.72 * d1 + d2) + vec3(spec);
    vec3 srgb = pow(clamp(lin, 0.0, 1.0), vec3(1.0 / 2.2));
    oCol = vec4(srgb, vCol.a);
  }}`;

  function compile(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }}
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  const uMvp = gl.getUniformLocation(prog, "uMvp");
  const uNormMat = gl.getUniformLocation(prog, "uNormMat");
  const uBaseColor = gl.getUniformLocation(prog, "uBaseColor");
  const uHasColor = gl.getUniformLocation(prog, "uHasColor");
  const uWire = gl.getUniformLocation(prog, "uWire");

  const meshes = [];
  let bmin = [Infinity, Infinity, Infinity], bmax = [-Infinity, -Infinity, -Infinity];
  let totalVerts = 0, totalTris = 0;

  (glb.json.meshes || []).forEach((m, mi) => {{
    (m.primitives || []).forEach((p) => {{
      const basePos = new Float32Array(readAccessor(glb, p.attributes.POSITION));
      const norm = p.attributes.NORMAL !== undefined ? readAccessor(glb, p.attributes.NORMAL) : new Float32Array(basePos.length);
      const hasColor = p.attributes.COLOR_0 !== undefined;
      const col = hasColor ? readAccessor(glb, p.attributes.COLOR_0) : new Float32Array((basePos.length / 3) * 4);
      const idx = readAccessor(glb, p.indices);
      const mat = (glb.json.materials || [])[p.material || 0] || {{}};
      const baseColor = (mat.pbrMetallicRoughness && mat.pbrMetallicRoughness.baseColorFactor) || [0.7, 0.75, 0.85, 1.0];
      const targets = (p.targets || []).map(t => readAccessor(glb, t.POSITION));

      for (let i = 0; i < basePos.length; i += 3) {{
        for (let k = 0; k < 3; k++) {{
          bmin[k] = Math.min(bmin[k], basePos[i + k]);
          bmax[k] = Math.max(bmax[k], basePos[i + k]);
        }}
      }}
      totalVerts += basePos.length / 3;
      totalTris += idx.length / 3;

      const curPos = new Float32Array(basePos);
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, curPos, targets.length ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      const nBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, nBuf);
      gl.bufferData(gl.ARRAY_BUFFER, norm, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

      const cBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, cBuf);
      gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);

      const iBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);

      // Build wireframe line indices
      const wIdx = new Uint32Array(idx.length * 2);
      for (let i = 0, w = 0; i < idx.length; i += 3) {{
        wIdx[w++] = idx[i]; wIdx[w++] = idx[i+1];
        wIdx[w++] = idx[i+1]; wIdx[w++] = idx[i+2];
        wIdx[w++] = idx[i+2]; wIdx[w++] = idx[i];
      }}
      const wBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wIdx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);

      meshes.push({{ vao, posBuf, iBuf, wBuf, idxCount: idx.length, wCount: wIdx.length, idxType: idx instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, basePos, curPos, targets, baseColor, hasColor: hasColor ? 1.0 : 0.0 }});
    }});
  }});

  document.getElementById("stats").textContent = `${{meshes.length}} mesh(es) · ${{totalVerts.toLocaleString()}} verts · ${{totalTris.toLocaleString()}} tris`;

  // Colorbar legend from scene extras
  const extras = glb.json.scenes && glb.json.scenes[0] && glb.json.scenes[0].extras;
  if (extras && extras.scalarLabel && extras.scalarRange) {{
    document.getElementById("legend").style.display = "block";
    document.getElementById("legend-title").textContent = extras.scalarLabel;
    document.getElementById("lmin").textContent = Number(extras.scalarRange[0]).toExponential(2);
    document.getElementById("lmax").textContent = Number(extras.scalarRange[1]).toExponential(2);
    const grads = {{
      // the turbo gradient is ten samples of Mikhailov's Turbo colormap (Apache License 2.0, Copyright 2019 Google LLC)
      turbo: "linear-gradient(90deg,#30123b,#4662d7,#36aaf9,#1ae4b6,#72fe5e,#c8ef34,#faba39,#f66b19,#cb2a04,#7a0403)",
      viridis: "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)",
      coolwarm: "linear-gradient(90deg,#3b4cc0,#8db0fe,#dddddd,#f49a7b,#b40426)",
      plasma: "linear-gradient(90deg,#0d0887,#7e03a8,#cc4778,#f89540,#f0f921)"
    }};
    document.getElementById("legend-bar").style.background = grads[extras.colormap] || grads.turbo;
  }}

  // Animation setup
  let animTimes = null, playing = true, animPhase = 0;
  if (glb.json.animations && glb.json.animations.length && glb.json.animations[0].samplers.length) {{
    animTimes = readAccessor(glb, glb.json.animations[0].samplers[0].input);
    if (animTimes.length >= 2) document.getElementById("anim").style.display = "flex";
  }}

  function applyMorph(u) {{
    if (!animTimes || animTimes.length < 2) return;
    const nf = animTimes.length;
    const f = u * (nf - 1);
    const i0 = Math.min(Math.floor(f), nf - 2);
    const a = f - i0;
    const tVal = animTimes[i0] * (1 - a) + animTimes[i0 + 1] * a;
    document.getElementById("time-label").textContent = `t = ${{tVal.toFixed(4)}} s`;
    for (const m of meshes) {{
      if (!m.targets.length) continue;
      const d0 = i0 > 0 ? m.targets[Math.min(i0 - 1, m.targets.length - 1)] : null;
      const d1 = m.targets[Math.min(i0, m.targets.length - 1)];
      for (let i = 0; i < m.basePos.length; i++) {{
        const v0 = d0 ? d0[i] : 0;
        const v1 = d1 ? d1[i] : 0;
        m.curPos[i] = m.basePos[i] + v0 * (1 - a) + v1 * a;
      }}
      gl.bindBuffer(gl.ARRAY_BUFFER, m.posBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.curPos);
    }}
  }}

  const center0 = [0.5*(bmin[0]+bmax[0]), 0.5*(bmin[1]+bmax[1]), 0.5*(bmin[2]+bmax[2])];
  const radius = Math.max(1e-4, 0.5 * Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]));
  let target = [...center0], yaw = 0.65, pitch = 0.45, dist = radius * 2.8, wire = false;

  document.getElementById("btn-reset").onclick = () => {{ target = [...center0]; yaw = 0.65; pitch = 0.45; dist = radius * 2.8; }};
  document.getElementById("btn-wire").onclick = (e) => {{ wire = !wire; e.target.classList.toggle("active", wire); }};
  document.getElementById("btn-play").onclick = (e) => {{ playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; }};
  document.getElementById("scrubber").oninput = (e) => {{ playing = false; document.getElementById("btn-play").textContent = "Play"; animPhase = e.target.value / 1000; applyMorph(animPhase); }};

  let drag = null;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {{ drag = {{ x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }}; canvas.setPointerCapture(e.pointerId); }});
  canvas.addEventListener("pointerup", () => {{ drag = null; }});
  canvas.addEventListener("pointermove", e => {{
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (!drag.pan) {{
      yaw -= dx * 0.007;
      pitch = Math.max(-1.54, Math.min(1.54, pitch + dy * 0.007));
    }} else {{
      const s = dist * 0.0018;
      const rx = -Math.sin(yaw), ry = Math.cos(yaw);
      const ux = -Math.sin(pitch)*Math.cos(yaw), uy = -Math.sin(pitch)*Math.sin(yaw), uz = Math.cos(pitch);
      target[0] -= (dx*rx - dy*ux)*s; target[1] -= (dx*ry - dy*uy)*s; target[2] -= (-dy*uz)*s;
    }}
  }});
  canvas.addEventListener("wheel", e => {{ e.preventDefault(); dist = Math.max(radius*0.2, Math.min(radius*30, dist * Math.exp(e.deltaY * 0.001))); }}, {{ passive: false }});

  function mul4(a, b) {{
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    return o;
  }}
  function perspective(fov, asp, n, f) {{
    const t = 1 / Math.tan(fov * 0.5), nf = 1 / (n - f);
    return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)*nf,-1, 0,0,2*f*n*nf,0]);
  }}
  function lookAt(e, c, u) {{
    let zx = e[0]-c[0], zy = e[1]-c[1], zz = e[2]-c[2];
    let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
    let xx = u[1]*zz - u[2]*zy, xy = u[2]*zx - u[0]*zz, xz = u[0]*zy - u[1]*zx;
    let xl = Math.hypot(xx, xy, xz) || 1; xx/=xl; xy/=xl; xz/=xl;
    let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
    return new Float32Array([
      xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx*e[0]+xy*e[1]+xz*e[2]), -(yx*e[0]+yy*e[1]+yz*e[2]), -(zx*e[0]+zy*e[1]+zz*e[2]), 1
    ]);
  }}

  let lastTs = performance.now();
  function render(ts) {{
    const dt = (ts - lastTs) * 0.001; lastTs = ts;
    if (animTimes && animTimes.length >= 2 && playing) {{
      animPhase = (animPhase + dt * 0.25) % 1.0;
      document.getElementById("scrubber").value = Math.round(animPhase * 1000);
      applyMorph(animPhase);
    }}
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.078, 0.094, 0.125, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const eye = [
      target[0] + dist * Math.cos(pitch) * Math.cos(yaw),
      target[1] + dist * Math.cos(pitch) * Math.sin(yaw),
      target[2] + dist * Math.sin(pitch)
    ];
    const view = lookAt(eye, target, [0, 0, 1]);
    const proj = perspective(0.75, Math.max(w, 1) / Math.max(h, 1), radius * 0.01, radius * 80);
    const mvp = mul4(proj, view);
    const nMat = new Float32Array([view[0],view[1],view[2], view[4],view[5],view[6], view[8],view[9],view[10]]);

    gl.useProgram(prog);
    gl.uniformMatrix4fv(uMvp, false, mvp);
    gl.uniformMatrix3fv(uNormMat, false, nMat);

    for (const m of meshes) {{
      gl.bindVertexArray(m.vao);
      gl.uniform4fv(uBaseColor, m.baseColor);
      gl.uniform1f(uHasColor, m.hasColor);
      gl.uniform1f(uWire, 0.0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.iBuf);
      gl.drawElements(gl.TRIANGLES, m.idxCount, m.idxType, 0);
      if (wire) {{
        gl.uniform1f(uWire, 1.0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.wBuf);
        gl.drawElements(gl.LINES, m.wCount, gl.UNSIGNED_INT, 0);
      }}
    }}
    requestAnimationFrame(render);
  }}
  requestAnimationFrame(render);
}})();
</script>
</body>
</html>
"##
    )
}

/// Serializes `scene` to `.glb` and wraps it in a shareable self-contained HTML 3D viewer.
pub fn export_scene_to_html(title: &str, scene: &GlbScene) -> Result<String, String> {
    let glb = write_glb(scene)?;
    Ok(export_glb_to_html(title, &glb))
}

/// Exports a [`CaseResult`] directly to a self-contained HTML 3D viewer file.
pub fn export_html3d_file(path: &Path, title: &str, res: &CaseResult, opts: &GlbOptions) -> Result<usize, String> {
    let scene = build_glb_scene_from_case(res, opts)?;
    let html = export_scene_to_html(title, &scene)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    write_atomic(path, html.as_bytes())?;
    Ok(html.len())
}

// --------------------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_triangle_scene(animated: bool) -> GlbScene {
        let mut mesh = GlbMesh {
            name: "Plate".into(),
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![],
            colors: vec![
                sample_colormap_linear(Colormap::Turbo, 0.0),
                sample_colormap_linear(Colormap::Turbo, 0.5),
                sample_colormap_linear(Colormap::Turbo, 1.0),
            ],
            indices: vec![0, 1, 2],
            uvs: vec![],
            material: GlbMaterial::default(),
            morph_frames: vec![],
        };
        let mut frame_times = vec![0.0];
        if animated {
            mesh.morph_frames.push(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.2]]);
            mesh.morph_frames.push(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
            frame_times = vec![0.0, 0.5, 1.0];
        }
        GlbScene {
            name: "UnitTest".into(),
            meshes: vec![mesh],
            frame_times,
            scalar_label: Some("von Mises Stress [Pa]".into()),
            scalar_range: Some((0.0, 1e8)),
            colormap: Colormap::Turbo,
            warnings: vec![],
        }
    }

    /// The JSON chunk of a `.glb`.
    fn glb_json(glb: &[u8]) -> JsonValue {
        let len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&glb[20..20 + len]).unwrap()
    }

    #[test]
    fn glb_without_new_material_features_has_no_extensions_or_textures() {
        let glb = write_glb(&sample_triangle_scene(false)).unwrap();
        let j = glb_json(&glb);
        assert!(j.get("extensionsUsed").is_none());
        assert!(j.get("textures").is_none() && j.get("images").is_none() && j.get("samplers").is_none());
        assert!(j["materials"][0].get("extensions").is_none());
        assert!(j["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_none());
    }

    #[test]
    fn glb_clear_material_writes_khr_extensions_and_embedded_texture() {
        // 1x1 PNG-signature stand-in: the writer embeds the bytes as they are
        let png =
            Arc::new(GlbImage { name: "t.png".into(), mime: "image/png", bytes: b"\x89PNG\r\n\x1a\nxxxx".to_vec() });
        let mut scene = sample_triangle_scene(false);
        scene.meshes[0].colors.clear();
        scene.meshes[0].material = GlbMaterial {
            transmission: 1.0,
            ior: 1.333,
            emissive: [0.2, 0.0, 0.0],
            emissive_strength: 3.0,
            textures: GlbTextures { base_color: Some(png), ..Default::default() },
            ..Default::default()
        };
        let glb = write_glb(&scene).unwrap();
        let j = glb_json(&glb);
        let used: Vec<&str> = j["extensionsUsed"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
        for e in ["KHR_materials_transmission", "KHR_materials_ior", "KHR_materials_emissive_strength"] {
            assert!(used.contains(&e), "{e} missing in {used:?}");
        }
        let m = &j["materials"][0];
        assert_eq!(m["extensions"]["KHR_materials_transmission"]["transmissionFactor"], 1.0);
        assert!((m["extensions"]["KHR_materials_ior"]["ior"].as_f64().unwrap() - 1.333).abs() < 1e-6);
        assert_eq!(m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"], 3.0);
        assert_eq!(m["pbrMetallicRoughness"]["baseColorTexture"]["index"], 0);
        assert_eq!(j["images"][0]["mimeType"], "image/png");
        // the textured mesh got box-projected TEXCOORD_0 and one vertex per triangle corner
        let attrs = &j["meshes"][0]["primitives"][0]["attributes"];
        let uv = attrs["TEXCOORD_0"].as_u64().unwrap() as usize;
        assert_eq!(j["accessors"][uv]["type"], "VEC2");
        assert_eq!(j["accessors"][uv]["count"], 3);
    }

    #[test]
    fn glb_header_chunks_alignment_and_json_validity() {
        let scene = sample_triangle_scene(true);
        let glb = write_glb(&scene).unwrap();

        // Check 12-byte GLB header
        assert!(glb.len() >= 28);
        let magic = u32::from_le_bytes(glb[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(glb[4..8].try_into().unwrap());
        let total_len = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
        assert_eq!(magic, 0x4654_6C67);
        assert_eq!(version, 2);
        assert_eq!(total_len, glb.len());
        assert_eq!(glb.len() % 4, 0);

        // Chunk 0: JSON
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let json_type = u32::from_le_bytes(glb[16..20].try_into().unwrap());
        assert_eq!(json_type, 0x4E4F_534A);
        assert_eq!(json_len % 4, 0);
        let json_slice = &glb[20..20 + json_len];
        let json_str = std::str::from_utf8(json_slice).unwrap();
        let parsed: JsonValue = serde_json::from_str(json_str).unwrap();
        assert_eq!(parsed["asset"]["version"], "2.0");
        assert_eq!(parsed["meshes"].as_array().unwrap().len(), 1);
        assert_eq!(parsed["animations"].as_array().unwrap().len(), 1);
        assert!(parsed["accessors"][0]["min"].is_array());
        assert!(parsed["accessors"][0]["max"].is_array());

        // Chunk 1: BIN
        let bin_hdr = 20 + json_len;
        let bin_len = u32::from_le_bytes(glb[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
        let bin_type = u32::from_le_bytes(glb[bin_hdr + 4..bin_hdr + 8].try_into().unwrap());
        assert_eq!(bin_type, 0x004E_4942);
        assert_eq!(bin_len % 4, 0);
        assert_eq!(bin_hdr + 8 + bin_len, total_len);
    }

    #[test]
    fn html_viewer_embeds_valid_base64_glb_and_no_cdn() {
        let scene = sample_triangle_scene(false);
        let glb = write_glb(&scene).unwrap();
        let html = export_glb_to_html("Bracket <Stress>", &glb);
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("Bracket &lt;Stress&gt;"));
        assert!(html.contains(&base64_encode(&glb)));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
    }

    #[test]
    fn glb_mode_index_and_multi_scalar_attributes() {
        let mut res = crate::run::empty_result(&crate::model::Project::default(), 0);
        res.visuals.push(Visual::Mesh {
            comp: 1,
            src: NodeSrc::Mp(0),
            nodes: Arc::new(vec![0, 1, 2]),
            tris: Arc::new(vec![[0, 1, 2]]),
            tri_elem: Arc::new(vec![0]),
            lines: Arc::new(vec![]),
            color: [120, 140, 180],
            name: "Part".into(),
            stress: Some(0),
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        res.modes.push(crate::result::Mode {
            freq: 15.0,
            damping: 0.01,
            eff_mass: [1.0, 0.0, 0.0],
            frames: vec![
                Snapshot {
                    t: 0.0,
                    mp: vec![vec![[0.0, 0.0, 0.0, 300.0], [1.0, 0.0, 0.0, 310.0], [0.0, 1.0, 0.0, 320.0]]],
                    stress: vec![vec![1.0e6]],
                    ..Default::default()
                },
                Snapshot {
                    t: 0.5,
                    mp: vec![vec![[0.0, 0.0, 0.0, 300.0], [1.0, 0.0, 0.1, 350.0], [0.0, 1.0, 0.0, 320.0]]],
                    stress: vec![vec![2.0e6]],
                    ..Default::default()
                },
            ],
        });
        res.modes.push(crate::result::Mode {
            freq: 42.0,
            damping: 0.02,
            eff_mass: [0.0, 2.0, 0.0],
            frames: vec![
                Snapshot {
                    t: 0.0,
                    mp: vec![vec![[0.0, 0.0, 0.0, 300.0], [1.0, 0.0, 0.0, 310.0], [0.0, 1.0, 0.0, 320.0]]],
                    stress: vec![vec![1.0e6]],
                    ..Default::default()
                },
                Snapshot {
                    t: 0.5,
                    mp: vec![vec![[0.0, 0.0, 0.0, 300.0], [1.0, 0.0, 0.8, 400.0], [0.0, 1.0, 0.0, 320.0]]],
                    stress: vec![vec![9.0e6]],
                    ..Default::default()
                },
            ],
        });

        let opts = GlbExtendedOptions {
            base: GlbOptions::default(),
            mode_index: Some(1),
            scalar_field: GlbScalarField::Temperature,
            extra_scalar_fields: vec![GlbScalarField::VonMisesStress, GlbScalarField::Displacement],
            attach_all_scalars: false,
        };
        let glb = export_case_to_glb_ext(&res, &opts).unwrap();
        let j = glb_json(&glb);
        assert_eq!(j["scenes"][0]["extras"]["scalarLabel"], "Temperature [K]");
        let attrs = &j["meshes"][0]["primitives"][0]["attributes"];
        assert!(attrs.get("_OMP_SCALAR_VON_MISES_STRESS_PA").is_some());
        assert!(attrs.get("_OMP_SCALAR_DISPLACEMENT_M").is_some());
        // Position max z on mode 1 frame 1 should be ~0.8 (not 0.1 from mode 0)
        let pos_acc = attrs["POSITION"].as_u64().unwrap() as usize;
        let max_z = j["accessors"][pos_acc]["max"][2].as_f64().unwrap();
        assert!((max_z - 0.8).abs() < 1e-5, "mode 1 max_z = {max_z}");
    }
}
