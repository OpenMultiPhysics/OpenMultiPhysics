//! Scene side of the tier-T1 path tracer: the material and primitive records, the conversion of a [`RenderScene`], the
//! lights and their derived constants, the multiple-scattering compensation tables, the environment map with its
//! importance-sampling CDFs, and the CPU build of the BVHs and the buffers the compute shaders read.
//!
//! Everything the GPU sees is in *render space* (`x_r = (x - center) / radius`, computed in `f64`, see
//! [`RenderSpace`]). The conversion keeps the world-space `f64` data of the extraction; only [`PtCpu::build`] turns it into
//! `f32`.

use super::accel::{
    BuildQuality, BvhNode, FlatBvh, GpuCapsule, GpuSphere, GpuTriangle, Primitive, RenderSpace, build_flat_bvh, reorder,
};
use super::project::{Cam, NEAR};
use super::scene::{RenderScene, apply_cmap};
use super::volume::{PtVolume, WATER_ABSORPTION, WATER_IOR};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Edge of the compensation tables (cos(theta) by perceptual roughness).
pub const TABLE_N: usize = 32;
/// Index of "no BVH of this kind" in the shader constants.
pub const NONE: u32 = u32::MAX;
/// `(1 - cos)` of the Sun's default angular radius is computed from this [rad].
pub const SUN_RADIUS: f64 = 4.65e-3;

// ------------------------------------------------------------------------------------------------ colors

/// sRGB (IEC 61966-2-1) electro-optical transfer function.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// sRGB opto-electronic transfer function (input clamped to 0..1).
pub fn linear_to_srgb(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

pub fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Cached 256-entry sRGB byte -> linear float lookup table (IEC 61966-2-1).
#[inline]
pub fn srgb_u8_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

#[inline]
fn dec(c: u8) -> f32 {
    srgb_u8_lut()[c as usize]
}

/// Linear RGB of an sRGB byte triple.
pub fn rgb8_to_linear(c: [u8; 3]) -> [f32; 3] {
    [dec(c[0]), dec(c[1]), dec(c[2])]
}

// ------------------------------------------------------------------------------------------------ materials, primitives

/// What a surface does with light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialKind {
    /// Lambert, or Lambert + GGX (metallic-roughness with energy compensation).
    Standard = 0,
    /// Smooth dielectric (glass, water): exact Fresnel, delta reflection and refraction.
    Glass = 1,
    /// Emits `emission` and reflects nothing.
    Emissive = 2,
}

/// A material of the scene. The color of a surface comes from the primitive (per-corner colors or the colormap), times the base
/// color texture when the material has one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PtMaterial {
    pub kind: MaterialKind,
    pub metallic: f32,
    /// perceptual roughness (alpha = max(r^2, 2e-3))
    pub roughness: f32,
    /// `false`: Lambert only (the plain diffuse look and every colormapped surface)
    pub specular: bool,
    /// index of refraction of a `Glass`, and of the dielectric of a `Standard` material with `transmission > 0`
    pub ior: f32,
    /// radiance of an `Emissive`, and the emission added to a `Standard` surface [W/(m^2 sr)] (both sides)
    pub emission: [f32; 3],
    /// absorption coefficient inside a `Glass` (Beer-Lambert), linear sRGB primaries [1/m]
    pub absorption: [f32; 3],
    /// `Standard`: fraction of the dielectric part that is a rough dielectric interface (reflection and refraction, Walter et al.
    /// 2007) instead of the diffuse base (glTF `KHR_materials_transmission`); the transmitted light is tinted by the base color
    pub transmission: f32,
    /// texture layers ([`PtGeometry::textures`]) of the base color, normal, roughness / metallic (glTF packing: G roughness, B
    /// metallic) and opacity (R) maps; [`NONE`] where the material has none
    pub tex: [u32; 4],
    /// texture coordinates: 0 the mesh's UVs where it has them, else triplanar; 1 triplanar; 2 the mesh's UVs only
    pub uv_mode: u32,
    /// edge of one texture tile of the triplanar projection [m]
    pub uv_scale: f32,
    /// OpenPBR EON rough diffuse roughness in `[0, 1]` (Portsmouth et al. 2024; 0 = exact Lambert)
    pub diffuse_roughness: f32,
    /// OpenPBR F82 grazing edge tint multiplier in `[0, 1]^3` for conductors (`[1.0; 3]` = exact Schlick)
    pub edge_tint: [f32; 3],
    /// Optional Hapke (2012) IMSA particulate regolith BRDF parameters (`bsdf_kind = 2.0`).
    pub hapke: Option<omp_core::materials::HapkeParams>,
}

/// `alpha` below which a transmissive material is a smooth (delta) interface.
pub const SMOOTH_ALPHA: f64 = 2.5e-3;

impl PtMaterial {
    pub const LAMBERT: PtMaterial = PtMaterial {
        kind: MaterialKind::Standard,
        metallic: 0.0,
        roughness: 1.0,
        specular: false,
        ior: 1.5,
        emission: [0.0; 3],
        absorption: [0.0; 3],
        transmission: 0.0,
        tex: [NONE; 4],
        uv_mode: 0,
        uv_scale: 0.0,
        diffuse_roughness: 0.0,
        edge_tint: [1.0; 3],
        hapke: None,
    };
    /// Metallic-roughness material with the GGX lobe.
    pub fn pbr(metallic: f32, roughness: f32) -> Self {
        PtMaterial {
            metallic: metallic.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.0, 1.0),
            specular: true,
            ..Self::LAMBERT
        }
    }
    /// Sets EON diffuse roughness in `[0, 1]`.
    pub fn with_diffuse_roughness(mut self, r: f32) -> Self {
        self.diffuse_roughness = if r.is_finite() { r.clamp(0.0, 1.0) } else { 0.0 };
        self
    }
    /// Sets F82-tint conductor edge tint multiplier in `[0, 1]^3`.
    pub fn with_edge_tint(mut self, tint: [f32; 3]) -> Self {
        self.edge_tint = tint.map(|c| if c.is_finite() { c.clamp(0.0, 1.0) } else { 1.0 });
        self
    }
    pub fn glass(ior: f32) -> Self {
        PtMaterial { kind: MaterialKind::Glass, ior, ..Self::LAMBERT }
    }
    /// A smooth dielectric that absorbs `absorption` [1/m] along the path inside it (Beer-Lambert).
    pub fn absorbing_glass(ior: f32, absorption: [f32; 3]) -> Self {
        PtMaterial { kind: MaterialKind::Glass, ior, absorption: absorption.map(|a| a.max(0.0)), ..Self::LAMBERT }
    }
    /// Pure metallic GGX conductor with perceptual roughness `roughness`.
    pub fn metal(roughness: f32) -> Self {
        Self::pbr(1.0, roughness)
    }
    /// Water at 20 °C: ior 1.333, the absorption of pure water ([`WATER_ABSORPTION`]).
    pub fn water() -> Self {
        Self::absorbing_glass(WATER_IOR, WATER_ABSORPTION)
    }
    /// Material for a free-surface [`LiquidAppearance`](omp_core::cfd::viz::LiquidAppearance) preset:
    /// glossy metallic GGX conductor for `LiquidMetal`, or smooth absorbing dielectric with physical IOR
    /// and Beer-Lambert absorption scaled by `absorption_scale` for dielectric liquids.
    pub fn liquid(style: omp_core::cfd::viz::LiquidAppearance, absorption_scale: f32) -> Self {
        if matches!(style, omp_core::cfd::viz::LiquidAppearance::LiquidMetal) {
            Self::pbr(style.metallic(), style.roughness())
        } else {
            let k = if absorption_scale.is_finite() { absorption_scale.max(0.0) } else { 1.0 };
            Self::absorbing_glass(style.ior(), style.absorption().map(|a| a * k))
        }
    }
    pub fn emissive(rgb: [f32; 3]) -> Self {
        PtMaterial { kind: MaterialKind::Emissive, emission: rgb, ..Self::LAMBERT }
    }
    /// A metallic-roughness material with transmission `t` (0..1) through a dielectric of index `ior` (a rough dielectric
    /// interface for `roughness > 0.05`, else smooth).
    pub fn transmissive(metallic: f32, roughness: f32, t: f32, ior: f32) -> Self {
        PtMaterial {
            transmission: t.clamp(0.0, 1.0),
            ior: if ior.is_finite() && ior > 0.0 { ior } else { 1.5 },
            ..Self::pbr(metallic, roughness)
        }
    }
    /// Whether the material reads any texture.
    pub fn textured(&self) -> bool {
        self.tex.iter().any(|t| *t != NONE)
    }
    /// The material of a [`MaterialAppearance`](omp_core::materials::MaterialAppearance) with the texture layers `tex` (from
    /// [`PtGeometry::texture_layer`]). Without transmission, emission and textures it is exactly [`PtMaterial::pbr`], so the
    /// images of appearances without the new features do not change.
    pub fn from_appearance(a: &omp_core::materials::MaterialAppearance, tex: [u32; 4]) -> Self {
        let mut m = Self::pbr(a.metallic, a.roughness);
        if a.transmission > 0.0 && a.transmission.is_finite() {
            m.transmission = a.transmission.min(1.0);
            m.ior = if a.ior.is_finite() && a.ior > 0.0 { a.ior } else { 1.5 };
        }
        let k = if a.emissive_strength.is_finite() { a.emissive_strength.max(0.0) } else { 0.0 };
        if a.emissive != [0; 3] && k > 0.0 {
            m.emission = rgb8_to_linear(a.emissive).map(|c| c * k);
        }
        if tex.iter().any(|t| *t != NONE) {
            m.tex = tex;
            m.uv_mode = match a.uv_mode {
                omp_core::materials::UvMode::Auto => 0,
                omp_core::materials::UvMode::Triplanar => 1,
                omp_core::materials::UvMode::Uv => 2,
            };
            m.uv_scale = if a.uv_scale.is_finite() && a.uv_scale > 0.0 { a.uv_scale } else { 0.1 };
        }
        m.hapke = a.hapke;
        m
    }
}

/// A triangle in world space with per-corner shading data.
#[derive(Clone, Debug)]
pub struct PtTri {
    pub v: [[f64; 3]; 3],
    /// unit vertex normals
    pub n: [[f32; 3]; 3],
    /// sRGB, not premultiplied
    pub rgba: [[u8; 4]; 3],
    /// colormap value per corner (NaN: not colormapped)
    pub val: [f32; 3],
    pub mat: u32,
    /// colors are final (not shaded)
    pub unlit: bool,
    /// never cast direct or indirect shadows (result slice planes)
    pub no_shadow: bool,
}

/// An analytic sphere with the rotation that its octant bands follow (`q` = w, x, y, z).
#[derive(Clone, Debug)]
pub struct PtSphere {
    pub c: [f64; 3],
    pub r: f64,
    pub q: [f64; 4],
    pub rgba: [[u8; 4]; 2],
    pub mat: u32,
}

#[derive(Clone, Debug)]
pub struct PtCapsule {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub r: f64,
    pub rgba: [u8; 4],
    pub mat: u32,
}

/// The world-space geometry and materials the path tracer works on.
#[derive(Clone, Debug)]
pub struct PtGeometry {
    pub tris: Vec<PtTri>,
    pub spheres: Vec<PtSphere>,
    pub capsules: Vec<PtCapsule>,
    pub materials: Vec<PtMaterial>,
    /// colormap of the triangle values (None: the viewer's blue-red map)
    pub cmap: Option<wbm::render::Colormap>,
    /// a scalar volume (emission-absorption, single scattering)
    pub volume: Option<PtVolume>,
    /// texture layers of the materials (`PtMaterial::tex`)
    pub textures: Vec<Arc<TexImage>>,
    /// per triangle (index into `tris`; shorter than `tris` or `None`: no record) the corners in the object frame and the mesh's
    /// texture coordinates, for the textured materials
    pub tri_tex: Vec<Option<TexCorners>>,
    /// per triangle (index into `tris`; shorter than `tris`: 0) 10-bit hashed component/object ID for denoiser edge/history separation
    pub tri_obj: Vec<u16>,
    /// problems met while converting the scene (textures that could not be read)
    pub warnings: Vec<String>,
}

impl Default for PtGeometry {
    fn default() -> Self {
        PtGeometry {
            tris: vec![],
            spheres: vec![],
            capsules: vec![],
            materials: vec![PtMaterial::LAMBERT],
            cmap: None,
            volume: None,
            textures: vec![],
            tri_tex: vec![],
            tri_obj: vec![],
            warnings: vec![],
        }
    }
}

// ------------------------------------------------------------------------------------------------ textures

/// Largest edge of a texture layer [texels]; larger images are downsampled when they are read.
pub const TEX_MAX: u32 = 1024;
/// Most texture layers of one scene (one layer of 1024 x 1024 RGBA8 is 4 MiB).
pub const TEX_MAX_LAYERS: usize = 32;

/// Largest edge [px] of an image read as a texture or an environment map: larger files are refused from their header, before
/// anything is decoded or allocated.
pub const IMAGE_MAX_EDGE: u64 = 16384;
/// Largest pixel count of an image read as a texture or an environment map (64 Mpx).
pub const IMAGE_MAX_PIXELS: u64 = 64 << 20;

/// Err (with `what` and the limits) when an image of `w` x `h` pixels is larger than [`IMAGE_MAX_EDGE`] or [`IMAGE_MAX_PIXELS`].
pub fn check_image_size(w: u64, h: u64, what: &str) -> Result<(), String> {
    if w > IMAGE_MAX_EDGE || h > IMAGE_MAX_EDGE || w.saturating_mul(h) > IMAGE_MAX_PIXELS {
        return Err(format!(
            "{what}: {w} x {h} pixels is larger than this renderer reads ({IMAGE_MAX_EDGE} per side, {} Mpx); scale it down",
            IMAGE_MAX_PIXELS >> 20
        ));
    }
    Ok(())
}

/// A texture image: RGBA8 (as stored in the file: sRGB for base color, linear for the data maps), square, `size` a power of two
/// up to [`TEX_MAX`] (the image is resampled to it).
#[derive(Debug)]
pub struct TexImage {
    /// where it came from (resolved path, or a name for generated images)
    pub key: String,
    pub size: u32,
    pub rgba: Vec<u8>,
}

impl TexImage {
    /// A texture from RGBA8 pixels of `size` x `size` (a power of two, at most [`TEX_MAX`]).
    pub fn from_rgba(key: &str, size: u32, rgba: Vec<u8>) -> Result<Self, String> {
        if !size.is_power_of_two() || size > TEX_MAX || rgba.len() != (size * size * 4) as usize {
            return Err(format!(
                "texture {key}: {size} x {size} is not a power of two up to {TEX_MAX}, or the pixels do not match"
            ));
        }
        Ok(TexImage { key: key.to_string(), size, rgba })
    }

    /// Reads an image file (PNG, JPEG or Radiance HDR, the formats of the `image` crate here) and resamples it to a square power
    /// of two (the next one above its larger edge, at most [`TEX_MAX`]). Cached by path and modification time.
    pub fn load(path: &std::path::Path) -> Result<Arc<TexImage>, String> {
        static CACHE: Mutex<Vec<(String, Arc<TexImage>)>> = Mutex::new(Vec::new());
        let mtime = std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let key = format!("{}|{mtime}", path.display());
        if let Ok(c) = CACHE.lock()
            && let Some((_, t)) = c.iter().find(|(k, _)| *k == key)
        {
            return Ok(t.clone());
        }
        // the size from the header first: a huge image is refused before it is decoded
        let what = format!("texture {}", path.display());
        let (w, h) = image::ImageReader::open(path)
            .and_then(|r| r.with_guessed_format())
            .map_err(|e| format!("{what}: {e}"))?
            .into_dimensions()
            .map_err(|e| format!("{what}: {e}"))?;
        check_image_size(w as u64, h as u64, &what)?;
        let img = image::open(path).map_err(|e| format!("{what}: {e}"))?.to_rgba8();
        let edge = img.width().max(img.height()).max(1);
        let size = edge.next_power_of_two().min(TEX_MAX);
        let img = if img.width() == size && img.height() == size {
            img
        } else {
            image::imageops::resize(&img, size, size, image::imageops::FilterType::Triangle)
        };
        let t = Arc::new(TexImage { key: path.display().to_string(), size, rgba: img.into_raw() });
        if let Ok(mut c) = CACHE.lock() {
            if c.len() >= 64 {
                c.remove(0);
            }
            c.push((key, t.clone()));
        }
        Ok(t)
    }

    /// The pixels resampled to `size` x `size` (the layer size of a texture array).
    pub fn resampled(&self, size: u32) -> Vec<u8> {
        if size == self.size {
            return self.rgba.clone();
        }
        match image::RgbaImage::from_raw(self.size, self.size, self.rgba.clone()) {
            Some(img) => image::imageops::resize(&img, size, size, image::imageops::FilterType::Triangle).into_raw(),
            None => vec![255; (size * size * 4) as usize],
        }
    }
}

/// The texture coordinates of a triangle of a textured material: its corners in the object frame [m] (body frame of a rigid
/// body, the undeformed position of a finite-element mesh; the triplanar projection follows the part) and the mesh's UVs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TexCorners {
    pub obj: [[f32; 3]; 3],
    pub uv: Option<[[f32; 2]; 3]>,
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

impl PtGeometry {
    /// Adds a material (merging equal ones) and returns its index.
    pub fn add_material(&mut self, m: PtMaterial) -> u32 {
        if let Some(i) = self.materials.iter().position(|x| *x == m) {
            return i as u32;
        }
        self.materials.push(m);
        (self.materials.len() - 1) as u32
    }

    /// Whether any triangle carries a field value to colormap, or the scene has a (colormapped) volume: the data-faithful
    /// pipeline is then the default.
    pub fn has_colormapped(&self) -> bool {
        self.volume.is_some() || self.tris.iter().any(|t| t.val.iter().all(|v| v.is_finite()))
    }

    /// The texture layer of the image at `path` (resolved against `base_dir`), loading it once per geometry; `None` (and a
    /// warning) when it cannot be read or the scene has [`TEX_MAX_LAYERS`] already.
    pub fn texture_layer(&mut self, path: &str, base_dir: Option<&std::path::Path>) -> Option<u32> {
        let Some(resolved) = omp_core::materials::resolve_texture(path, base_dir) else {
            let w = format!(
                "texture '{path}' not found{}",
                base_dir.map_or(String::new(), |d| format!(" (relative paths are read from {})", d.display()))
            );
            if !self.warnings.contains(&w) {
                self.warnings.push(w);
            }
            return None;
        };
        let key = resolved.display().to_string();
        if let Some(i) = self.textures.iter().position(|t| t.key == key) {
            return Some(i as u32);
        }
        if self.textures.len() >= TEX_MAX_LAYERS {
            let w = format!("more than {TEX_MAX_LAYERS} textures in the scene: '{path}' is left out");
            if !self.warnings.contains(&w) {
                self.warnings.push(w);
            }
            return None;
        }
        match TexImage::load(&resolved) {
            Ok(t) => {
                self.textures.push(t);
                Some((self.textures.len() - 1) as u32)
            }
            Err(e) => {
                if !self.warnings.contains(&e) {
                    self.warnings.push(e);
                }
                None
            }
        }
    }

    /// The material of an appearance (textures loaded into this geometry).
    pub fn appearance_material(
        &mut self,
        a: &omp_core::materials::MaterialAppearance,
        base_dir: Option<&std::path::Path>,
    ) -> PtMaterial {
        let maps = &a.maps;
        let mut tex = [NONE; 4];
        for (k, p) in [&maps.base_color, &maps.normal, &maps.roughness_metallic, &maps.opacity].into_iter().enumerate()
        {
            if let Some(p) = p.as_deref().filter(|p| !p.trim().is_empty()) {
                tex[k] = self.texture_layer(p, base_dir).unwrap_or(NONE);
            }
        }
        PtMaterial::from_appearance(a, tex)
    }

    /// The path-traced view of an extracted scene. Triangles keep their per-corner normals, colors and field values; the
    /// material appearance of a part (`WorldTri::look`) becomes its material (GGX, transmission, emission, textures), else
    /// metallic / roughness of `WorldTri::mat` a GGX material. Colormapped triangles get the plain metallic-roughness material of
    /// their appearance: no textures, transmission or emission (the legend stays true). Analytic spheres
    /// stay analytic. Segments become capsules whose radius is the stroke's half width at the segment's depth (strokes of low
    /// alpha, the ground grid and the world axes are guides of the viewer and are left out). Overlay markers and labels are not
    /// geometry.
    pub fn from_render_scene(sc: &RenderScene, cam: &Cam) -> Self {
        let mut g = PtGeometry { cmap: sc.cmap, ..Default::default() };
        let base_dir = sc.base_dir.as_deref();
        let mut ids: HashMap<(u32, u32), u32> = HashMap::new();
        // material of each look (index into sc.looks), loaded on first use
        let mut look_mat: HashMap<u32, (u32, bool, bool)> = HashMap::new();
        let mut look = |g: &mut PtGeometry, k: u32| -> Option<(u32, bool, bool)> {
            if let Some(v) = look_mat.get(&k) {
                return Some(*v);
            }
            let a = sc.looks.get(k as usize)?;
            let m = g.appearance_material(a, base_dir);
            let v = (g.add_material(m), m.textured(), m.transmission > 0.0);
            look_mat.insert(k, v);
            Some(v)
        };
        let mut tri_info: Vec<(u32, u32)> = Vec::with_capacity(sc.tris.len());
        for (idx, t) in sc.tris.iter().enumerate() {
            if !t.v.iter().flatten().all(|x| x.is_finite()) {
                continue;
            }
            let mapped = t.val.iter().all(|v| v.is_finite());
            let mut textured = false;
            let mut transmissive = false;
            let looked = if mapped || t.look == u32::MAX { None } else { look(&mut g, t.look) };
            let mat = match (looked, t.mat) {
                (Some((m, tx, tr)), _) => {
                    textured = tx;
                    transmissive = tr;
                    m
                }
                (None, None) => 0,
                (None, Some((m, r))) => {
                    *ids.entry((m.to_bits(), r.to_bits())).or_insert_with(|| g.add_material(PtMaterial::pbr(m, r)))
                }
            };
            let out_i = tri_info.len();
            if textured {
                // corners in the object frame (the world corners when the scene gave none: a projection fixed in space)
                let tc = sc
                    .tex_corners
                    .get(t.tex as usize)
                    .copied()
                    .unwrap_or_else(|| TexCorners { obj: t.v.map(|p| p.map(|x| x as f32)), uv: None });
                g.tri_tex.resize(out_i, None);
                g.tri_tex.push(Some(tc));
            }
            let flags = (u32::from(mapped) << 30) | (u32::from(transmissive) << 31);
            tri_info.push((idx as u32, mat | flags));
        }
        let convert_tri = |&(idx, packed): &(u32, u32)| -> (PtTri, u16) {
            let t = &sc.tris[idx as usize];
            let mapped = (packed & (1 << 30)) != 0;
            let transmissive = (packed & (1 << 31)) != 0;
            let mat = packed & 0x3fff_ffff;
            let fnorm = cross3(sub3(t.v[1], t.v[0]), sub3(t.v[2], t.v[0]));
            let fl = len3(fnorm);
            let n = t.n.map(|n| {
                let l = len3(n);
                if l > 1e-12 {
                    [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
                } else if fl > 1e-300 {
                    [(fnorm[0] / fl) as f32, (fnorm[1] / fl) as f32, (fnorm[2] / fl) as f32]
                } else {
                    [0.0, 0.0, 1.0]
                }
            });
            let mut rgba = t.col.map(|c| c.to_srgba_unmultiplied());
            if transmissive {
                // a transmissive surface shows its coverage by refraction, not by alpha (it would be dimmed twice)
                rgba.iter_mut().for_each(|c| c[3] = 255);
            }
            (
                PtTri {
                    v: t.v,
                    n,
                    rgba,
                    val: if mapped { t.val } else { [f32::NAN; 3] },
                    mat,
                    unlit: !t.shade,
                    no_shadow: t.no_shadow,
                },
                hash_obj_id(t.comp),
            )
        };
        let (tris, tri_obj): (Vec<PtTri>, Vec<u16>) = if tri_info.len() >= 4096 {
            tri_info.par_iter().map(convert_tri).unzip()
        } else {
            tri_info.iter().map(convert_tri).unzip()
        };
        g.tris = tris;
        g.tri_obj = tri_obj;
        for s in &sc.spheres {
            if !(s.radius > 0.0) || !s.center.iter().all(|x| x.is_finite()) {
                continue;
            }
            let mat = if s.look == u32::MAX { 0 } else { look(&mut g, s.look).map_or(0, |v| v.0) };
            g.spheres.push(PtSphere {
                c: s.center,
                r: s.radius,
                q: s.q,
                rgba: s.colors.map(|c| c.to_srgba_unmultiplied()),
                mat,
            });
        }
        const AXES: [[u8; 4]; 3] = [[220, 70, 70, 255], [70, 190, 70, 255], [80, 120, 230, 255]];
        for s in &sc.segs {
            if s.rgba[3] < 128 || (s.a == [0.0; 3] && AXES.contains(&s.rgba)) {
                continue;
            }
            let mid = [(s.a[0] + s.b[0]) * 0.5, (s.a[1] + s.b[1]) * 0.5, (s.a[2] + s.b[2]) * 0.5];
            let r = if cam.ortho {
                s.half as f64 / cam.ortho_scale
            } else {
                s.half as f64 * cam.depth(mid).max(NEAR) / cam.focal
            };
            if !(r > 0.0) || !r.is_finite() || !s.a.iter().chain(&s.b).all(|x| x.is_finite()) {
                continue;
            }
            g.capsules.push(PtCapsule { a: s.a, b: s.b, r, rgba: s.rgba, mat: 0 });
        }
        if let Some(m) = &sc.media {
            g.add_media(m);
        }
        g
    }

    /// Number of triangles that carry a texture record (no allocation).
    pub fn tex_record_count(&self) -> usize {
        if self.tri_tex.is_empty() {
            return 0;
        }
        self.tris
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                matches!(self.tri_tex.get(*i), Some(Some(_)))
                    && self.materials.get(t.mat as usize).is_some_and(|m| m.textured())
                    && !t.val.iter().all(|v| v.is_finite())
            })
            .count()
    }

    /// The index of the texture record of every triangle (`NONE` without), in triangle order; the records are the `Some` entries
    /// of [`tri_tex`](Self::tri_tex) whose material is textured.
    pub fn tex_records(&self) -> (Vec<u32>, Vec<f32>) {
        if self.tri_tex.is_empty() {
            return (vec![NONE; self.tris.len()], Vec::new());
        }
        let mut idx = vec![NONE; self.tris.len()];
        let mut rec: Vec<f32> = vec![];
        for (i, t) in self.tris.iter().enumerate() {
            let Some(Some(tc)) = self.tri_tex.get(i) else { continue };
            if !self.materials.get(t.mat as usize).is_some_and(|m| m.textured()) || t.val.iter().all(|v| v.is_finite())
            {
                continue;
            }
            idx[i] = (rec.len() / TEX_REC) as u32;
            for p in tc.obj {
                rec.extend_from_slice(&p);
            }
            match tc.uv {
                Some(uv) => {
                    for q in uv {
                        rec.extend_from_slice(&q);
                    }
                    rec.push(1.0);
                }
                None => rec.extend_from_slice(&[0.0; 7]),
            }
        }
        (idx, rec)
    }

    /// Per-triangle texture record indices only (without allocating the float record payload).
    fn tex_record_indices(&self) -> Vec<u32> {
        let mut idx = vec![NONE; self.tris.len()];
        if self.tri_tex.is_empty() {
            return idx;
        }
        let mut next = 0u32;
        for (i, t) in self.tris.iter().enumerate() {
            if !matches!(self.tri_tex.get(i), Some(Some(_))) {
                continue;
            }
            if !self.materials.get(t.mat as usize).is_some_and(|m| m.textured()) || t.val.iter().all(|v| v.is_finite())
            {
                continue;
            }
            idx[i] = next;
            next += 1;
        }
        idx
    }

    /// Adds the volume and the liquid surfaces of `m`: the volume with its transfer table, each liquid mesh as triangles of
    /// its optical preset (absorbing dielectric with Beer-Lambert attenuation for dielectric liquids, or glossy metallic GGX
    /// conductor for `LiquidMetal`; closed meshes with outward normals so hit orientation distinguishes inside and outside).
    pub fn add_media(&mut self, m: &super::volume::SceneMedia) {
        if let Some(v) = &m.volume {
            let mut pv = PtVolume::from_medium(v);
            // memory budget: a grid too large for the GPU (or for its 3D texture limit) is downsampled
            let budget = super::volume::volume_budget_bytes();
            if let Some((g, levels)) = pv.grid.fit_budget(budget, super::volume::VOLUME_MAX_DIM) {
                let n0 = pv.grid.n;
                let w = format!(
                    "volume '{}' {}x{}x{} ({:.1} MiB) exceeds the volume budget of {:.2} MiB (OMP_RENDER_VOLUME_MB) or {} cells per axis: rendered at 1/{} resolution, {}x{}x{}",
                    pv.grid.name,
                    n0[0],
                    n0[1],
                    n0[2],
                    (4 * pv.grid.values.len()) as f64 / 1_048_576.0,
                    budget as f64 / 1_048_576.0,
                    super::volume::VOLUME_MAX_DIM,
                    1u32 << levels,
                    g.n[0],
                    g.n[1],
                    g.n[2]
                );
                pv.grid = std::sync::Arc::new(g);
                if !self.warnings.contains(&w) {
                    self.warnings.push(w);
                }
            }
            self.volume = Some(pv);
        }
        if m.liquids.iter().any(|l| !l.tris.is_empty()) {
            use omp_core::cfd::viz::LiquidAppearance;
            let scale = if m.liquid_absorption_scale.is_finite() && m.liquid_absorption_scale >= 0.0 {
                m.liquid_absorption_scale
            } else {
                1.0
            };
            let all_water = m.liquids.iter().filter(|l| !l.tris.is_empty()).all(|l| l.style == LiquidAppearance::Water);
            for l in &m.liquids {
                if l.tris.is_empty() {
                    continue;
                }
                let is_metal = l.style == LiquidAppearance::LiquidMetal;
                let (mat_def, base_rgba, liq_ior) = if is_metal {
                    let c = l.style.shallow_rgb().map(|x| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    (
                        PtMaterial::pbr(l.style.metallic(), l.style.roughness()),
                        [[c[0], c[1], c[2], 255]; 3],
                        l.style.ior(),
                    )
                } else if l.style == LiquidAppearance::Water && all_water {
                    let ior = if m.liquid_ior > 1.0 { m.liquid_ior } else { WATER_IOR };
                    let absorption = if m.liquid_ior <= 1.0 && m.liquid_absorption == [0.0; 3] {
                        WATER_ABSORPTION.map(|a| a * scale)
                    } else if m.liquid_absorption == WATER_ABSORPTION && (scale - 1.0).abs() > 1e-6 {
                        WATER_ABSORPTION.map(|a| a * scale)
                    } else {
                        m.liquid_absorption
                    };
                    (PtMaterial::absorbing_glass(ior, absorption), [[255; 4]; 3], ior)
                } else {
                    (PtMaterial::liquid(l.style, scale), [[255; 4]; 3], l.style.ior())
                };
                let mat_liquid = self.add_material(mat_def);
                let has_foam = l.foam.len() == l.verts.len();
                let shallow_rgb = l.style.shallow_rgb();
                let foam_rgb = l.style.foam_rgb();
                // Lazy whitewater froth material tiers (smoothly blending from clear liquid to rough diffuse crest foam)
                let mut foam_mats: [Option<u32>; 3] = [None; 3];
                let corner_foam_rgba = |fk: f32| -> [u8; 4] {
                    let tc = ((fk - 0.15) / 0.55).clamp(0.0, 1.0);
                    let w = 0.5 + 0.5 * tc;
                    let rgb = [0, 1, 2].map(|c| {
                        let v = shallow_rgb[c] + (foam_rgb[c] - shallow_rgb[c]) * w;
                        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    });
                    [rgb[0], rgb[1], rgb[2], 255]
                };
                for t in &l.tris {
                    let idx = t.map(|i| i as usize);
                    if idx.iter().any(|i| *i >= l.verts.len() || *i >= l.normals.len()) {
                        continue;
                    }
                    let (mat, rgba) = if has_foam {
                        let f = idx.map(|i| {
                            let x = l.foam[i];
                            if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }
                        });
                        let f_avg = (f[0] + f[1] + f[2]) * (1.0 / 3.0);
                        if f_avg >= 0.22 {
                            let tier = if f_avg >= 0.72 {
                                2
                            } else if f_avg >= 0.45 {
                                1
                            } else {
                                0
                            };
                            let fmat = *foam_mats[tier].get_or_insert_with(|| {
                                let fm = if is_metal {
                                    match tier {
                                        0 => PtMaterial::pbr(0.65, 0.25).with_diffuse_roughness(0.40),
                                        1 => PtMaterial::pbr(0.30, 0.48).with_diffuse_roughness(0.55),
                                        _ => PtMaterial::pbr(0.0, 0.72).with_diffuse_roughness(0.65),
                                    }
                                } else {
                                    match tier {
                                        0 => PtMaterial::transmissive(0.0, 0.05, 0.65, liq_ior)
                                            .with_diffuse_roughness(0.55),
                                        1 => PtMaterial::transmissive(0.0, 0.05, 0.30, liq_ior)
                                            .with_diffuse_roughness(0.65),
                                        _ => PtMaterial::pbr(0.0, 0.75).with_diffuse_roughness(0.70),
                                    }
                                };
                                self.add_material(fm)
                            });
                            (fmat, f.map(corner_foam_rgba))
                        } else {
                            (mat_liquid, base_rgba)
                        }
                    } else {
                        (mat_liquid, base_rgba)
                    };
                    self.tris.push(PtTri {
                        v: idx.map(|i| l.verts[i]),
                        n: idx.map(|i| l.normals[i]),
                        rgba,
                        val: [f32::NAN; 3],
                        mat,
                        unlit: false,
                        no_shadow: false,
                    });
                }
            }
        }
    }

    /// The render space of the geometry (center and radius of its bounding box, in `f64`).
    pub fn render_space(&self) -> RenderSpace {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        let mut grow = |p: [f64; 3], r: f64| {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] - r);
                hi[k] = hi[k].max(p[k] + r);
            }
        };
        for t in &self.tris {
            for v in t.v {
                grow(v, 0.0);
            }
        }
        for s in &self.spheres {
            grow(s.c, s.r);
        }
        for c in &self.capsules {
            grow(c.a, c.r);
            grow(c.b, c.r);
        }
        if let Some(v) = &self.volume {
            let (a, b) = v.bounds();
            grow(a, 0.0);
            grow(b, 0.0);
        }
        if lo[0] > hi[0] {
            return RenderSpace { center: [0.0; 3], radius: 1.0 };
        }
        let center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        let h = [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (hi[2] - lo[2]) * 0.5];
        RenderSpace { center, radius: (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt().max(1e-9) }
    }
}

/// The colormap as a 256-entry linear-RGB table (the same table the raster looks colors up in, here decoded to linear).
pub fn cmap_lut(cmap: Option<wbm::render::Colormap>) -> Vec<[f32; 3]> {
    (0..256)
        .map(|i| {
            let c = apply_cmap(cmap, i as f32 / 255.0);
            [dec(c.r()), dec(c.g()), dec(c.b())]
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ compensation tables

/// The shared roughness remap of the tables and the shader: `alpha = max(r^2, 2e-3)`.
pub fn alpha_of(r: f64) -> f64 {
    (r * r).max(2e-3)
}

fn lambda(z: f64, a: f64) -> f64 {
    0.5 * ((a * a * (1.0 - z * z) + z * z).sqrt() / z - 1.0)
}

/// Directional albedo `E(mu, alpha)` of the GGX reflection lobe, by stratified visible-normal sampling in `f64`:
/// `F = 1` when `f0` is `None` (`E_1` of the metal lobe), else the Fresnel-Schlick term of `f0` (`E_d` of the dielectric
/// base). `grid x grid` samples: deterministic.
pub fn directional_albedo(mu: f64, alpha: f64, f0: Option<f64>, grid: usize) -> f64 {
    let mu = mu.clamp(1e-4, 1.0);
    let wo = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
    let ws = {
        let v = [wo[0] * alpha, wo[1] * alpha, wo[2]];
        let l = len3(v);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let lo = lambda(mu, alpha);
    let mut sum = 0.0;
    for i in 0..grid {
        let phi = 2.0 * PI * (i as f64 + 0.5) / grid as f64;
        for j in 0..grid {
            let u2 = (j as f64 + 0.5) / grid as f64;
            let z = (1.0 - u2) * (1.0 + ws[2]) - ws[2];
            let s = (1.0 - z * z).clamp(0.0, 1.0).sqrt();
            let h = [s * phi.cos() + ws[0], s * phi.sin() + ws[1], z + ws[2]];
            let hn = [h[0] * alpha, h[1] * alpha, h[2]];
            let l = len3(hn);
            let h = [hn[0] / l, hn[1] / l, hn[2] / l];
            let ch = wo[0] * h[0] + wo[1] * h[1] + wo[2] * h[2];
            if ch <= 0.0 {
                continue;
            }
            let wi = [2.0 * ch * h[0] - wo[0], 2.0 * ch * h[1] - wo[1], 2.0 * ch * h[2] - wo[2]];
            if wi[2] <= 1e-6 {
                continue;
            }
            let li = lambda(wi[2], alpha);
            let f = match f0 {
                None => 1.0,
                Some(f0) => f0 + (1.0 - f0) * (1.0 - ch).powi(5),
            };
            sum += f * (1.0 + lo) / (1.0 + lo + li);
        }
    }
    sum / (grid * grid) as f64
}

/// Mean albedo `2 int E(mu) mu dmu` of a GGX lobe over the hemisphere (`E-bar`), by midpoint quadrature in `mu`.
pub fn mean_albedo(alpha: f64, f0: Option<f64>, grid: usize, mu_steps: usize) -> f64 {
    (0..mu_steps)
        .map(|k| {
            let mu = (k as f64 + 0.5) / mu_steps as f64;
            2.0 * directional_albedo(mu, alpha, f0, grid) * mu / mu_steps as f64
        })
        .sum()
}

/// Tables of the multiple-scattering compensation (`TABLE_N` x `TABLE_N`, row = perceptual roughness, column = cos theta;
/// both axes include their end points): `e1` of the metal lobe, `ed` of the dielectric base, and `ebar_d` per roughness.
#[derive(Clone, Debug)]
pub struct CompTables {
    pub e1: Vec<f32>,
    pub ed: Vec<f32>,
    pub ebar_d: Vec<f32>,
}

/// Builds the tables (about 0.2 s on 8 cores; cached by [`comp_tables`]).
pub fn build_comp_tables() -> CompTables {
    let n = TABLE_N;
    let rows: Vec<(Vec<f32>, Vec<f32>, f32)> = (0..n)
        .into_par_iter()
        .map(|j| {
            let r = j as f64 / (n - 1) as f64;
            let a = alpha_of(r);
            let mut e1 = Vec::with_capacity(n);
            let mut ed = Vec::with_capacity(n);
            for i in 0..n {
                let mu = (i as f64 / (n - 1) as f64).max(1e-3);
                e1.push(directional_albedo(mu, a, None, 96) as f32);
                ed.push(directional_albedo(mu, a, Some(0.04), 96) as f32);
            }
            (e1, ed, mean_albedo(a, Some(0.04), 64, 64) as f32)
        })
        .collect();
    let mut t = CompTables { e1: vec![], ed: vec![], ebar_d: vec![] };
    for (e1, ed, eb) in rows {
        t.e1.extend(e1);
        t.ed.extend(ed);
        t.ebar_d.push(eb);
    }
    t
}

/// The compensation tables, built once per process.
pub fn comp_tables() -> &'static CompTables {
    static T: OnceLock<CompTables> = OnceLock::new();
    T.get_or_init(build_comp_tables)
}

// ------------------------------------------------------------------------------------------------ environment map

/// An equirectangular environment map (z up, row 0 at the zenith), linear RGB, radiance in W/(m^2 sr).
#[derive(Clone, Debug)]
pub struct HdriMap {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<f32>,
}

/// Importance-sampling CDFs of an [`HdriMap`]: `marginal` over the rows (`h + 1` entries), `conditional` per
/// row (`h` rows of `w + 1` entries), each normalized to 1.
#[derive(Clone, Debug)]
pub struct HdriCdf {
    pub marginal: Vec<f32>,
    pub conditional: Vec<f32>,
}

impl HdriMap {
    /// A procedural test environment: a sky gradient, a dark ground, a small bright Sun spot and a rectangular "window".
    pub fn procedural(w: usize, h: usize) -> Self {
        let mut rgb = vec![0f32; w * h * 3];
        let sun = {
            let (t, p) = (40f64.to_radians(), 120f64.to_radians());
            [t.sin() * p.cos(), t.sin() * p.sin(), t.cos()]
        };
        for i in 0..h {
            let theta = PI * (i as f64 + 0.5) / h as f64;
            for j in 0..w {
                let phi = 2.0 * PI * (j as f64 + 0.5) / w as f64;
                let d = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()];
                let mut c = if theta < 0.5 * PI {
                    let s = (theta / (0.5 * PI)).powf(0.7);
                    [0.15 + 0.4 * s, 0.25 + 0.32 * s, 0.50 + 0.15 * s]
                } else {
                    [0.12, 0.11, 0.10]
                };
                let cosang = d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2];
                let ang = cosang.clamp(-1.0, 1.0).acos();
                let spot = 60.0 * (-0.5 * (ang / 0.06).powi(2)).exp();
                c[0] += 1.0 * spot;
                c[1] += 0.85 * spot;
                c[2] += 0.6 * spot;
                if (200f64.to_radians()..230f64.to_radians()).contains(&phi)
                    && (60f64.to_radians()..80f64.to_radians()).contains(&theta)
                {
                    c = [5.0, 5.0, 5.5];
                }
                let k = 3 * (i * w + j);
                rgb[k] = c[0] as f32;
                rgb[k + 1] = c[1] as f32;
                rgb[k + 2] = c[2] as f32;
            }
        }
        HdriMap { w, h, rgb }
    }

    /// Texel of a direction: the same mapping as the shader (theta = acos z, phi = atan2 y x).
    pub fn texel(&self, d: [f64; 3]) -> (usize, usize) {
        let theta = d[2].clamp(-1.0, 1.0).acos();
        let mut phi = d[1].atan2(d[0]);
        if phi < 0.0 {
            phi += 2.0 * PI;
        }
        let j = ((phi / (2.0 * PI)) * self.w as f64) as usize;
        let i = ((theta / PI) * self.h as f64) as usize;
        (i.min(self.h - 1), j.min(self.w - 1))
    }

    /// Bilinear interpolation at `(u, v)` in `[0, 1]^2` (wrap in `u`, clamp in `v`, texel centers at `(j+0.5)/w, (i+0.5)/h`).
    pub fn bilerp(&self, u: f64, v: f64) -> [f32; 3] {
        let (w, h) = (self.w, self.h);
        let x = (u - u.floor()) * w as f64 - 0.5;
        let y = (v.clamp(0.0, 1.0) * h as f64 - 0.5).clamp(0.0, (h - 1) as f64);
        let j0_raw = x.floor() as isize;
        let fx = (x - j0_raw as f64) as f32;
        let j0 = j0_raw.rem_euclid(w as isize) as usize;
        let j1 = (j0 + 1) % w;
        let i0 = (y.floor() as usize).min(h - 1);
        let i1 = (i0 + 1).min(h - 1);
        let fy = (y - i0 as f64) as f32;
        let px = |i: usize, j: usize| {
            let k = 3 * (i * w + j);
            [self.rgb[k], self.rgb[k + 1], self.rgb[k + 2]]
        };
        let (c00, c10, c01, c11) = (px(i0, j0), px(i0, j1), px(i1, j0), px(i1, j1));
        [0, 1, 2].map(|c| {
            let a = c00[c] * (1.0 - fx) + c10[c] * fx;
            let b = c01[c] * (1.0 - fx) + c11[c] * fx;
            a * (1.0 - fy) + b * fy
        })
    }

    pub fn radiance(&self, d: [f64; 3]) -> [f32; 3] {
        let theta = d[2].clamp(-1.0, 1.0).acos();
        let mut phi = d[1].atan2(d[0]);
        if phi < 0.0 {
            phi += 2.0 * PI;
        }
        self.bilerp(phi / (2.0 * PI), theta / PI)
    }

    fn lum_at(&self, i: usize, j: usize) -> f64 {
        let k = 3 * (i * self.w + j);
        lum([self.rgb[k], self.rgb[k + 1], self.rgb[k + 2]]) as f64
    }

    /// The sampling CDFs: separable 3x3 max-dilated luminance `(lum_max + 1e-3 mean) sin(min(v, 1 - v) pi)` per texel
    /// so bilinear boundaries near bright spots do not produce fireflies and poles stay symmetric.
    pub fn build_cdf(&self) -> HdriCdf {
        let (w, h) = (self.w, self.h);
        let mut raw = vec![0f64; w * h];
        for i in 0..h {
            for j in 0..w {
                raw[i * w + j] = self.lum_at(i, j);
            }
        }
        let mut h_max = vec![0f64; w * h];
        for i in 0..h {
            for j in 0..w {
                let jl = (j + w - 1) % w;
                let jr = (j + 1) % w;
                h_max[i * w + j] = raw[i * w + jl].max(raw[i * w + j]).max(raw[i * w + jr]);
            }
        }
        let mut dilated = vec![0f64; w * h];
        for i in 0..h {
            let iu = i.saturating_sub(1);
            let id = (i + 1).min(h - 1);
            for j in 0..w {
                dilated[i * w + j] = h_max[iu * w + j].max(h_max[i * w + j]).max(h_max[id * w + j]);
            }
        }
        let mean = dilated.iter().sum::<f64>() / (w * h).max(1) as f64;
        let eps = 1e-3 * mean.max(1e-12);
        let mut row_sums = vec![0f64; h];
        let mut conditional = vec![0f32; h * (w + 1)];
        for i in 0..h {
            let v = (i as f64 + 0.5) / h as f64;
            let sin_t = (v.min(1.0 - v) * PI).sin();
            let mut acc = 0.0;
            let weights: Vec<f64> = (0..w).map(|j| (dilated[i * w + j] + eps) * sin_t).collect();
            let total: f64 = weights.iter().sum();
            row_sums[i] = total;
            for j in 0..w {
                conditional[i * (w + 1) + j] = (acc / total) as f32;
                acc += weights[j];
            }
            conditional[i * (w + 1) + w] = 1.0;
        }
        let total: f64 = row_sums.iter().sum();
        let mut marginal = vec![0f32; h + 1];
        let mut acc = 0.0;
        for i in 0..h {
            marginal[i] = (acc / total) as f32;
            acc += row_sums[i];
        }
        marginal[h] = 1.0;
        HdriCdf { marginal, conditional }
    }

    /// Solid-angle density of sampling direction `d` with `cdf` (as the shader's `env_pdf` without the selection
    /// probability).
    pub fn pdf(&self, cdf: &HdriCdf, d: [f64; 3]) -> f64 {
        let theta = d[2].clamp(-1.0, 1.0).acos();
        let sin_t = (theta.min(PI - theta)).sin();
        if sin_t < 1e-6 {
            return 0.0;
        }
        let (i, j) = self.texel(d);
        let p_row = (cdf.marginal[i + 1] - cdf.marginal[i]) as f64;
        let c = &cdf.conditional[i * (self.w + 1)..];
        let p_col = (c[j + 1] - c[j]) as f64;
        (self.w * self.h) as f64 * p_row * p_col / (2.0 * PI * PI * sin_t)
    }

    /// Samples a direction from `u` in [0, 1)^2: returns the direction, the solid-angle density and the bilinearly interpolated radiance.
    pub fn sample(&self, cdf: &HdriCdf, u: [f64; 2]) -> ([f64; 3], f64, [f32; 3]) {
        let (w, h) = (self.w, self.h);
        let search = |c: &[f32], u: f64| -> usize {
            let (mut lo, mut hi) = (0usize, c.len() - 1);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if (c[mid] as f64) <= u {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let i = search(&cdf.marginal, u[0]);
        let (m0, m1) = (cdf.marginal[i] as f64, cdf.marginal[i + 1] as f64);
        let dv = ((u[0] - m0) / (m1 - m0).max(1e-30)).clamp(0.0, 0.999_999_9);
        let row = &cdf.conditional[i * (w + 1)..(i + 1) * (w + 1)];
        let j = search(row, u[1]);
        let (c0, c1) = (row[j] as f64, row[j + 1] as f64);
        let du = ((u[1] - c0) / (c1 - c0).max(1e-30)).clamp(0.0, 0.999_999_9);
        let (uu, vv) = ((j as f64 + du) / w as f64, (i as f64 + dv) / h as f64);
        let (theta, phi) = (PI * vv, 2.0 * PI * uu);
        let sin_t = (vv.min(1.0 - vv) * PI).sin();
        let dir = [sin_t * phi.cos(), sin_t * phi.sin(), theta.cos()];
        let pdf = if sin_t < 1e-6 { 0.0 } else { (w * h) as f64 * (m1 - m0) * (c1 - c0) / (2.0 * PI * PI * sin_t) };
        (dir, pdf, self.bilerp(uu, vv))
    }

    /// Exact irradiance on the +z plane `E = int L cos(theta) dOmega` per channel, summed texel by texel in closed form (the
    /// map is piecewise constant in (u, v); `h` must be even so that no row straddles the equator).
    pub fn irradiance_z(&self) -> [f64; 3] {
        let mut e = [0f64; 3];
        let dphi = 2.0 * PI / self.w as f64;
        for i in 0..self.h {
            let (t0, t1) = (PI * i as f64 / self.h as f64, PI * (i + 1) as f64 / self.h as f64);
            if t1 > 0.5 * PI + 1e-12 {
                break;
            }
            let wgt = dphi * (t1.sin().powi(2) - t0.sin().powi(2)) * 0.5;
            for j in 0..self.w {
                let k = 3 * (i * self.w + j);
                for c in 0..3 {
                    e[c] += self.rgb[k + c] as f64 * wgt;
                }
            }
        }
        e
    }

    /// Irradiance on a plane with normal `n` from a downsampled copy of the map (about 0.5 % accurate): used to find the
    /// brightest orientation for the exposure.
    fn irradiance_lum(&self, n: [f64; 3], step_i: usize, step_j: usize) -> f64 {
        let mut e = 0.0;
        for i in (0..self.h).step_by(step_i) {
            let (t0, t1) = (PI * i as f64 / self.h as f64, PI * ((i + step_i).min(self.h)) as f64 / self.h as f64);
            let theta = 0.5 * (t0 + t1);
            for j in (0..self.w).step_by(step_j) {
                // the last block of a row is narrower when step_j does not divide the width
                let bw = (j + step_j).min(self.w) - j;
                let dom = (t0.cos() - t1.cos()) * 2.0 * PI * bw as f64 / self.w as f64;
                let phi = 2.0 * PI * (j as f64 + 0.5 * bw as f64) / self.w as f64;
                let d = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()];
                let c = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
                if c > 0.0 {
                    let mut l = 0.0;
                    let mut cnt = 0.0;
                    for ii in i..(i + step_i).min(self.h) {
                        for jj in j..(j + step_j).min(self.w) {
                            l += self.lum_at(ii, jj);
                            cnt += 1.0;
                        }
                    }
                    e += l / cnt * c * dom;
                }
            }
        }
        e
    }

    pub fn mean_luminance(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..self.h {
            let sin_t = (PI * (i as f64 + 0.5) / self.h as f64).sin();
            for j in 0..self.w {
                s += self.lum_at(i, j) * sin_t;
            }
        }
        // sum(sin) over the rows normalizes to the solid-angle mean
        let wsum: f64 = (0..self.h).map(|i| (PI * (i as f64 + 0.5) / self.h as f64).sin()).sum::<f64>() * self.w as f64;
        s / wsum
    }
}

// ------------------------------------------------------------------------------------------------ lights

/// The Sun: a cone of angular radius `radius` [rad] (0: a delta light) about `dir` (the direction to it), with the normal
/// irradiance `irradiance` [W/m^2] and a color.
#[derive(Clone, Debug)]
pub struct SunLight {
    pub dir: [f64; 3],
    pub irradiance: f64,
    pub radius: f64,
    pub color: [f32; 3],
}

#[derive(Clone, Debug)]
pub enum Environment {
    /// uniform radiance [W/(m^2 sr)] (black: no environment light)
    Uniform([f32; 3]),
    Hdri(Arc<HdriMap>),
}

/// What the camera and the scene see besides the lights ([`super::env`]): a ground plane or shadow catcher, the
/// environment as the background, and fixed exposure constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage {
    pub ground: super::env::GroundMode,
    /// camera rays that leave the scene show the environment (else the background color of the caller)
    pub env_visible: bool,
    /// the exposure reference `E_ref` (None: from the lights, [`PtLighting::derived`]); fixed by the environment so that its
    /// intensity changes the image and the costly search over plane orientations is done once per map
    pub e_ref: Option<f64>,
    /// luminance irradiance of an unoccluded +z plane from all lights (None: computed by [`PtLighting::derived`])
    pub e_ground: Option<f64>,
    /// factor on the radiance of an environment map (`Environment::Hdri`), a frame constant: changing it needs no upload
    pub env_scale: f32,
    /// rotation of an environment map about +z [rad] (the map's content turns counterclockwise seen from above), a frame
    /// constant
    pub env_rot: f32,
}

impl Default for Stage {
    fn default() -> Self {
        Stage {
            ground: Default::default(),
            env_visible: false,
            e_ref: None,
            e_ground: None,
            env_scale: 1.0,
            env_rot: 0.0,
        }
    }
}

/// Linear albedo of the ground plane.
pub const GROUND_ALBEDO: f32 = 0.5;

#[derive(Clone, Debug)]
pub struct PtLighting {
    pub sun: Option<SunLight>,
    pub env: Environment,
    pub stage: Stage,
}

/// Constants derived from the lights (what the shader's `Frame` carries).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LightDerived {
    /// selection probabilities of the sun and the environment: 1 when present (both are sampled at every vertex)
    pub p_sun: f32,
    pub p_env: f32,
    /// exposure `pi / E_ref`: a white Lambert plane in the best-lit orientation gets exactly 1
    pub k_exp: f32,
    pub e_ref: f64,
    /// `1 - cos(radius)`, computed in `f64`
    pub sun_h: f64,
    pub sun_radiance: [f32; 3],
    /// luminance irradiance of an unoccluded +z plane (the reference of the shadow catcher)
    pub e_ground: f64,
}

impl PtLighting {
    /// The default key light of the viewer for a light direction: a sun of irradiance `0.7 pi` and a uniform white environment
    /// of radiance 0.3 (so that `E_ref = pi` and the exposure is 1).
    pub fn key_light(dir: [f64; 3]) -> Self {
        PtLighting {
            sun: Some(SunLight { dir, irradiance: 0.7 * PI, radius: SUN_RADIUS, color: [1.0; 3] }),
            env: Environment::Uniform([0.3; 3]),
            stage: Stage::default(),
        }
    }

    /// A uniform environment only.
    pub fn uniform(rgb: [f32; 3]) -> Self {
        PtLighting { sun: None, env: Environment::Uniform(rgb), stage: Stage::default() }
    }

    /// Luminance irradiance of an unoccluded +z plane from the sun and the environment.
    pub fn ground_irradiance(&self) -> f64 {
        let sun = match &self.sun {
            Some(s) if s.irradiance > 0.0 => {
                let n = (s.dir[0] * s.dir[0] + s.dir[1] * s.dir[1] + s.dir[2] * s.dir[2]).sqrt().max(1e-300);
                lum(s.color) as f64 * s.irradiance * (s.dir[2] / n).max(0.0)
            }
            _ => 0.0,
        };
        let env = match &self.env {
            Environment::Uniform(c) => PI * lum(*c) as f64,
            Environment::Hdri(m) => {
                // (the rotation about z does not change the irradiance of a +z plane)
                let e = m.irradiance_z();
                lum([e[0] as f32, e[1] as f32, e[2] as f32]) as f64 * self.stage.env_scale.max(0.0) as f64
            }
        };
        sun + env
    }

    pub fn derived(&self) -> LightDerived {
        let (sun_lum, sun_h, sun_radiance) = match &self.sun {
            Some(s) if s.irradiance > 0.0 => {
                let h = if s.radius > 0.0 { 2.0 * (0.5 * s.radius).sin().powi(2) } else { 0.0 };
                // radiance of the disc E / (pi sin^2 delta) with sin^2 = h (2 - h); a delta light carries the irradiance
                let k = if h > 0.0 { s.irradiance / (PI * h * (2.0 - h)) } else { s.irradiance };
                (lum(s.color) as f64 * s.irradiance, h, s.color.map(|c| (c as f64 * k) as f32))
            }
            _ => (0.0, 0.0, [0.0; 3]),
        };
        let (env_lum, env_e_max) = match &self.env {
            Environment::Uniform(c) => (lum(*c) as f64, PI * lum(*c) as f64),
            // the exposure reference is given: only whether the map has light matters
            Environment::Hdri(m) if self.stage.e_ref.is_some() => {
                (if self.stage.env_scale > 0.0 && m.rgb.iter().any(|c| *c > 0.0) { 1.0 } else { 0.0 }, 0.0)
            }
            Environment::Hdri(m) => {
                let (si, sj) = ((m.h / 32).max(1), (m.w / 64).max(1));
                // brightest orientation of the environment alone over a Fibonacci set of normals
                let n = 256;
                let best = (0..n)
                    .into_par_iter()
                    .map(|k| {
                        let z = 1.0 - 2.0 * (k as f64 + 0.5) / n as f64;
                        let phi = k as f64 * PI * (3.0 - 5f64.sqrt());
                        let r = (1.0 - z * z).sqrt();
                        m.irradiance_lum([r * phi.cos(), r * phi.sin(), z], si, sj)
                    })
                    .fold(|| 0.0, f64::max)
                    .reduce(|| 0.0, f64::max);
                // the brightest orientation turns with the map: only the scale matters
                let k = self.stage.env_scale.max(0.0) as f64;
                (m.mean_luminance() * k, best * k)
            }
        };
        // Both lights are sampled at every vertex (shader `nee_light`), so each has selection probability 1; the power-based
        // light selection only matters with many lights (emissive triangles), which this tier does not sample yet.
        let (p_sun, p_env) = (if sun_lum > 0.0 { 1.0 } else { 0.0 }, if env_lum > 0.0 { 1.0 } else { 0.0 });
        // E_ref: the sun adds its normal irradiance to the environment's irradiance on the best-lit plane (for a uniform
        // environment that is pi L; for a map the brightest orientation of the map alone is a bound, exact when the sun
        // faces away from it)
        let e_ref = self.stage.e_ref.unwrap_or(sun_lum + env_e_max);
        // the shadow catcher's reference (only computed when the scene has one)
        let e_ground = match self.stage.ground {
            super::env::GroundMode::ShadowCatcher => self.stage.e_ground.unwrap_or_else(|| self.ground_irradiance()),
            _ => 0.0,
        };
        LightDerived {
            p_sun,
            p_env,
            k_exp: if e_ref > 1e-12 { (PI / e_ref) as f32 } else { 1.0 },
            e_ref,
            sun_h,
            sun_radiance,
            e_ground,
        }
    }
}

// ------------------------------------------------------------------------------------------------ CPU build

#[derive(Clone, Debug, Default, Serialize)]
pub struct PtBuildStats {
    pub triangles: usize,
    pub spheres: usize,
    pub capsules: usize,
    pub nodes: usize,
    pub max_depth: u32,
    pub sah_cost: f32,
    /// time of the builder (PLOC + flatten) of the three trees [ms]
    pub bvh_ms: f64,
    /// time of the whole CPU scene build including the buffers [ms]
    pub total_ms: f64,
}

/// What the GPU needs, in render space: three BVHs in one node array, the primitives in leaf order, the per-triangle
/// attributes and the primitive records.
pub struct PtCpu {
    pub space: RenderSpace,
    pub nodes: Vec<BvhNode>,
    pub tris: Vec<GpuTriangle>,
    /// `tri_order[slot]` = index in [`PtGeometry::tris`] of the triangle in leaf slot `slot`
    pub tri_order: Vec<u32>,
    pub spheres: Vec<GpuSphere>,
    pub sphere_order: Vec<u32>,
    pub capsules: Vec<GpuCapsule>,
    pub capsule_order: Vec<u32>,
    /// four `vec4<u32>` per triangle (original order): three corners (normal xyz, value) and (rgba x3, meta); then, from
    /// `prim_words`, one `vec4<u32>` per sphere (rgba of the two octant colors, material, 0) and per capsule (rgba, 0, material,
    /// 0), both in leaf order (the shaders read the packed words from this u32 buffer, never from `f32` bit patterns)
    pub vattr: Vec<[u32; 4]>,
    /// first `vec4` of the sphere / capsule words in `vattr` (capsule `c` is at `prim_words + spheres + c`)
    pub prim_words: u32,
    /// spheres then capsules, three `vec4<f32>` each (leaf order)
    pub prims: Vec<[f32; 4]>,
    /// root node of the triangle, sphere and capsule trees (`NONE` when absent)
    pub roots: [u32; 3],
    /// first `vec4` of the spheres / capsules in `prims`
    pub sphere_base: u32,
    pub capsule_base: u32,
    pub has_transparent: bool,
    pub has_transmissive: bool,
    pub bvh: [FlatBvh; 3],
    pub stats: PtBuildStats,
    /// SAH cost of the three trees when they were built (a refit that doubles it asks for a rebuild)
    pub sah_built: f32,
}

fn pack_rgba(c: [u8; 4]) -> u32 {
    c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16 | (c[3] as u32) << 24
}

fn to_r(space: &RenderSpace, p: [f64; 3]) -> [f32; 3] {
    [
        ((p[0] - space.center[0]) / space.radius) as f32,
        ((p[1] - space.center[1]) / space.radius) as f32,
        ((p[2] - space.center[2]) / space.radius) as f32,
    ]
}

impl PtCpu {
    pub fn build(geom: &PtGeometry, quality: BuildQuality) -> PtCpu {
        let t0 = Instant::now();
        let space = geom.render_space();
        let recs: Vec<GpuTriangle> = geom
            .tris
            .par_iter()
            .enumerate()
            .map(|(i, t)| GpuTriangle {
                v0: to_r(&space, t.v[0]),
                i0: i as u32,
                v1: to_r(&space, t.v[1]),
                i1: 0,
                v2: to_r(&space, t.v[2]),
                i2: 0,
            })
            .collect();
        let sph: Vec<GpuSphere> = geom
            .spheres
            .iter()
            .map(|s| GpuSphere { center: to_r(&space, s.c), radius: (s.r / space.radius) as f32 })
            .collect();
        let cap: Vec<GpuCapsule> = geom
            .capsules
            .iter()
            .map(|c| GpuCapsule {
                pa: to_r(&space, c.a),
                radius: (c.r / space.radius) as f32,
                pb: to_r(&space, c.b),
                material: c.mat,
            })
            .collect();

        let (t_b, s_b, c_b) = {
            let (a, (b, c)) = rayon::join(
                || build_flat_bvh(&recs, quality),
                || rayon::join(|| build_flat_bvh(&sph, quality), || build_flat_bvh(&cap, quality)),
            );
            (a, b, c)
        };
        let bvh_ms = t0.elapsed().as_secs_f64() * 1e3;
        let tris = reorder(&recs, &t_b.order);
        let spheres = reorder(&sph, &s_b.order);
        let capsules = reorder(&cap, &c_b.order);

        // nodes of the three trees in one array; interior nodes hold the index of the right child, which moves with the base
        let mut nodes: Vec<BvhNode> = Vec::with_capacity(t_b.nodes.len() + s_b.nodes.len() + c_b.nodes.len());
        let mut roots = [NONE; 3];
        for (k, b) in [&t_b, &s_b, &c_b].into_iter().enumerate() {
            if b.nodes.is_empty() {
                continue;
            }
            let base = nodes.len() as u32;
            roots[k] = base;
            nodes.extend(b.nodes.iter().map(|n| if n.b == 0 { BvhNode { a: n.a + base, ..*n } } else { *n }));
        }

        // per-triangle attributes (original order)
        let mut has_transparent = false;
        let mut vattr: Vec<[u32; 4]> = vec![[0; 4]; 4 * geom.tris.len()];
        let tri_obj = &geom.tri_obj;
        if geom.tri_tex.is_empty() {
            vattr
                .par_chunks_mut(4)
                .enumerate()
                .zip(geom.tris.par_iter())
                .for_each(|((idx, out), t)| fill_tri_attr(out, t, NONE, tri_obj.get(idx).copied().unwrap_or(0)));
        } else {
            let rec = geom.tex_record_indices();
            vattr
                .par_chunks_mut(4)
                .enumerate()
                .zip(geom.tris.par_iter())
                .zip(rec.par_iter())
                .for_each(|(((idx, out), t), r)| fill_tri_attr(out, t, *r, tri_obj.get(idx).copied().unwrap_or(0)));
        }
        has_transparent |= geom.tris.iter().any(|t| t.no_shadow || t.rgba.iter().any(|c| c[3] < 255));

        // sphere and capsule records
        let mut prims: Vec<[f32; 4]> = Vec::with_capacity(3 * (spheres.len() + capsules.len()));
        let sphere_base = 0u32;
        for (slot, s) in spheres.iter().enumerate() {
            let src = &geom.spheres[s_b.order[slot] as usize];
            prims.extend(sphere_records(s, src));
            has_transparent |= src.rgba.iter().any(|c| c[3] < 255);
        }
        let capsule_base = prims.len() as u32;
        for (slot, c) in capsules.iter().enumerate() {
            let src = &geom.capsules[c_b.order[slot] as usize];
            prims.extend(capsule_records(c, src));
            has_transparent |= src.rgba[3] < 255;
        }
        if prims.is_empty() {
            prims.push([0.0; 4]);
        }
        // the same words as u32 (the copies in `prims` are still read by the opacity test of the traversal)
        let prim_words = vattr.len() as u32;
        for slot in 0..spheres.len() {
            let src = &geom.spheres[s_b.order[slot] as usize];
            vattr.push([pack_rgba(src.rgba[0]), pack_rgba(src.rgba[1]), src.mat & 0xffff, 0]);
        }
        for slot in 0..capsules.len() {
            let src = &geom.capsules[c_b.order[slot] as usize];
            vattr.push([pack_rgba(src.rgba), 0, src.mat & 0xffff, 0]);
        }

        let has_transmissive = geom
            .materials
            .iter()
            .any(|m| m.kind == MaterialKind::Glass || (m.kind == MaterialKind::Standard && m.transmission > 0.0));
        let max_depth = t_b.stats.max_depth.max(s_b.stats.max_depth).max(c_b.stats.max_depth);
        let sah = t_b.stats.sah_cost + s_b.stats.sah_cost + c_b.stats.sah_cost;
        let stats = PtBuildStats {
            triangles: tris.len(),
            spheres: spheres.len(),
            capsules: capsules.len(),
            nodes: nodes.len(),
            max_depth,
            sah_cost: sah,
            bvh_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        PtCpu {
            space,
            nodes,
            tris,
            tri_order: t_b.order.clone(),
            spheres,
            sphere_order: s_b.order.clone(),
            capsules,
            capsule_order: c_b.order.clone(),
            vattr,
            prim_words,
            prims,
            roots,
            sphere_base,
            capsule_base,
            has_transparent,
            has_transmissive,
            bvh: [t_b, s_b, c_b],
            stats,
            sah_built: sah,
        }
    }

    /// Moves the primitives to the positions and attributes of `geom` without building the trees again: same render space, same
    /// leaf order, the boxes of the three trees refitted (`FlatBvh::refit`). `geom` must have the triangles, spheres and capsules
    /// of the build in the same order (an animation frame of the same model); with other counts nothing changes and `None` comes
    /// back. The result tells how much the trees degraded, [`RefitStats::degraded`] asks for a new build.
    pub fn refit(&mut self, geom: &PtGeometry) -> Option<RefitStats> {
        if geom.tris.len() != self.tris.len()
            || geom.spheres.len() != self.spheres.len()
            || geom.capsules.len() != self.capsules.len()
        {
            return None;
        }
        let t0 = Instant::now();
        let space = self.space;
        {
            let order = &self.tri_order;
            self.tris.par_iter_mut().enumerate().for_each(|(slot, rec)| {
                let i = order[slot] as usize;
                let t = &geom.tris[i];
                *rec = GpuTriangle {
                    v0: to_r(&space, t.v[0]),
                    i0: i as u32,
                    v1: to_r(&space, t.v[1]),
                    i1: 0,
                    v2: to_r(&space, t.v[2]),
                    i2: 0,
                };
            });
        }
        for (slot, s) in self.spheres.iter_mut().enumerate() {
            let src = &geom.spheres[self.sphere_order[slot] as usize];
            *s = GpuSphere { center: to_r(&space, src.c), radius: (src.r / space.radius) as f32 };
        }
        for (slot, c) in self.capsules.iter_mut().enumerate() {
            let src = &geom.capsules[self.capsule_order[slot] as usize];
            *c = GpuCapsule {
                pa: to_r(&space, src.a),
                radius: (src.r / space.radius) as f32,
                pb: to_r(&space, src.b),
                material: src.mat,
            };
        }
        {
            let (tris, spheres, capsules) = (&self.tris, &self.spheres, &self.capsules);
            let [bt, bs, bc] = &mut self.bvh;
            if !bt.nodes.is_empty() {
                bt.refit(|slot| tris[slot].bounds());
            }
            if !bs.nodes.is_empty() {
                bs.refit(|slot| spheres[slot].bounds());
            }
            if !bc.nodes.is_empty() {
                bc.refit(|slot| capsules[slot].bounds());
            }
        }
        for k in 0..3 {
            if self.roots[k] == NONE {
                continue;
            }
            let base = self.roots[k] as usize;
            for (i, n) in self.bvh[k].nodes.iter().enumerate() {
                self.nodes[base + i].bmin = n.bmin;
                self.nodes[base + i].bmax = n.bmax;
            }
        }
        // attributes of the triangles (original order)
        let tri_obj = &geom.tri_obj;
        if geom.tri_tex.is_empty() {
            self.vattr[..4 * geom.tris.len()]
                .par_chunks_mut(4)
                .enumerate()
                .zip(geom.tris.par_iter())
                .for_each(|((idx, out), t)| fill_tri_attr(out, t, NONE, tri_obj.get(idx).copied().unwrap_or(0)));
        } else {
            let rec = geom.tex_record_indices();
            self.vattr[..4 * geom.tris.len()]
                .par_chunks_mut(4)
                .enumerate()
                .zip(geom.tris.par_iter())
                .zip(rec.par_iter())
                .for_each(|(((idx, out), t), r)| fill_tri_attr(out, t, *r, tri_obj.get(idx).copied().unwrap_or(0)));
        }
        let mut transparent = geom.tris.iter().any(|t| t.no_shadow || t.rgba.iter().any(|c| c[3] < 255));
        // sphere and capsule records
        let mut at = 0usize;
        for (slot, s) in self.spheres.iter().enumerate() {
            let src = &geom.spheres[self.sphere_order[slot] as usize];
            self.prims[at..at + 3].copy_from_slice(&sphere_records(s, src));
            at += 3;
            transparent |= src.rgba.iter().any(|c| c[3] < 255);
            self.vattr[self.prim_words as usize + slot] =
                [pack_rgba(src.rgba[0]), pack_rgba(src.rgba[1]), src.mat & 0xffff, 0];
        }
        let n_s = self.spheres.len();
        for (slot, c) in self.capsules.iter().enumerate() {
            let src = &geom.capsules[self.capsule_order[slot] as usize];
            self.prims[at..at + 3].copy_from_slice(&capsule_records(c, src));
            at += 3;
            transparent |= src.rgba[3] < 255;
            self.vattr[self.prim_words as usize + n_s + slot] = [pack_rgba(src.rgba), 0, src.mat & 0xffff, 0];
        }
        self.has_transparent = transparent;
        self.has_transmissive = geom
            .materials
            .iter()
            .any(|m| m.kind == MaterialKind::Glass || (m.kind == MaterialKind::Standard && m.transmission > 0.0));
        let sah: f32 = self.bvh.iter().map(|b| b.stats.sah_cost).sum();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.sah_cost = sah;
        self.stats.bvh_ms = ms;
        Some(RefitStats { ms, sah_cost: sah, sah_cost_built: self.sah_built })
    }
}

/// What a [`PtCpu::refit`] did.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct RefitStats {
    pub ms: f64,
    /// SAH cost of the trees after the refit and when they were built
    pub sah_cost: f32,
    pub sah_cost_built: f32,
}

impl RefitStats {
    /// Whether the refitted trees cost this much more to traverse than the built ones that a new build pays off.
    pub fn degraded(&self) -> bool {
        self.sah_cost > 1.5 * self.sah_cost_built.max(1e-6)
    }
}

/// Hashes a component id into a compact 10-bit object identifier (`0` stays `0`; non-zero maps into `1..=1023`).
#[inline]
pub fn hash_obj_id(comp: u32) -> u16 {
    if comp == 0 {
        0
    } else {
        1 + ((comp.wrapping_mul(2_654_435_761) >> 22) % 1023) as u16
    }
}

/// The four `vec4<u32>` of a triangle in the attribute buffer: three corners (normal xyz, field value) and (rgba x3, meta). A
/// textured triangle (never colormapped) keeps the index of its texture record in the first corner's value slot and sets meta
/// bit 20. Bits 22..32 carry the 10-bit object id used by the temporal/spatial denoiser.
fn fill_tri_attr(out: &mut [[u32; 4]], t: &PtTri, rec: u32, obj_id: u16) {
    let mapped = t.val.iter().all(|v| v.is_finite());
    let textured = !mapped && rec != NONE;
    for k in 0..3 {
        out[k] = [
            t.n[k][0].to_bits(),
            t.n[k][1].to_bits(),
            t.n[k][2].to_bits(),
            if mapped { t.val[k].to_bits() } else { 0 },
        ];
    }
    if textured {
        out[0][3] = rec;
    }
    let transparent = t.rgba.iter().any(|c| c[3] < 255);
    let meta = (t.mat & 0xffff)
        | (mapped as u32) << 16
        | (t.unlit as u32) << 17
        | (transparent as u32) << 18
        | (transparent as u32) << 19
        | (textured as u32) << 20
        | (t.no_shadow as u32) << 21
        | ((obj_id as u32) & 0x3ff) << 22;
    out[3] = [pack_rgba(t.rgba[0]), pack_rgba(t.rgba[1]), pack_rgba(t.rgba[2]), meta];
}

/// The three `vec4<f32>` of a sphere in the primitive buffer.
fn sphere_records(s: &GpuSphere, src: &PtSphere) -> [[f32; 4]; 3] {
    [
        [s.center[0], s.center[1], s.center[2], s.radius],
        [src.q[0] as f32, src.q[1] as f32, src.q[2] as f32, src.q[3] as f32],
        [
            f32::from_bits(pack_rgba(src.rgba[0])),
            f32::from_bits(pack_rgba(src.rgba[1])),
            f32::from_bits(src.mat & 0xffff),
            0.0,
        ],
    ]
}

/// The three `vec4<f32>` of a capsule in the primitive buffer.
fn capsule_records(c: &GpuCapsule, src: &PtCapsule) -> [[f32; 4]; 3] {
    [
        [c.pa[0], c.pa[1], c.pa[2], c.radius],
        [c.pb[0], c.pb[1], c.pb[2], 0.0],
        [f32::from_bits(pack_rgba(src.rgba)), 0.0, f32::from_bits(src.mat & 0xffff), 0.0],
    ]
}

// ------------------------------------------------------------------------------------------------ data buffer

/// Offsets (in `f32` elements) of the sections of the shader's `data` buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct DataLayout {
    pub mat: u32,
    pub cmap: u32,
    pub e1: u32,
    pub ed: u32,
    pub ebar: u32,
    pub env_marg: u32,
    pub env_cond: u32,
    pub env_tex: u32,
    /// texture records ([`TEX_REC`] floats per textured triangle), `NONE` without
    pub tex_rec: u32,
    pub tex_rec_len: u32,
}

pub const MAT_STRIDE: usize = 32;
/// Floats of one texture record (three object-frame corners, three UVs, a flag for the UVs).
pub const TEX_REC: usize = 16;
/// Entries of the directional albedo table of a rough dielectric (per side, cos theta from 0 to 1).
pub const DIEL_N: usize = 32;

/// Directional albedo `E(mu)` of the single-scattering rough dielectric interface (reflection + transmission, flux; GGX,
/// height-correlated Smith, exact Fresnel; Walter et al. 2007) with relative index `eta` = n_transmitted / n_incident, by
/// stratified visible-normal sampling (64 x 64): with VNDF sampling the weight of a reflected or refracted direction is
/// `F G2 / G1` or `(1 - F) G2 / G1`. The shader divides the throughput by it (albedo scaling: every interface conserves energy,
/// the glass furnace returns 1).
pub fn dielectric_albedo(mu: f64, alpha: f64, eta: f64, grid: usize) -> f64 {
    let mu = mu.clamp(1e-3, 1.0);
    let wo = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
    let ws = {
        let v = [wo[0] * alpha, 0.0, wo[2]];
        let l = len3(v);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let lo = lambda(mu, alpha);
    let lam_abs = |z: f64| lambda(z.abs().max(1e-9), alpha);
    let fres = |ci: f64| {
        let st2 = (1.0 - ci * ci) / (eta * eta);
        if st2 >= 1.0 {
            return (1.0, 0.0);
        }
        let ct = (1.0 - st2).sqrt();
        let rs = (ci - eta * ct) / (ci + eta * ct);
        let rp = (eta * ci - ct) / (eta * ci + ct);
        (0.5 * (rs * rs + rp * rp), ct)
    };
    let mut sum = 0.0;
    for i in 0..grid {
        let phi = 2.0 * PI * (i as f64 + 0.5) / grid as f64;
        for j in 0..grid {
            let u2 = (j as f64 + 0.5) / grid as f64;
            let z = (1.0 - u2) * (1.0 + ws[2]) - ws[2];
            let st = (1.0 - z * z).clamp(0.0, 1.0).sqrt();
            let h = [st * phi.cos() + ws[0], st * phi.sin() + ws[1], z + ws[2]];
            let hn = [h[0] * alpha, h[1] * alpha, h[2]];
            let l = len3(hn);
            let m = [hn[0] / l, hn[1] / l, hn[2] / l];
            let c = wo[0] * m[0] + wo[1] * m[1] + wo[2] * m[2];
            if c <= 0.0 {
                continue;
            }
            let (f, ct) = fres(c.min(1.0));
            // reflection
            let wr_z = 2.0 * c * m[2] - wo[2];
            if wr_z > 0.0 {
                sum += f * (1.0 + lo) / (1.0 + lo + lam_abs(wr_z));
            }
            // refraction: wi = -wo / eta + (c / eta - ct) m
            if f < 1.0 {
                let wt_z = -wo[2] / eta + (c / eta - ct) * m[2];
                if wt_z < 0.0 {
                    sum += (1.0 - f) * (1.0 + lo) / (1.0 + lo + lam_abs(wt_z));
                }
            }
        }
    }
    sum / (grid * grid) as f64
}

/// The tables of [`dielectric_albedo`] of one material: entering (`eta = ior`) then leaving (`1 / ior`), [`DIEL_N`] entries
/// each. Cached per (roughness, ior).
pub fn dielectric_tables(roughness: f32, ior: f32) -> Arc<Vec<f32>> {
    static CACHE: Mutex<Vec<((u32, u32), Arc<Vec<f32>>)>> = Mutex::new(Vec::new());
    let key = (roughness.to_bits(), ior.to_bits());
    if let Ok(c) = CACHE.lock()
        && let Some((_, t)) = c.iter().find(|(k, _)| *k == key)
    {
        return t.clone();
    }
    let a = alpha_of(roughness as f64);
    let t: Vec<f32> = [ior as f64, 1.0 / ior as f64]
        .into_iter()
        .flat_map(|eta| {
            (0..DIEL_N)
                .into_par_iter()
                .map(move |i| dielectric_albedo(i as f64 / (DIEL_N - 1) as f64, a, eta, 64).max(1e-3) as f32)
                .collect::<Vec<f32>>()
        })
        .collect();
    let t = Arc::new(t);
    if let Ok(mut c) = CACHE.lock() {
        if c.len() >= 64 {
            c.remove(0);
        }
        c.push((key, t.clone()));
    }
    t
}

/// The `data` buffer: materials ([`MAT_STRIDE`] floats each), the colormap (256 x 4), `E_1`, `E_d`, `E-bar_d`, the environment map
/// with its CDFs, the dielectric albedo tables of the rough transmissive materials and the texture records (`tex_rec`, from
/// [`PtGeometry::tex_records`]).
///
/// Material record: 0 kind, 1 metallic, 2 roughness, 3 specular, 4 ior, 5..7 absorption, 8..10 emission, 11 transmission,
/// 12..15 texture layers (base color, normal, roughness / metallic, opacity; -1 none), 16 uv mode, 17 uv scale [m], 18 offset of
/// the dielectric tables (-1: smooth or none), 19 diffuse roughness (EON) or Hapke porosity `K(phi)`, 20..22 edge tint (F82),
/// 23 `bsdf_kind` (`0` = GGX/EON, `2` = Hapke IMSA), 24..31 Hapke parameters (`w, b, c, b_s0, h_s, b_c0, h_c, theta_p_rad`);
/// indices are stored as exact floats. (Word 7 stays `absorption.b` for Beer-Lambert glass/water.)
pub fn assemble_data(
    materials: &[PtMaterial],
    lut: &[[f32; 3]],
    tables: &CompTables,
    env: Option<(&HdriMap, &HdriCdf)>,
    tex_rec: &[f32],
) -> (Vec<f32>, DataLayout) {
    let mut d: Vec<f32> = Vec::new();
    let mut l = DataLayout { mat: 0, ..Default::default() };
    let mut diel: Vec<(usize, Arc<Vec<f32>>)> = vec![];
    for (i, m) in materials.iter().enumerate() {
        let mut r = [0f32; MAT_STRIDE];
        r[0] = m.kind as u32 as f32;
        r[1] = m.metallic;
        r[2] = m.roughness;
        r[3] = if m.specular { 1.0 } else { 0.0 };
        r[4] = m.ior;
        r[5] = m.absorption[0];
        r[6] = m.absorption[1];
        r[7] = m.absorption[2];
        r[8] = m.emission[0];
        r[9] = m.emission[1];
        r[10] = m.emission[2];
        r[11] = m.transmission;
        // indices as exact small floats (-1: none), not as u32 bit patterns (those would be denormals)
        for k in 0..4 {
            r[12 + k] = if m.tex[k] == NONE { -1.0 } else { m.tex[k] as f32 };
        }
        r[16] = m.uv_mode as f32;
        r[17] = m.uv_scale;
        r[18] = -1.0;
        r[19] = m.diffuse_roughness.clamp(0.0, 1.0);
        r[20] = m.edge_tint[0].clamp(0.0, 1.0);
        r[21] = m.edge_tint[1].clamp(0.0, 1.0);
        r[22] = m.edge_tint[2].clamp(0.0, 1.0);
        if let Some(hp) = m.hapke {
            r[19] = hp.porosity_k().max(1.0);
            r[23] = 2.0; // bsdf_kind = Hapke IMSA
            r[24] = hp.w.clamp(0.0, 0.9999);
            r[25] = hp.b.clamp(0.0, 0.999);
            r[26] = hp.c.clamp(-1.0, 1.0);
            r[27] = hp.b_s0.max(0.0);
            r[28] = hp.h_s.max(1.0e-4);
            r[29] = hp.b_c0.max(0.0);
            r[30] = hp.h_c.max(1.0e-4);
            r[31] = hp.theta_p_deg.clamp(0.0, 80.0).to_radians();
        } else {
            r[23] = 0.0;
        }
        if m.kind == MaterialKind::Standard && m.transmission > 0.0 && alpha_of(m.roughness as f64) > SMOOTH_ALPHA {
            diel.push((i, dielectric_tables(m.roughness, m.ior)));
        }
        d.extend_from_slice(&r);
    }
    l.cmap = d.len() as u32;
    for c in lut {
        d.extend_from_slice(&[c[0], c[1], c[2], 0.0]);
    }
    l.e1 = d.len() as u32;
    d.extend_from_slice(&tables.e1);
    l.ed = d.len() as u32;
    d.extend_from_slice(&tables.ed);
    l.ebar = d.len() as u32;
    d.extend_from_slice(&tables.ebar_d);
    // the dielectric tables before the environment map, so that their offsets stay exact in f32
    for (i, t) in diel {
        d[i * MAT_STRIDE + 18] = d.len() as f32;
        d.extend_from_slice(&t);
    }
    l.env_marg = d.len() as u32;
    if let Some((m, c)) = env {
        d.extend_from_slice(&c.marginal);
        l.env_cond = d.len() as u32;
        d.extend_from_slice(&c.conditional);
        l.env_tex = d.len() as u32;
        d.extend_from_slice(&m.rgb);
    } else {
        l.env_cond = d.len() as u32;
        l.env_tex = d.len() as u32;
        d.extend_from_slice(&[0.0; 4]);
    }
    if tex_rec.is_empty() {
        l.tex_rec = NONE;
    } else {
        l.tex_rec = d.len() as u32;
        l.tex_rec_len = tex_rec.len() as u32;
        d.extend_from_slice(tex_rec);
    }
    (d, l)
}
