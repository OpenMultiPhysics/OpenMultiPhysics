//! Core `OMP3D v1` scene, material, geometry, FE mesh, terrain, mechanism,
//! valvetrain, modal, and harmonic extraction.
//!
//! Pure Rust (no `egui` or `wgpu` dependencies) so HTML 3D export works
//! identically in headless `omp-cli`, `omp-mcp`, `omp-server`, and the GUI.

use super::{BinPacker, Html3dOptions, Html3dQuantity, pack_domains};
use crate::assemble::{Anchor, ArrowSrc, LinkStyle, NodeSrc, TriSurf, Visual, qmul, qrot};
use crate::cfd::viz::ObjKind;
use crate::gltf_export::{GlbImage, load_glb_image};
use crate::materials::{MaterialAppearance, resolve_texture, resolve_texture_within};
use crate::mechviz::glyph::{self, GlyphKind, Side as GlyphSide, Tone as GlyphTone};
use crate::model::{StudyKind, base64_encode};
use crate::run::{CaseResult, Snapshot, SoilAccum, TERRAIN_TILE};
use crate::valvetrain::viz::Tone as VtTone;
use serde::Serialize;
use serde_json::{Value as JsonValue, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::TAU;
use std::path::PathBuf;

// --------------------------------------------------------------------------- math & utilities

#[inline]
pub(crate) fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
pub(crate) fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-12 && l.is_finite() {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// World position of an anchor at `snap` (matches `render::scene::anchor_world`).
pub(crate) fn anchor_point(a: &Anchor, snap: &Snapshot) -> [f64; 3] {
    if a.body < 0 {
        return a.local;
    }
    match snap.bodies.get(a.body as usize) {
        Some(b) => add3([b[0], b[1], b[2]], qrot([b[3], b[4], b[5], b[6]], a.local)),
        None => a.local,
    }
}

/// World position of FE node `k` (local mesh index) at `snap`, returning `None` if absent or non-finite.
fn mesh_node_pos_opt(snap: &Snapshot, src: NodeSrc, nodes: &[i32], k: usize) -> Option<[f64; 3]> {
    let id = nodes.get(k).copied()?.max(0) as usize;
    let p = match src {
        NodeSrc::Global => snap.nodes.get(id).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
        NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
    }?;
    p.iter().all(|v| v.is_finite()).then_some(p)
}

/// World position of FE node `k` (local mesh index) at `snap` (matches `render::scene::mesh_node`).
pub(crate) fn mesh_node_pos(snap: &Snapshot, src: NodeSrc, nodes: &[i32], k: usize) -> [f64; 3] {
    mesh_node_pos_opt(snap, src, nodes, k).unwrap_or([0.0; 3])
}

/// Distinct marker RGB color (0..1) and 3D glyph shape matching `render::scene`.
fn marker_style(kind: char) -> ([f32; 3], &'static str) {
    match kind {
        'c' => ([90.0 / 255.0, 220.0 / 255.0, 120.0 / 255.0], "octahedron"),
        'p' => ([245.0 / 255.0, 175.0 / 255.0, 55.0 / 255.0], "sphere"),
        's' => ([75.0 / 255.0, 200.0 / 255.0, 250.0 / 255.0], "cube"),
        _ => ([120.0 / 255.0, 200.0 / 255.0, 255.0 / 255.0], "octahedron"),
    }
}

/// Evenly subsamples `0..n` to at most `max_frames` indices, always keeping first and last.
pub(crate) fn select_frame_indices(n: usize, animate: bool, max_frames: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    if !animate || n == 1 {
        return vec![n - 1];
    }
    let cap = max_frames.max(2);
    if n <= cap {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity(cap);
    for i in 0..cap {
        let idx = ((i as f64) * ((n - 1) as f64) / ((cap - 1) as f64)).round() as usize;
        let idx = idx.min(n - 1);
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

/// Finds index in `times` whose timestamp is closest to `t`.
pub(crate) fn nearest_time_index(times: &[f64], t: f64) -> usize {
    if times.len() <= 1 {
        return 0;
    }
    let p = times.partition_point(|&x| x < t);
    if p == 0 {
        0
    } else if p >= times.len() {
        times.len() - 1
    } else if (times[p] - t).abs() < (t - times[p - 1]).abs() {
        p
    } else {
        p - 1
    }
}

/// Area-weighted smooth vertex normals for an indexed triangle surface.
pub(crate) fn compute_smooth_normals(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f64; 3]; verts.len()];
    for t in tris {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            continue;
        }
        let p0 = verts[i0].map(|c| sanitize_f32(c) as f64);
        let p1 = verts[i1].map(|c| sanitize_f32(c) as f64);
        let p2 = verts[i2].map(|c| sanitize_f32(c) as f64);
        let n = cross3(sub3(p1, p0), sub3(p2, p0));
        for &idx in &[i0, i1, i2] {
            acc[idx][0] += n[0];
            acc[idx][1] += n[1];
            acc[idx][2] += n[2];
        }
    }
    acc.into_iter()
        .map(|n| {
            let u = norm3(n);
            [u[0] as f32, u[1] as f32, u[2] as f32]
        })
        .collect()
}

/// Typed axis-aligned scene bounds serialized under `manifest.bounds`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ManifestBounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub size: f64,
}

/// Typed timeline metadata serialized under `manifest.timeline`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ManifestTimeline {
    pub kind: &'static str,
    pub values: Vec<f64>,
    pub unit: String,
    pub label: String,
}

/// Canonical colormap stop tables exported from [`crate::colormap`] under `manifest.colormaps`.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ManifestColormaps {
    pub default_name: String,
    pub stops: BTreeMap<&'static str, Vec<[f64; 3]>>,
}

/// Typed PBR material texture map data URLs serialized under `manifest.materials[].maps`.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct ManifestMaterialMaps {
    #[serde(skip_serializing_if = "Option::is_none")]
    base_color: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    normal: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    roughness_metallic: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    opacity: Option<String>,
}

/// Typed PBR material record serialized under `manifest.materials[]`.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ManifestMaterial {
    name: String,
    color: [f32; 4],
    metallic: f32,
    roughness: f32,
    opacity: f32,
    transmission: f32,
    ior: f32,
    emissive: [f32; 3],
    emissive_strength: f32,
    double_sided: bool,
    uv_scale: f32,
    maps: ManifestMaterialMaps,
}

/// Typed component registry entry serialized under `manifest.components[]`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ManifestComponent {
    id: u32,
    name: String,
    kind: String,
    anchor: [f64; 3],
}

/// Top-level `OMP3D v1` manifest payload consumed by `viewer.js`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Manifest {
    pub version: u32,
    pub title: String,
    pub case_name: String,
    pub study_kind: &'static str,
    pub up_axis: &'static str,
    pub bounds: ManifestBounds,
    pub timeline: ManifestTimeline,
    pub colormaps: ManifestColormaps,
    pub materials: Vec<ManifestMaterial>,
    pub components: Vec<ManifestComponent>,
    pub bodies: Vec<JsonValue>,
    pub fe_meshes: Vec<JsonValue>,
    pub floors: Vec<JsonValue>,
    pub terrains: Vec<JsonValue>,
    pub links: Vec<JsonValue>,
    pub joints: Vec<JsonValue>,
    pub glyphs: Vec<JsonValue>,
    pub markers: Vec<JsonValue>,
    pub particles: Vec<JsonValue>,
    pub valvetrains: Vec<JsonValue>,
    pub arrows: JsonValue,
    pub cfd: Vec<JsonValue>,
    pub mag3d: Vec<JsonValue>,
    pub mag2d: Vec<JsonValue>,
    pub mag_devices: Vec<JsonValue>,
    pub nozzles: Vec<JsonValue>,
    pub wbm_fields: Vec<JsonValue>,
    pub modes: Vec<JsonValue>,
    pub harmonics: JsonValue,
}

/// Builds canonical colormap LUT stop tables from [`crate::colormap`] for the manifest.
fn build_colormaps(default_name: &str) -> ManifestColormaps {
    let active = crate::colormap::Colormap::parse(default_name)
        .map(crate::colormap::Colormap::name)
        .unwrap_or("default");
    let mut stops = BTreeMap::new();
    for cmap in crate::colormap::Colormap::ALL {
        stops.insert(cmap.name(), crate::colormap::stops(cmap).to_vec());
    }
    ManifestColormaps {
        default_name: active.to_string(),
        stops,
    }
}

/// Running axis-aligned bounding box in world meters.
#[derive(Clone, Debug)]
pub(crate) struct BoundsAcc {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Default for BoundsAcc {
    fn default() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }
}

impl BoundsAcc {
    pub(crate) fn expand(&mut self, p: [f64; 3]) {
        if !p.iter().all(|v| v.is_finite()) {
            return;
        }
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }

    pub(crate) fn expand_radius(&mut self, p: [f64; 3], r: f64) {
        if !p.iter().all(|v| v.is_finite()) || !r.is_finite() {
            return;
        }
        let r = r.abs();
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k] - r);
            self.max[k] = self.max[k].max(p[k] + r);
        }
    }

    pub(crate) fn to_bounds(&self, fallback_size: f64) -> ManifestBounds {
        let (min, max) = if self.min[0].is_finite() && self.max[0].is_finite() {
            (self.min, self.max)
        } else {
            let hs = if fallback_size.is_finite() && fallback_size > 1e-6 {
                0.5 * fallback_size
            } else {
                0.5
            };
            ([-hs, -hs, -hs], [hs, hs, hs])
        };
        let dx = max[0] - min[0];
        let dy = max[1] - min[1];
        let dz = max[2] - min[2];
        let size = dx.max(dy).max(dz).max(1e-4);
        ManifestBounds { min, max, size }
    }
}

// --------------------------------------------------------------------------- materials & textures

struct MaterialRegistry<'a> {
    opts: &'a Html3dOptions,
    materials: Vec<ManifestMaterial>,
    comp_cache: HashMap<(u32, [u8; 3], bool), usize>,
    data_urls: HashMap<String, Option<String>>,
}

impl<'a> MaterialRegistry<'a> {
    fn new(opts: &'a Html3dOptions) -> Self {
        Self {
            opts,
            materials: Vec::new(),
            comp_cache: HashMap::new(),
            data_urls: HashMap::new(),
        }
    }

    fn resolve_path(&self, path: &str) -> Option<PathBuf> {
        if self.opts.confine_textures {
            resolve_texture_within(path, self.opts.texture_dir.as_deref())
        } else {
            resolve_texture(path, self.opts.texture_dir.as_deref())
        }
    }

    fn texture_data_url(&mut self, path: &str) -> Option<String> {
        let file = self.resolve_path(path)?;
        let key = file.display().to_string();
        if let Some(cached) = self.data_urls.get(&key) {
            return cached.clone();
        }
        let encoded = load_glb_image(&file).ok().map(|img: GlbImage| {
            format!("data:{};base64,{}", img.mime, base64_encode(&img.bytes))
        });
        self.data_urls.insert(key, encoded.clone());
        encoded
    }

    fn build_maps(&mut self, app: &MaterialAppearance) -> ManifestMaterialMaps {
        ManifestMaterialMaps {
            base_color: app.maps.base_color.as_deref().and_then(|p| self.texture_data_url(p)),
            normal: app.maps.normal.as_deref().and_then(|p| self.texture_data_url(p)),
            roughness_metallic: app
                .maps
                .roughness_metallic
                .as_deref()
                .and_then(|p| self.texture_data_url(p)),
            opacity: app.maps.opacity.as_deref().and_then(|p| self.texture_data_url(p)),
        }
    }

    /// Returns index into `self.materials` for a visual component.
    fn for_component(&mut self, comp: u32, fallback_rgb: [u8; 3], name: &str, is_fe: bool) -> usize {
        let key = (comp, fallback_rgb, is_fe);
        if let Some(&idx) = self.comp_cache.get(&key) {
            return idx;
        }
        let mat = if let Some(app) = self.opts.appearances.get(&comp).cloned() {
            let trans = app.transmission.clamp(0.0, 1.0);
            let opacity = if trans > 0.0 {
                1.0
            } else {
                app.opacity
                    .clamp(0.0, 1.0)
                    .min(app.color[3] as f32 / 255.0)
            };
            let maps = self.build_maps(&app);
            ManifestMaterial {
                name: name.to_string(),
                color: [
                    app.color[0] as f32 / 255.0,
                    app.color[1] as f32 / 255.0,
                    app.color[2] as f32 / 255.0,
                    opacity,
                ],
                metallic: app.metallic.clamp(0.0, 1.0),
                roughness: app.roughness.clamp(0.04, 1.0),
                opacity,
                transmission: trans,
                ior: if app.ior.is_finite() && app.ior >= 1.0 { app.ior } else { 1.5 },
                emissive: [
                    app.emissive[0] as f32 / 255.0,
                    app.emissive[1] as f32 / 255.0,
                    app.emissive[2] as f32 / 255.0,
                ],
                emissive_strength: sanitize_f32(app.emissive_strength).max(0.0),
                double_sided: true,
                uv_scale: if app.uv_scale.is_finite() && app.uv_scale > 1e-6 { app.uv_scale } else { 0.1 },
                maps,
            }
        } else {
            ManifestMaterial {
                name: name.to_string(),
                color: [
                    fallback_rgb[0] as f32 / 255.0,
                    fallback_rgb[1] as f32 / 255.0,
                    fallback_rgb[2] as f32 / 255.0,
                    1.0,
                ],
                metallic: if is_fe { 0.12 } else { 0.22 },
                roughness: if is_fe { 0.55 } else { 0.45 },
                opacity: 1.0,
                transmission: 0.0,
                ior: 1.5,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                double_sided: true,
                uv_scale: 0.1,
                maps: ManifestMaterialMaps::default(),
            }
        };
        let idx = self.materials.len();
        self.materials.push(mat);
        self.comp_cache.insert(key, idx);
        idx
    }

    fn custom_solid(&mut self, name: &str, rgb: [u8; 3], metallic: f32, roughness: f32) -> usize {
        let idx = self.materials.len();
        self.materials.push(ManifestMaterial {
            name: name.to_string(),
            color: [
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
                1.0,
            ],
            metallic,
            roughness,
            opacity: 1.0,
            transmission: 0.0,
            ior: 1.5,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            double_sided: true,
            uv_scale: 0.1,
            maps: ManifestMaterialMaps::default(),
        });
        idx
    }
}

// --------------------------------------------------------------------------- body sizing (for joints/glyphs)

fn box_char_size(dx: f64, dy: f64, dz: f64) -> f64 {
    let mut prod = 1.0;
    let mut n = 0;
    for d in [dx.abs(), dy.abs(), dz.abs()] {
        if d > 1e-9 && d.is_finite() {
            prod *= d;
            n += 1;
        }
    }
    match n {
        0 => 0.0,
        1 => prod,
        2 => prod.sqrt(),
        _ => prod.cbrt(),
    }
}

fn compute_body_sizes(visuals: &[Visual], fallback_model_size: f64) -> (HashMap<i32, f64>, f64) {
    let mut sizes: HashMap<i32, f64> = HashMap::new();
    for v in visuals {
        let Visual::Body { id, shape, dims, surf, .. } = v else {
            continue;
        };
        if *id < 0 {
            continue;
        }
        let s = match *shape {
            0 => box_char_size(dims[0], dims[1], dims[2]),
            1 | 5 => 2.0 * dims[0].abs(),
            2 => {
                let d = 2.0 * dims[0].abs();
                let l = dims[1].abs();
                if d > 1e-9 && l > 1e-9 {
                    (d * d * l).cbrt()
                } else {
                    d.max(l)
                }
            }
            3 => 2.0 * box_char_size(dims[0], dims[1], dims[2]),
            4 => {
                if let Some(ts) = surf
                    && !ts.verts.is_empty()
                {
                    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                    for p in &ts.verts {
                        for k in 0..3 {
                            let val = p[k] as f64;
                            lo[k] = lo[k].min(val);
                            hi[k] = hi[k].max(val);
                        }
                    }
                    box_char_size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
                } else {
                    box_char_size(dims[0], dims[1], dims[2])
                }
            }
            _ => 0.0,
        };
        if s > 1e-9 && s.is_finite() {
            sizes
                .entry(*id)
                .and_modify(|cur| *cur = cur.max(s))
                .or_insert(s);
        }
    }
    let fallback = if !sizes.is_empty() {
        let mut vals: Vec<f64> = sizes.values().copied().collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    } else if fallback_model_size.is_finite() && fallback_model_size > 1e-4 {
        fallback_model_size * 0.20
    } else {
        0.1
    };
    (sizes, fallback.max(1e-4))
}

fn attached_body_size(
    sizes: &HashMap<i32, f64>,
    fallback: f64,
    a: &Anchor,
    b: Option<&Anchor>,
) -> f64 {
    let lookup = |an: &Anchor| {
        (an.body >= 0)
            .then(|| sizes.get(&an.body).copied())
            .flatten()
            .filter(|s| *s > 1e-9)
    };
    match (lookup(a), b.and_then(lookup)) {
        (Some(x), Some(y)) => x.min(y),
        (Some(x), None) | (None, Some(x)) => x,
        (None, None) => fallback,
    }
}

// --------------------------------------------------------------------------- FE element-to-node average

fn avg_elem_to_nodes(
    nv: usize,
    tris: &[[u32; 3]],
    tri_elem: &[u32],
    elem_vals: &[f32],
) -> Vec<f32> {
    let mut sum = vec![0.0f32; nv];
    let mut cnt = vec![0u32; nv];
    for (ti, tri) in tris.iter().enumerate() {
        let e = tri_elem.get(ti).copied().unwrap_or(ti as u32) as usize;
        let Some(&v) = elem_vals.get(e) else { continue };
        if !v.is_finite() {
            continue;
        }
        for &k in tri {
            let idx = k as usize;
            if idx < nv {
                sum[idx] += v;
                cnt[idx] += 1;
            }
        }
    }
    sum.into_iter()
        .zip(cnt)
        .map(|(s, c)| if c > 0 { s / c as f32 } else { 0.0 })
        .collect()
}

fn parse_label_and_unit(raw: &str, default_label: &str) -> (String, String) {
    let s = raw.trim();
    if s.is_empty() {
        return (default_label.into(), String::new());
    }
    if let (Some(l), Some(r)) = (s.rfind('['), s.rfind(']'))
        && r > l
    {
        let label = s[..l].trim().to_string();
        let unit = s[l + 1..r].trim().to_string();
        return (
            if label.is_empty() {
                default_label.into()
            } else {
                label
            },
            unit,
        );
    }
    (s.to_string(), String::new())
}

// --------------------------------------------------------------------------- Valvetrain mesh helper

fn vt_tone_rgb(t: VtTone) -> [f32; 3] {
    let c: [u8; 3] = match t {
        VtTone::Cam => [120, 135, 165],
        VtTone::Edge => [55, 62, 80],
        VtTone::Mark => [235, 140, 50],
        VtTone::Shaft => [150, 150, 158],
        VtTone::Follower => [190, 150, 90],
        VtTone::Rod => [170, 175, 185],
        VtTone::Arm => [120, 170, 130],
        VtTone::Valve => [205, 205, 212],
        VtTone::Spring => [240, 190, 80],
        VtTone::Fixed => [115, 120, 135],
    };
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
}

fn push_tube_mesh(
    a: [f64; 3],
    b: [f64; 3],
    r: f64,
    col: [f32; 3],
    segs: usize,
    pos: &mut Vec<f32>,
    norm: &mut Vec<f32>,
    vcol: &mut Vec<f32>,
    idx: &mut Vec<u32>,
) {
    let d = sub3(b, a);
    let len = dot3(d, d).sqrt();
    if !(len > 1e-12 && r > 1e-12) {
        return;
    }
    let w = scale3(d, 1.0 / len);
    let h = if w[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = norm3(cross3(h, w));
    let v = cross3(w, u);
    let base = (pos.len() / 3) as u32;
    for i in 0..segs {
        let th = TAU * i as f64 / segs as f64;
        let (sn, cs) = th.sin_cos();
        let n = add3(scale3(u, cs), scale3(v, sn));
        let off = scale3(n, r);
        let pa = add3(a, off);
        let pb = add3(b, off);
        for p in [pa, pb] {
            pos.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
            norm.extend_from_slice(&[n[0] as f32, n[1] as f32, n[2] as f32]);
            vcol.extend_from_slice(&col);
        }
    }
    for i in 0..segs as u32 {
        let next = (i + 1) % segs as u32;
        let a0 = base + 2 * i;
        let b0 = a0 + 1;
        let a1 = base + 2 * next;
        let b1 = a1 + 1;
        idx.extend_from_slice(&[a0, a1, b1, a0, b1, b0]);
    }
}

/// Simple cylinder surface (hub fallback for legacy CFD `ObjKind::Disk` without stored mesh).
fn hub_cylinder_surf(r: f64, len: f64) -> TriSurf {
    let r = r.max(1e-4) as f32;
    let hl = (0.5 * len.max(1e-4)) as f32;
    let segs = 20usize;
    let mut verts = Vec::with_capacity(2 * segs + 2);
    let mut tris = Vec::with_capacity(4 * segs);
    for s in 0..segs {
        let th = TAU * s as f64 / segs as f64;
        let (x, y) = (r * th.cos() as f32, r * th.sin() as f32);
        verts.push([x, y, -hl]);
        verts.push([x, y, hl]);
    }
    let bot = verts.len() as u32;
    verts.push([0.0, 0.0, -hl]);
    let top = verts.len() as u32;
    verts.push([0.0, 0.0, hl]);
    for s in 0..segs as u32 {
        let next = (s + 1) % segs as u32;
        let (b0, t0, b1, t1) = (2 * s, 2 * s + 1, 2 * next, 2 * next + 1);
        tris.push([b0, b1, t1]);
        tris.push([b0, t1, t0]);
        tris.push([bot, b1, b0]);
        tris.push([top, t0, t1]);
    }
    TriSurf { verts, tris }
}

/// Normalizes a domain field name into a canonical lowercase ASCII snake_case slug.
pub(crate) fn slug_key(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_us = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "field".into()
    } else {
        out
    }
}

/// Canonical selection key for a CFD extra scalar field (`DomainViz::extras`).
pub(crate) fn cfd_extra_key(name: &str) -> String {
    let slug = slug_key(name);
    if matches!(
        slug.as_str(),
        "speed" | "ux" | "uy" | "uz" | "p" | "vort" | "q" | "temp" | "particles"
    ) {
        format!("cfd:extra:{slug}")
    } else {
        format!("cfd:{slug}")
    }
}

/// Canonical selection key for a rocket nozzle FV field (`NozzleFieldViz::fields`).
pub(crate) fn nozzle_field_key(name: &str) -> String {
    format!("nozzle:{}", slug_key(name))
}

/// Enumerates all exportable 3D result quantities present in `res`, in stable display order.
pub(crate) fn available_quantities(res: &CaseResult) -> Vec<Html3dQuantity> {
    let mut out: Vec<Html3dQuantity> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |key: String, label: String, group: &str, unit: String| {
        if seen.insert(key.clone()) {
            out.push(Html3dQuantity {
                key,
                label,
                group: group.to_string(),
                unit,
            });
        }
    };

    // 1. FE Mesh quantities (when time/static frames exist)
    if !res.frames.is_empty() {
        let mut has_disp = false;
        let mut has_stress = false;
        let mut has_temp = false;
        let mut has_efield = false;
        let mut has_plastic = false;
        let mut has_scalar = false;
        let mut has_fsi_p = false;

        let fsi_node_ids: HashSet<i32> = if let Some(cfd) = &res.cfd {
            let mut ids = HashSet::new();
            for d in &cfd.domains {
                if d.surfs.is_empty() || d.frames.is_empty() {
                    continue;
                }
                for fr in &d.frames {
                    for (s, fp) in d.surfs.iter().zip(&fr.surf_p) {
                        for (&nid, &p) in s.nodes.iter().zip(&fp.p) {
                            if nid >= 0 && p.is_finite() {
                                ids.insert(nid);
                            }
                        }
                    }
                }
            }
            ids
        } else {
            HashSet::new()
        };

        for vis in &res.visuals {
            let Visual::Mesh {
                src,
                nodes,
                stress,
                scalar,
                efield,
                ..
            } = vis
            else {
                continue;
            };
            if nodes.is_empty() {
                continue;
            }
            has_disp = true;
            if let Some(si) = *stress {
                if !has_stress
                    && res
                        .frames
                        .iter()
                        .any(|s| s.stress.get(si).is_some_and(|v| !v.is_empty()))
                {
                    has_stress = true;
                }
                if !has_plastic
                    && res
                        .frames
                        .iter()
                        .any(|s| s.plastic.get(si).is_some_and(|v| !v.is_empty()))
                {
                    has_plastic = true;
                }
            }
            if let NodeSrc::Mp(m) = *src
                && !*scalar
                && !has_temp
                && res.frames.iter().any(|s| {
                    s.mp.get(m)
                        .is_some_and(|mp| mp.iter().any(|p| p[3].is_finite() && p[3] != 0.0))
                })
            {
                has_temp = true;
            }
            if let Some(ei) = *efield
                && !has_efield
                && res
                    .frames
                    .iter()
                    .any(|s| s.efield.get(ei).is_some_and(|v| !v.is_empty()))
            {
                has_efield = true;
            }
            if *scalar && !has_scalar {
                has_scalar = match *src {
                    NodeSrc::Global => res.frames.iter().any(|s| !s.field.is_empty()),
                    NodeSrc::Mp(m) => res.frames.iter().any(|s| {
                        s.mp.get(m)
                            .is_some_and(|mp| mp.iter().any(|p| p[3].is_finite() && p[3] != 0.0))
                    }),
                };
            }
            if !has_fsi_p
                && matches!(*src, NodeSrc::Global)
                && !fsi_node_ids.is_empty()
                && nodes.iter().any(|nid| fsi_node_ids.contains(nid))
            {
                has_fsi_p = true;
            }
        }

        if has_disp {
            push("fe:disp".into(), "Displacement |u|".into(), "FE Mesh", "m".into());
        }
        if has_stress {
            push("fe:stress".into(), "von Mises Stress".into(), "FE Mesh", "Pa".into());
        }
        if has_temp {
            push("fe:temp".into(), "Temperature".into(), "FE Mesh", "K".into());
        }
        if has_efield {
            push("fe:efield".into(), "Electric Field |E|".into(), "FE Mesh", "V/m".into());
        }
        if has_plastic {
            push("fe:plastic".into(), "Plastic Strain".into(), "FE Mesh", "-".into());
        }
        if has_scalar {
            let (lbl, unit) = parse_label_and_unit(&res.field_name, "Scalar Field");
            push("fe:scalar".into(), lbl, "FE Mesh", unit);
        }
        if has_fsi_p {
            push("fe:fsi_p".into(), "Fluid Surface Pressure".into(), "FE Mesh", "Pa".into());
        }
    }

    // 2. Forces, Moments & Contacts
    let primary_snaps: &[Snapshot] = if !res.frames.is_empty() {
        &res.frames
    } else if let Some(m) = res.modes.first() {
        &m.frames
    } else {
        &[]
    };
    if !primary_snaps.is_empty() {
        if !res.arrows.is_empty() {
            push(
                "arrows:forces".into(),
                "Force & Moment Vectors".into(),
                "Forces & Contacts",
                "N / N·m".into(),
            );
        }
        if primary_snaps.iter().any(|s| !s.contacts.is_empty()) {
            push(
                "arrows:contacts".into(),
                "Contact Forces".into(),
                "Forces & Contacts",
                "N".into(),
            );
        }
    }

    // 3. CFD 2D/3D domains
    if let Some(cfd) = &res.cfd {
        let mut has_speed = false;
        let mut has_ux = false;
        let mut has_uy = false;
        let mut has_uz = false;
        let mut has_p = false;
        let mut has_vol_vel = false;
        let mut has_temp = false;
        let mut has_particles = false;
        let mut extras_found: Vec<(String, String, String)> = Vec::new();
        let mut extra_seen: HashSet<String> = HashSet::new();

        for d in &cfd.domains {
            if d.frames.is_empty() {
                continue;
            }
            for fr in &d.frames {
                let vol_ok = fr
                    .vol
                    .as_deref()
                    .filter(|v| v.n[0] > 0 && v.n[1] > 0 && v.n[2] > 0);
                let pl_ux = !fr.ua.is_empty();
                let pl_uy = !fr.ub.is_empty();
                let pl_uz = !fr.un.is_empty();
                let v_ux = vol_ok.is_some_and(|v| !v.ux.is_empty());
                let v_uy = vol_ok.is_some_and(|v| !v.uy.is_empty());
                let v_uz = vol_ok.is_some_and(|v| !v.uz.is_empty());
                if pl_ux || v_ux {
                    has_ux = true;
                }
                if pl_uy || v_uy {
                    has_uy = true;
                }
                if pl_uz || v_uz {
                    has_uz = true;
                }
                if (pl_ux && pl_uy) || (v_ux && v_uy) {
                    has_speed = true;
                }
                if v_ux && v_uy {
                    has_vol_vel = true;
                }
                if !fr.p.is_empty() || vol_ok.is_some_and(|v| !v.p.is_empty()) {
                    has_p = true;
                }
                if !fr.temp.is_empty() || vol_ok.is_some_and(|v| !v.temp.is_empty()) {
                    has_temp = true;
                }
                if !fr.particles.is_empty() {
                    has_particles = true;
                }
            }
            for (ei, ex) in d.extras.iter().enumerate() {
                let has_data = d.frames.iter().any(|fr| {
                    fr.extra.get(ei).is_some_and(|ep| !ep.v.is_empty())
                        || fr.vol.as_deref().is_some_and(|v| {
                            v.n[0] > 0
                                && v.n[1] > 0
                                && v.n[2] > 0
                                && v.extra.get(ei).is_some_and(|q| !q.is_empty())
                        })
                });
                if has_data {
                    let key = cfd_extra_key(&ex.name);
                    if extra_seen.insert(key.clone()) {
                        extras_found.push((key, ex.name.clone(), ex.unit.clone()));
                    }
                }
            }
        }

        if has_speed {
            push("cfd:speed".into(), "Speed |u|".into(), "CFD", "m/s".into());
        }
        if has_ux {
            push("cfd:ux".into(), "Velocity u_x".into(), "CFD", "m/s".into());
        }
        if has_uy {
            push("cfd:uy".into(), "Velocity u_y".into(), "CFD", "m/s".into());
        }
        if has_uz {
            push("cfd:uz".into(), "Velocity u_z".into(), "CFD", "m/s".into());
        }
        if has_p {
            push("cfd:p".into(), "Gauge Pressure".into(), "CFD", "Pa".into());
        }
        if has_vol_vel {
            push("cfd:vort".into(), "Vorticity |ω|".into(), "CFD", "1/s".into());
            push("cfd:q".into(), "Q-Criterion".into(), "CFD", "1/s²".into());
        }
        if has_temp {
            push("cfd:temp".into(), "Temperature".into(), "CFD", "K".into());
        }
        for (key, label, unit) in extras_found {
            push(key, label, "CFD", unit);
        }
        if has_particles {
            push("cfd:particles".into(), "Lagrangian Particles".into(), "CFD", String::new());
        }
    }

    // 4. Magnetics 3D domains
    if let Some(m3d) = &res.mag_3d {
        let valid: Vec<_> = m3d
            .domains
            .iter()
            .filter(|d| !d.frames.is_empty() && !d.verts.is_empty())
            .collect();
        if !valid.is_empty() {
            let any_f = |f: fn(&crate::mag::viz::Mag3dFrame) -> bool| {
                valid.iter().any(|d| d.frames.iter().any(f))
            };
            let specs: &[(&str, &str, &str, fn(&crate::mag::viz::Mag3dFrame) -> bool)] = &[
                ("mag3d:b_mag", "Magnetic Flux Density |B|", "T", |fr| !fr.b_mag.is_empty()),
                ("mag3d:bx", "Magnetic Flux Density B_x", "T", |fr| !fr.bx.is_empty()),
                ("mag3d:by", "Magnetic Flux Density B_y", "T", |fr| !fr.by.is_empty()),
                ("mag3d:bz", "Magnetic Flux Density B_z", "T", |fr| !fr.bz.is_empty()),
                ("mag3d:h_mag", "Magnetic Field |H|", "A/m", |fr| !fr.h_mag.is_empty()),
                ("mag3d:hx", "Magnetic Field H_x", "A/m", |fr| !fr.hx.is_empty()),
                ("mag3d:hy", "Magnetic Field H_y", "A/m", |fr| !fr.hy.is_empty()),
                ("mag3d:hz", "Magnetic Field H_z", "A/m", |fr| !fr.hz.is_empty()),
                ("mag3d:j_mag", "Current Density |J|", "A/m²", |fr| !fr.j_mag.is_empty()),
                ("mag3d:loss", "Loss Density", "W/m³", |fr| !fr.loss_density.is_empty()),
                ("mag3d:energy", "Energy Density", "J/m³", |fr| !fr.energy_density.is_empty()),
                ("mag3d:phi", "Magnetic Potential φ", "A", |fr| !fr.phi.is_empty()),
            ];
            for &(key, label, unit, pred) in specs {
                if any_f(pred) {
                    push(key.into(), label.into(), "Magnetics 3D", unit.into());
                }
            }
        }
    }

    // 5. Magnetics 2D / Axisymmetric domains & 3D-anchored magnetic actuators
    if let Some(mag) = &res.mag {
        let valid: Vec<_> = mag
            .domains
            .iter()
            .filter(|d| !d.frames.is_empty() && !d.nodes.is_empty() && !d.tris.is_empty())
            .collect();
        if !valid.is_empty() {
            let axi = valid[0].axisymmetric;
            let any_f = |f: fn(&crate::mag::viz::MagFrame) -> bool| {
                valid.iter().any(|d| d.frames.iter().any(f))
            };
            if any_f(|fr| !fr.b_mag.is_empty() || (!fr.bx.is_empty() && !fr.by.is_empty())) {
                push("mag2d:b_mag".into(), "Magnetic Flux Density |B|".into(), "Magnetics 2D", "T".into());
            }
            if any_f(|fr| !fr.bx.is_empty()) {
                push("mag2d:bx".into(), if axi { "B_r" } else { "B_x" }.into(), "Magnetics 2D", "T".into());
            }
            if any_f(|fr| !fr.by.is_empty()) {
                push("mag2d:by".into(), if axi { "B_z" } else { "B_y" }.into(), "Magnetics 2D", "T".into());
            }
            if any_f(|fr| !fr.hx.is_empty() && !fr.hy.is_empty()) {
                push("mag2d:h_mag".into(), "Magnetic Field |H|".into(), "Magnetics 2D", "A/m".into());
            }
            if any_f(|fr| !fr.hx.is_empty()) {
                push("mag2d:hx".into(), if axi { "H_r" } else { "H_x" }.into(), "Magnetics 2D", "A/m".into());
            }
            if any_f(|fr| !fr.hy.is_empty()) {
                push("mag2d:hy".into(), if axi { "H_z" } else { "H_y" }.into(), "Magnetics 2D", "A/m".into());
            }
            if any_f(|fr| !fr.potential.is_empty()) {
                push(
                    "mag2d:az".into(),
                    if axi { "Flux r·A_φ" } else { "Vector Potential A_z" }.into(),
                    "Magnetics 2D",
                    if axi { "Wb/(2π)" } else { "Wb/m" }.into(),
                );
            }
            if any_f(|fr| !fr.j_mag.is_empty()) {
                push("mag2d:j_mag".into(), if axi { "|J_φ|" } else { "|J_z|" }.into(), "Magnetics 2D", "A/m²".into());
            }
            if any_f(|fr| !fr.loss_density.is_empty()) {
                push("mag2d:loss".into(), "Loss Density".into(), "Magnetics 2D", "W/m³".into());
            }
            if any_f(|fr| !fr.energy_density.is_empty()) {
                push("mag2d:energy".into(), "Energy Density".into(), "Magnetics 2D", "J/m³".into());
            }
        }
        if mag
            .devices
            .iter()
            .any(|d| d.anchor_3d.is_some() && !d.frames.is_empty())
        {
            push(
                "mag2d:actuators".into(),
                "Magnetic Actuators".into(),
                "Magnetics 2D",
                String::new(),
            );
        }
    }

    // 6. Rocket Nozzle FV fields
    for nf in &res.nozzle_fields {
        if nf.frames.is_empty()
            || nf.fields.is_empty()
            || nf.ni == 0
            || nf.nj == 0
            || nf.x.len() < 2
            || nf.r_wall.len() != nf.x.len()
        {
            continue;
        }
        for m in &nf.fields {
            push(
                nozzle_field_key(&m.name),
                m.name.clone(),
                "Nozzle",
                m.unit.clone(),
            );
        }
    }

    // 7. Acoustics / WBM complex 3D fields
    let valid_wbm: Vec<_> = res
        .fields
        .iter()
        .filter(|wf| !wf.verts.is_empty() && !wf.values.is_empty())
        .collect();
    if let Some(first) = valid_wbm.first() {
        let unit = if first.unit.is_empty() {
            "Pa".to_string()
        } else {
            first.unit.clone()
        };
        let any_pressure = valid_wbm.iter().any(|wf| {
            wf.unit.eq_ignore_ascii_case("pa")
                || wf.name.to_ascii_lowercase().contains("pressure")
        });
        push("wbm:real".into(), "Real Re(p e^{jωt})".into(), "Acoustics (WBM)", unit.clone());
        push("wbm:imag".into(), "Imaginary Im(p)".into(), "Acoustics (WBM)", unit.clone());
        push("wbm:mag".into(), "Magnitude |p|".into(), "Acoustics (WBM)", unit);
        if any_pressure {
            push(
                "wbm:spl".into(),
                "Sound Pressure Level (SPL)".into(),
                "Acoustics (WBM)",
                "dB".into(),
            );
        }
        push("wbm:phase".into(), "Phase".into(), "Acoustics (WBM)", "rad".into());
    }

    // 8. Structural / Buckling modes and Harmonic response
    if res.modes.iter().any(|m| !m.frames.is_empty()) {
        let is_buckling = res.kind == StudyKind::Buckling;
        push(
            "modes".into(),
            if is_buckling {
                "Buckling Modes".into()
            } else {
                "Structural Modes".into()
            },
            "Modal / Harmonic",
            if is_buckling { "λ".into() } else { "Hz".into() },
        );
    }
    if !res.harmonics.is_empty() {
        push(
            "harmonics".into(),
            "Harmonic Response (FRF)".into(),
            "Modal / Harmonic",
            "Hz".into(),
        );
    }

    out
}

// --------------------------------------------------------------------------- Main manifest builder

pub(crate) fn build_manifest(
    title: &str,
    res: &CaseResult,
    opts: &Html3dOptions,
) -> Result<(Manifest, BinPacker), String> {
    let mut bin = BinPacker::new();
    let mut bounds = BoundsAcc::default();
    let mut mats = MaterialRegistry::new(opts);

    // Choose primary snapshot sequence for visuals.
    let empty_frames: [Snapshot; 0] = [];
    let primary_snaps: &[Snapshot] = if !res.frames.is_empty() {
        &res.frames
    } else if let Some(m) = res.modes.first() {
        &m.frames
    } else {
        &empty_frames
    };
    let frame_ids = select_frame_indices(primary_snaps.len(), opts.animate, opts.max_frames);
    let ref_snap_owned = Snapshot::default();
    let ref_snap: &Snapshot = primary_snaps.first().unwrap_or(&ref_snap_owned);

    // Build timeline metadata (time, step, mode phase, frequency, or domain frames).
    let (tl_kind, tl_values, tl_unit, tl_label) = build_timeline(res, opts, primary_snaps, &frame_ids);

    // Component registry & first-seen anchor.
    let mut comp_seen: HashSet<u32> = HashSet::new();
    let mut components: Vec<ManifestComponent> = Vec::new();
    let mut record_comp = |id: u32, name: &str, kind: &str, anchor: [f64; 3]| {
        if id != u32::MAX && comp_seen.insert(id) {
            components.push(ManifestComponent {
                id,
                name: name.to_string(),
                kind: kind.to_string(),
                anchor: [sanitize_f64(anchor[0]), sanitize_f64(anchor[1]), sanitize_f64(anchor[2])],
            });
        }
    };

    let (body_sizes, fallback_body_size) = compute_body_sizes(&res.visuals, res.size);

    // ---- 1. Rigid / CAD Bodies (`Visual::Body`) ----
    let mut bodies: Vec<JsonValue> = Vec::new();
    let mut body_ids_in_order: Vec<i32> = Vec::new();

    for vis in &res.visuals {
        let Visual::Body { id, comp, shape, dims, offset, color, name, surf } = vis else {
            continue;
        };
        let Ok(bid) = usize::try_from(*id) else {
            continue;
        };
        if frame_ids.is_empty() || primary_snaps.first().is_none_or(|s| bid >= s.bodies.len()) {
            continue;
        }
        let mat_idx = mats.for_component(*comp, *color, name, false);
        let eff_dims = if *shape == 5 {
            let r = if dims[0].is_finite() && dims[0] > 1e-6 {
                dims[0]
            } else {
                0.02
            };
            [r, r, r]
        } else {
            dims.map(sanitize_f64)
        };
        let off = offset.map(sanitize_f64);

        // Poses across all selected frames: [px, py, pz, qw, qx, qy, qz]
        let mut poses = Vec::with_capacity(frame_ids.len() * 7);
        for &fi in &frame_ids {
            let b = primary_snaps[fi]
                .bodies
                .get(bid)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
            for &v in &b {
                poses.push(sanitize_f32(v as f32));
            }
            let pos = [b[0], b[1], b[2]];
            let q = [b[3], b[4], b[5], b[6]];
            let center = add3(pos, qrot(q, off));
            match *shape {
                0 => bounds.expand_radius(center, 0.5 * dot3(eff_dims, eff_dims).sqrt()),
                1 | 5 => bounds.expand_radius(center, eff_dims[0]),
                2 => bounds.expand_radius(
                    center,
                    (eff_dims[0] * eff_dims[0] + 0.25 * eff_dims[1] * eff_dims[1]).sqrt(),
                ),
                3 => bounds.expand_radius(center, eff_dims[0].max(eff_dims[1]).max(eff_dims[2])),
                4 => {
                    if let Some(ts) = surf {
                        for v in &ts.verts {
                            let lp = add3([v[0] as f64, v[1] as f64, v[2] as f64], off);
                            bounds.expand(add3(pos, qrot(q, lp)));
                        }
                    } else {
                        bounds.expand_radius(center, 0.05);
                    }
                }
                _ => bounds.expand_radius(center, 0.05),
            }
        }
        let b0 = ref_snap
            .bodies
            .get(bid)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let anchor0 = add3([b0[0], b0[1], b0[2]], qrot([b0[3], b0[4], b0[5], b0[6]], off));
        record_comp(*comp, name, "body", anchor0);

        let geom = match *shape {
            0 => json!({ "type": "box", "size": eff_dims }),
            1 | 5 => json!({ "type": "sphere", "r": eff_dims[0] }),
            2 => json!({ "type": "cylinder", "r": eff_dims[0], "length": eff_dims[1], "axis": eff_dims[2] as u32 }),
            3 => json!({ "type": "ellipsoid", "radii": eff_dims }),
            4 => {
                if let Some(ts) = surf
                    && !ts.verts.is_empty()
                    && !ts.tris.is_empty()
                {
                    let flat_v: Vec<f32> = ts.verts.iter().flat_map(|p| p.map(sanitize_f32)).collect();
                    let norms = compute_smooth_normals(&ts.verts, &ts.tris);
                    let flat_n: Vec<f32> = norms.iter().flat_map(|n| *n).collect();
                    let flat_t: Vec<u32> = ts.tris.iter().flat_map(|t| *t).collect();
                    json!({
                        "type": "trisurf",
                        "pos": bin.push_f32(&flat_v),
                        "norm": bin.push_f32(&flat_n),
                        "idx": bin.push_u32(&flat_t),
                    })
                } else {
                    json!({ "type": "sphere", "r": 0.05 })
                }
            }
            _ => json!({ "type": "box", "size": eff_dims }),
        };
        let entry = json!({
            "id": *id,
            "bodyId": *id,
            "compId": *comp,
            "name": name,
            "shape": *shape,
            "dims": eff_dims,
            "offset": off,
            "mat": mat_idx,
            "geom": geom,
            "poses": bin.push_f32(&poses),
        });
        bodies.push(entry);
        body_ids_in_order.push(*id);
    }

    // Also emit CFD immersed bodies / rotors / disks as rigid `bodies` entries linked to `cfdDomain`.
    let mut markers: Vec<JsonValue> = Vec::new();
    if let Some(cfd) = &res.cfd {
        let mut cfd_body_id = body_ids_in_order.iter().copied().max().unwrap_or(-1) + 1;
        for (di, d) in cfd.domains.iter().enumerate() {
            if d.frames.is_empty() {
                continue;
            }
            let cfd_times: Vec<f64> = d.frames.iter().map(|f| f.t).collect();
            let sample_times: Vec<f64> = if !frame_ids.is_empty() {
                frame_ids.iter().map(|&fi| primary_snaps[fi].t).collect()
            } else {
                select_frame_indices(d.frames.len(), opts.animate, opts.max_cfd_frames)
                    .into_iter()
                    .map(|ci| d.frames[ci].t)
                    .collect()
            };

            for (si, sh) in d.shapes.iter().enumerate() {
                // Skip if represented only by an already-exported Chrono body visual without its own surface.
                if sh.surf.is_none() && sh.kind != ObjKind::Disk {
                    continue;
                }
                let surf = match (&sh.surf, sh.kind) {
                    (Some(m), _) => m.clone(),
                    (None, ObjKind::Disk) => hub_cylinder_surf(sh.hub.max(0.01), 0.5 * sh.hub.max(0.01)),
                    _ => continue,
                };
                if surf.verts.is_empty() || surf.tris.is_empty() {
                    continue;
                }
                let (rgb, kind_str) = match sh.kind {
                    ObjKind::Body => ([130, 145, 168], "cfd_body"),
                    ObjKind::Rotor => ([210, 130, 75], "cfd_rotor"),
                    ObjKind::Disk => ([105, 120, 145], "cfd_disk"),
                };
                let mat_idx = if sh.id != u32::MAX && opts.appearances.contains_key(&sh.id) {
                    mats.for_component(sh.id, rgb, &sh.comp, false)
                } else {
                    mats.custom_solid(&sh.comp, rgb, 0.35, 0.4)
                };

                let mut poses = Vec::with_capacity(sample_times.len() * 7);
                for &t in &sample_times {
                    let cfi = nearest_time_index(&cfd_times, t);
                    let pose = d.frames[cfi]
                        .poses
                        .get(si)
                        .copied()
                        .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
                    for &v in &pose {
                        poses.push(sanitize_f32(v));
                    }
                    let pos = [pose[0] as f64, pose[1] as f64, pose[2] as f64];
                    let q = [pose[3] as f64, pose[4] as f64, pose[5] as f64, pose[6] as f64];
                    for v in &surf.verts {
                        bounds.expand(add3(pos, qrot(q, [v[0] as f64, v[1] as f64, v[2] as f64])));
                    }
                }
                let flat_v: Vec<f32> = surf
                    .verts
                    .iter()
                    .flat_map(|p| p.map(sanitize_f32))
                    .collect();
                let norms = compute_smooth_normals(&surf.verts, &surf.tris);
                let flat_n: Vec<f32> = norms.iter().flat_map(|n| *n).collect();
                let flat_t: Vec<u32> = surf.tris.iter().flat_map(|t| *t).collect();
                let p0 = [poses[0] as f64, poses[1] as f64, poses[2] as f64];
                record_comp(sh.id, &sh.comp, kind_str, p0);

                bodies.push(json!({
                    "id": cfd_body_id,
                    "bodyId": cfd_body_id,
                    "compId": sh.id,
                    "name": sh.comp,
                    "shape": 4,
                    "dims": [sh.radius, sh.hub, sh.blades as f64],
                    "offset": [0.0, 0.0, 0.0],
                    "mat": mat_idx,
                    "cfdDomain": di,
                    "cfdKind": kind_str,
                    "geom": {
                        "type": "trisurf",
                        "pos": bin.push_f32(&flat_v),
                        "norm": bin.push_f32(&flat_n),
                        "idx": bin.push_u32(&flat_t),
                    },
                    "poses": bin.push_f32(&poses),
                }));
                cfd_body_id += 1;
            }

            // Emit 3D CFD probes as markers.
            for pr in &d.probes3 {
                let mut mpos = Vec::with_capacity(sample_times.len() * 3);
                for &t in &sample_times {
                    let cfi = nearest_time_index(&cfd_times, t);
                    let lo = d.frames[cfi].lo(d.axes);
                    let wp = add3(lo, pr.rel);
                    bounds.expand(wp);
                    mpos.extend_from_slice(&[wp[0] as f32, wp[1] as f32, wp[2] as f32]);
                }
                let p0 = [mpos[0] as f64, mpos[1] as f64, mpos[2] as f64];
                record_comp(pr.id, &pr.comp, "cfd_probe", p0);
                markers.push(json!({
                    "compId": pr.id,
                    "name": pr.comp,
                    "kind": "P",
                    "pos": bin.push_f32(&mpos),
                }));
            }
        }
    }

    // ---- 2. Finite Element Meshes (`Visual::Mesh`: 3D solids, 2D shells, 1D beams/cables/trusses) ----
    let mut fe_meshes: Vec<JsonValue> = Vec::new();
    let mut fe_visual_indices: Vec<usize> = Vec::new();
    let has_time_frames = !res.frames.is_empty();
    let inc_fe_disp = has_time_frames && opts.includes_quantity("fe:disp");
    let inc_fe_stress = has_time_frames && opts.includes_quantity("fe:stress");
    let inc_fe_temp = has_time_frames && opts.includes_quantity("fe:temp");
    let inc_fe_efield = has_time_frames && opts.includes_quantity("fe:efield");
    let inc_fe_plastic = has_time_frames && opts.includes_quantity("fe:plastic");
    let inc_fe_scalar = has_time_frames && opts.includes_quantity("fe:scalar");
    let inc_fe_fsi_p = has_time_frames && opts.includes_quantity("fe:fsi_p");

    // Pre-collect CFD FSI surface pressures mapped by global FE node id per selected frame.
    let fsi_maps: Vec<HashMap<i32, f32>> = if inc_fe_fsi_p
        && let Some(cfd) = &res.cfd
        && cfd.domains.iter().any(|d| !d.surfs.is_empty() && !d.frames.is_empty())
    {
        frame_ids
            .iter()
            .map(|&fi| {
                let t = primary_snaps[fi].t;
                let mut map = HashMap::new();
                for d in &cfd.domains {
                    if d.surfs.is_empty() || d.frames.is_empty() {
                        continue;
                    }
                    let times: Vec<f64> = d.frames.iter().map(|f| f.t).collect();
                    let cfi = nearest_time_index(&times, t);
                    for (s, fp) in d.surfs.iter().zip(&d.frames[cfi].surf_p) {
                        for (&nid, &p) in s.nodes.iter().zip(&fp.p) {
                            if nid >= 0 && p.is_finite() {
                                map.insert(nid, p);
                            }
                        }
                    }
                }
                map
            })
            .collect()
    } else {
        Vec::new()
    };

    for (vi, vis) in res.visuals.iter().enumerate() {
        let Visual::Mesh {
            comp,
            src,
            nodes,
            tris,
            tri_elem,
            lines,
            color,
            name,
            stress,
            scalar,
            efield,
            line_radius,
        } = vis
        else {
            continue;
        };
        let nv = nodes.len();
        if nv == 0 || frame_ids.is_empty() {
            continue;
        }
        let mat_idx = mats.for_component(*comp, *color, name, true);
        let base_color: [f32; 4] = if let Some(app) = opts.appearances.get(comp) {
            let opacity = if app.transmission > 0.0 {
                1.0
            } else {
                app.opacity.clamp(0.0, 1.0).min(app.color[3] as f32 / 255.0)
            };
            [
                app.color[0] as f32 / 255.0,
                app.color[1] as f32 / 255.0,
                app.color[2] as f32 / 255.0,
                opacity,
            ]
        } else {
            [
                color[0] as f32 / 255.0,
                color[1] as f32 / 255.0,
                color[2] as f32 / 255.0,
                1.0,
            ]
        };
        let eff_line_r = sanitize_f32(*line_radius).max(0.0);
        let bound_r = if tris.is_empty() && eff_line_r > 0.0 {
            eff_line_r as f64
        } else {
            0.0
        };

        // Reference positions from frame 0
        let mut ref_pos = Vec::with_capacity(nv * 3);
        let mut center_acc = [0.0f64; 3];
        let mut n_ref_valid = 0usize;
        for k in 0..nv {
            let p = if let Some(pt) = mesh_node_pos_opt(ref_snap, *src, nodes, k) {
                bounds.expand_radius(pt, bound_r);
                for ax in 0..3 {
                    center_acc[ax] += pt[ax];
                }
                n_ref_valid += 1;
                pt
            } else {
                [0.0; 3]
            };
            for ax in 0..3 {
                ref_pos.push(sanitize_f32(p[ax] as f32));
            }
        }
        let anchor0 = if n_ref_valid > 0 {
            scale3(center_acc, 1.0 / n_ref_valid as f64)
        } else {
            [0.0; 3]
        };
        record_comp(*comp, name, "fe_mesh", anchor0);

        // Per-frame node positions (displacement is computed live in JS from framePos - refPos)
        let mut frame_pos = if inc_fe_disp {
            Vec::with_capacity(frame_ids.len() * nv * 3)
        } else {
            Vec::new()
        };
        for &fi in &frame_ids {
            let snap = &primary_snaps[fi];
            for k in 0..nv {
                let p = if let Some(pt) = mesh_node_pos_opt(snap, *src, nodes, k) {
                    bounds.expand_radius(pt, bound_r);
                    pt
                } else {
                    [0.0; 3]
                };
                if inc_fe_disp {
                    frame_pos.push(sanitize_f32(p[0] as f32));
                    frame_pos.push(sanitize_f32(p[1] as f32));
                    frame_pos.push(sanitize_f32(p[2] as f32));
                }
            }
        }

        // Collect selected scalar fields on this FE mesh
        let mut scalars: Vec<JsonValue> = Vec::new();

        // 2a. von Mises stress (Pa)
        if inc_fe_stress
            && let Some(si) = *stress
            && frame_ids
                .iter()
                .any(|&fi| primary_snaps[fi].stress.get(si).is_some_and(|v| !v.is_empty()))
        {
            let mut s_lo = f32::INFINITY;
            let mut s_hi = f32::NEG_INFINITY;
            let mut s_frames = Vec::with_capacity(frame_ids.len());
            for &fi in &frame_ids {
                let vals = primary_snaps[fi]
                    .stress
                    .get(si)
                    .filter(|v| !v.is_empty())
                    .map(|es| avg_elem_to_nodes(nv, tris, tri_elem, es))
                    .unwrap_or_else(|| vec![0.0; nv]);
                for &v in &vals {
                    if v.is_finite() {
                        s_lo = s_lo.min(v);
                        s_hi = s_hi.max(v);
                    }
                }
                s_frames.push(bin.push_u16q(&vals));
            }
            if !s_lo.is_finite() {
                (s_lo, s_hi) = (0.0, 0.0);
            }
            scalars.push(json!({
                "key": "stress",
                "id": "stress",
                "label": "von Mises Stress",
                "symbol": "σ_vM",
                "unit": "Pa",
                "signed": false,
                "globalMin": s_lo as f64,
                "globalMax": s_hi as f64,
                "min": s_lo as f64,
                "max": s_hi as f64,
                "values": s_frames.clone(),
                "frames": s_frames,
            }));
        }

        // 2b. Temperature (K) on multiphysics thermal parts (`scalar == false`)
        if inc_fe_temp
            && let NodeSrc::Mp(m) = *src
            && !*scalar
            && frame_ids.iter().any(|&fi| {
                primary_snaps[fi]
                    .mp
                    .get(m)
                    .is_some_and(|mp| mp.iter().any(|p| p[3].is_finite() && p[3] != 0.0))
            })
        {
            let mut t_lo = f32::INFINITY;
            let mut t_hi = f32::NEG_INFINITY;
            let mut t_frames = Vec::with_capacity(frame_ids.len());
            for &fi in &frame_ids {
                let mp_nodes = primary_snaps[fi].mp.get(m);
                let vals: Vec<f32> = (0..nv)
                    .map(|k| {
                        let id = nodes[k].max(0) as usize;
                        mp_nodes
                            .and_then(|v| v.get(id))
                            .map(|p| sanitize_f32(p[3]))
                            .unwrap_or(0.0)
                    })
                    .collect();
                for &v in &vals {
                    if v.is_finite() {
                        t_lo = t_lo.min(v);
                        t_hi = t_hi.max(v);
                    }
                }
                t_frames.push(bin.push_u16q(&vals));
            }
            if !t_lo.is_finite() {
                (t_lo, t_hi) = (0.0, 0.0);
            }
            scalars.push(json!({
                "key": "temp",
                "id": "temp",
                "label": "Temperature",
                "symbol": "T",
                "unit": "K",
                "signed": false,
                "globalMin": t_lo as f64,
                "globalMax": t_hi as f64,
                "min": t_lo as f64,
                "max": t_hi as f64,
                "values": t_frames.clone(),
                "frames": t_frames,
            }));
        }

        // 2c. Electric field |E| (V/m)
        if inc_fe_efield
            && let Some(ei) = *efield
            && frame_ids
                .iter()
                .any(|&fi| primary_snaps[fi].efield.get(ei).is_some_and(|v| !v.is_empty()))
        {
            let mut e_lo = f32::INFINITY;
            let mut e_hi = f32::NEG_INFINITY;
            let mut e_frames = Vec::with_capacity(frame_ids.len());
            for &fi in &frame_ids {
                let vals = primary_snaps[fi]
                    .efield
                    .get(ei)
                    .filter(|v| !v.is_empty())
                    .map(|es| avg_elem_to_nodes(nv, tris, tri_elem, es))
                    .unwrap_or_else(|| vec![0.0; nv]);
                for &v in &vals {
                    if v.is_finite() {
                        e_lo = e_lo.min(v);
                        e_hi = e_hi.max(v);
                    }
                }
                e_frames.push(bin.push_u16q(&vals));
            }
            if !e_lo.is_finite() {
                (e_lo, e_hi) = (0.0, 0.0);
            }
            scalars.push(json!({
                "key": "efield",
                "id": "efield",
                "label": "Electric Field |E|",
                "symbol": "|E|",
                "unit": "V/m",
                "signed": false,
                "globalMin": e_lo as f64,
                "globalMax": e_hi as f64,
                "min": e_lo as f64,
                "max": e_hi as f64,
                "values": e_frames.clone(),
                "frames": e_frames,
            }));
        }

        // 2d. Equivalent plastic strain ε_p,eq (-)
        if inc_fe_plastic
            && let Some(si) = *stress
            && frame_ids
                .iter()
                .any(|&fi| primary_snaps[fi].plastic.get(si).is_some_and(|v| !v.is_empty()))
        {
            let mut p_lo = f32::INFINITY;
            let mut p_hi = f32::NEG_INFINITY;
            let mut p_frames = Vec::with_capacity(frame_ids.len());
            for &fi in &frame_ids {
                let vals = primary_snaps[fi]
                    .plastic
                    .get(si)
                    .filter(|v| !v.is_empty())
                    .map(|es| avg_elem_to_nodes(nv, tris, tri_elem, es))
                    .unwrap_or_else(|| vec![0.0; nv]);
                for &v in &vals {
                    if v.is_finite() {
                        p_lo = p_lo.min(v);
                        p_hi = p_hi.max(v);
                    }
                }
                p_frames.push(bin.push_u16q(&vals));
            }
            if !p_lo.is_finite() {
                (p_lo, p_hi) = (0.0, 0.0);
            }
            scalars.push(json!({
                "key": "plastic",
                "id": "plastic",
                "label": "Plastic Strain",
                "symbol": "ε_p,eq",
                "unit": "-",
                "signed": false,
                "globalMin": p_lo as f64,
                "globalMax": p_hi as f64,
                "min": p_lo as f64,
                "max": p_hi as f64,
                "values": p_frames.clone(),
                "frames": p_frames,
            }));
        }

        // 2e. Nodal scalar field (global `Snapshot::field`, or `NodeSrc::Mp` channel `p[3]` when
        // `scalar == true`, e.g. VBD displacement [m] or spatial tendon tension [N])
        let has_scalar_field = inc_fe_scalar
            && *scalar
            && match *src {
                NodeSrc::Global => frame_ids.iter().any(|&fi| !primary_snaps[fi].field.is_empty()),
                NodeSrc::Mp(m) => frame_ids.iter().any(|&fi| {
                    primary_snaps[fi]
                        .mp
                        .get(m)
                        .is_some_and(|mp| mp.iter().any(|p| p[3].is_finite() && p[3] != 0.0))
                }),
            };
        if has_scalar_field {
            let (lbl, unit) = parse_label_and_unit(&res.field_name, "Scalar Field");
            let mut f_lo = f32::INFINITY;
            let mut f_hi = f32::NEG_INFINITY;
            let mut f_frames = Vec::with_capacity(frame_ids.len());
            for &fi in &frame_ids {
                let vals: Vec<f32> = match *src {
                    NodeSrc::Global => {
                        let fld = &primary_snaps[fi].field;
                        (0..nv)
                            .map(|k| {
                                let id = nodes[k].max(0) as usize;
                                fld.get(id).copied().map(sanitize_f32).unwrap_or(0.0)
                            })
                            .collect()
                    }
                    NodeSrc::Mp(m) => {
                        let mp_nodes = primary_snaps[fi].mp.get(m);
                        (0..nv)
                            .map(|k| {
                                let id = nodes[k].max(0) as usize;
                                mp_nodes
                                    .and_then(|v| v.get(id))
                                    .map(|p| sanitize_f32(p[3]))
                                    .unwrap_or(0.0)
                            })
                            .collect()
                    }
                };
                for &v in &vals {
                    if v.is_finite() {
                        f_lo = f_lo.min(v);
                        f_hi = f_hi.max(v);
                    }
                }
                f_frames.push(bin.push_u16q(&vals));
            }
            if !f_lo.is_finite() {
                (f_lo, f_hi) = (0.0, 0.0);
            }
            let signed = f_lo < 0.0 && f_hi > 0.0;
            scalars.push(json!({
                "key": "scalar",
                "id": "scalar",
                "label": lbl,
                "symbol": if res.field_name.is_empty() { "φ" } else { &res.field_name },
                "unit": unit,
                "signed": signed,
                "globalMin": f_lo as f64,
                "globalMax": f_hi as f64,
                "min": f_lo as f64,
                "max": f_hi as f64,
                "values": f_frames.clone(),
                "frames": f_frames,
            }));
        }

        // 2f. CFD FSI surface pressure (`fsi_p`) on coupled FE surfaces
        if inc_fe_fsi_p
            && matches!(*src, NodeSrc::Global)
            && !fsi_maps.is_empty()
            && nodes.iter().any(|nid| fsi_maps.iter().any(|m| m.contains_key(nid)))
        {
            let mut p_lo = f32::INFINITY;
            let mut p_hi = f32::NEG_INFINITY;
            let mut p_frames = Vec::with_capacity(frame_ids.len());
            for m in &fsi_maps {
                let vals: Vec<f32> = nodes
                    .iter()
                    .map(|nid| m.get(nid).copied().unwrap_or(f32::NAN))
                    .collect();
                for &v in &vals {
                    if v.is_finite() {
                        p_lo = p_lo.min(v);
                        p_hi = p_hi.max(v);
                    }
                }
                p_frames.push(bin.push_f32(&vals));
            }
            if !p_lo.is_finite() {
                (p_lo, p_hi) = (0.0, 0.0);
            }
            let signed = p_lo < 0.0 && p_hi > 0.0;
            scalars.push(json!({
                "key": "fsi_p",
                "id": "fsi_p",
                "label": "Fluid Surface Pressure",
                "symbol": "p_fsi",
                "unit": "Pa",
                "signed": signed,
                "globalMin": p_lo as f64,
                "globalMax": p_hi as f64,
                "min": p_lo as f64,
                "max": p_hi as f64,
                "values": p_frames.clone(),
                "frames": p_frames,
            }));
        }

        let mut mesh_obj = json!({
            "compId": *comp,
            "name": name,
            "mat": mat_idx,
            "color": base_color,
            "nVerts": nv,
            "lineRadius": eff_line_r,
            "refPos": bin.push_f32(&ref_pos),
            "scalars": scalars,
        });
        let obj = mesh_obj.as_object_mut().unwrap();
        if inc_fe_disp {
            obj.insert("framePos".into(), bin.push_f32(&frame_pos));
        }
        if !tris.is_empty() {
            let flat_t: Vec<u32> = tris
                .iter()
                .filter(|t| t.iter().all(|&k| (k as usize) < nv))
                .flat_map(|t| *t)
                .collect();
            if !flat_t.is_empty() {
                obj.insert("tris".into(), bin.push_u32(&flat_t));
            }
        }
        if !lines.is_empty() {
            let flat_l: Vec<u32> = lines
                .iter()
                .filter(|l| (l[0] as usize) < nv && (l[1] as usize) < nv)
                .flat_map(|l| *l)
                .collect();
            if !flat_l.is_empty() {
                obj.insert("lines".into(), bin.push_u32(&flat_l));
            }
        }
        fe_meshes.push(mesh_obj);
        fe_visual_indices.push(vi);
    }

    // ---- 3. Floors (`Visual::Floor`) ----
    let mut floors: Vec<JsonValue> = Vec::new();
    for vis in &res.visuals {
        if let Visual::Floor { height, size } = vis {
            let h = sanitize_f64(*height);
            let s = sanitize_f64(*size).abs().max(0.1);
            bounds.expand([-s, -s, h]);
            bounds.expand([s, s, h]);
            floors.push(json!({ "height": h, "size": s }));
        }
    }

    // ---- 4. Terrains (`Visual::Terrain`: static heightfield + deformable SCM soil) ----
    let mut terrains: Vec<JsonValue> = Vec::new();
    let mut soil_accum = SoilAccum::default();
    let has_dyn_terrain = res
        .visuals
        .iter()
        .any(|v| matches!(v, Visual::Terrain { dynamic: Some(_), .. }));
    let accumulated_soil: Vec<Vec<Vec<crate::run::TerrainTile>>> = if has_dyn_terrain && !frame_ids.is_empty() {
        frame_ids
            .iter()
            .map(|&fi| soil_accum.at(primary_snaps, fi))
            .collect()
    } else {
        Vec::new()
    };

    for vis in &res.visuals {
        let Visual::Terrain {
            comp,
            dynamic,
            x0,
            y0,
            dx,
            dy,
            nx,
            ny,
            heights,
            base,
            deformable,
        } = vis
        else {
            continue;
        };
        let (x0, y0, dx, dy, base) = (
            sanitize_f64(*x0),
            sanitize_f64(*y0),
            sanitize_f64(*dx),
            sanitize_f64(*dy),
            sanitize_f64(*base),
        );
        if let Some(k) = *dynamic {
            if *nx < 2 || *ny < 2 || accumulated_soil.is_empty() {
                continue;
            }
            // Cap grid resolution to keep HTML size reasonable while preserving full world extent.
            let max_side = 256usize;
            let step_x = (*nx).div_ceil(max_side).max(1);
            let step_y = (*ny).div_ceil(max_side).max(1);
            let gnx = (*nx).div_ceil(step_x).max(2);
            let gny = (*ny).div_ceil(step_y).max(2);
            let dy_eff = if dy > 1e-12 { dy } else { dx };
            let gdx = dx * (*nx - 1) as f64 / (gnx - 1) as f64;
            let gdy = dy_eff * (*ny - 1) as f64 / (gny - 1) as f64;
            let ts = dx * TERRAIN_TILE as f64;

            let mut frame_heights = Vec::with_capacity(accumulated_soil.len());
            for frame_tiles in &accumulated_soil {
                let mut grid = vec![base as f32; gnx * gny];
                if let Some(tiles) = frame_tiles.get(k) {
                    for tile in tiles {
                        if tile.h.len() < (TERRAIN_TILE + 1) * (TERRAIN_TILE + 1) {
                            continue;
                        }
                        let ox = tile.i as f64 * ts;
                        let oy = tile.j as f64 * ts;
                        for tj in 0..=TERRAIN_TILE {
                            let wy = oy + tj as f64 * dx;
                            let gy_f = (wy - y0) / gdy;
                            if gy_f < -0.5 || gy_f > (gny as f64 - 0.5) {
                                continue;
                            }
                            let gy = gy_f.round().clamp(0.0, (gny - 1) as f64) as usize;
                            for ti in 0..=TERRAIN_TILE {
                                let wx = ox + ti as f64 * dx;
                                let gx_f = (wx - x0) / gdx;
                                if gx_f < -0.5 || gx_f > (gnx as f64 - 0.5) {
                                    continue;
                                }
                                let gx = gx_f.round().clamp(0.0, (gnx - 1) as f64) as usize;
                                let h = sanitize_f32(tile.h[tj * (TERRAIN_TILE + 1) + ti]);
                                grid[gy * gnx + gx] = h;
                            }
                        }
                    }
                }
                frame_heights.push(bin.push_f32(&grid));
            }
            bounds.expand([x0, y0, base]);
            bounds.expand([x0 + (gnx - 1) as f64 * gdx, y0 + (gny - 1) as f64 * gdy, base]);
            record_comp(*comp, "Terrain", "terrain", [x0 + 0.5 * (gnx - 1) as f64 * gdx, y0 + 0.5 * (gny - 1) as f64 * gdy, base]);
            terrains.push(json!({
                "compId": *comp,
                "x0": x0,
                "y0": y0,
                "dx": gdx,
                "dy": gdy,
                "nx": gnx,
                "ny": gny,
                "base": base,
                "deformable": true,
                "frameHeights": frame_heights,
            }));
        } else if *nx >= 2 && *ny >= 2 && heights.len() >= nx * ny {
            let hs: Vec<f32> = heights[..nx * ny].iter().map(|&v| sanitize_f32(v)).collect();
            let (mut zlo, mut zhi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &h in &hs {
                zlo = zlo.min(h as f64);
                zhi = zhi.max(h as f64);
            }
            if !zlo.is_finite() {
                (zlo, zhi) = (base, base);
            }
            bounds.expand([x0, y0, zlo]);
            bounds.expand([x0 + (*nx - 1) as f64 * dx, y0 + (*ny - 1) as f64 * dy, zhi]);
            record_comp(*comp, "Terrain", "terrain", [x0 + 0.5 * (*nx - 1) as f64 * dx, y0 + 0.5 * (*ny - 1) as f64 * dy, 0.5 * (zlo + zhi)]);
            terrains.push(json!({
                "compId": *comp,
                "x0": x0,
                "y0": y0,
                "dx": dx,
                "dy": dy,
                "nx": *nx,
                "ny": *ny,
                "base": base,
                "deformable": *deformable,
                "heights": bin.push_f32(&hs),
            }));
        }
    }

    // ---- 5. Links (`Visual::Link`: rods, actuators, springs) ----
    let mut links: Vec<JsonValue> = Vec::new();
    for vis in &res.visuals {
        let Visual::Link { a, b, style, comp, l0, r } = vis else {
            continue;
        };
        if frame_ids.is_empty() {
            continue;
        }
        let (style_str, color) = match style {
            LinkStyle::Rod => ("rod", [0.78f32, 0.78, 0.78]),
            LinkStyle::Actuator => ("actuator", [0.35f32, 0.43, 0.63]),
            LinkStyle::Spring => ("spring", [0.94f32, 0.75, 0.31]),
        };
        let mut endpoints = Vec::with_capacity(frame_ids.len() * 6);
        for &fi in &frame_ids {
            let snap = &primary_snaps[fi];
            let pa = anchor_point(a, snap);
            let pb = anchor_point(b, snap);
            bounds.expand(pa);
            bounds.expand(pb);
            endpoints.extend_from_slice(&[
                sanitize_f32(pa[0] as f32),
                sanitize_f32(pa[1] as f32),
                sanitize_f32(pa[2] as f32),
                sanitize_f32(pb[0] as f32),
                sanitize_f32(pb[1] as f32),
                sanitize_f32(pb[2] as f32),
            ]);
        }
        let pa0 = anchor_point(a, ref_snap);
        let pb0 = anchor_point(b, ref_snap);
        record_comp(*comp, style_str, "link", scale3(add3(pa0, pb0), 0.5));
        links.push(json!({
            "compId": *comp,
            "style": style_str,
            "l0": sanitize_f64(*l0),
            "r": sanitize_f64(*r),
            "color": color,
            "endpoints": bin.push_f32(&endpoints),
        }));
    }

    // ---- 6. Joints (`Visual::Joint`) ----
    let mut joints: Vec<JsonValue> = Vec::new();
    for vis in &res.visuals {
        let Visual::Joint { at, axis, comp, name } = vis else {
            continue;
        };
        if frame_ids.is_empty() {
            continue;
        }
        let jsize = (attached_body_size(&body_sizes, fallback_body_size, at, None) * 0.35).max(1e-4);
        let mut pos_buf = Vec::with_capacity(frame_ids.len() * 3);
        let mut ax_buf = Vec::with_capacity(frame_ids.len() * 3);
        for &fi in &frame_ids {
            let snap = &primary_snaps[fi];
            let p = anchor_point(at, snap);
            let ax = if at.body >= 0 {
                snap.bodies
                    .get(at.body as usize)
                    .zip(ref_snap.bodies.get(at.body as usize))
                    .map(|(b, b0)| {
                        let q0i = [b0[3], -b0[4], -b0[5], -b0[6]];
                        qrot([b[3], b[4], b[5], b[6]], qrot(q0i, *axis))
                    })
                    .unwrap_or(*axis)
            } else {
                *axis
            };
            let ax = norm3(ax);
            bounds.expand(p);
            pos_buf.extend_from_slice(&[
                sanitize_f32(p[0] as f32),
                sanitize_f32(p[1] as f32),
                sanitize_f32(p[2] as f32),
            ]);
            ax_buf.extend_from_slice(&[
                sanitize_f32(ax[0] as f32),
                sanitize_f32(ax[1] as f32),
                sanitize_f32(ax[2] as f32),
            ]);
        }
        record_comp(*comp, name, "joint", anchor_point(at, ref_snap));
        joints.push(json!({
            "compId": *comp,
            "name": name,
            "size": jsize,
            "pos": bin.push_f32(&pos_buf),
            "axis": bin.push_f32(&ax_buf),
        }));
    }

    // ---- 7. Glyphs (`Visual::Glyph`: revolute, prismatic, gears, pulleys, motors, screws, rsda, bushing) ----
    let mut glyphs: Vec<JsonValue> = Vec::new();
    for vis in &res.visuals {
        let Visual::Glyph { at, first, glyph: g, comp, name } = vis else {
            continue;
        };
        if frame_ids.is_empty() {
            continue;
        }
        let glyph_size = (attached_body_size(&body_sizes, fallback_body_size, first, Some(at)) * 0.20).max(1e-5);
        let mut g_frames = Vec::with_capacity(frame_ids.len());
        for &fi in &frame_ids {
            let snap = &primary_snaps[fi];
            let pa = anchor_point(first, snap);
            let pb = anchor_point(at, snap);
            let rel_q = |anc: &Anchor| -> [f64; 4] {
                if anc.body >= 0
                    && let (Some(b), Some(b0)) = (
                        snap.bodies.get(anc.body as usize),
                        ref_snap.bodies.get(anc.body as usize),
                    )
                {
                    qmul([b[3], b[4], b[5], b[6]], [b0[3], -b0[4], -b0[5], -b0[6]])
                } else {
                    [1.0, 0.0, 0.0, 0.0]
                }
            };
            let axis = if g.body_frame {
                if first.body >= 0
                    && let Some(b) = snap.bodies.get(first.body as usize)
                {
                    qrot([b[3], b[4], b[5], b[6]], g.axis)
                } else {
                    g.axis
                }
            } else {
                qrot(rel_q(at), g.axis)
            };
            let sa = GlyphSide { pos: pa, phase: glyph::twist_about(rel_q(first), axis) };
            let sb = GlyphSide { pos: pb, phase: glyph::twist_about(rel_q(at), axis) };
            let polys = glyph::polys(g, axis, glyph_size, sa, sb);
            let mut segs: Vec<f32> = Vec::new();
            let mut tones: Vec<u8> = Vec::new();
            for poly in polys {
                let tbyte: u8 = match poly.tone {
                    GlyphTone::Housing => 0,
                    GlyphTone::Moving => 1,
                    GlyphTone::Pin => 2,
                    GlyphTone::Belt => 3,
                    GlyphTone::Tick => {
                        if g.kind == GlyphKind::Bushing {
                            5
                        } else {
                            4
                        }
                    }
                };
                for w in poly.pts.windows(2) {
                    bounds.expand(w[0]);
                    bounds.expand(w[1]);
                    segs.extend_from_slice(&[
                        sanitize_f32(w[0][0] as f32),
                        sanitize_f32(w[0][1] as f32),
                        sanitize_f32(w[0][2] as f32),
                        sanitize_f32(w[1][0] as f32),
                        sanitize_f32(w[1][1] as f32),
                        sanitize_f32(w[1][2] as f32),
                    ]);
                    tones.push(tbyte);
                }
            }
            g_frames.push(json!({
                "segs": bin.push_f32(&segs),
                "tones": bin.push_u8(&tones),
            }));
        }
        record_comp(*comp, name, "glyph", anchor_point(at, ref_snap));
        glyphs.push(json!({
            "compId": *comp,
            "name": name,
            "frames": g_frames,
        }));
    }

    // ---- 8. Markers (`Visual::Marker`) ----
    for vis in &res.visuals {
        let Visual::Marker { at, comp, name, kind } = vis else {
            continue;
        };
        if frame_ids.is_empty() {
            continue;
        }
        let mut pos_buf = Vec::with_capacity(frame_ids.len() * 3);
        for &fi in &frame_ids {
            let p = anchor_point(at, &primary_snaps[fi]);
            bounds.expand(p);
            pos_buf.extend_from_slice(&[
                sanitize_f32(p[0] as f32),
                sanitize_f32(p[1] as f32),
                sanitize_f32(p[2] as f32),
            ]);
        }
        let (col, shape) = marker_style(*kind);
        record_comp(*comp, name, "marker", anchor_point(at, ref_snap));
        markers.push(json!({
            "compId": *comp,
            "name": name,
            "kind": kind.to_string(),
            "shape": shape,
            "color": col,
            "pos": bin.push_f32(&pos_buf),
        }));
    }

    // ---- 9. Particles (`Visual::Particles`) ----
    let mut particles: Vec<JsonValue> = Vec::new();
    for vis in &res.visuals {
        let Visual::Particles { comp, cloud, radius, color, name } = vis else {
            continue;
        };
        if frame_ids.is_empty() {
            continue;
        }
        let r = sanitize_f64(*radius).abs().max(1e-6);
        let pt_col = if let Some(app) = opts.appearances.get(comp) {
            [
                app.color[0] as f32 / 255.0,
                app.color[1] as f32 / 255.0,
                app.color[2] as f32 / 255.0,
            ]
        } else {
            [
                color[0] as f32 / 255.0,
                color[1] as f32 / 255.0,
                color[2] as f32 / 255.0,
            ]
        };
        let mut p_frames = Vec::with_capacity(frame_ids.len());
        let mut first_pt: Option<[f64; 3]> = None;
        for &fi in &frame_ids {
            let pts = primary_snaps[fi]
                .particles
                .get(*cloud)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let mut buf = Vec::with_capacity(pts.len() * 3);
            for p in pts {
                if !p.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let p64 = [p[0] as f64, p[1] as f64, p[2] as f64];
                if first_pt.is_none() {
                    first_pt = Some(p64);
                }
                bounds.expand_radius(p64, r);
                buf.push(p[0]);
                buf.push(p[1]);
                buf.push(p[2]);
            }
            p_frames.push(json!({ "pos": bin.push_f32(&buf) }));
        }
        if let Some(p0) = first_pt {
            record_comp(*comp, name, "particles", p0);
        }
        particles.push(json!({
            "compId": *comp,
            "name": name,
            "radius": r,
            "color": pt_col,
            "frames": p_frames,
        }));
    }

    // ---- 10. Valvetrains (`Visual::Valvetrain`) ----
    let mut valvetrains: Vec<JsonValue> = Vec::new();
    for vis in &res.visuals {
        let Visual::Valvetrain { comp, name, viz } = vis else {
            continue;
        };
        if frame_ids.is_empty() {
            continue;
        }
        let mut vt_frames = Vec::with_capacity(frame_ids.len());
        for &fi in &frame_ids {
            let snap = &primary_snaps[fi];
            let vals = snap
                .scalars
                .get(viz.slot..viz.slot + viz.n_values)
                .unwrap_or(&[]);
            let d = viz.draw(vals);
            let mut pos: Vec<f32> = Vec::new();
            let mut norm: Vec<f32> = Vec::new();
            let mut col: Vec<f32> = Vec::new();
            let mut idx: Vec<u32> = Vec::new();

            for (t, a, b, r) in &d.tubes {
                bounds.expand_radius(*a, *r);
                bounds.expand_radius(*b, *r);
                push_tube_mesh(*a, *b, *r, vt_tone_rgb(*t), 12, &mut pos, &mut norm, &mut col, &mut idx);
            }
            for (t, tri) in &d.tris {
                let c = vt_tone_rgb(*t);
                let n = norm3(cross3(sub3(tri[1], tri[0]), sub3(tri[2], tri[0])));
                let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
                let base = (pos.len() / 3) as u32;
                for p in tri {
                    bounds.expand(*p);
                    pos.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
                    norm.extend_from_slice(&nf);
                    col.extend_from_slice(&c);
                }
                idx.extend_from_slice(&[base, base + 1, base + 2]);
            }
            let mut line_segs: Vec<f32> = Vec::new();
            let mut line_cols: Vec<f32> = Vec::new();
            for (t, pts) in &d.lines {
                let c = vt_tone_rgb(*t);
                for w in pts.windows(2) {
                    bounds.expand(w[0]);
                    bounds.expand(w[1]);
                    line_segs.extend_from_slice(&[
                        w[0][0] as f32,
                        w[0][1] as f32,
                        w[0][2] as f32,
                        w[1][0] as f32,
                        w[1][1] as f32,
                        w[1][2] as f32,
                    ]);
                    line_cols.extend_from_slice(&c);
                    line_cols.extend_from_slice(&c);
                }
            }
            let mut fobj = json!({
                "pos": bin.push_f32(&pos),
                "norm": bin.push_f32(&norm),
                "col": bin.push_f32(&col),
                "idx": bin.push_u32(&idx),
            });
            if !line_segs.is_empty() {
                let m = fobj.as_object_mut().unwrap();
                m.insert("lines".into(), bin.push_f32(&line_segs));
                m.insert("lineCol".into(), bin.push_f32(&line_cols));
            }
            vt_frames.push(fobj);
        }
        let tip = add3(viz.origin, qrot(viz.quat, [0.0, 0.0, viz.stem_len()]));
        record_comp(*comp, name, "valvetrain", tip);
        valvetrains.push(json!({
            "compId": *comp,
            "name": name,
            "frames": vt_frames,
        }));
    }

    // ---- 11. Force/Moment Arrows & Contacts ----
    let arrows = pack_arrows(res, opts, primary_snaps, &frame_ids, &mut bin, &mut bounds);

    // ---- 12. Domain-Specific 3D Payloads (CFD, Mag3D, Mag2D, MagDevices, Nozzles, WBM Fields) ----
    let cfd = pack_domains::pack_cfd(res, opts, &mut bin, &mut bounds);
    let mag3d = pack_domains::pack_mag3d(res, opts, &mut bin, &mut bounds);
    let mag2d = pack_domains::pack_mag2d(res, opts, &mut bin, &mut bounds);
    let mag_devices = pack_domains::pack_mag_devices(res, opts, &mut bounds);
    let nozzles = pack_domains::pack_nozzles(res, opts, &mut bin, &mut bounds);
    let wbm_fields = pack_domains::pack_wbm_fields(res, opts, &mut bin, &mut bounds);

    // ---- 13. Modes (`CaseResult::modes`) ----
    let modes = pack_modes(res, opts, &body_ids_in_order, &fe_visual_indices, &mut bin);

    // ---- 14. Harmonics (`CaseResult::harmonics`) ----
    let harmonics = pack_harmonics(res, opts, &body_ids_in_order, &fe_visual_indices, &mut bin);

    let manifest = Manifest {
        version: 1,
        title: title.to_string(),
        case_name: res.case_name.clone(),
        study_kind: res.kind.key(),
        up_axis: "Z",
        bounds: bounds.to_bounds(res.size),
        timeline: ManifestTimeline {
            kind: tl_kind,
            values: tl_values,
            unit: tl_unit,
            label: tl_label,
        },
        colormaps: build_colormaps(&opts.colormap),
        materials: mats.materials,
        components,
        bodies,
        fe_meshes,
        floors,
        terrains,
        links,
        joints,
        glyphs,
        markers,
        particles,
        valvetrains,
        arrows,
        cfd,
        mag3d,
        mag2d,
        mag_devices,
        nozzles,
        wbm_fields,
        modes,
        harmonics,
    };

    Ok((manifest, bin))
}

fn build_timeline(
    res: &CaseResult,
    opts: &Html3dOptions,
    primary_snaps: &[Snapshot],
    frame_ids: &[usize],
) -> (&'static str, Vec<f64>, String, String) {
    if res.kind == StudyKind::Frequency && !res.harmonics.is_empty() && opts.includes_quantity("harmonics") {
        let vals: Vec<f64> = res.harmonics.iter().map(|h| sanitize_f64(h.freq)).collect();
        return ("freq", vals, "Hz".into(), "Frequency".into());
    }
    if matches!(res.kind, StudyKind::Modal | StudyKind::Buckling)
        && opts.includes_quantity("modes")
        && let Some(m0) = res.modes.first()
        && !m0.frames.is_empty()
    {
        let m_fids = select_frame_indices(m0.frames.len(), true, opts.max_frames.min(36));
        let vals: Vec<f64> = m_fids
            .iter()
            .enumerate()
            .map(|(i, _)| TAU * i as f64 / m_fids.len().max(1) as f64)
            .collect();
        let lbl = if res.kind == StudyKind::Buckling {
            "Buckling Mode"
        } else {
            "Mode Phase"
        };
        return ("phase", vals, "rad".into(), lbl.into());
    }
    if !frame_ids.is_empty() {
        let vals: Vec<f64> = frame_ids
            .iter()
            .map(|&fi| sanitize_f64(primary_snaps[fi].t))
            .collect();
        return match res.kind {
            StudyKind::Static => ("step", vals, String::new(), "Step".into()),
            StudyKind::Modal => ("phase", vals, "rad".into(), "Mode Phase".into()),
            StudyKind::Buckling => ("phase", vals, "rad".into(), "Buckling Mode".into()),
            StudyKind::Frequency => ("freq", vals, "Hz".into(), "Frequency".into()),
            StudyKind::DcSweep => {
                let (lbl, unit) = res
                    .mag_3d
                    .as_ref()
                    .filter(|m| !m.sweep_name.is_empty())
                    .map(|m| (m.sweep_name.clone(), m.sweep_unit.clone()))
                    .or_else(|| {
                        res.mag
                            .as_ref()
                            .filter(|m| !m.sweep_name.is_empty())
                            .map(|m| (m.sweep_name.clone(), m.sweep_unit.clone()))
                    })
                    .unwrap_or_else(|| ("Sweep".into(), String::new()));
                ("sweep", vals, unit, lbl)
            }
            StudyKind::Transient => ("time", vals, "s".into(), "Time".into()),
        };
    }
    if let Some(cfd) = &res.cfd
        && let Some(d) = cfd.domains.iter().max_by_key(|d| d.frames.len())
        && !d.frames.is_empty()
    {
        let fids = select_frame_indices(d.frames.len(), opts.animate, opts.max_cfd_frames);
        let vals: Vec<f64> = fids.iter().map(|&i| sanitize_f64(d.frames[i].t)).collect();
        return ("time", vals, "s".into(), "Time".into());
    }
    if let Some(m3d) = &res.mag_3d
        && let Some(d) = m3d.domains.iter().max_by_key(|d| d.frames.len())
        && !d.frames.is_empty()
    {
        let fids = select_frame_indices(d.frames.len(), opts.animate, opts.max_frames);
        if d.frames[0].freq.is_some() {
            let vals: Vec<f64> = fids
                .iter()
                .map(|&i| sanitize_f64(d.frames[i].freq.unwrap_or(0.0)))
                .collect();
            return ("freq", vals, "Hz".into(), "Frequency".into());
        }
        let vals: Vec<f64> = fids.iter().map(|&i| sanitize_f64(d.frames[i].t)).collect();
        return ("time", vals, "s".into(), "Time".into());
    }
    if let Some(m) = &res.mag
        && let Some(d) = m.domains.iter().max_by_key(|d| d.frames.len())
        && !d.frames.is_empty()
    {
        let fids = select_frame_indices(d.frames.len(), opts.animate, opts.max_frames);
        if d.frames[0].freq.is_some() {
            let vals: Vec<f64> = fids
                .iter()
                .map(|&i| sanitize_f64(d.frames[i].freq.unwrap_or(0.0)))
                .collect();
            return ("freq", vals, "Hz".into(), "Frequency".into());
        }
        let vals: Vec<f64> = fids.iter().map(|&i| sanitize_f64(d.frames[i].t)).collect();
        return ("time", vals, "s".into(), "Time".into());
    }
    if let Some(nf) = res.nozzle_fields.iter().max_by_key(|f| f.frames.len())
        && !nf.frames.is_empty()
    {
        let fids = select_frame_indices(nf.frames.len(), opts.animate, opts.max_frames);
        let vals: Vec<f64> = fids.iter().map(|&i| sanitize_f64(nf.frames[i].t)).collect();
        return ("time", vals, "s".into(), "Time".into());
    }
    if let Some(wf) = res.fields.first()
        && !wf.freqs.is_empty()
    {
        let vals: Vec<f64> = wf.freqs.iter().map(|&f| sanitize_f64(f)).collect();
        return ("freq", vals, "Hz".into(), "Frequency".into());
    }
    ("time", vec![0.0], "s".into(), "Time".into())
}

fn pack_arrows(
    res: &CaseResult,
    opts: &Html3dOptions,
    primary_snaps: &[Snapshot],
    frame_ids: &[usize],
    bin: &mut BinPacker,
    bounds: &mut BoundsAcc,
) -> JsonValue {
    let has_contacts = frame_ids
        .iter()
        .any(|&fi| !primary_snaps[fi].contacts.is_empty());
    let inc_forces = !res.arrows.is_empty() && opts.includes_quantity("arrows:forces");
    let inc_contacts = has_contacts && opts.includes_quantity("arrows:contacts");
    if !inc_forces && !inc_contacts {
        return JsonValue::Null;
    }
    let meta: Vec<JsonValue> = if inc_forces {
        res.arrows
            .iter()
            .map(|a| {
                let kind = match a.src {
                    ArrowSrc::Item(_) => "item",
                    ArrowSrc::Contact(_) => "contact",
                };
                json!({
                    "compId": a.comp,
                    "name": a.name,
                    "kind": kind,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let n_arrows = if inc_forces { res.arrows.len() } else { 0 };
    let mut origins = Vec::with_capacity(frame_ids.len() * n_arrows * 3);
    let mut vecs = Vec::with_capacity(frame_ids.len() * n_arrows * 6);
    let mut contacts = if inc_contacts {
        Vec::with_capacity(frame_ids.len())
    } else {
        Vec::new()
    };

    for &fi in frame_ids {
        let snap = &primary_snaps[fi];
        if inc_forces {
            for (ai, am) in res.arrows.iter().enumerate() {
                let p = anchor_point(&am.at, snap);
                bounds.expand(p);
                origins.extend_from_slice(&[
                    sanitize_f32(p[0] as f32),
                    sanitize_f32(p[1] as f32),
                    sanitize_f32(p[2] as f32),
                ]);
                let v = snap.arrows.get(ai).copied().unwrap_or([0.0; 6]);
                for &c in &v {
                    vecs.push(sanitize_f32(c));
                }
            }
        }
        if inc_contacts {
            let mut cpos = Vec::with_capacity(snap.contacts.len() * 3);
            let mut cfrc = Vec::with_capacity(snap.contacts.len() * 3);
            for c in &snap.contacts {
                if !c.iter().all(|v| v.is_finite()) {
                    continue;
                }
                bounds.expand([c[0] as f64, c[1] as f64, c[2] as f64]);
                cpos.extend_from_slice(&[c[0], c[1], c[2]]);
                cfrc.extend_from_slice(&[c[3], c[4], c[5]]);
            }
            contacts.push(json!({
                "pos": bin.push_f32(&cpos),
                "force": bin.push_f32(&cfrc),
            }));
        }
    }

    json!({
        "meta": meta,
        "origins": if inc_forces { bin.push_f32(&origins) } else { JsonValue::Null },
        "vecs": if inc_forces { bin.push_f32(&vecs) } else { JsonValue::Null },
        "contacts": contacts,
    })
}

fn pack_modes(
    res: &CaseResult,
    opts: &Html3dOptions,
    body_ids_in_order: &[i32],
    fe_visual_indices: &[usize],
    bin: &mut BinPacker,
) -> Vec<JsonValue> {
    if !opts.includes_quantity("modes") {
        return Vec::new();
    }
    let is_buckling = res.kind == StudyKind::Buckling;
    let mut out = Vec::with_capacity(res.modes.len());
    for (mi, m) in res.modes.iter().enumerate() {
        let m_fids = select_frame_indices(m.frames.len(), true, opts.max_frames.min(36));
        if m_fids.is_empty() {
            continue;
        }
        let mut body_poses = Vec::with_capacity(body_ids_in_order.len());
        for &bid in body_ids_in_order {
            let mut poses = Vec::with_capacity(m_fids.len() * 7);
            for &fi in &m_fids {
                let b = m.frames[fi]
                    .bodies
                    .get(bid.max(0) as usize)
                    .copied()
                    .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
                for &v in &b {
                    poses.push(sanitize_f32(v as f32));
                }
            }
            body_poses.push(bin.push_f32(&poses));
        }
        let mut fe_frame_pos = Vec::with_capacity(fe_visual_indices.len());
        for &vi in fe_visual_indices {
            let Visual::Mesh { src, nodes, .. } = &res.visuals[vi] else {
                continue;
            };
            let nv = nodes.len();
            let mut pos = Vec::with_capacity(m_fids.len() * nv * 3);
            for &fi in &m_fids {
                let snap = &m.frames[fi];
                for k in 0..nv {
                    let p = mesh_node_pos(snap, *src, nodes, k);
                    pos.push(sanitize_f32(p[0] as f32));
                    pos.push(sanitize_f32(p[1] as f32));
                    pos.push(sanitize_f32(p[2] as f32));
                }
            }
            fe_frame_pos.push(bin.push_f32(&pos));
        }

        let mut obj = json!({
            "index": mi,
            "freq": sanitize_f64(m.freq),
            "damping": sanitize_f64(m.damping),
            "isBuckling": is_buckling,
            "effMass": m.eff_mass.map(sanitize_f64),
            "nFrames": m_fids.len(),
            "bodyPoses": body_poses,
            "feFramePos": fe_frame_pos,
        });
        if is_buckling {
            obj.as_object_mut()
                .unwrap()
                .insert("lambda".into(), json!(sanitize_f64(m.freq)));
        }
        out.push(obj);
    }
    out
}

fn pack_harmonics(
    res: &CaseResult,
    opts: &Html3dOptions,
    body_ids_in_order: &[i32],
    fe_visual_indices: &[usize],
    bin: &mut BinPacker,
) -> JsonValue {
    if res.harmonics.is_empty() || !opts.includes_quantity("harmonics") {
        return JsonValue::Null;
    }
    let freqs: Vec<f64> = res.harmonics.iter().map(|h| sanitize_f64(h.freq)).collect();
    let mut per_freq = Vec::with_capacity(res.harmonics.len());

    for h in &res.harmonics {
        let mut body_re = Vec::with_capacity(body_ids_in_order.len() * 6);
        let mut body_im = Vec::with_capacity(body_ids_in_order.len() * 6);
        for &bid in body_ids_in_order {
            let hb = h
                .bodies
                .get(bid.max(0) as usize)
                .copied()
                .unwrap_or([[0.0; 2]; 6]);
            for k in 0..6 {
                body_re.push(sanitize_f32(hb[k][0]));
                body_im.push(sanitize_f32(hb[k][1]));
            }
        }

        let mut fe_pos_re = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_pos_im = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_stress_re = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_stress_im = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_temp_re = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_temp_im = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_scalar_re = Vec::with_capacity(fe_visual_indices.len());
        let mut fe_scalar_im = Vec::with_capacity(fe_visual_indices.len());

        for &vi in fe_visual_indices {
            let Visual::Mesh {
                src,
                nodes,
                tris,
                tri_elem,
                stress,
                scalar,
                ..
            } = &res.visuals[vi]
            else {
                continue;
            };
            let nv = nodes.len();
            let mut pr = Vec::with_capacity(nv * 3);
            let mut pi = Vec::with_capacity(nv * 3);
            for k in 0..nv {
                let id = nodes[k].max(0) as usize;
                let d3: [[f32; 2]; 3] = match *src {
                    NodeSrc::Global => h.nodes.get(id).copied().unwrap_or([[0.0; 2]; 3]),
                    NodeSrc::Mp(m) => h
                        .mp
                        .get(m)
                        .and_then(|v| v.get(id))
                        .map(|p| [p[0], p[1], p[2]])
                        .unwrap_or([[0.0; 2]; 3]),
                };
                for ax in 0..3 {
                    pr.push(sanitize_f32(d3[ax][0]));
                    pi.push(sanitize_f32(d3[ax][1]));
                }
            }
            fe_pos_re.push(bin.push_f32(&pr));
            fe_pos_im.push(bin.push_f32(&pi));

            if let Some(si) = *stress
                && let Some(hs) = h.stress.get(si)
                && !hs.is_empty()
            {
                let re_el: Vec<f32> = hs.iter().map(|v| sanitize_f32(v[0])).collect();
                let im_el: Vec<f32> = hs.iter().map(|v| sanitize_f32(v[1])).collect();
                let nr = avg_elem_to_nodes(nv, tris, tri_elem, &re_el);
                let ni = avg_elem_to_nodes(nv, tris, tri_elem, &im_el);
                fe_stress_re.push(bin.push_f32(&nr));
                fe_stress_im.push(bin.push_f32(&ni));
            } else {
                fe_stress_re.push(JsonValue::Null);
                fe_stress_im.push(JsonValue::Null);
            }

            if let NodeSrc::Mp(m) = *src
                && !*scalar
                && let Some(hm) = h.mp.get(m)
                && !hm.is_empty()
            {
                let mut tr = Vec::with_capacity(nv);
                let mut ti = Vec::with_capacity(nv);
                for k in 0..nv {
                    let id = nodes[k].max(0) as usize;
                    let v = hm.get(id).map(|p| p[3]).unwrap_or([0.0; 2]);
                    tr.push(sanitize_f32(v[0]));
                    ti.push(sanitize_f32(v[1]));
                }
                fe_temp_re.push(bin.push_f32(&tr));
                fe_temp_im.push(bin.push_f32(&ti));
            } else {
                fe_temp_re.push(JsonValue::Null);
                fe_temp_im.push(JsonValue::Null);
            }

            if *scalar && matches!(*src, NodeSrc::Global) && !h.field.is_empty() {
                let mut sr = Vec::with_capacity(nv);
                let mut si_v = Vec::with_capacity(nv);
                for k in 0..nv {
                    let id = nodes[k].max(0) as usize;
                    let v = h.field.get(id).copied().unwrap_or([0.0; 2]);
                    sr.push(sanitize_f32(v[0]));
                    si_v.push(sanitize_f32(v[1]));
                }
                fe_scalar_re.push(bin.push_f32(&sr));
                fe_scalar_im.push(bin.push_f32(&si_v));
            } else if *scalar
                && let NodeSrc::Mp(m) = *src
                && let Some(hm) = h.mp.get(m)
                && !hm.is_empty()
            {
                let mut sr = Vec::with_capacity(nv);
                let mut si_v = Vec::with_capacity(nv);
                for k in 0..nv {
                    let id = nodes[k].max(0) as usize;
                    let v = hm.get(id).map(|p| p[3]).unwrap_or([0.0; 2]);
                    sr.push(sanitize_f32(v[0]));
                    si_v.push(sanitize_f32(v[1]));
                }
                fe_scalar_re.push(bin.push_f32(&sr));
                fe_scalar_im.push(bin.push_f32(&si_v));
            } else {
                fe_scalar_re.push(JsonValue::Null);
                fe_scalar_im.push(JsonValue::Null);
            }
        }

        per_freq.push(json!({
            "bodyRe": bin.push_f32(&body_re),
            "bodyIm": bin.push_f32(&body_im),
            "fePosRe": fe_pos_re,
            "fePosIm": fe_pos_im,
            "feStressRe": fe_stress_re,
            "feStressIm": fe_stress_im,
            "feTempRe": fe_temp_re,
            "feTempIm": fe_temp_im,
            "feScalarRe": fe_scalar_re,
            "feScalarIm": fe_scalar_im,
        }));
    }

    json!({
        "freqs": freqs,
        "perFreq": per_freq,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::ArrowMeta;
    use crate::model::Project;
    use crate::run::empty_result;
    use std::sync::Arc;

    fn synthetic_html3d_case() -> CaseResult {
        let mut res = empty_result(&Project::default(), 0);
        res.case_name = "Html3dParityTest".into();
        res.field_name = "Tension [N]".into();
        res.size = 2.0;

        // 1. MPM particle clouds (normal + empty + large >10k)
        res.visuals.push(Visual::Particles {
            comp: 10,
            cloud: 0,
            radius: 0.015,
            color: [214, 182, 122],
            name: "mpm_sand".into(),
        });
        res.visuals.push(Visual::Particles {
            comp: 11,
            cloud: 1,
            radius: 0.01,
            color: [235, 242, 250],
            name: "mpm_empty".into(),
        });
        res.visuals.push(Visual::Particles {
            comp: 12,
            cloud: 2,
            radius: 0.004,
            color: [85, 165, 215],
            name: "mpm_large".into(),
        });

        // 2. VBD cloth (`NodeSrc::Mp(0)`, empty `tri_elem`, `scalar: true`)
        res.visuals.push(Visual::Mesh {
            comp: 20,
            src: NodeSrc::Mp(0),
            nodes: Arc::new(vec![0, 1, 2, 3]),
            tris: Arc::new(vec![[0, 1, 2], [0, 2, 3]]),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(vec![]),
            color: [160, 190, 220],
            name: "vbd_cloth".into(),
            stress: None,
            scalar: true,
            efield: None,
            line_radius: 0.0,
        });

        // 3. Routed spatial tendon / VBD cable rod (`NodeSrc::Mp(1)`, empty `tris` + `tri_elem`,
        //    `lines` + `line_radius > 0`, `scalar: true`)
        res.visuals.push(Visual::Mesh {
            comp: 21,
            src: NodeSrc::Mp(1),
            nodes: Arc::new(vec![0, 1, 2]),
            tris: Arc::new(vec![]),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(vec![[0, 1], [1, 2]]),
            color: [230, 130, 60],
            name: "spatial_tendon_cable".into(),
            stress: None,
            scalar: true,
            efield: None,
            line_radius: 0.01,
        });

        // 4. Legacy FE thermal multiphysics solid (`NodeSrc::Mp(2)`, `scalar: false`)
        res.visuals.push(Visual::Mesh {
            comp: 22,
            src: NodeSrc::Mp(2),
            nodes: Arc::new(vec![0, 1, 2]),
            tris: Arc::new(vec![[0, 1, 2]]),
            tri_elem: Arc::new(vec![0]),
            lines: Arc::new(vec![]),
            color: [170, 170, 200],
            name: "thermal_solid".into(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });

        // 5. Markers (`'s'`, `'c'`, `'p'`)
        res.visuals.push(Visual::Marker {
            at: Anchor { body: -1, local: [0.2, 0.2, 0.3] },
            comp: 30,
            name: "contact_sensor".into(),
            kind: 's',
        });
        res.visuals.push(Visual::Marker {
            at: Anchor { body: -1, local: [0.5, 0.2, 0.3] },
            comp: 31,
            name: "hydroelastic_contact".into(),
            kind: 'c',
        });
        res.visuals.push(Visual::Marker {
            at: Anchor { body: -1, local: [0.8, 0.2, 0.3] },
            comp: 32,
            name: "tendon_pinhole".into(),
            kind: 'p',
        });

        // 6. Mimic joint coupler link (`Visual::Link`)
        res.visuals.push(Visual::Link {
            a: Anchor { body: -1, local: [0.0, -0.5, 0.0] },
            b: Anchor { body: -1, local: [0.6, -0.5, 0.2] },
            style: LinkStyle::Rod,
            comp: 40,
            l0: 0.0,
            r: 0.0,
        });

        // 7. Force arrow metadata + snapshot contacts
        res.arrows.push(ArrowMeta {
            comp: 31,
            name: "hydroelastic_wrench".into(),
            at: Anchor { body: -1, local: [0.5, 0.2, 0.3] },
            src: ArrowSrc::Contact(0),
        });

        let large_pts: Vec<[f32; 3]> = (0..10_500)
            .map(|i| [(i % 100) as f32 * 0.005, ((i / 100) % 100) as f32 * 0.005, (i / 10_000) as f32 * 0.005])
            .collect();

        let snap0 = Snapshot {
            t: 0.0,
            mp: vec![
                vec![
                    [0.0, 0.0, 0.5, 0.0],
                    [0.5, 0.0, 0.5, 0.0],
                    [0.5, 0.5, 0.5, 0.0],
                    [0.0, 0.5, 0.5, 0.0],
                ],
                vec![
                    [0.0, 0.0, 0.0, 10.0],
                    [0.5, 0.0, 0.2, 25.0],
                    [1.0, 0.0, 0.0, 40.0],
                ],
                vec![
                    [-0.8, 0.0, 0.0, 300.0],
                    [-0.6, 0.0, 0.0, 350.0],
                    [-0.7, 0.2, 0.0, 400.0],
                ],
            ],
            particles: vec![
                vec![[-0.4, -0.2, 0.1], [-0.3, -0.2, 0.1]],
                vec![],
                large_pts.clone(),
            ],
            arrows: vec![[0.0, 0.0, 30.0, 0.0, 0.0, 0.0]],
            contacts: vec![[0.5, 0.2, 0.3, 5.0, -2.0, 50.0]],
            ..Default::default()
        };
        let snap1 = Snapshot {
            t: 0.1,
            mp: vec![
                vec![
                    [0.0, 0.0, 0.5, 0.0],
                    [0.5, 0.0, 0.45, 0.05],
                    [0.5, 0.5, 0.4, 0.10],
                    [0.0, 0.5, 0.48, 0.02],
                ],
                vec![
                    [0.0, 0.0, 0.0, 15.0],
                    [0.5, 0.0, 0.25, 50.0],
                    [1.0, 0.0, 0.0, 90.0],
                ],
                vec![
                    [-0.8, 0.0, 0.0, 310.0],
                    [-0.6, 0.0, 0.0, 370.0],
                    [-0.7, 0.2, 0.0, 420.0],
                ],
            ],
            particles: vec![
                vec![[-0.4, -0.2, 0.08], [-0.3, -0.2, 0.08]],
                vec![],
                large_pts,
            ],
            arrows: vec![[4.0, 0.0, 60.0, 0.0, 1.0, 0.0]],
            contacts: vec![[0.5, 0.2, 0.3, 12.0, -4.0, 85.0]],
            ..Default::default()
        };
        res.frames = vec![snap0, snap1];
        res
    }

    #[test]
    fn html3d_pack_parity_vbd_tendon_mpm_markers_contacts() {
        let res = synthetic_html3d_case();
        let (manifest, bin) = build_manifest("Parity Test", &res, &Html3dOptions::default())
            .expect("build_manifest should succeed");

        // Serializes cleanly to valid JSON and non-empty compressed binary payload
        let encoded = serde_json::to_string(&manifest).expect("manifest must serialize to JSON");
        let reparsed: JsonValue = serde_json::from_str(&encoded).expect("manifest JSON must round-trip");
        assert_eq!(reparsed["version"], 1);
        let b64 = bin.finish_gzip_base64().expect("binary payload should gzip/base64");
        assert!(!b64.is_empty());

        // FE meshes: cloth (`tris` + scalar), cable (`lines` + `lineRadius > 0` + scalar), thermal (`temp`)
        let fe = reparsed["feMeshes"].as_array().expect("feMeshes array");
        assert_eq!(fe.len(), 3);

        let cloth = &fe[0];
        assert!(cloth.get("tris").is_some());
        assert_eq!(cloth["scalars"][0]["key"], "scalar");
        assert!(cloth["scalars"][0].get("values").is_some());
        assert!(cloth["scalars"][0]["globalMax"].as_f64().unwrap() > 0.0);

        let cable = &fe[1];
        assert!(cable.get("tris").is_none());
        assert!(cable.get("lines").is_some());
        assert!(cable["lineRadius"].as_f64().unwrap() > 0.0);
        assert!(cable["color"].as_array().is_some_and(|c| c.len() == 4));
        assert_eq!(cable["scalars"][0]["key"], "scalar");
        assert_eq!(cable["scalars"][0]["unit"], "N");

        let thermal = &fe[2];
        assert_eq!(thermal["scalars"][0]["key"], "temp");
        assert_eq!(thermal["scalars"][0]["unit"], "K");

        // Particles: normal MPM cloud, empty cloud, and >10k cloud all packed cleanly
        let pts = reparsed["particles"].as_array().expect("particles array");
        assert_eq!(pts.len(), 3);
        assert_eq!(pts[0]["frames"][0]["pos"]["n"], 6);
        assert_eq!(pts[1]["frames"][0]["pos"]["n"], 0);
        assert_eq!(pts[2]["frames"][0]["pos"]["n"], 10_500 * 3);

        // Markers: 's', 'c', 'p' carry distinct colors and shapes
        let markers = reparsed["markers"].as_array().expect("markers array");
        assert_eq!(markers.len(), 3);
        assert_eq!(markers[0]["kind"], "s");
        assert_eq!(markers[0]["shape"], "cube");
        assert_eq!(markers[1]["kind"], "c");
        assert_eq!(markers[1]["shape"], "octahedron");
        assert_eq!(markers[2]["kind"], "p");
        assert_eq!(markers[2]["shape"], "sphere");
        assert_ne!(markers[0]["color"], markers[1]["color"]);
        assert_ne!(markers[1]["color"], markers[2]["color"]);

        // Links & Arrows / Contacts
        let links = reparsed["links"].as_array().expect("links array");
        assert_eq!(links.len(), 1);
        assert_eq!(links[0]["style"], "rod");

        let arrows = &reparsed["arrows"];
        assert!(arrows.is_object());
        assert_eq!(arrows["meta"].as_array().unwrap().len(), 1);
        let contacts = arrows["contacts"].as_array().expect("contacts per frame");
        assert_eq!(contacts.len(), 2);
        assert_eq!(contacts[1]["pos"]["n"], 3);
        assert_eq!(contacts[1]["force"]["n"], 3);

        // Bounds enclose all NodeSrc::Mp vertices and particle clouds
        let bmin = reparsed["bounds"]["min"].as_array().unwrap();
        let bmax = reparsed["bounds"]["max"].as_array().unwrap();
        assert!(bmin[0].as_f64().unwrap() <= -0.8 + 1e-6);
        assert!(bmax[0].as_f64().unwrap() >= 1.01 - 1e-6);
    }

    #[test]
    fn html3d_manifest_schema_keys_and_colormap_luts() {
        let res = synthetic_html3d_case();
        let opts = Html3dOptions {
            colormap: "viridis".into(),
            ..Html3dOptions::default()
        };
        let (manifest, _bin) = build_manifest("Schema Test", &res, &opts)
            .expect("build_manifest should succeed");
        let v: JsonValue = serde_json::to_value(&manifest).expect("manifest must serialize");
        let obj = v.as_object().expect("manifest root must be a JSON object");

        // Exact top-level keys consumed by viewer.js plus typed colormaps section
        for key in [
            "version",
            "title",
            "caseName",
            "studyKind",
            "upAxis",
            "bounds",
            "timeline",
            "colormaps",
            "materials",
            "components",
            "bodies",
            "feMeshes",
            "floors",
            "terrains",
            "links",
            "joints",
            "glyphs",
            "markers",
            "particles",
            "valvetrains",
            "arrows",
            "cfd",
            "mag3d",
            "mag2d",
            "magDevices",
            "nozzles",
            "wbmFields",
            "modes",
            "harmonics",
        ] {
            assert!(obj.contains_key(key), "missing expected manifest key '{key}'");
        }

        // Bounds & timeline metadata keys
        let bounds = obj["bounds"].as_object().expect("bounds object");
        assert!(bounds.contains_key("min") && bounds.contains_key("max") && bounds.contains_key("size"));
        assert!(bounds["size"].as_f64().is_some_and(|s| s.is_finite() && s > 0.0));

        let tl = obj["timeline"].as_object().expect("timeline object");
        for k in ["kind", "values", "unit", "label"] {
            assert!(tl.contains_key(k), "missing timeline key '{k}'");
        }

        // Material camelCase keys match viewer.js expectations
        let mat0 = obj["materials"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|m| m.as_object())
            .expect("at least one material");
        for k in [
            "name",
            "color",
            "metallic",
            "roughness",
            "opacity",
            "transmission",
            "ior",
            "emissive",
            "emissiveStrength",
            "doubleSided",
            "uvScale",
            "maps",
        ] {
            assert!(mat0.contains_key(k), "missing material key '{k}'");
        }

        // Colormap LUTs exported from crate::colormap are present and finite in [0, 1]
        let cmaps = obj["colormaps"].as_object().expect("colormaps object");
        assert_eq!(cmaps["defaultName"], "viridis");
        let stops_map = cmaps["stops"].as_object().expect("colormaps.stops object");
        for cmap in crate::colormap::Colormap::ALL {
            let arr = stops_map
                .get(cmap.name())
                .and_then(|x| x.as_array())
                .unwrap_or_else(|| panic!("missing colormap LUT '{}'", cmap.name()));
            let canonical = crate::colormap::stops(cmap);
            assert_eq!(arr.len(), canonical.len(), "stop count mismatch for {}", cmap.name());
            for (stop_val, expected) in arr.iter().zip(canonical) {
                let rgb = stop_val.as_array().expect("stop must be [r, g, b]");
                assert_eq!(rgb.len(), 3);
                for ch in 0..3 {
                    let c = rgb[ch].as_f64().expect("channel must be f64");
                    assert!(c.is_finite() && (0.0..=1.0).contains(&c));
                    assert!((c - expected[ch]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn html3d_quantity_enumeration_and_filtering() {
        let res = synthetic_html3d_case();
        let avail = crate::html3d::available_quantities(&res);
        let keys: Vec<&str> = avail.iter().map(|q| q.key.as_str()).collect();
        assert_eq!(
            keys,
            vec!["fe:disp", "fe:temp", "fe:scalar", "arrows:forces", "arrows:contacts"]
        );

        // Exact key, short name, and domain wildcard resolution
        let resolved = crate::html3d::resolve_quantities(
            &res,
            &["TEMP".into(), "arrows:contacts".into()],
        )
        .expect("should resolve short and canonical keys");
        assert!(resolved.contains("fe:temp"));
        assert!(resolved.contains("arrows:contacts"));
        assert_eq!(resolved.len(), 2);

        let wild = crate::html3d::resolve_quantities(&res, &["arrows:*".into()])
            .expect("domain wildcard should resolve");
        assert!(wild.contains("arrows:forces"));
        assert!(wild.contains("arrows:contacts"));
        assert_eq!(wild.len(), 2);

        let none = crate::html3d::resolve_quantities(&res, &["none".into()])
            .expect("'none' should yield empty set");
        assert!(none.is_empty());

        assert!(
            crate::html3d::resolve_quantities(&res, &["nonexistent_qty".into()]).is_err(),
            "unknown quantity token must return Err"
        );

        // Full vs filtered payload size & manifest verification
        let (_, bin_all) =
            build_manifest("Full", &res, &Html3dOptions::default()).expect("full build");
        let full_b64 = bin_all.finish_gzip_base64().unwrap();

        let opts_temp_only = Html3dOptions {
            include_quantities: Some(["fe:temp".to_string()].into_iter().collect()),
            initial_field: Some("fe:scalar".into()),
            ..Html3dOptions::default()
        };
        let (m_temp, bin_temp) =
            build_manifest("TempOnly", &res, &opts_temp_only).expect("filtered build");
        let v_temp: JsonValue = serde_json::to_value(&m_temp).unwrap();
        let temp_b64 = bin_temp.finish_gzip_base64().unwrap();
        assert!(temp_b64.len() < full_b64.len(), "filtered payload should shrink");

        let fe = v_temp["feMeshes"].as_array().unwrap();
        assert_eq!(fe.len(), 3);
        // Displacement omitted -> no framePos
        assert!(fe[0].get("framePos").is_none());
        // Cloth & cable scalars omitted; thermal mesh retains only temp
        assert!(fe[0]["scalars"].as_array().unwrap().is_empty());
        assert!(fe[1]["scalars"].as_array().unwrap().is_empty());
        assert_eq!(fe[2]["scalars"].as_array().unwrap().len(), 1);
        assert_eq!(fe[2]["scalars"][0]["key"], "temp");
        // Arrows omitted
        assert!(v_temp["arrows"].is_null());

        // Filtered-out initial_field is cleared in HTML config
        let html = crate::html3d::export_case_to_html3d("TempOnly", &res, &opts_temp_only)
            .expect("html3d export with filtered initial_field");
        assert!(html.contains("\"initialField\":null"));

        // Empty allow-list -> geometry/animation only, zero scalar fields
        let opts_empty = Html3dOptions {
            include_quantities: Some(HashSet::new()),
            ..Html3dOptions::default()
        };
        let (m_empty, _) = build_manifest("GeomOnly", &res, &opts_empty).expect("empty filter");
        let v_empty: JsonValue = serde_json::to_value(&m_empty).unwrap();
        for mesh in v_empty["feMeshes"].as_array().unwrap() {
            assert!(mesh.get("refPos").is_some());
            assert!(mesh.get("framePos").is_none());
            assert!(mesh["scalars"].as_array().unwrap().is_empty());
        }
        assert!(v_empty["arrows"].is_null());
        assert_eq!(v_empty["particles"].as_array().unwrap().len(), 3);
    }
}
