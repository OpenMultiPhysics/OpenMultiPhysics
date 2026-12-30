//! World-space render scene of the 3D viewer, and its extraction from the visuals of a model.
//!
//! [`RenderScene::extract`] turns `Visual` + `Snapshot` + [`SceneOpts`] into world-space geometry (triangles with
//! vertex normals, base colors and, where a field is colormapped, the scalar value itself; analytic spheres; line
//! segments) plus the annotations the egui layer draws on top (labels, value-tag anchors, overlay markers, all as world
//! points). Nothing is projected or shaded here: [`super::project::project`] turns the scene into the screen-space
//! triangles of the raster paths, and the GPU renderers read the world data directly.
//!
//! With `lod` on, the extraction decides view-dependent things for one camera (facet counts from the size on screen,
//! culling of bodies outside the view, spheres that reach the near plane drawn as triangles); with it off, the scene is
//! complete and independent of the camera except for the light that follows it.

use super::project::{Cam, NEAR, Scene, Tri};
use ecolor::Color32;
use emath::Pos2;
use omp_core::assemble::{Anchor, LinkStyle, NodeSrc, TriSurf, Visual, qrot};
use omp_core::run::Snapshot;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

/// Line width and color for scene primitives, decoupled from `eframe::egui::Stroke`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stroke {
    pub width: f32,
    pub color: Color32,
}

impl Stroke {
    pub const NONE: Self = Self { width: 0.0, color: Color32::TRANSPARENT };

    pub const fn new(width: f32, color: Color32) -> Self {
        Self { width, color }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field {
    None,
    Displacement,
    Temperature,
    Stress,
    Scalar,
    /// |E| of electrostatics parts, per element
    EField,
    /// equivalent plastic strain of J2 solids, per element (`Snapshot::plastic`)
    Plastic,
    /// |B| of 3D magnetics domains (`CaseResult::mag_3d`)
    MagB,
}

/// Field component displayed for 3D magnetic domains (`CaseResult::mag_3d`).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Mag3dField {
    #[default]
    BMag,
    Bx,
    By,
    Bz,
    HMag,
    Hx,
    Hy,
    Hz,
    JMag,
    LossDensity,
    EnergyDensity,
    Phi,
}

impl Mag3dField {
    pub const ALL: [Mag3dField; 12] = [
        Mag3dField::BMag,
        Mag3dField::Bx,
        Mag3dField::By,
        Mag3dField::Bz,
        Mag3dField::HMag,
        Mag3dField::Hx,
        Mag3dField::Hy,
        Mag3dField::Hz,
        Mag3dField::JMag,
        Mag3dField::LossDensity,
        Mag3dField::EnergyDensity,
        Mag3dField::Phi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Mag3dField::BMag => "|B| [T]",
            Mag3dField::Bx => "Bx [T]",
            Mag3dField::By => "By [T]",
            Mag3dField::Bz => "Bz [T]",
            Mag3dField::HMag => "|H| [A/m]",
            Mag3dField::Hx => "Hx [A/m]",
            Mag3dField::Hy => "Hy [A/m]",
            Mag3dField::Hz => "Hz [A/m]",
            Mag3dField::JMag => "|J| [A/m²]",
            Mag3dField::LossDensity => "loss density [W/m³]",
            Mag3dField::EnergyDensity => "energy density [J/m³]",
            Mag3dField::Phi => "φ [A]",
        }
    }

    pub fn signed(self) -> bool {
        matches!(
            self,
            Mag3dField::Bx
                | Mag3dField::By
                | Mag3dField::Bz
                | Mag3dField::Hx
                | Mag3dField::Hy
                | Mag3dField::Hz
                | Mag3dField::Phi
        )
    }

    pub fn available(self, fr: &omp_core::mag::viz::Mag3dFrame) -> bool {
        match self {
            Mag3dField::BMag => !fr.b_mag.is_empty(),
            Mag3dField::Bx => !fr.bx.is_empty(),
            Mag3dField::By => !fr.by.is_empty(),
            Mag3dField::Bz => !fr.bz.is_empty(),
            Mag3dField::HMag => !fr.h_mag.is_empty(),
            Mag3dField::Hx => !fr.hx.is_empty(),
            Mag3dField::Hy => !fr.hy.is_empty(),
            Mag3dField::Hz => !fr.hz.is_empty(),
            Mag3dField::JMag => !fr.j_mag.is_empty(),
            Mag3dField::LossDensity => !fr.loss_density.is_empty(),
            Mag3dField::EnergyDensity => !fr.energy_density.is_empty(),
            Mag3dField::Phi => !fr.phi.is_empty(),
        }
    }
}

/// Display options for 3D magnetic fields (`CaseResult::mag_3d`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mag3dOpts {
    pub field: Mag3dField,
    /// Optional index into `Mag3dViz::domains` when selecting a specific 3D domain's field range.
    pub active_domain: Option<usize>,
    pub global_range: bool,
    pub show_surface: bool,
    pub skip_air_surface: bool,
    pub show_slice: bool,
    pub slice_axis: usize,
    pub slice_pos: f32,
    pub slice_alpha: f32,
    pub show_vectors: bool,
    /// Show H vector glyphs instead of B vector glyphs when H data is present.
    pub vector_h: bool,
    pub max_vectors: usize,
    /// Trace 3D bidirectional RK4 B-field streamlines seeded around magnets/coils/cores.
    pub show_streamlines: bool,
    /// Target number of streamline seed points (4..=120).
    pub n_streamlines: usize,
    /// Render marching-tetrahedra |B| isosurfaces colored by field value.
    pub show_isosurface: bool,
    /// Number of contour levels to show (<= 1 uses single `iso_frac`; >= 2 distributes evenly).
    pub iso_levels: usize,
    /// Single isosurface threshold fraction of peak |B| in (0.05..=0.95) when `iso_levels <= 1`.
    pub iso_frac: f32,
    /// Isosurface opacity in (0.1..=1.0).
    pub iso_alpha: f32,
    /// Animate AC harmonic phase Re(B e^{jωt}) for harmonic 3D MQS frames.
    pub animate_harmonic: bool,
}

impl Default for Mag3dOpts {
    fn default() -> Self {
        Self {
            field: Mag3dField::BMag,
            active_domain: None,
            global_range: true,
            show_surface: true,
            skip_air_surface: true,
            show_slice: true,
            slice_axis: 2,
            slice_pos: 0.5,
            slice_alpha: 0.92,
            show_vectors: true,
            vector_h: false,
            max_vectors: 300,
            show_streamlines: false,
            n_streamlines: 24,
            show_isosurface: false,
            iso_levels: 5,
            iso_frac: 0.35,
            iso_alpha: 0.55,
            animate_harmonic: false,
        }
    }
}

/// Sub-entity kind encoded in the top 4 bits of picking IDs (`0` keeps component IDs unchanged).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u32)]
pub enum PickEntityKind {
    Component = 0,
    Face = 1,
    Edge = 2,
    Vertex = 3,
    Node = 4,
}

/// Decoded sub-entity pick result (`(kind << 28) | index`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct PickSubId {
    pub kind: PickEntityKind,
    pub index: u32,
}

impl PickSubId {
    pub const fn new(kind: PickEntityKind, index: u32) -> Self {
        Self { kind, index }
    }

    pub const fn pack(self) -> u32 {
        ((self.kind as u32) << 28) | (self.index & 0x0FFF_FFFF)
    }

    pub fn unpack(raw: u32) -> Option<Self> {
        if raw == BG_ID || raw == u32::MAX {
            return None;
        }
        let kind = match raw >> 28 {
            0 => PickEntityKind::Component,
            1 => PickEntityKind::Face,
            2 => PickEntityKind::Edge,
            3 => PickEntityKind::Vertex,
            4 => PickEntityKind::Node,
            _ => return None,
        };
        Some(Self { kind, index: raw & 0x0FFF_FFFF })
    }
}

/// CAD/1D geometry preview rendered with shaded faces, crisp crease/B-rep edges, and vertices.
pub struct CadPreview<'a> {
    pub mesh: &'a omp_core::geom::PreviewMesh,
    pub base_color: Color32,
    pub face_colors: &'a [(u32, Color32)],
    pub highlight_faces: &'a [u32],
    pub highlight_edges: &'a [u32],
    pub highlight_vertices: &'a [u32],
    pub pick_mode: Option<PickEntityKind>,
    pub show_edges: bool,
    pub show_vertices: bool,
}

/// Component id of pixels without any surface (picking).
pub const BG_ID: u32 = u32::MAX - 1;

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt().max(1e-300);
    [a[0] / l, a[1] / l, a[2] / l]
}
pub fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Blue → cyan → green → yellow → red colormap, t in [0, 1].
pub fn colormap(t: f32) -> Color32 {
    let [r, g, b] = omp_core::colormap::eval_rgb(omp_core::colormap::Colormap::Default, t as f64);
    Color32::from_rgb(r, g, b)
}

/// Colormap `cmap` (None: the default blue-red map) at `t` in [0, 1].
pub fn apply_cmap(cmap: Option<wbm::render::Colormap>, t: f32) -> Color32 {
    let [r, g, b] = omp_core::colormap::eval_rgb(cmap.into(), t as f64);
    Color32::from_rgb(r, g, b)
}

/// Node → triangle adjacency of a triangle mesh (compressed rows).
pub struct Adjacency {
    start: Vec<u32>,
    list: Vec<u32>,
}

pub fn adjacency(n: usize, tris: &[[u32; 3]]) -> Adjacency {
    let mut start = vec![0u32; n + 1];
    for t in tris {
        for &k in t {
            if (k as usize) < n {
                start[k as usize + 1] += 1;
            }
        }
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut list = vec![0u32; start[n] as usize];
    for (i, t) in tris.iter().enumerate() {
        for &k in t {
            if (k as usize) < n {
                list[fill[k as usize] as usize] = i as u32;
                fill[k as usize] += 1;
            }
        }
    }
    Adjacency { start, list }
}

/// Smoothed corner normals and bounding radius of a rigid surface (local frame).
pub struct SurfInfo {
    normals: Vec<[[f64; 3]; 3]>,
    radius: f64,
}

/// Per-corner normals of a triangle mesh, smoothed across edges whose dihedral angle is
/// below ~40° (sharp feature edges stay crisp).
pub fn corner_normals(pos: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<[[f64; 3]; 3]> {
    corner_normals_with(pos, tris, &adjacency(pos.len(), tris))
}

pub fn corner_normals_with(pos: &[[f64; 3]], tris: &[[u32; 3]], adj: &Adjacency) -> Vec<[[f64; 3]; 3]> {
    let face = |t: &[u32; 3]| {
        if (t[0] as usize) < pos.len() && (t[1] as usize) < pos.len() && (t[2] as usize) < pos.len() {
            cross(sub(pos[t[1] as usize], pos[t[0] as usize]), sub(pos[t[2] as usize], pos[t[0] as usize]))
        } else {
            [0.0; 3]
        }
    };
    let corners = |(i, t): (usize, &[u32; 3]), fnorm: &[[f64; 3]], unit: &[[f64; 3]]| {
        let ni = unit[i];
        let fallback = if dot(ni, ni) > 0.0 { ni } else { [0.0, 0.0, 1.0] };
        t.map(|k| {
            let mut acc = [0.0; 3];
            if let (Some(a), Some(b)) = (adj.start.get(k as usize), adj.start.get(k as usize + 1)) {
                for &j in &adj.list[*a as usize..*b as usize] {
                    if dot(ni, unit[j as usize]) > 0.76 {
                        acc = add(acc, fnorm[j as usize]);
                    }
                }
            }
            if dot(acc, acc) > 0.0 { norm(acc) } else { fallback }
        })
    };
    if tris.len() > 20_000 {
        let fnorm: Vec<[f64; 3]> = tris.par_iter().map(face).collect();
        let unit: Vec<[f64; 3]> = fnorm.par_iter().map(|n| norm(*n)).collect();
        tris.par_iter().enumerate().map(|x| corners(x, &fnorm, &unit)).collect()
    } else {
        let fnorm: Vec<[f64; 3]> = tris.iter().map(face).collect();
        let unit: Vec<[f64; 3]> = fnorm.iter().map(|n| norm(*n)).collect();
        tris.iter().enumerate().map(|x| corners(x, &fnorm, &unit)).collect()
    }
}

/// A world-space triangle. `n` holds the vertex normals (also for flat triangles: the face normal three times); the
/// projection shades `col` with them. Where the color comes from a colormapped field, `val` is the field value
/// normalized to the color range (NaN: not colormapped) and `col` the color it maps to.
#[derive(Clone, Debug)]
pub struct WorldTri {
    pub v: [[f64; 3]; 3],
    pub n: [[f64; 3]; 3],
    pub col: [Color32; 3],
    pub val: [f32; 3],
    /// metallic and roughness of the surface (None: the plain diffuse look)
    pub mat: Option<(f32, f32)>,
    /// component (pick id)
    pub comp: u32,
    /// shade `col` with `n` (otherwise `col` is final)
    pub shade: bool,
    /// project the corners as they are, without clipping against the near plane (colored surfaces)
    pub raw: bool,
    /// drawn alpha-blended after the opaque surfaces when the colors carry alpha
    pub blend: bool,
    /// material appearance of the part (index into `RenderScene::looks`, `u32::MAX`: none); the path tracer's material, the
    /// raster keeps using `mat` and `col`
    pub look: u32,
    /// texture coordinates of the corners (index into `RenderScene::tex_corners`, `u32::MAX`: none; only for textured looks)
    pub tex: u32,
    /// never cast direct or indirect shadows (e.g., result cut/slice planes)
    pub no_shadow: bool,
}

/// An analytic sphere (ray-traced per pixel instead of tessellated): center, radius, orientation (octant bands show the
/// rotation) and the two alternating octant colors.
#[derive(Clone, Debug)]
pub struct WorldSphere {
    pub center: [f64; 3],
    pub radius: f64,
    pub q: [f64; 4],
    pub colors: [Color32; 2],
    pub comp: u32,
    /// material appearance (index into `RenderScene::looks`, `u32::MAX`: none)
    pub look: u32,
}

/// A line segment with round ends (a dot when both ends coincide); `half` is the half width in points, `id` the pick id
/// (`u32::MAX`: unpickable).
#[derive(Clone, Debug)]
pub struct WorldSeg {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub half: f32,
    pub rgba: [u8; 4],
    pub id: u32,
}

/// A marker drawn over the image at a world point (no depth test): a dot of `size` points.
#[derive(Clone, Debug)]
pub struct OverlayDot {
    pub p: [f64; 3],
    pub size: f32,
    pub color: Color32,
}

/// The scene of one frame in world space.
pub struct RenderScene {
    /// the camera the scene was extracted for (view-dependent tessellation, the light)
    pub camera: Cam,
    /// view-dependent decisions were made for `camera`
    pub lod: bool,
    /// direction towards the light (the one light of the scene)
    pub light: [f64; 3],
    pub tris: Vec<WorldTri>,
    pub spheres: Vec<WorldSphere>,
    pub segs: Vec<WorldSeg>,
    /// markers drawn over the image (joints)
    pub overlay: Vec<OverlayDot>,
    /// part labels: anchor, text, color (laid out by the egui layer, never part of the geometry)
    pub labels: Vec<([f64; 3], String, Color32)>,
    /// world anchor of each component (for value tags), first one wins
    pub anchors: Vec<(u32, [f64; 3])>,
    /// colormap of `WorldTri::val` (None: the default blue-red map)
    pub cmap: Option<wbm::render::Colormap>,
    /// legend of the field coloring: label, lower and upper end of the color range
    pub legend: Option<(&'static str, f32, f32)>,
    /// volumes and liquid surfaces for the path tracer (the raster ignores them); never set by [`RenderScene::extract`]
    pub media: Option<std::sync::Arc<super::volume::SceneMedia>>,
    /// material appearances of the parts (`WorldTri::look`, `WorldSphere::look`), for the path tracer
    pub looks: Vec<std::sync::Arc<omp_core::materials::MaterialAppearance>>,
    /// object-frame corners and UVs of the triangles of textured looks (`WorldTri::tex`)
    pub tex_corners: Vec<super::pt_scene::TexCorners>,
    /// folder that relative texture paths of the looks are read from (the model's folder; set by the caller, None: only absolute
    /// paths are found)
    pub base_dir: Option<std::path::PathBuf>,
    // state of the builder: what the primitives added next get
    comp: u32,
    blend: bool,
    no_shadow: bool,
    mat: Option<(f32, f32)>,
    look: u32,
    /// the look of the primitives added next has textures: their corners in `frame` are recorded
    look_textured: bool,
    /// object frame of the primitives added next (position, rotation w x y z): world = x + q l
    frame: Option<([f64; 3], [f64; 4])>,
}

/// Runs `f(scene, i)` for i in 0..n, in parallel chunks of at least `grain` items each drawing into its own scene; the
/// parts are appended in order (the result is the same as a serial run).
fn par_build<F>(sc: &mut RenderScene, n: usize, grain: usize, f: F)
where
    F: Fn(&mut RenderScene, usize) + Sync,
{
    if n <= grain {
        for i in 0..n {
            f(sc, i);
        }
        return;
    }
    let chunk = (n / (rayon::current_num_threads() * 4)).max(grain);
    let base = &*sc;
    let parts: Vec<RenderScene> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut s = base.sub();
            for i in c * chunk..((c + 1) * chunk).min(n) {
                f(&mut s, i);
            }
            s
        })
        .collect();
    for p in parts {
        sc.append(p);
    }
}

impl RenderScene {
    /// An empty scene for `cam`.
    pub fn new(cam: &Cam, lod: bool, cmap: Option<wbm::render::Colormap>) -> Self {
        RenderScene {
            camera: *cam,
            lod,
            light: cam.light(),
            tris: vec![],
            spheres: vec![],
            segs: vec![],
            overlay: vec![],
            labels: vec![],
            anchors: vec![],
            cmap,
            legend: None,
            media: None,
            looks: vec![],
            tex_corners: vec![],
            base_dir: None,
            comp: u32::MAX,
            blend: false,
            no_shadow: false,
            mat: None,
            look: u32::MAX,
            look_textured: false,
            frame: None,
        }
    }
    /// An empty scene with the same camera, light and builder state.
    /// (The looks are copied, so that the current look index stays valid in the part; `append` maps them back.)
    fn sub(&self) -> RenderScene {
        RenderScene {
            comp: self.comp,
            blend: self.blend,
            no_shadow: self.no_shadow,
            mat: self.mat,
            look: self.look,
            look_textured: self.look_textured,
            frame: self.frame,
            looks: self.looks.clone(),
            ..RenderScene::new(&self.camera, self.lod, self.cmap)
        }
    }
    fn append(&mut self, o: RenderScene) {
        // the looks of the part as indices into this scene's looks (added where new)
        let remap: Vec<u32> = o
            .looks
            .iter()
            .map(|a| match self.looks.iter().position(|l| std::sync::Arc::ptr_eq(l, a) || **l == **a) {
                Some(i) => i as u32,
                None => {
                    self.looks.push(a.clone());
                    (self.looks.len() - 1) as u32
                }
            })
            .collect();
        let look_of = |k: u32| if k == u32::MAX { k } else { remap.get(k as usize).copied().unwrap_or(u32::MAX) };
        let base = self.tex_corners.len() as u32;
        self.tris.extend(o.tris.into_iter().map(|t| WorldTri {
            tex: if t.tex == u32::MAX { t.tex } else { t.tex + base },
            look: look_of(t.look),
            ..t
        }));
        self.tex_corners.extend(o.tex_corners);
        self.spheres.extend(o.spheres.into_iter().map(|s| WorldSphere { look: look_of(s.look), ..s }));
        self.segs.extend(o.segs);
        self.overlay.extend(o.overlay);
        self.labels.extend(o.labels);
        self.anchors.extend(o.anchors);
    }
    /// Whether the world point `p` is in front of the camera (always, when the scene is not extracted for a view).
    fn front(&self, p: [f64; 3]) -> bool {
        !self.lod || self.camera.p(p).is_some()
    }
    fn push(&mut self, v: [[f64; 3]; 3], n: [[f64; 3]; 3], col: [Color32; 3], val: [f32; 3], shade: bool, raw: bool) {
        let obj = match self.frame {
            Some((x, q)) if self.look_textured => {
                let qi = [q[0], -q[1], -q[2], -q[3]];
                Some(v.map(|p| qrot(qi, sub(p, x)).map(|c| c as f32)))
            }
            _ => None,
        };
        self.push_obj(v, n, col, val, shade, raw, obj);
    }
    /// As `push`, with the corners in the object frame given (`None`: no texture coordinates).
    fn push_obj(
        &mut self,
        v: [[f64; 3]; 3],
        n: [[f64; 3]; 3],
        col: [Color32; 3],
        val: [f32; 3],
        shade: bool,
        raw: bool,
        obj: Option<[[f32; 3]; 3]>,
    ) {
        let tex = match obj {
            Some(obj) if self.look_textured => {
                self.tex_corners.push(super::pt_scene::TexCorners { obj, uv: None });
                (self.tex_corners.len() - 1) as u32
            }
            _ => u32::MAX,
        };
        self.tris.push(WorldTri {
            v,
            n,
            col,
            val,
            mat: self.mat,
            comp: self.comp,
            shade,
            raw,
            blend: self.blend,
            look: self.look,
            tex,
            no_shadow: self.no_shadow,
        });
    }
    fn clear_look(&mut self) {
        self.set_look(None, None);
    }
    /// smooth-shaded triangle of a colormapped field (`vals`: the normalized field values `cols` came from) with its corners in
    /// the object frame (textured looks of deforming meshes; `None`: none)
    fn tri_smooth_val_obj(
        &mut self,
        v: [[f64; 3]; 3],
        n: [[f64; 3]; 3],
        cols: [Color32; 3],
        vals: [f32; 3],
        obj: Option<[[f32; 3]; 3]>,
    ) {
        self.push_obj(v, n, cols, vals, true, false, obj);
    }
    /// Sets the look of the primitives added next (`None`: none), and their object frame (`None`: world space, or corners given
    /// per triangle).
    fn set_look(&mut self, a: Option<&omp_core::materials::MaterialAppearance>, frame: Option<([f64; 3], [f64; 4])>) {
        match a {
            Some(a) => {
                let i = match self.looks.iter().position(|l| **l == *a) {
                    Some(i) => i,
                    None => {
                        self.looks.push(std::sync::Arc::new(a.clone()));
                        self.looks.len() - 1
                    }
                };
                self.look = i as u32;
                self.look_textured = !a.maps.is_empty();
            }
            None => {
                self.look = u32::MAX;
                self.look_textured = false;
            }
        }
        self.frame = frame;
    }
    fn tri(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], col: Color32, shaded: bool) {
        let n = if shaded { cross(sub(b, a), sub(c, a)) } else { [0.0; 3] };
        self.push([a, b, c], [n; 3], [col; 3], [f32::NAN; 3], shaded, false);
    }
    /// Adds an analytic sphere with orientation `q`. False if it reaches the near plane (the caller then draws it as
    /// triangles, which are clipped). Only for a scene extracted for a view.
    fn sphere(&mut self, center: [f64; 3], radius: f64, q: [f64; 4], colors: [Color32; 2]) -> bool {
        if self.lod {
            let cam = &self.camera;
            let z = dot(sub(center, cam.eye), cam.f);
            if z + radius < NEAR {
                return true;
            }
            if z - radius < NEAR {
                return false;
            }
        }
        self.spheres.push(WorldSphere { center, radius, q, colors, comp: self.comp, look: self.look });
        true
    }
    /// smooth-shaded triangle: per-vertex normals and colors
    fn tri_smooth(&mut self, v: [[f64; 3]; 3], n: [[f64; 3]; 3], cols: [Color32; 3]) {
        self.push(v, n, cols, [f32::NAN; 3], true, false);
    }
    /// triangle with final colors, projected without near-plane clipping
    fn tri_raw(&mut self, v: [[f64; 3]; 3], cols: [Color32; 3]) {
        self.push(v, [[0.0; 3]; 3], cols, [f32::NAN; 3], false, true);
    }
    fn quad_smooth(&mut self, v: [[f64; 3]; 4], n: [[f64; 3]; 4], col: Color32) {
        self.tri_smooth([v[0], v[1], v[2]], [n[0], n[1], n[2]], [col; 3]);
        self.tri_smooth([v[0], v[2], v[3]], [n[0], n[2], n[3]], [col; 3]);
    }
    fn quad(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], col: Color32) {
        self.tri(a, b, c, col, true);
        self.tri(a, c, d, col, true);
    }
    /// Depth-tested polyline (one point, or two equal ones: a dot of the stroke's width).
    fn line(&mut self, pts: &[[f64; 3]], stroke: Stroke) {
        self.line_id(pts, stroke, u32::MAX);
    }
    fn line_id(&mut self, pts: &[[f64; 3]], stroke: Stroke, id: u32) {
        let rgba = stroke.color.to_srgba_unmultiplied();
        let half = stroke.width * 0.5;
        if pts.len() == 1 {
            self.seg(pts[0], pts[0], half, rgba, id);
        }
        for w in pts.windows(2) {
            self.seg(w[0], w[1], half, rgba, id);
        }
    }
    fn seg(&mut self, a: [f64; 3], b: [f64; 3], half: f32, rgba: [u8; 4], id: u32) {
        self.segs.push(WorldSeg { a, b, half, rgba, id });
    }
    /// Appends world-space contact force arrows from `Snapshot::contacts` (`[px, py, pz, fx, fy, fz]`)
    /// scaled so the largest contact force has length `max_len` [m]. Drawn as emerald world segments
    /// (visible in both rasterizers and the path tracer via capsules).
    pub fn append_contacts(&mut self, contacts: &[[f32; 6]], max_len: f64) {
        if contacts.is_empty() || !(max_len > 0.0) || !max_len.is_finite() {
            return;
        }
        let mut fmax = 0.0f64;
        for c in contacts {
            if !c.iter().all(|v| v.is_finite()) {
                continue;
            }
            let m = ((c[3] as f64).powi(2) + (c[4] as f64).powi(2) + (c[5] as f64).powi(2)).sqrt();
            fmax = fmax.max(m);
        }
        if !(fmax > 1e-30) {
            return;
        }
        let col = Color32::from_rgb(90, 220, 120);
        let scale_f = max_len / fmax;
        for c in contacts {
            if !c.iter().all(|v| v.is_finite()) {
                continue;
            }
            let p = [c[0] as f64, c[1] as f64, c[2] as f64];
            let fv = [c[3] as f64, c[4] as f64, c[5] as f64];
            let fm = dot(fv, fv).sqrt();
            if fm <= 1e-9 * fmax {
                continue;
            }
            let l = fm * scale_f;
            let dir = scale(fv, 1.0 / fm);
            let tip = add(p, scale(dir, l));
            self.line(&[p, p], Stroke::new(5.0, col));
            self.line(&[p, tip], Stroke::new(2.2, col));
            let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
            let ortho = norm(cross(dir, up));
            let hl = l * 0.25;
            let base = sub(tip, scale(dir, hl));
            self.line(&[tip, add(base, scale(ortho, hl * 0.45))], Stroke::new(1.8, col));
            self.line(&[tip, sub(base, scale(ortho, hl * 0.45))], Stroke::new(1.8, col));
        }
    }
}

/// A smooth-shaded tube of radius `r` between `a` and `b` with per-endpoint colors and optional
/// normalized field values (`val_a`, `val_b`; `NaN` when not colormapped). Outward radial normals
/// match the counter-clockwise triangle winding.
fn tube_val(
    sc: &mut RenderScene,
    a: [f64; 3],
    b: [f64; 3],
    r: f64,
    col_a: Color32,
    col_b: Color32,
    val_a: f32,
    val_b: f32,
    ns: usize,
) {
    if !(r > 0.0) || !r.is_finite() || !a.iter().chain(&b).all(|v| v.is_finite()) || ns < 3 {
        return;
    }
    let d = sub(b, a);
    let l = dot(d, d).sqrt();
    if !(l > 1e-12) {
        return;
    }
    let e = [d[0] / l, d[1] / l, d[2] / l];
    let h = if e[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u = norm(cross(e, h));
    let v = cross(e, u);
    let ring = |i: usize| {
        let th = std::f64::consts::TAU * i as f64 / ns as f64;
        add(scale(u, th.cos()), scale(v, th.sin()))
    };
    let at = |c: [f64; 3], n: [f64; 3]| add(c, scale(n, r));
    for i in 0..ns {
        let (n0, n1) = (ring(i), ring(i + 1));
        let (a0, a1, b1, b0) = (at(a, n0), at(a, n1), at(b, n1), at(b, n0));
        sc.tri_smooth_val_obj([a0, a1, b1], [n0, n1, n1], [col_a, col_a, col_b], [val_a, val_a, val_b], None);
        sc.tri_smooth_val_obj([a0, b1, b0], [n0, n1, n0], [col_a, col_b, col_b], [val_a, val_b, val_b], None);
    }
}

/// A smooth-shaded tube of radius `r` between `a` and `b` (open ends: neighbouring segments overlap).
fn tube(sc: &mut RenderScene, a: [f64; 3], b: [f64; 3], r: f64, col: Color32, ns: usize) {
    tube_val(sc, a, b, r, col, col, f32::NAN, f32::NAN, ns);
}

pub fn anchor_world(a: &Anchor, snap: &Snapshot) -> [f64; 3] {
    if a.body < 0 {
        return a.local;
    }
    match snap.bodies.get(a.body as usize) {
        Some(b) => add([b[0], b[1], b[2]], qrot([b[3], b[4], b[5], b[6]], a.local)),
        None => a.local,
    }
}

/// Node position of a mesh visual (local index k).
pub fn mesh_node(snap: &Snapshot, src: NodeSrc, nodes: &[i32], k: u32) -> [f64; 3] {
    let id = nodes.get(k as usize).copied().unwrap_or(0).max(0) as usize;
    match src {
        NodeSrc::Global => snap.nodes.get(id).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).unwrap_or([0.0; 3]),
        NodeSrc::Mp(m) => {
            snap.mp.get(m).and_then(|v| v.get(id)).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).unwrap_or([0.0; 3])
        }
    }
}

/// Bounding box of everything drawable.
pub fn bbox(visuals: &[Visual], snap: &Snapshot) -> ([f64; 3], [f64; 3]) {
    bbox_iter(visuals.iter(), snap)
}

pub fn bbox_iter_opt<'v>(visuals: impl Iterator<Item = &'v Visual>, snap: &Snapshot) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut addp = |p: [f64; 3], r: f64| {
        if !p.iter().all(|v| v.is_finite()) {
            return;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] - r);
            hi[k] = hi[k].max(p[k] + r);
        }
    };
    for v in visuals {
        match v {
            Visual::Body { id, dims, shape, surf, .. } => {
                if let Some(b) = snap.bodies.get(*id as usize) {
                    let pos = [b[0], b[1], b[2]];
                    if let Some(s) = surf
                        && !s.verts.is_empty()
                    {
                        let q = [b[3], b[4], b[5], b[6]];
                        for p in &s.verts {
                            addp(add(pos, qrot(q, [p[0] as f64, p[1] as f64, p[2] as f64])), 0.0);
                        }
                    } else {
                        let r = if *shape == 0 || *shape == 3 {
                            dims[0].max(dims[1]).max(dims[2]) * 0.6
                        } else {
                            dims[0].max(dims[1]) * 0.6
                        };
                        addp(pos, r);
                    }
                }
            }
            Visual::GearMesh { body, surf, .. } => {
                if let Some(b) = usize::try_from(*body).ok().and_then(|idx| snap.bodies.get(idx))
                    && !surf.verts.is_empty()
                {
                    let pos = [b[0], b[1], b[2]];
                    let q = [b[3], b[4], b[5], b[6]];
                    for p in &surf.verts {
                        addp(add(pos, qrot(q, [p[0] as f64, p[1] as f64, p[2] as f64])), 0.0);
                    }
                }
            }
            Visual::Mesh { src, nodes, tris, line_radius, .. } => {
                let r = if tris.is_empty() && line_radius.is_finite() && *line_radius > 0.0 {
                    *line_radius as f64
                } else {
                    0.0
                };
                for &raw_id in nodes.iter() {
                    let id = raw_id.max(0) as usize;
                    let pt = match src {
                        NodeSrc::Global => snap.nodes.get(id).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
                        NodeSrc::Mp(m) => {
                            snap.mp.get(*m).and_then(|v| v.get(id)).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
                        }
                    };
                    if let Some(p) = pt {
                        addp(p, r);
                    }
                }
            }
            Visual::Link { a, b, .. } => {
                addp(anchor_world(a, snap), 0.0);
                addp(anchor_world(b, snap), 0.0);
            }
            Visual::Joint { at, .. } | Visual::Marker { at, .. } => addp(anchor_world(at, snap), 0.0),
            Visual::Glyph { at, first, glyph, .. } => {
                addp(anchor_world(at, snap), 0.0);
                addp(anchor_world(first, snap), glyph.r[0].max(glyph.r[1]));
            }
            Visual::Particles { cloud, radius, .. } => {
                let r = if radius.is_finite() { radius.abs() } else { 0.0 };
                for q in snap.particles.get(*cloud).map(|v| v.as_slice()).unwrap_or(&[]) {
                    addp([q[0] as f64, q[1] as f64, q[2] as f64], r);
                }
            }
            Visual::Valvetrain { viz, .. } => {
                addp(viz.lo, 0.0);
                addp(viz.hi, 0.0);
            }
            _ => {}
        }
    }
    lo[0].is_finite().then_some((lo, hi))
}

pub fn bbox_iter<'v>(visuals: impl Iterator<Item = &'v Visual>, snap: &Snapshot) -> ([f64; 3], [f64; 3]) {
    bbox_iter_opt(visuals, snap).unwrap_or(([-1.0; 3], [1.0; 3]))
}

/// Options of the extraction: what to draw and how it is colored (the geometry part of the viewer's draw options; no
/// widget state).
pub struct SceneOpts<'a> {
    /// undeformed state for displacement coloring
    pub reference: &'a Snapshot,
    /// quantity that colors the FE meshes
    pub field: Field,
    /// part names as labels
    pub show_names: bool,
    /// draw floors and vehicle terrains
    pub show_ground: bool,
    /// draw an axis arrow at each joint
    pub show_axes: bool,
    /// draw joints, motors, gears and belts as parts
    pub show_glyphs: bool,
    /// dark theme (colors of the ground, grid and edges)
    pub dark: bool,
    /// color map of field coloring (None: the default blue-red map)
    pub cmap: Option<wbm::render::Colormap>,
    /// center of the ground grid
    pub target: [f64; 3],
    /// per-component visual material appearances (by `Component::id`)
    pub appearances: Option<&'a HashMap<u32, omp_core::materials::MaterialAppearance>>,
    /// display settings for 3D magnetic domains
    pub mag3d: Mag3dOpts,
    /// temperature range for coloring
    pub t_range: (f32, f32),
    /// highlighted components
    pub highlight: &'a [u32],
    /// components drawn in a fixed color
    pub comp_colors: &'a [(u32, Color32)],
    /// mesh coloring by caller-supplied values (replaces the `field` coloring of meshes)
    pub values: Option<&'a NodeValues>,
    /// extra extent of the scene (e.g. CFD domain boxes) for the ground grid
    pub bounds: Option<([f64; 3], [f64; 3])>,
    /// colored surfaces: vertices, triangles, per-vertex colors (fully transparent: not drawn) and whether to shade them
    pub surfaces: &'a [SurfaceSet],
    /// smooth-shaded surfaces: vertices, triangles, per-vertex colors and normals
    pub meshes: &'a [MeshSet],
    /// free-surface translucent liquids (VOF LBM and SPH), rendered with physical optical shading
    pub liquids: &'a [LiquidSurfaceSet],
    /// 3D line segments (outlines)
    pub lines3d: &'a [([f64; 3], [f64; 3], Color32)],
    /// 3D polylines with a width: points, color, width px
    pub polylines: &'a [(Vec<[f64; 3]>, Color32, f32)],
    /// depth-tested, blended dots: position, color, diameter px
    pub dots: &'a [([f64; 3], Color32, f32)],
    /// spheres of a physical size: center, radius [world units], color
    pub spheres: &'a [([f64; 3], f32, Color32)],
    /// shared cached batches of physical-size spheres (zero-clone SPH / particle batches)
    pub sphere_batches: &'a [Arc<Vec<([f64; 3], f32, Color32)>>],
    /// CAD / 1D geometry preview
    pub cad_preview: Option<&'a CadPreview<'a>>,
    /// rigid bodies colored by a field around them
    pub paint: Option<&'a BodyPaint>,
    /// 3D magnetic domain fields and active frame index
    pub mag_3d: Option<&'a omp_core::mag::viz::Mag3dViz>,
    pub mag_3d_frame: usize,
    /// harmonic phase angle [rad] for animating 3D harmonic MQS fields
    pub mag_3d_phase: Option<f32>,
}

/// Colored surface of [`SceneOpts::surfaces`].
pub type SurfaceSet = (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool);
/// Smooth-shaded surface of [`SceneOpts::meshes`].
pub type MeshSet = (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, Vec<[f64; 3]>);

/// Smooth free-surface liquid mesh with optical appearance and optional field-color tinting.
/// Buffers are reference-counted (`Arc`) so frozen frames share geometry across repaints without deep clones.
#[derive(Clone, Debug)]
pub struct LiquidSurfaceSet {
    pub verts: Arc<Vec<[f64; 3]>>,
    pub tris: Arc<Vec<[u32; 3]>>,
    pub normals: Arc<Vec<[f32; 3]>>,
    /// optional per-vertex crest / splash foam factor in [0, 1]
    pub foam: Arc<Vec<f32>>,
    /// optional per-vertex colormap tint when field-colored liquid mode is active
    pub field_colors: Arc<Vec<Color32>>,
    pub style: omp_core::cfd::viz::LiquidAppearance,
    /// user opacity multiplier (default 1.0)
    pub opacity: f32,
    /// crest / splash foam intensity in [0, 1] (default 0.7)
    pub foam_strength: f32,
    /// blend between pure optical liquid (0) and field colormap with Fresnel/specular sheen (1)
    pub field_blend: f32,
    /// revision identifier for O(1) frame-key change detection
    pub rev: u64,
}

impl Default for LiquidSurfaceSet {
    fn default() -> Self {
        Self {
            verts: Arc::new(Vec::new()),
            tris: Arc::new(Vec::new()),
            normals: Arc::new(Vec::new()),
            foam: Arc::new(Vec::new()),
            field_colors: Arc::new(Vec::new()),
            style: omp_core::cfd::viz::LiquidAppearance::Water,
            opacity: 1.0,
            foam_strength: 0.7,
            field_blend: 0.0,
            rev: 0,
        }
    }
}

/// Per-mesh optical parameters shared by all projected triangles of one [`LiquidSurfaceSet`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LiquidMat {
    /// deep bulk sRGB (0..1) and base alpha * opacity (0..1)
    pub deep_alpha: [f32; 4],
    /// foam highlight sRGB (0..1) and field_blend (0..1)
    pub foam_col: [f32; 4],
    /// [ior, roughness, metallic, foam_strength]
    pub optical: [f32; 4],
}

/// Projected translucent liquid triangle for per-pixel GPU liquid shading or CPU software shading.
#[derive(Clone, Copy, Debug)]
pub struct LiquidTri {
    pub p: [Pos2; 3],
    pub d: [f32; 3],
    pub cam_p: [[f32; 3]; 3],
    pub cam_n: [[f32; 3]; 3],
    /// per-vertex shallow / field-blended sRGB (0..255) and crest/splash foam (0..255)
    pub shallow_foam: [[u8; 4]; 3],
    /// per-vertex spatial shallow-to-deep cue in [0, 1] (0 = shallow puddle / crest, 1 = deep bulk)
    pub depth_cue: [f32; 3],
    /// index into [`ProjectedLiquids::mats`]
    pub mat_idx: u32,
}

/// Projected liquid triangles paired with their per-mesh optical parameter table.
#[derive(Clone, Debug, Default)]
pub struct ProjectedLiquids {
    pub tris: Vec<LiquidTri>,
    pub mats: Vec<LiquidMat>,
}

impl<'a> SceneOpts<'a> {
    /// Default options for the model state `reference` (the undeformed state): no field coloring, ground and glyphs on,
    /// light theme, nothing extra.
    pub fn new(reference: &'a Snapshot) -> Self {
        SceneOpts {
            reference,
            field: Field::None,
            show_names: false,
            show_ground: true,
            show_axes: false,
            show_glyphs: true,
            dark: false,
            cmap: None,
            target: [0.0; 3],
            appearances: None,
            mag3d: Mag3dOpts::default(),
            t_range: (0.0, 0.0),
            highlight: &[],
            comp_colors: &[],
            values: None,
            bounds: None,
            surfaces: &[],
            meshes: &[],
            liquids: &[],
            lines3d: &[],
            polylines: &[],
            dots: &[],
            spheres: &[],
            sphere_batches: &[],
            cad_preview: None,
            paint: None,
            mag_3d: None,
            mag_3d_frame: 0,
            mag_3d_phase: None,
        }
    }
}

/// Rigid-body surfaces colored by a field around them, point by point (e.g. the pressure of the fluid on the bodies
/// immersed in a CFD domain). Large faces are subdivided so the colors follow the field.
pub struct BodyPaint {
    /// bodies (snapshot index) to color
    pub bodies: HashSet<i32>,
    /// longest edge of the colored triangles [m] (the resolution of the field)
    pub step: f64,
    /// color at a world point of a surface with its unit normal (either side; None: the body's own color there)
    pub color: Box<dyn Fn([f64; 3], [f64; 3]) -> Option<Color32> + Send + Sync>,
    /// changes with everything the colors depend on (image cache)
    pub key: u64,
}

/// Triangles (world corners and normals) of a body visual for [`BodyPaint`]: the primitives tessellated, faces cut
/// into pieces no longer than `step` where that matters (flat box faces, cylinder sides).
fn body_tris(
    shape: u8,
    dims: [f64; 3],
    surf: Option<&TriSurf>,
    info: Option<&SurfInfo>,
    q: [f64; 4],
    w: &dyn Fn([f64; 3]) -> [f64; 3],
    px: f64,
    step: f64,
) -> Vec<([[f64; 3]; 3], [[f64; 3]; 3])> {
    let mut out = vec![];
    let cuts = |len: f64| ((len / step.max(1e-12)).ceil() as usize).clamp(1, 24);
    let mut quad = |v: [[f64; 3]; 4], n: [[f64; 3]; 4]| {
        out.push(([v[0], v[1], v[2]], [n[0], n[1], n[2]]));
        out.push(([v[0], v[2], v[3]], [n[0], n[2], n[3]]));
    };
    match shape {
        0 => {
            let h = dims.map(|d| 0.5 * d);
            // each face: axis a fixed at ±h, cut along the two others
            for a in 0..3 {
                let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                let (nb, nc) = (cuts(dims[b]), cuts(dims[c]));
                for sg in [-1.0, 1.0] {
                    let mut nl = [0.0; 3];
                    nl[a] = sg;
                    let n = qrot(q, nl);
                    let at = |i: usize, j: usize| {
                        let mut l = [0.0; 3];
                        l[a] = sg * h[a];
                        l[b] = -h[b] + dims[b] * i as f64 / nb as f64;
                        l[c] = -h[c] + dims[c] * j as f64 / nc as f64;
                        w(l)
                    };
                    for i in 0..nb {
                        for j in 0..nc {
                            quad([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], [n; 4]);
                        }
                    }
                }
            }
        }
        1 | 3 | 5 => {
            let s = if shape == 3 { dims } else { [dims[0].max(1e-9); 3] };
            let nu =
                facets(px, 4, 12, 40).max(cuts(std::f64::consts::TAU * s[0].max(s[1])).next_multiple_of(4)).min(64);
            let nv = nu / 2;
            let loc = |i: usize, j: usize| {
                let th = std::f64::consts::TAU * i as f64 / nu as f64;
                let ph = std::f64::consts::PI * j as f64 / nv as f64;
                [ph.sin() * th.cos(), ph.sin() * th.sin(), ph.cos()]
            };
            let pt = |i: usize, j: usize| {
                let u = loc(i, j);
                w([s[0] * u[0], s[1] * u[1], s[2] * u[2]])
            };
            let nrm = |i: usize, j: usize| {
                let u = loc(i, j);
                norm(qrot(q, [u[0] / s[0], u[1] / s[1], u[2] / s[2]]))
            };
            for i in 0..nu {
                for j in 0..nv {
                    quad(
                        [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)],
                        [nrm(i, j), nrm(i + 1, j), nrm(i + 1, j + 1), nrm(i, j + 1)],
                    );
                }
            }
        }
        2 => {
            let (rr, len, ax) = (dims[0], dims[1], dims[2] as usize);
            let map = |v: [f64; 3]| -> [f64; 3] {
                match ax {
                    0 => [v[2], v[0], v[1]],
                    1 => [v[1], v[2], v[0]],
                    _ => v,
                }
            };
            let ns = facets(px, 8, 16, 48).max(cuts(std::f64::consts::TAU * rr).next_multiple_of(8)).min(64);
            let (nh, nr) = (cuts(len), cuts(rr));
            let th = |i: usize| std::f64::consts::TAU * i as f64 / ns as f64;
            let pt = |i: usize, r: f64, z: f64| w(map([r * th(i).cos(), r * th(i).sin(), z]));
            let nrm = |i: usize| qrot(q, map([th(i).cos(), th(i).sin(), 0.0]));
            for i in 0..ns {
                for k in 0..nh {
                    let (z0, z1) =
                        (-0.5 * len + len * k as f64 / nh as f64, -0.5 * len + len * (k + 1) as f64 / nh as f64);
                    quad(
                        [pt(i, rr, z0), pt(i + 1, rr, z0), pt(i + 1, rr, z1), pt(i, rr, z1)],
                        [nrm(i), nrm(i + 1), nrm(i + 1), nrm(i)],
                    );
                }
                // end caps in rings
                for sg in [-1.0, 1.0] {
                    let n = qrot(q, map([0.0, 0.0, sg]));
                    let z = sg * 0.5 * len;
                    for k in 0..nr {
                        let (r0, r1) = (rr * k as f64 / nr as f64, rr * (k + 1) as f64 / nr as f64);
                        quad([pt(i, r0, z), pt(i, r1, z), pt(i + 1, r1, z), pt(i + 1, r0, z)], [n; 4]);
                    }
                }
            }
        }
        _ => {
            if let (Some(s), Some(info)) = (surf, info) {
                let pos: Vec<[f64; 3]> = s.verts.iter().map(|p| w([p[0] as f64, p[1] as f64, p[2] as f64])).collect();
                for (t, n) in s.tris.iter().zip(&info.normals) {
                    out.push((t.map(|k| pos[k as usize]), n.map(|n| norm(qrot(q, n)))));
                }
            }
        }
    }
    out
}

/// Draws triangles colored by a [`BodyPaint`] (`col` where it gives no color), cut into pieces no longer than its step.
fn paint_tris(sc: &mut RenderScene, tris: &[([[f64; 3]; 3], [[f64; 3]; 3])], paint: &BodyPaint, col: Color32) {
    par_build(sc, tris.len(), 512, |sc, ti| {
        let (v, n) = tris[ti];
        let edge = (0..3).map(|k| dot(sub(v[(k + 1) % 3], v[k]), sub(v[(k + 1) % 3], v[k])).sqrt()).fold(0.0, f64::max);
        let m = ((edge / paint.step.max(1e-12)).ceil() as usize).clamp(1, 16);
        // corners of the sub-triangles: (i, j) with i + j <= m, barycentric (1 - a - b, a, b)
        let idx = |i: usize, j: usize| i * (m + 1) - i * i.saturating_sub(1) / 2 + j;
        let mut pts: Vec<([f64; 3], [f64; 3], Color32)> = Vec::with_capacity((m + 1) * (m + 2) / 2);
        for i in 0..=m {
            for j in 0..=m - i {
                let (a, b) = (i as f64 / m as f64, j as f64 / m as f64);
                let c = 1.0 - a - b;
                let p = [0, 1, 2].map(|k| c * v[0][k] + a * v[1][k] + b * v[2][k]);
                let nn = norm([0, 1, 2].map(|k| c * n[0][k] + a * n[1][k] + b * n[2][k]));
                pts.push((p, nn, (paint.color)(p, nn).unwrap_or(col)));
            }
        }
        debug_assert_eq!(idx(m, 0), pts.len() - 1);
        let tri = |sc: &mut RenderScene, a: usize, b: usize, c: usize| {
            let (pa, pb, pc) = (pts[a], pts[b], pts[c]);
            sc.tri_smooth([pa.0, pb.0, pc.0], [pa.1, pb.1, pc.1], [pa.2, pb.2, pc.2]);
        };
        for i in 0..m {
            for j in 0..m - i {
                tri(sc, idx(i, j), idx(i + 1, j), idx(i, j + 1));
                if j + 1 < m - i {
                    tri(sc, idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
                }
            }
        }
    });
}

/// Bounding box of everything drawable: the visuals and the extra extents (`bounds`, CAD preview, magnetics domains).
pub fn bbox_with(
    visuals: &[Visual],
    snap: &Snapshot,
    bounds: Option<([f64; 3], [f64; 3])>,
    cad_preview: Option<&CadPreview>,
    mag_3d: Option<&omp_core::mag::viz::Mag3dViz>,
) -> Option<([f64; 3], [f64; 3])> {
    let mut b = bounds;
    if let Some(cad) = cad_preview {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in cad.mesh.verts.iter().chain(&cad.mesh.edge_pts).chain(&cad.mesh.vertices) {
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if lo[0].is_finite() {
            b = Some(match b {
                Some((a, c)) => (
                    [a[0].min(lo[0]), a[1].min(lo[1]), a[2].min(lo[2])],
                    [c[0].max(hi[0]), c[1].max(hi[1]), c[2].max(hi[2])],
                ),
                None => (lo, hi),
            });
        }
    }
    if let Some(m3d) = mag_3d {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for d in &m3d.domains {
            for p in &d.verts {
                for k in 0..3 {
                    let v = p[k] as f64;
                    if v.is_finite() {
                        lo[k] = lo[k].min(v);
                        hi[k] = hi[k].max(v);
                    }
                }
            }
        }
        if lo[0].is_finite() {
            b = Some(match b {
                Some((a, c)) => (
                    [a[0].min(lo[0]), a[1].min(lo[1]), a[2].min(lo[2])],
                    [c[0].max(hi[0]), c[1].max(hi[1]), c[2].max(hi[2])],
                ),
                None => (lo, hi),
            });
        }
    }
    let vis_b = bbox_iter_opt(visuals.iter(), snap);
    match (vis_b, b) {
        (Some((va, vb)), Some((ea, eb))) => Some((
            [va[0].min(ea[0]), va[1].min(ea[1]), va[2].min(ea[2])],
            [vb[0].max(eb[0]), vb[1].max(eb[1]), vb[2].max(eb[2])],
        )),
        (Some(v), None) => Some(v),
        (None, Some(e)) => Some(e),
        (None, None) => None,
    }
}

/// [`bbox_with`] with the extents of `o`.
pub fn bbox_opts_valid(visuals: &[Visual], snap: &Snapshot, o: &SceneOpts) -> Option<([f64; 3], [f64; 3])> {
    bbox_with(visuals, snap, o.bounds, o.cad_preview, o.mag_3d)
}

/// [`bbox_opts_valid`], or the unit box when nothing is drawn.
pub fn bbox_opts(visuals: &[Visual], snap: &Snapshot, o: &SceneOpts) -> ([f64; 3], [f64; 3]) {
    bbox_opts_valid(visuals, snap, o).unwrap_or(([-1.0; 3], [1.0; 3]))
}

/// Caller-supplied values for mesh coloring (e.g. harmonic amplitudes / phases); NaN or
/// missing entries keep the mesh color.
#[derive(Default, Clone)]
pub struct NodeValues {
    /// per global FE node
    pub global: Vec<f32>,
    /// per multiphysics part and node
    pub mp: Vec<Vec<f32>>,
    /// per stress part and element (averaged to the nodes); used instead of the node values
    /// on meshes with stress output when non-empty
    pub elem: Vec<Vec<f32>>,
    pub range: (f32, f32),
}

/// World position of an anchor at `snap`.
pub fn anchor_point(a: &Anchor, snap: &Snapshot) -> [f64; 3] {
    anchor_world(a, snap)
}

struct BodySizesEntry {
    key: u64,
    surfs: Vec<Weak<TriSurf>>,
    sizes: Arc<HashMap<i32, f64>>,
    fallback: f64,
}

/// Caches of the extraction, keyed by the shared buffers of the visuals (kept between frames by the viewer).
#[derive(Default)]
pub struct SceneCache {
    /// smoothed corner normals (local frame) and bounding radius of rigid surface meshes
    surf: Mutex<HashMap<usize, (Weak<TriSurf>, Arc<SurfInfo>)>>,
    /// node -> triangle adjacency of FE meshes, by triangle list (and node count)
    adj: Mutex<HashMap<usize, (Weak<Vec<[u32; 3]>>, usize, Arc<Adjacency>)>>,
    /// frame-invariant characteristic body sizes (recomputed only when body visuals change)
    body_sizes: Mutex<Option<BodySizesEntry>>,
}

impl SceneCache {
    /// Frame-invariant characteristic size [m] of each rigid body visual and fallback size, cached across frames.
    fn body_sizes(&self, visuals: &[Visual], reference: &Snapshot) -> (Arc<HashMap<i32, f64>>, f64) {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut h = DefaultHasher::new();
        visuals.len().hash(&mut h);
        let mut surfs: Vec<Weak<TriSurf>> = Vec::new();
        let mut has_body = false;
        for v in visuals {
            match v {
                Visual::Body { id, shape, dims, surf, .. } => {
                    if *id < 0 {
                        continue;
                    }
                    has_body = true;
                    0u8.hash(&mut h);
                    id.hash(&mut h);
                    shape.hash(&mut h);
                    for d in dims {
                        d.to_bits().hash(&mut h);
                    }
                    match surf {
                        Some(s) => {
                            (Arc::as_ptr(s) as usize).hash(&mut h);
                            s.verts.len().hash(&mut h);
                            surfs.push(Arc::downgrade(s));
                        }
                        None => 0usize.hash(&mut h),
                    }
                }
                Visual::GearMesh { body, surf, .. } => {
                    if *body < 0 {
                        continue;
                    }
                    has_body = true;
                    1u8.hash(&mut h);
                    body.hash(&mut h);
                    (Arc::as_ptr(surf) as usize).hash(&mut h);
                    surf.verts.len().hash(&mut h);
                    surfs.push(Arc::downgrade(surf));
                }
                _ => {}
            }
        }
        if !has_body {
            let (sizes, fallback) = compute_body_sizes(visuals, reference);
            return (Arc::new(sizes), fallback);
        }
        let key = h.finish();
        if let Some(entry) = self.body_sizes.lock().unwrap().as_ref()
            && entry.key == key
            && entry.surfs.len() == surfs.len()
            && entry.surfs.iter().zip(&surfs).all(|(a, b)| a.strong_count() > 0 && a.ptr_eq(b))
        {
            return (entry.sizes.clone(), entry.fallback);
        }
        let (sizes, fallback) = compute_body_sizes(visuals, reference);
        let sizes = Arc::new(sizes);
        if !sizes.is_empty() {
            *self.body_sizes.lock().unwrap() = Some(BodySizesEntry { key, surfs, sizes: sizes.clone(), fallback });
        }
        (sizes, fallback)
    }

    /// Normals and radius of a rigid surface, computed once (local frame).
    fn surf_info(&self, s: &Arc<TriSurf>) -> Arc<SurfInfo> {
        let key = Arc::as_ptr(s) as usize;
        // the cache holds a weak reference: the address cannot be reused while the entry exists
        if let Some((_, info)) = self.surf.lock().unwrap().get(&key).filter(|(w, _)| w.strong_count() > 0) {
            return info.clone();
        }
        let p: Vec<[f64; 3]> = s.verts.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect();
        let radius = p.iter().map(|v| dot(*v, *v)).fold(0.0, f64::max).sqrt();
        let info = Arc::new(SurfInfo { normals: corner_normals(&p, &s.tris), radius });
        let mut m = self.surf.lock().unwrap();
        if m.len() > 256 {
            m.retain(|_, (w, _)| w.strong_count() > 0);
        }
        m.insert(key, (Arc::downgrade(s), info.clone()));
        info
    }

    /// Node -> triangle adjacency of a mesh, computed once per triangle list.
    fn adjacency(&self, tris: &Arc<Vec<[u32; 3]>>, n: usize) -> Arc<Adjacency> {
        let key = Arc::as_ptr(tris) as usize;
        if let Some((_, _, a)) =
            self.adj.lock().unwrap().get(&key).filter(|(w, nn, _)| *nn == n && w.strong_count() > 0)
        {
            return a.clone();
        }
        let a = Arc::new(adjacency(n, tris));
        let mut m = self.adj.lock().unwrap();
        if m.len() > 256 {
            m.retain(|_, (w, _, _)| w.strong_count() > 0);
        }
        m.insert(key, (Arc::downgrade(tris), n, a.clone()));
        a
    }
}

const HL_COL: Color32 = Color32::from_rgb(255, 210, 60);

/// Scales RGB channels in sRGB space by `k` while keeping alpha unchanged.
/// Unlike `Color32::gamma_multiply`, this preserves opacity on opaque surfaces.
fn shade_rgb(c: Color32, k: f32) -> Color32 {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    let s = |u: u8| ((u as f32 * k).round().clamp(0.0, 255.0)) as u8;
    Color32::from_rgba_unmultiplied(s(r), s(g), s(b), a)
}

/// Geometric mean of the positive extents of a 3D box (handles thin/2D/1D shapes gracefully).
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

/// Computes a frame-invariant characteristic size [m] for each rigid body visual (and a
/// frame-invariant fallback size from the median body size or the reference-pose extent).
fn compute_body_sizes(visuals: &[Visual], reference: &Snapshot) -> (HashMap<i32, f64>, f64) {
    let mut sizes: HashMap<i32, f64> = HashMap::new();
    for v in visuals {
        let (id, s) = match v {
            Visual::Body { id, shape, dims, surf, .. } => {
                if *id < 0 {
                    continue;
                }
                let s = match *shape {
                    0 => box_char_size(dims[0], dims[1], dims[2]),
                    1 => 2.0 * dims[0].abs(),
                    2 => {
                        let d = 2.0 * dims[0].abs();
                        let l = dims[1].abs();
                        if d > 1e-9 && l > 1e-9 { (d * d * l).cbrt() } else { d.max(l) }
                    }
                    3 => 2.0 * box_char_size(dims[0], dims[1], dims[2]),
                    4 => {
                        if let Some(surf) = surf
                            && !surf.verts.is_empty()
                        {
                            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                            for p in &surf.verts {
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
                (*id, s)
            }
            Visual::GearMesh { body, surf, .. } => {
                if *body < 0 || surf.verts.is_empty() {
                    continue;
                }
                let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for p in &surf.verts {
                    for k in 0..3 {
                        let val = p[k] as f64;
                        lo[k] = lo[k].min(val);
                        hi[k] = hi[k].max(val);
                    }
                }
                (*body, box_char_size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
            }
            _ => continue,
        };
        if s > 1e-9 && s.is_finite() {
            sizes.entry(id).and_modify(|cur| *cur = cur.max(s)).or_insert(s);
        }
    }
    let fallback = if !sizes.is_empty() {
        let mut vals: Vec<f64> = sizes.values().copied().collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    } else {
        let (lo, hi) = bbox_iter(visuals.iter(), reference);
        let ref_ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
        ref_ext * 0.20
    };
    (sizes, fallback.max(1e-4))
}

/// Shared inputs of the scene build (read by the parallel workers).
struct Ctx<'a> {
    cache: &'a SceneCache,
    cam: &'a Cam,
    visuals: &'a [Visual],
    snap: &'a Snapshot,
    reference: &'a Snapshot,
    o: &'a SceneOpts<'a>,
    dark: bool,
    tc: Color32,
    /// frame-invariant characteristic size [m] of each rigid body (for joint glyph & axis scaling)
    body_sizes: Arc<HashMap<i32, f64>>,
    /// frame-invariant fallback body size [m] when a joint is not attached to any sized body
    fallback_body_size: f64,
    dmax: f32,
    smax: f32,
    /// largest |E| of the electrostatics parts
    emax: f32,
    /// largest equivalent plastic strain of the J2 solids
    pmax: f32,
    flo: f32,
    fhi: f32,
    /// some multiphysics node has a temperature
    has_t: bool,
    highlight: HashSet<u32>,
    fixed: HashMap<u32, Color32>,
    /// visuals that may draw their name (bodies sharing a component and name are labelled once)
    label_ok: Vec<bool>,
    /// components that carry a dynamic deformable terrain visual (suppresses any legacy flat rigid
    /// patch stored alongside it in older `.ompr` files)
    dyn_terrain_comps: HashSet<u32>,
}

/// Number of facets around a shape whose silhouette is `px` points across (a multiple of `mult`).
fn facets(px: f64, mult: usize, lo: usize, hi: usize) -> usize {
    if !px.is_finite() {
        return hi;
    }
    ((px * 0.5).ceil().max(1.0) as usize).next_multiple_of(mult).clamp(lo, hi)
}

impl<'a> Ctx<'a> {
    fn cm(&self, t: f32) -> Color32 {
        apply_cmap(self.o.cmap, t)
    }
    fn hl(&self, c: u32) -> bool {
        self.highlight.contains(&c)
    }

    /// Characteristic size [m] of the body/bodies attached to a joint (frame-invariant).
    fn attached_body_size(&self, a: &Anchor, b: Option<&Anchor>) -> f64 {
        let lookup = |an: &Anchor| {
            (an.body >= 0).then(|| self.body_sizes.get(&an.body).copied()).flatten().filter(|s| *s > 1e-9)
        };
        let sa = lookup(a);
        let sb = b.and_then(lookup);
        match (sa, sb) {
            (Some(x), Some(y)) => x.min(y),
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => self.fallback_body_size,
        }
    }

    /// Joint dot with optional axis arrow and name.
    fn joint_dot(
        &self,
        sc: &mut RenderScene,
        at: &Anchor,
        first: Option<&Anchor>,
        axis: &[f64; 3],
        comp: u32,
        name: &str,
    ) {
        let (snap, reference, o) = (self.snap, self.reference, self.o);
        let tc = self.tc;
        let (comp, axis) = (&comp, axis);
        let p = anchor_world(at, snap);
        let hc = self.hl(*comp);
        if sc.front(p) {
            sc.anchors.push((*comp, p));
            let sz: f32 = if hc { 13.0 } else { 9.0 };
            sc.overlay.push(OverlayDot { p, size: sz, color: Color32::from_rgb(230, 230, 230) });
            sc.overlay.push(OverlayDot {
                p,
                size: sz - 4.0,
                color: if hc { HL_COL } else { Color32::from_rgb(220, 60, 60) },
            });
            if o.show_axes || hc {
                // axis arrow (body rotation applied for body anchors)
                let ax = if at.body >= 0 {
                    snap.bodies
                        .get(at.body as usize)
                        .zip(reference.bodies.get(at.body as usize))
                        .map(|(b, b0)| {
                            let q0 = [b0[3], -b0[4], -b0[5], -b0[6]];
                            qrot([b[3], b[4], b[5], b[6]], qrot(q0, *axis))
                        })
                        .unwrap_or(*axis)
                } else {
                    *axis
                };
                let len = (self.attached_body_size(at, first) * 0.35).max(1e-6);
                sc.line(
                    &[p, add(p, scale(norm(ax), len))],
                    Stroke::new(if hc { 3.0 } else { 2.0 }, if hc { HL_COL } else { Color32::from_rgb(240, 120, 120) }),
                );
            }
            if o.show_names || hc {
                sc.labels.push((p, name.to_string(), if hc { HL_COL } else { tc }));
            }
        }
    }

    /// Draws visual `i` into `sc`.
    fn visual(&self, sc: &mut RenderScene, i: usize) {
        let (cam, snap, reference, o) = (self.cam, self.snap, self.reference, self.o);
        let tc = self.tc;
        match &self.visuals[i] {
            Visual::Body { id, comp, shape, dims, offset, color, name, surf } => {
                let Some(b) = snap.bodies.get(*id as usize) else { return };
                sc.comp = *comp;
                let q = [b[3], b[4], b[5], b[6]];
                let x = [b[0], b[1], b[2]];
                let w = |l: [f64; 3]| add(x, qrot(q, add(l, *offset)));
                let app = if self.fixed.contains_key(comp) || self.hl(*comp) {
                    None
                } else {
                    o.appearances.and_then(|m| m.get(comp))
                };
                let mut col = if let Some(a) = app {
                    let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                    Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
                } else {
                    self.fixed.get(comp).copied().unwrap_or(Color32::from_rgb(color[0], color[1], color[2]))
                };
                if self.hl(*comp) {
                    col = HL_COL;
                }
                let prev_mat = sc.mat;
                let prev_blend = sc.blend;
                if let Some(a) = app {
                    sc.mat = Some((a.metallic, a.roughness));
                    if col.a() < 255 {
                        sc.blend = true;
                    }
                }
                sc.set_look(app, Some((x, q)));
                let center = w([0.0; 3]);
                if sc.front(center) {
                    sc.anchors.push((*comp, center));
                }
                if o.show_names && !name.is_empty() && self.label_ok[i] && sc.front(x) {
                    sc.labels.push((x, name.clone(), tc));
                }
                let info = match (*shape, surf) {
                    (0..=3 | 5, _) => None,
                    (_, Some(s)) => Some(self.cache.surf_info(s)),
                    _ => None,
                };
                // bounding sphere: skip bodies outside the view, facet the rest by their size on screen
                let rad = match shape {
                    0 => 0.5 * dot(*dims, *dims).sqrt(),
                    1 | 5 => dims[0],
                    3 => dims[0].max(dims[1]).max(dims[2]),
                    2 => (dims[0] * dims[0] + 0.25 * dims[1] * dims[1]).sqrt(),
                    _ => info.as_ref().map(|i| i.radius).unwrap_or(0.0),
                };
                if sc.lod && !cam.visible(center, rad) {
                    sc.mat = prev_mat;
                    sc.clear_look();
                    sc.blend = prev_blend;
                    return;
                }
                let zc = cam.depth(center);
                let px = if sc.lod && zc > rad { rad / zc * cam.focal } else { f64::INFINITY };
                if let Some(pt) = o.paint.filter(|pt| pt.bodies.contains(id) && !self.hl(*comp)) {
                    // colored by a field: the field's colors, not the look's textures
                    sc.clear_look();
                    let tris = body_tris(*shape, *dims, surf.as_deref(), info.as_deref(), q, &w, px, pt.step);
                    paint_tris(sc, &tris, pt, col);
                    sc.mat = prev_mat;
                    sc.clear_look();
                    sc.blend = prev_blend;
                    return;
                }
                match shape {
                    0 => {
                        let h = [dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5];
                        let c = |sx: f64, sy: f64, sz: f64| w([sx * h[0], sy * h[1], sz * h[2]]);
                        let faces = [
                            [c(-1., -1., -1.), c(1., -1., -1.), c(1., 1., -1.), c(-1., 1., -1.)],
                            [c(-1., -1., 1.), c(1., -1., 1.), c(1., 1., 1.), c(-1., 1., 1.)],
                            [c(-1., -1., -1.), c(1., -1., -1.), c(1., -1., 1.), c(-1., -1., 1.)],
                            [c(-1., 1., -1.), c(1., 1., -1.), c(1., 1., 1.), c(-1., 1., 1.)],
                            [c(-1., -1., -1.), c(-1., 1., -1.), c(-1., 1., 1.), c(-1., -1., 1.)],
                            [c(1., -1., -1.), c(1., 1., -1.), c(1., 1., 1.), c(1., -1., 1.)],
                        ];
                        for fa in faces {
                            sc.quad(fa[0], fa[1], fa[2], fa[3], col);
                        }
                    }
                    1 | 5 if col.a() == 255 && sc.sphere(center, dims[0].max(1e-9), q, [col, shade_rgb(col, 0.82)]) => {
                    }
                    1 | 3 | 5 => {
                        let s = if *shape == 3 { *dims } else { [dims[0].max(1e-9); 3] };
                        let nu = facets(px, 4, 12, 40);
                        let nv = nu / 2;
                        let loc = |i: usize, j: usize| {
                            let th = std::f64::consts::TAU * i as f64 / nu as f64;
                            let ph = std::f64::consts::PI * j as f64 / nv as f64;
                            [ph.sin() * th.cos(), ph.sin() * th.sin(), ph.cos()]
                        };
                        let pt = |i: usize, j: usize| {
                            let u = loc(i, j);
                            w([s[0] * u[0], s[1] * u[1], s[2] * u[2]])
                        };
                        // ellipsoid normal ∝ (x/a², y/b², z/c²), rotated with the body
                        let nrm = |i: usize, j: usize| {
                            let u = loc(i, j);
                            qrot(q, [u[0] / s[0], u[1] / s[1], u[2] / s[2]])
                        };
                        for i in 0..nu {
                            for j in 0..nv {
                                // soft octant bands show the rotation without faceting
                                let c2 = if (i * 4 / nu + j * 2 / nv) % 2 == 0 { col } else { shade_rgb(col, 0.82) };
                                sc.quad_smooth(
                                    [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)],
                                    [nrm(i, j), nrm(i + 1, j), nrm(i + 1, j + 1), nrm(i, j + 1)],
                                    c2,
                                );
                            }
                        }
                    }
                    2 => {
                        let (rr, h, ax) = (dims[0], dims[1] * 0.5, dims[2] as usize);
                        let map = |v: [f64; 3]| -> [f64; 3] {
                            match ax {
                                0 => [v[2], v[0], v[1]],
                                1 => [v[1], v[2], v[0]],
                                _ => v,
                            }
                        };
                        let ns = facets(px, 8, 16, 48);
                        let pt = |i: usize, z: f64| {
                            let th = std::f64::consts::TAU * i as f64 / ns as f64;
                            w(map([rr * th.cos(), rr * th.sin(), z]))
                        };
                        let nrm = |i: usize| {
                            let th = std::f64::consts::TAU * i as f64 / ns as f64;
                            qrot(q, map([th.cos(), th.sin(), 0.0]))
                        };
                        for i in 0..ns {
                            let c2 = if (i * 8 / ns) % 2 == 0 { col } else { shade_rgb(col, 0.85) };
                            sc.quad_smooth(
                                [pt(i, -h), pt(i + 1, -h), pt(i + 1, h), pt(i, h)],
                                [nrm(i), nrm(i + 1), nrm(i + 1), nrm(i)],
                                c2,
                            );
                            sc.tri(w(map([0.0, 0.0, h])), pt(i, h), pt(i + 1, h), c2, true);
                            sc.tri(w(map([0.0, 0.0, -h])), pt(i + 1, -h), pt(i, -h), c2, true);
                        }
                    }
                    _ => {
                        if let (Some(s), Some(info)) = (surf, info) {
                            let pos: Vec<[f64; 3]> =
                                s.verts.iter().map(|p| w([p[0] as f64, p[1] as f64, p[2] as f64])).collect();
                            // normals of the local frame, turned with the body
                            par_build(sc, s.tris.len().min(info.normals.len()), 4096, |sc, k| {
                                let t = s.tris[k];
                                sc.tri_smooth(
                                    t.map(|k| pos[k as usize]),
                                    info.normals[k].map(|n| qrot(q, n)),
                                    [col; 3],
                                );
                            });
                        }
                    }
                }
                sc.mat = prev_mat;
                sc.clear_look();
                sc.blend = prev_blend;
            }
            Visual::GearMesh { body, comp, surf, color, name } => {
                let Some(b) = usize::try_from(*body).ok().and_then(|idx| snap.bodies.get(idx)) else { return };
                sc.comp = *comp;
                let q = [b[3], b[4], b[5], b[6]];
                let x = [b[0], b[1], b[2]];
                let w = |l: [f64; 3]| add(x, qrot(q, l));
                let app = if self.fixed.contains_key(comp) || self.hl(*comp) {
                    None
                } else {
                    o.appearances.and_then(|m| m.get(comp))
                };
                let mut col = if let Some(a) = app {
                    let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                    Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
                } else {
                    self.fixed.get(comp).copied().unwrap_or(Color32::from_rgb(color[0], color[1], color[2]))
                };
                if self.hl(*comp) {
                    col = HL_COL;
                }
                let prev_mat = sc.mat;
                let prev_blend = sc.blend;
                if let Some(a) = app {
                    sc.mat = Some((a.metallic, a.roughness));
                    if col.a() < 255 {
                        sc.blend = true;
                    }
                } else {
                    sc.mat = Some((0.65, 0.32));
                }
                sc.set_look(app, Some((x, q)));
                if sc.front(x) {
                    sc.anchors.push((*comp, x));
                }
                if o.show_names && !name.is_empty() && self.label_ok[i] && sc.front(x) {
                    sc.labels.push((x, name.clone(), tc));
                }
                let info = self.cache.surf_info(surf);
                if sc.lod && !cam.visible(x, info.radius) {
                    sc.mat = prev_mat;
                    sc.clear_look();
                    sc.blend = prev_blend;
                    return;
                }
                if !surf.verts.is_empty() && !surf.tris.is_empty() {
                    let pos: Vec<[f64; 3]> =
                        surf.verts.iter().map(|p| w([p[0] as f64, p[1] as f64, p[2] as f64])).collect();
                    par_build(sc, surf.tris.len().min(info.normals.len()), 4096, |sc, k| {
                        let t = surf.tris[k];
                        sc.tri_smooth(
                            t.map(|k| pos[k as usize]),
                            info.normals[k].map(|n| qrot(q, n)),
                            [col; 3],
                        );
                    });
                }
                sc.mat = prev_mat;
                sc.clear_look();
                sc.blend = prev_blend;
            }
            Visual::Floor { .. } | Visual::Terrain { .. } if !o.show_ground => {}
            Visual::Terrain { comp, dynamic: Some(k), x0, y0, dx, nx, ny, base, .. } => {
                // Deformable soil: render the entire patch `[x0, xe] × [y0, ye]` at once. Stored
                // tiles that are completely flat emit a single quad (and any uncovered tile spans
                // outside stored tiles likewise emit coalesced flat sand quads at `z = base`),
                // while deformed tiles triangulate sunken cells and coalesce flat runs per row.
                sc.comp = *comp;
                if *nx < 2 || *ny < 2 || *dx <= 0.0 {
                    return;
                }
                let tiles = snap.soil.get(*k).map(|v| v.as_slice()).unwrap_or(&[]);
                let n = omp_core::run::TERRAIN_TILE;
                let dx = *dx;
                let base = *base;
                let ts = dx * n as f64;
                let (xe, ye) = (x0 + dx * (*nx as f64 - 1.0), y0 + dx * (*ny as f64 - 1.0));
                let col = |h: f64| -> Color32 {
                    // sand, darker where the soil sank
                    let s = ((base - h) / 0.12).clamp(0.0, 1.0) as f32;
                    Color32::from_rgb((196.0 - 90.0 * s) as u8, (172.0 - 90.0 * s) as u8, (124.0 - 70.0 * s) as u8)
                };
                let flat_col = col(base);
                let cell_span = |origin: f64, lo: f64, hi: f64| -> (usize, usize) {
                    let mut c0 = ((lo - origin) / dx - 0.5).floor() as isize + 1;
                    let mut c1 = ((hi - origin) / dx + 0.5).ceil() as isize - 1;
                    c0 = c0.clamp(0, n as isize);
                    c1 = c1.clamp(0, n as isize);
                    while c0 > 0 && origin + (c0 as f64 - 0.5) * dx > lo {
                        c0 -= 1;
                    }
                    while (c0 as usize) < n && origin + (c0 as f64 + 0.5) * dx <= lo {
                        c0 += 1;
                    }
                    while (c1 as usize) < n && origin + (c1 as f64 + 0.5) * dx < hi {
                        c1 += 1;
                    }
                    while c1 > 0 && origin + (c1 as f64 - 0.5) * dx >= hi {
                        c1 -= 1;
                    }
                    (c0 as usize, (c1 as usize).max(c0 as usize))
                };

                let (ia, ib) = ((x0 / ts).floor() as i32, (xe / ts).ceil() as i32 - 1);
                let (ja, jb) = ((y0 / ts).floor() as i32, (ye / ts).ceil() as i32 - 1);
                let mut covered: HashSet<(i32, i32)> = HashSet::with_capacity(tiles.len());
                for t in tiles {
                    if t.h.len() >= (n + 1) * (n + 1) && t.i >= ia && t.i <= ib && t.j >= ja && t.j <= jb {
                        covered.insert((t.i, t.j));
                    }
                }

                par_build(sc, tiles.len(), 4, |sc, ti| {
                    let t = &tiles[ti];
                    if t.h.len() < (n + 1) * (n + 1) {
                        return;
                    }
                    let (ox, oy) = (t.i as f64 * ts, t.j as f64 * ts);
                    let (i_lo, i_hi) = cell_span(ox, *x0, xe);
                    let (j_lo, j_hi) = cell_span(oy, *y0, ye);
                    if i_lo >= i_hi || j_lo >= j_hi {
                        return;
                    }
                    let z = |i: usize, j: usize| t.h[j * (n + 1) + i] as f64;
                    let all_flat = (j_lo..=j_hi).all(|j| (i_lo..=i_hi).all(|i| (z(i, j) - base).abs() < 5e-4));
                    if all_flat {
                        let (xa, xb, ya, yb) = (
                            ox + i_lo as f64 * dx,
                            ox + i_hi as f64 * dx,
                            oy + j_lo as f64 * dx,
                            oy + j_hi as f64 * dx,
                        );
                        sc.quad([xa, ya, base], [xb, ya, base], [xb, yb, base], [xa, yb, base], flat_col);
                        return;
                    }
                    let p = |i: usize, j: usize| [ox + i as f64 * dx, oy + j as f64 * dx, z(i, j)];
                    let flat = |i: usize, j: usize| {
                        [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                            .iter()
                            .all(|&(a, b)| (z(a, b) - base).abs() < 5e-4)
                    };
                    for j in j_lo..j_hi {
                        let mut i = i_lo;
                        while i < i_hi {
                            if flat(i, j) {
                                let s0 = i;
                                while i < i_hi && flat(i, j) {
                                    i += 1;
                                }
                                let (xa, xb, ya, yb) = (
                                    ox + s0 as f64 * dx,
                                    ox + i as f64 * dx,
                                    oy + j as f64 * dx,
                                    oy + (j + 1) as f64 * dx,
                                );
                                sc.quad([xa, ya, base], [xb, ya, base], [xb, yb, base], [xa, yb, base], flat_col);
                                continue;
                            }
                            let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
                            let cc = col((a[2] + b[2] + c[2] + d[2]) * 0.25);
                            sc.tri(a, b, c, cc, true);
                            sc.tri(a, c, d, cc, true);
                            i += 1;
                        }
                    }
                });

                // Fill any tiles in `[x0, xe] × [y0, ye]` not stored in `snap.soil[k]` (e.g., when
                // a huge terrain exceeds `MAX_FULL_TERRAIN_TILES` or on a pre-run preview frame)
                // with coalesced flat sandy quads using the exact same cell-aligned bounds.
                let full_count = ((ib - ia + 1).max(0) as usize).saturating_mul((jb - ja + 1).max(0) as usize);
                if covered.len() < full_count {
                    for tj in ja..=jb {
                        let oy = tj as f64 * ts;
                        let (j_lo, j_hi) = cell_span(oy, *y0, ye);
                        if j_lo >= j_hi {
                            continue;
                        }
                        let (ya, yb) = (oy + j_lo as f64 * dx, oy + j_hi as f64 * dx);
                        let mut ti = ia;
                        while ti <= ib {
                            if covered.contains(&(ti, tj)) {
                                ti += 1;
                                continue;
                            }
                            let ox0 = ti as f64 * ts;
                            let (i_lo0, i_hi0) = cell_span(ox0, *x0, xe);
                            if i_lo0 >= i_hi0 {
                                ti += 1;
                                continue;
                            }
                            let xa = ox0 + i_lo0 as f64 * dx;
                            let mut xb = ox0 + i_hi0 as f64 * dx;
                            ti += 1;
                            while ti <= ib && !covered.contains(&(ti, tj)) {
                                let ox = ti as f64 * ts;
                                let (i_lo, i_hi) = cell_span(ox, *x0, xe);
                                if i_lo >= i_hi {
                                    break;
                                }
                                xb = ox + i_hi as f64 * dx;
                                ti += 1;
                            }
                            sc.quad([xa, ya, base], [xb, ya, base], [xb, yb, base], [xa, yb, base], flat_col);
                        }
                    }
                }
            }
            Visual::Terrain { comp, x0, y0, dx, dy, nx, ny, heights, .. } => {
                // Skip any legacy flat rigid patch paired with a deformable terrain on the same component
                if self.dyn_terrain_comps.contains(comp) {
                    return;
                }
                sc.comp = *comp;
                let hs = heights.as_slice();
                if hs.len() < nx * ny || *nx < 2 || *ny < 2 {
                    return;
                }
                let rigid = if self.dark { Color32::from_rgb(70, 76, 70) } else { Color32::from_rgb(178, 184, 172) };
                let (nx, ny) = (*nx, *ny);
                let pt = |i: usize, j: usize| [x0 + i as f64 * dx, y0 + j as f64 * dy, hs[j * nx + i] as f64];
                par_build(sc, ny - 1, 16, |sc, j| {
                    for i in 0..nx - 1 {
                        let (a, b, c, d) = (pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1));
                        sc.tri(a, b, c, rigid, true);
                        sc.tri(a, c, d, rigid, true);
                    }
                });
            }
            Visual::Floor { height, size } => {
                let s = *size;
                sc.comp = u32::MAX;
                let c = if self.dark { Color32::from_rgb(60, 64, 72) } else { Color32::from_rgb(190, 194, 200) };
                sc.quad([-s, -s, *height], [s, -s, *height], [s, s, *height], [-s, s, *height], c);
            }
            Visual::Mesh {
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
            } => {
                sc.comp = *comp;
                let field = o.field;
                let (dmax, smax, emax, pmax, flo, fhi) =
                    (self.dmax, self.smax, self.emax, self.pmax, self.flo, self.fhi);
                let fc = self.fixed.get(comp).copied();
                let mesh_app =
                    if fc.is_some() || self.hl(*comp) { None } else { o.appearances.and_then(|m| m.get(comp)) };
                let base = if self.hl(*comp) {
                    HL_COL
                } else if let Some(c) = fc {
                    c
                } else if let Some(a) = mesh_app {
                    let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                    Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
                } else {
                    Color32::from_rgb(color[0], color[1], color[2])
                };
                let prev_mat = sc.mat;
                let prev_blend = sc.blend;
                if let Some(a) = mesh_app {
                    sc.mat = Some((a.metallic, a.roughness));
                    if field == Field::None && o.values.is_none() && base.a() < 255 {
                        sc.blend = true;
                    }
                }
                // the corners of a textured look are the undeformed node positions (the texture follows the material)
                sc.set_look(mesh_app, None);
                if !nodes.is_empty() {
                    let p = mesh_node(snap, *src, nodes, (nodes.len() / 2) as u32);
                    if sc.front(p) {
                        sc.anchors.push((*comp, p));
                    }
                }
                let id_of = |k: u32| nodes.get(k as usize).copied().unwrap_or(0).max(0) as usize;
                let disp = |k: u32| -> f32 {
                    let a = mesh_node(snap, *src, nodes, k);
                    let b0 = mesh_node(reference, *src, nodes, k);
                    (((a[0] - b0[0]).powi(2) + (a[1] - b0[1]).powi(2) + (a[2] - b0[2]).powi(2)).sqrt()) as f32
                };
                let temp = |k: u32| -> Option<f32> {
                    match src {
                        NodeSrc::Mp(m) => snap.mp.get(*m).and_then(|v| v.get(id_of(k))).map(|p| p[3]),
                        NodeSrc::Global if *scalar => snap.field.get(id_of(k)).copied(),
                        _ => None,
                    }
                };
                let has_t = matches!(src, NodeSrc::Mp(_)) && !*scalar && self.has_t;
                let ext_val = |k: u32| -> Option<f32> {
                    let nv = o.values?;
                    let v = match src {
                        NodeSrc::Global => nv.global.get(id_of(k)).copied(),
                        NodeSrc::Mp(m) => nv.mp.get(*m).and_then(|x| x.get(id_of(k))).copied(),
                    }?;
                    v.is_finite().then_some(v)
                };
                let ext_t = |v: f32| -> f32 {
                    let (lo, hi) = o.values.map(|n| n.range).unwrap_or((0.0, 1.0));
                    (v - lo) / (hi - lo).max(1e-30)
                };
                // color of a node and, where it comes from a colormapped field, the normalized value it maps from (NaN: none)
                let vcolt = |k: u32| -> (Color32, f32) {
                    let ct = |t: f32| (self.cm(t), t);
                    if fc.is_some() {
                        return (base, f32::NAN);
                    }
                    if o.values.is_some() {
                        return ext_val(k).map(|v| ct(ext_t(v))).unwrap_or((base, f32::NAN));
                    }
                    match field {
                        Field::Displacement => ct(disp(k) / dmax),
                        Field::Temperature if has_t => {
                            ct((temp(k).unwrap_or(o.t_range.0) - o.t_range.0) / (o.t_range.1 - o.t_range.0).max(1e-9))
                        }
                        Field::Scalar if *scalar && fhi > flo => ct((temp(k).unwrap_or(flo) - flo) / (fhi - flo)),
                        _ => (base, f32::NAN),
                    }
                };
                let node = |k: usize| mesh_node(snap, *src, nodes, k as u32);
                let pos: Vec<[f64; 3]> = if nodes.len() > 20_000 {
                    (0..nodes.len()).into_par_iter().map(node).collect()
                } else {
                    (0..nodes.len()).map(node).collect()
                };
                let cn = corner_normals_with(&pos, tris, &self.cache.adjacency(tris, pos.len()));
                // element stresses averaged to the nodes for smooth contours
                let ext_elem = o.values.and_then(|nv| stress.and_then(|si| nv.elem.get(si)));
                let avg = |es: &[f32]| -> Vec<f32> {
                    let mut acc = vec![(0.0f32, 0u32); nodes.len()];
                    for (ti, t) in tris.iter().enumerate() {
                        let e = tri_elem.get(ti).copied().unwrap_or(0) as usize;
                        let v = es.get(e).copied().unwrap_or(0.0);
                        for k in t {
                            if let Some(a) = acc.get_mut(*k as usize) {
                                a.0 += v;
                                a.1 += 1;
                            }
                        }
                    }
                    acc.iter().map(|(s, n)| if *n > 0 { s / *n as f32 } else { 0.0 }).collect()
                };
                // |E| of an electrostatics part (per element), scaled by the largest |E| of the model
                let efield_vals = if field == Field::EField && fc.is_none() && o.values.is_none() {
                    efield.and_then(|ei| snap.efield.get(ei))
                } else {
                    None
                };
                let plastic_vals = if field == Field::Plastic && fc.is_none() && o.values.is_none() {
                    stress.and_then(|si| snap.plastic.get(si)).filter(|v| !v.is_empty())
                } else {
                    None
                };
                let node_scale = if plastic_vals.is_some() {
                    pmax
                } else if efield_vals.is_some() {
                    emax
                } else {
                    smax
                };
                let node_stress: Option<Vec<f32>> = match (field, stress) {
                    _ if o.values.is_some() && ext_elem.is_none() => None,
                    _ if plastic_vals.is_some() => plastic_vals.map(|es| avg(es)),
                    _ if efield_vals.is_some() => efield_vals.map(|es| avg(es)),
                    (_, Some(si)) if fc.is_none() && (field == Field::Stress || ext_elem.is_some()) => {
                        ext_elem.or(snap.stress.get(*si)).map(|es| avg(es))
                    }
                    _ => None,
                };
                let ref_pos: Option<Vec<[f32; 3]>> = sc.look_textured.then(|| {
                    (0..nodes.len()).map(|k| mesh_node(reference, *src, nodes, k as u32).map(|c| c as f32)).collect()
                });
                par_build(sc, tris.len(), 4096, |sc, ti| {
                    let t = tris[ti];
                    if t.iter().any(|&k| (k as usize) >= pos.len()) {
                        return;
                    }
                    let vw = t.map(|k| pos[k as usize]);
                    let obj = ref_pos.as_ref().map(|r| t.map(|k| r.get(k as usize).copied().unwrap_or([0.0; 3])));
                    let cv: [(Color32, f32); 3] = match &node_stress {
                        Some(ns) if ext_elem.is_some() => t.map(|k| {
                            ns.get(k as usize)
                                .copied()
                                .filter(|v| v.is_finite())
                                .map(|v| ext_t(v))
                                .map(|x| (self.cm(x), x))
                                .unwrap_or((base, f32::NAN))
                        }),
                        Some(ns) => t.map(|k| {
                            let x = ns.get(k as usize).copied().unwrap_or(0.0) / node_scale;
                            (self.cm(x), x)
                        }),
                        None => t.map(vcolt),
                    };
                    sc.tri_smooth_val_obj(vw, cn[ti], cv.map(|c| c.0), cv.map(|c| c.1), obj);
                });
                let lw = if tris.is_empty() { 4.0 } else { 1.0 };
                // A 1D mesh whose section radius exceeds a quarter of its own span is not a slender
                // rod (e.g. a 2D plane-strain or 2D-CFD-coupled beam with unit out-of-plane depth
                // wz = 1 m and a short span); drawing a circular tube of that radius turns it into
                // a giant hollow ring wider than the part itself. Fall back to the polyline.
                let draw_tube = tris.is_empty() && line_radius.is_finite() && *line_radius > 0.0 && {
                    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                    for p in &pos {
                        if !p.iter().all(|v| v.is_finite()) {
                            continue;
                        }
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                    let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
                    let span = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    span.is_finite() && span > 0.0 && (*line_radius as f64) <= 0.25 * span
                };
                par_build(sc, lines.len(), 8192, |sc, li| {
                    let l = lines[li];
                    let (Some(&a), Some(&bb)) = (pos.get(l[0] as usize), pos.get(l[1] as usize)) else { return };
                    if !a.iter().chain(&bb).all(|v| v.is_finite()) {
                        return;
                    }
                    // 1D parts (beams, cables, trusses, routed tendons): per-endpoint colors and
                    // field values drive both 3D tube geometry and polyline fallbacks.
                    let (c0, v0, c1, v1, c_line) = if !tris.is_empty() {
                        let edge = Color32::from_black_alpha(90);
                        (edge, f32::NAN, edge, f32::NAN, edge)
                    } else {
                        let (ca, va) = vcolt(l[0]);
                        let (cb, vb) = vcolt(l[1]);
                        let cl = if o.values.is_some() {
                            ca
                        } else if field == Field::Displacement {
                            self.cm(disp(l[0]).max(disp(l[1])) / dmax)
                        } else if va.is_finite() {
                            ca
                        } else {
                            base
                        };
                        (ca, va, cb, vb, cl)
                    };
                    // 1D parts (beams, cables, trusses): a tube of the section radius once it is wide enough on screen
                    if draw_tube {
                        let mid = [(a[0] + bb[0]) * 0.5, (a[1] + bb[1]) * 0.5, (a[2] + bb[2]) * 0.5];
                        let zc = cam.depth(mid);
                        let rw = *line_radius as f64;
                        // switch where the tube is as wide as the thin line (so a beam does not thicken zooming out)
                        let px = if !sc.lod {
                            f64::INFINITY
                        } else if cam.ortho {
                            rw * cam.ortho_scale
                        } else if zc > rw {
                            rw / zc * cam.focal
                        } else {
                            f64::INFINITY
                        };
                        if px > lw as f64 * 0.5 {
                            tube_val(sc, a, bb, rw, c0, c1, v0, v1, 10);
                            return;
                        }
                    }
                    sc.line(&[a, bb], Stroke::new(lw, c_line));
                });
                if o.show_names && !nodes.is_empty() {
                    let p = mesh_node(snap, *src, nodes, (nodes.len() / 2) as u32);
                    if sc.front(p) {
                        sc.labels.push((p, name.clone(), tc));
                    }
                }
                sc.mat = prev_mat;
                sc.clear_look();
                sc.blend = prev_blend;
            }
            Visual::Link { a, b, style, comp, l0, r } => {
                let pa = anchor_world(a, snap);
                let pb = anchor_world(b, snap);
                let mid = add(pa, scale(sub(pb, pa), 0.5));
                if sc.front(mid) {
                    sc.anchors.push((*comp, mid));
                }
                let hc = self.hl(*comp);
                match style {
                    LinkStyle::Rod => {
                        sc.line(&[pa, pb], Stroke::new(3.0, if hc { HL_COL } else { Color32::from_rgb(200, 200, 200) }))
                    }
                    LinkStyle::Actuator => {
                        // the housing keeps its length (a share of the length in the reference frame); the rod
                        // slides out of it as the actuator extends
                        let l = dot(sub(pb, pa), sub(pb, pa)).sqrt();
                        let l_ref = {
                            let d0 = sub(anchor_world(b, reference), anchor_world(a, reference));
                            dot(d0, d0).sqrt()
                        };
                        let hl = if *l0 > 0.0 {
                            l0.min(0.9 * l)
                        } else if l_ref > 1e-9 {
                            (0.55 * l_ref).min(0.9 * l)
                        } else {
                            0.55 * l
                        };
                        let m = if l > 1e-12 { add(pa, scale(sub(pb, pa), hl / l)) } else { pa };
                        sc.line(&[pa, m], Stroke::new(8.0, if hc { HL_COL } else { Color32::from_rgb(90, 110, 160) }));
                        sc.line(&[m, pb], Stroke::new(3.0, Color32::from_rgb(210, 210, 215)));
                        sc.line(&[pa, m], Stroke::new(3.0, Color32::from_rgb(210, 210, 215)));
                    }
                    LinkStyle::Spring => {
                        // a helix with a fixed number of turns whose radius follows the length in the reference frame,
                        // so stretching changes the pitch only
                        let d = sub(pb, pa);
                        let l = dot(d, d).sqrt().max(1e-9);
                        let e = norm(d);
                        let l_ref = {
                            let d0 = sub(anchor_world(b, reference), anchor_world(a, reference));
                            dot(d0, d0).sqrt()
                        };
                        let h = if e[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                        let p1 = norm(cross(e, h));
                        let p2 = cross(e, p1);
                        let l_base = if *l0 > 0.0 {
                            *l0
                        } else if l_ref > 1e-9 {
                            l_ref
                        } else {
                            l
                        };
                        let amp = if *r > 0.0 { *r } else { (l_base * 0.06).clamp(0.005, 0.05) };
                        let (turns, per_turn) = (8usize, 8usize);
                        let (lead, nz) = (0.1, turns * per_turn);
                        let mut pts = vec![pa];
                        for i in 0..=nz {
                            let u = i as f64 / nz as f64;
                            let ang = u * turns as f64 * std::f64::consts::TAU;
                            let s = lead + (1.0 - 2.0 * lead) * u;
                            let off = add(scale(p1, amp * ang.cos()), scale(p2, amp * ang.sin()));
                            pts.push(add(add(pa, scale(d, s)), off));
                        }
                        pts.push(pb);
                        sc.line(&pts, Stroke::new(2.0, if hc { HL_COL } else { Color32::from_rgb(240, 190, 80) }));
                    }
                }
            }
            Visual::Joint { at, axis, comp, name } => self.joint_dot(sc, at, None, axis, *comp, name),
            Visual::Glyph { at, first, glyph, comp, name } if !o.show_glyphs => {
                self.joint_dot(sc, at, Some(first), &glyph.axis, *comp, name)
            }
            Visual::Glyph { at, first, glyph, comp, name } => {
                use omp_core::mechviz::glyph::{GlyphKind, Side, Tone, bushing_strain, polys, twist_about};
                let hc = self.hl(*comp);
                let (pa, pb) = (anchor_world(first, snap), anchor_world(at, snap));
                if sc.front(pb) {
                    sc.anchors.push((*comp, pb));
                    if o.show_names || hc {
                        sc.labels.push((pb, name.clone(), if hc { HL_COL } else { tc }));
                    }
                }
                // rotation of a body since the reference pose
                let rel = |a: &Anchor| -> [f64; 4] {
                    match (snap.bodies.get(a.body.max(0) as usize), reference.bodies.get(a.body.max(0) as usize)) {
                        (Some(b), Some(b0)) if a.body >= 0 => {
                            omp_core::assemble::qmul([b[3], b[4], b[5], b[6]], [b0[3], -b0[4], -b0[5], -b0[6]])
                        }
                        _ => [1.0, 0.0, 0.0, 0.0],
                    }
                };
                // joints: axis given at the reference pose, follows the guide body; gears: axis in the frame of the first body
                let axis = if glyph.body_frame {
                    match snap.bodies.get(first.body.max(0) as usize) {
                        Some(b) if first.body >= 0 => qrot([b[3], b[4], b[5], b[6]], glyph.axis),
                        _ => glyph.axis,
                    }
                } else {
                    qrot(rel(at), glyph.axis)
                };
                let side = |p: [f64; 3], a: &Anchor| Side { pos: p, phase: twist_about(rel(a), axis) };
                let glyph_size = (self.attached_body_size(first, Some(at)) * 0.20).max(1e-6);
                // rubber of a bushing: tinted by its deflection (brown relaxed, red at the largest deflection shown)
                let rubber = (glyph.kind == GlyphKind::Bushing).then(|| {
                    let k = bushing_strain(axis, glyph_size, side(pa, first), side(pb, at)).clamp(0.0, 1.0);
                    let mix = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * k).round() as u8;
                    Color32::from_rgb(mix(120, 235), mix(90, 60), mix(60, 45))
                });
                for poly in polys(glyph, axis, glyph_size, side(pa, first), side(pb, at)) {
                    let (w, col) = match poly.tone {
                        Tone::Housing => (1.5, Color32::from_rgb(150, 160, 180)),
                        Tone::Moving => (2.0, Color32::from_rgb(95, 160, 215)),
                        Tone::Pin => (1.2, Color32::from_rgb(200, 200, 205)),
                        Tone::Belt => (3.0, Color32::from_rgb(200, 150, 70)),
                        Tone::Tick => match rubber {
                            Some(c) => (2.2, c),
                            None => (1.5, Color32::from_rgb(230, 190, 110)),
                        },
                    };
                    sc.line(&poly.pts, Stroke::new(w, if hc { HL_COL } else { col }));
                }
            }
            Visual::Valvetrain { comp, name, viz } => {
                use omp_core::valvetrain::viz::Tone;
                sc.comp = *comp;
                let hc = self.hl(*comp);
                // the values of this frame: a snapshot without them (older results) shows the valvetrain at rest
                let vals = snap.scalars.get(viz.slot..viz.slot + viz.n_values).unwrap_or(&[]);
                let d = viz.draw(vals);
                let color = |t: Tone| -> (Color32, f32) {
                    let (c, w) = match t {
                        Tone::Cam => (Color32::from_rgb(120, 135, 165), 1.5),
                        Tone::Edge => (Color32::from_rgb(55, 62, 80), 1.2),
                        Tone::Mark => (Color32::from_rgb(235, 140, 50), 2.0),
                        Tone::Shaft => (Color32::from_rgb(150, 150, 158), 1.5),
                        Tone::Follower => (Color32::from_rgb(190, 150, 90), 1.5),
                        Tone::Rod => (Color32::from_rgb(170, 175, 185), 1.5),
                        Tone::Arm => (Color32::from_rgb(120, 170, 130), 1.5),
                        Tone::Valve => (Color32::from_rgb(205, 205, 212), 1.5),
                        Tone::Spring => (Color32::from_rgb(240, 190, 80), 2.6),
                        Tone::Fixed => (Color32::from_rgb(115, 120, 135), 1.4),
                    };
                    (if hc { HL_COL } else { c }, w)
                };
                for (t, a, b, r) in &d.tubes {
                    tube(sc, *a, *b, *r, color(*t).0, 16);
                }
                for (t, v) in &d.tris {
                    sc.tri(v[0], v[1], v[2], color(*t).0, true);
                }
                for (t, pts) in &d.lines {
                    let (c, w) = color(*t);
                    sc.line(pts, Stroke::new(w, c));
                }
                // anchor and label at the valve tip
                // stem tip in world coordinates: the valve's placement rotation applies to the label anchor too
                let t = omp_core::assemble::qrot(viz.quat, [0.0, 0.0, viz.stem_len()]);
                let tip = [viz.origin[0] + t[0], viz.origin[1] + t[1], viz.origin[2] + t[2]];
                if sc.front(tip) {
                    sc.anchors.push((*comp, tip));
                    if o.show_names || hc {
                        sc.labels.push((tip, name.clone(), if hc { HL_COL } else { tc }));
                    }
                }
            }
            Visual::Particles { comp, cloud, radius, color, name } => {
                sc.comp = *comp;
                let fc = self.fixed.get(comp).copied();
                let app = if fc.is_some() || self.hl(*comp) { None } else { o.appearances.and_then(|m| m.get(comp)) };
                let col = if self.hl(*comp) {
                    HL_COL
                } else if let Some(c) = fc {
                    c
                } else if let Some(a) = app {
                    let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                    Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
                } else {
                    Color32::from_rgb(color[0], color[1], color[2])
                };
                let prev_mat = sc.mat;
                if let Some(a) = app {
                    sc.mat = Some((a.metallic, a.roughness));
                }
                sc.set_look(app, None);
                let pts = snap.particles.get(*cloud).map(|v| v.as_slice()).unwrap_or(&[]);
                let r = if radius.is_finite() { radius.max(1e-9) } else { 1e-9 };
                // each particle as an analytic sphere; near the camera as a small octahedron (clipped)
                par_build(sc, pts.len(), 2048, |sc, k| {
                    let q = pts[k];
                    let c = [q[0] as f64, q[1] as f64, q[2] as f64];
                    if !c.iter().all(|v| v.is_finite()) {
                        return;
                    }
                    if sc.sphere(c, r, [1.0, 0.0, 0.0, 0.0], [col; 2]) {
                        return;
                    }
                    let px = [c[0] + r, c[1], c[2]];
                    let nx = [c[0] - r, c[1], c[2]];
                    let py = [c[0], c[1] + r, c[2]];
                    let ny = [c[0], c[1] - r, c[2]];
                    let pz = [c[0], c[1], c[2] + r];
                    let nz = [c[0], c[1], c[2] - r];
                    for (a, b) in [(px, py), (py, nx), (nx, ny), (ny, px)] {
                        sc.tri(a, b, pz, col, true);
                        sc.tri(b, a, nz, col, true);
                    }
                });
                if let Some(q) = pts.iter().find(|q| q.iter().all(|v| v.is_finite())) {
                    let p = [q[0] as f64, q[1] as f64, q[2] as f64];
                    if sc.front(p) {
                        sc.anchors.push((*comp, p));
                        if o.show_names && !name.is_empty() {
                            sc.labels.push((p, name.clone(), tc));
                        }
                    }
                }
                sc.mat = prev_mat;
                sc.clear_look();
            }
            Visual::Marker { at, comp, name, kind } => {
                let p = anchor_world(at, snap);
                if !p.iter().all(|v| v.is_finite()) {
                    return;
                }
                sc.comp = *comp;
                let hc = self.hl(*comp);
                let base_col = match *kind {
                    // Camera: dark anodized slate body
                    'c' => Color32::from_rgb(56, 64, 78),
                    // LiDAR puck: metallic titanium grey
                    'l' => Color32::from_rgb(138, 148, 162),
                    // IMU chip: PCB forest green
                    'i' => Color32::from_rgb(42, 130, 86),
                    // GPS puck: ceramic off-white
                    'g' => Color32::from_rgb(225, 228, 232),
                    // Radar flat patch panel: matte charcoal-copper
                    'r' => Color32::from_rgb(76, 82, 92),
                    // Force / torque / load-cell disc: machined stainless steel
                    'f' | 's' => Color32::from_rgb(176, 184, 196),
                    // Thermocouple probe tip: copper-orange sheath
                    't' => Color32::from_rgb(218, 134, 68),
                    // Microphone capsule: satin nickel
                    'm' => Color32::from_rgb(165, 170, 178),
                    // Spatial tendon pinhole / pulley waypoint: warm gold sphere
                    'p' => Color32::from_rgb(245, 175, 55),
                    // Probe crosshair / legacy boundary condition glyphs: sky-blue
                    _ => Color32::from_rgb(120, 200, 255),
                };
                let col = if hc { HL_COL } else { self.fixed.get(comp).copied().unwrap_or(base_col) };
                let r = (self.attached_body_size(at, None) * 0.045).max(1e-4);

                let emit_box = |sc: &mut RenderScene, c: [f64; 3], hx: f64, hy: f64, hz: f64, col: Color32| {
                    let v = |sx: f64, sy: f64, sz: f64| [c[0] + sx * hx, c[1] + sy * hy, c[2] + sz * hz];
                    sc.quad(v(-1., -1., -1.), v(-1., 1., -1.), v(1., 1., -1.), v(1., -1., -1.), col);
                    sc.quad(v(-1., -1., 1.), v(1., -1., 1.), v(1., 1., 1.), v(-1., 1., 1.), col);
                    sc.quad(v(-1., -1., -1.), v(1., -1., -1.), v(1., -1., 1.), v(-1., -1., 1.), col);
                    sc.quad(v(-1., 1., -1.), v(-1., 1., 1.), v(1., 1., 1.), v(1., 1., -1.), col);
                    sc.quad(v(-1., -1., -1.), v(-1., -1., 1.), v(-1., 1., 1.), v(-1., 1., -1.), col);
                    sc.quad(v(1., -1., -1.), v(1., 1., -1.), v(1., 1., 1.), v(1., -1., 1.), col);
                };
                let emit_cyl_z = |sc: &mut RenderScene, c: [f64; 3], rad: f64, h: f64, n: usize, col: Color32| {
                    let z0 = c[2] - 0.5 * h;
                    let z1 = c[2] + 0.5 * h;
                    let bot_c = [c[0], c[1], z0];
                    let top_c = [c[0], c[1], z1];
                    for k in 0..n {
                        let a0 = (k as f64 / n as f64) * std::f64::consts::TAU;
                        let a1 = ((k + 1) as f64 / n as f64) * std::f64::consts::TAU;
                        let b0 = [c[0] + rad * a0.cos(), c[1] + rad * a0.sin(), z0];
                        let b1 = [c[0] + rad * a1.cos(), c[1] + rad * a1.sin(), z0];
                        let t0 = [c[0] + rad * a0.cos(), c[1] + rad * a0.sin(), z1];
                        let t1 = [c[0] + rad * a1.cos(), c[1] + rad * a1.sin(), z1];
                        sc.quad(b0, b1, t1, t0, col);
                        sc.tri(top_c, t0, t1, shade_rgb(col, 1.08), true);
                        sc.tri(bot_c, b1, b0, shade_rgb(col, 0.78), true);
                    }
                };
                let emit_cyl_x = |sc: &mut RenderScene, c: [f64; 3], rad: f64, len: f64, n: usize, col: Color32| {
                    let x0 = c[0];
                    let x1 = c[0] + len;
                    let c0 = [x0, c[1], c[2]];
                    let c1 = [x1, c[1], c[2]];
                    for k in 0..n {
                        let a0 = (k as f64 / n as f64) * std::f64::consts::TAU;
                        let a1 = ((k + 1) as f64 / n as f64) * std::f64::consts::TAU;
                        let p0 = [x0, c[1] + rad * a0.cos(), c[2] + rad * a0.sin()];
                        let p1 = [x0, c[1] + rad * a1.cos(), c[2] + rad * a1.sin()];
                        let q0 = [x1, c[1] + rad * a0.cos(), c[2] + rad * a0.sin()];
                        let q1 = [x1, c[1] + rad * a1.cos(), c[2] + rad * a1.sin()];
                        sc.quad(p0, q0, q1, p1, col);
                        sc.tri(c1, q0, q1, shade_rgb(col, 0.72), true);
                        sc.tri(c0, p1, p0, shade_rgb(col, 0.85), true);
                    }
                };
                let emit_octa = |sc: &mut RenderScene, c: [f64; 3], rad: f64, col: Color32| {
                    let px = [c[0] + rad, c[1], c[2]];
                    let nx = [c[0] - rad, c[1], c[2]];
                    let py = [c[0], c[1] + rad, c[2]];
                    let ny = [c[0], c[1] - rad, c[2]];
                    let pz = [c[0], c[1], c[2] + rad];
                    let nz = [c[0], c[1], c[2] - rad];
                    for (a, b) in [(px, py), (py, nx), (nx, ny), (ny, px)] {
                        sc.tri(a, b, pz, col, true);
                        sc.tri(b, a, nz, col, true);
                    }
                };
                let emit_cone_z = |sc: &mut RenderScene, base: [f64; 3], rad: f64, h: f64, n: usize, col: Color32| {
                    let tip = [base[0], base[1], base[2] + h];
                    for k in 0..n {
                        let a0 = (k as f64 / n as f64) * std::f64::consts::TAU;
                        let a1 = ((k + 1) as f64 / n as f64) * std::f64::consts::TAU;
                        let b0 = [base[0] + rad * a0.cos(), base[1] + rad * a0.sin(), base[2]];
                        let b1 = [base[0] + rad * a1.cos(), base[1] + rad * a1.sin(), base[2]];
                        sc.tri(b0, b1, tip, col, true);
                        sc.tri(base, b1, b0, shade_rgb(col, 0.8), true);
                    }
                };

                match *kind {
                    'c' => {
                        // Camera body + protruding cylindrical lens barrel (+X) + glass element
                        emit_box(sc, p, r * 0.72, r * 0.95, r * 0.68, col);
                        let barrel_col = if hc { HL_COL } else { Color32::from_rgb(36, 40, 48) };
                        emit_cyl_x(sc, [p[0] + r * 0.68, p[1], p[2]], r * 0.44, r * 0.78, 12, barrel_col);
                        let glass_col = if hc { HL_COL } else { Color32::from_rgb(65, 130, 190) };
                        emit_cyl_x(sc, [p[0] + r * 1.44, p[1], p[2]], r * 0.34, r * 0.08, 12, glass_col);
                    }
                    'l' => {
                        // LiDAR puck cylinder with dark optical scanning visor band
                        emit_cyl_z(sc, [p[0], p[1], p[2] - r * 0.32], r * 1.05, r * 0.28, 14, col);
                        let band = if hc { HL_COL } else { Color32::from_rgb(28, 34, 44) };
                        emit_cyl_z(sc, p, r * 1.02, r * 0.46, 14, band);
                        emit_cyl_z(sc, [p[0], p[1], p[2] + r * 0.34], r * 1.05, r * 0.24, 14, col);
                    }
                    'i' => {
                        // IMU PCB + die package + subtle RGB local axis stubs
                        emit_box(sc, p, r * 0.92, r * 0.92, r * 0.16, col);
                        let die = if hc { HL_COL } else { Color32::from_rgb(38, 40, 46) };
                        emit_box(sc, [p[0], p[1], p[2] + r * 0.22], r * 0.44, r * 0.44, r * 0.12, die);
                        let ax_r = r * 0.08;
                        emit_box(sc, [p[0] + r * 0.75, p[1], p[2] + r * 0.22], r * 0.42, ax_r, ax_r, Color32::from_rgb(215, 70, 70));
                        emit_box(sc, [p[0], p[1] + r * 0.75, p[2] + r * 0.22], ax_r, r * 0.42, ax_r, Color32::from_rgb(70, 195, 85));
                        emit_box(sc, [p[0], p[1], p[2] + r * 0.68], ax_r, ax_r, r * 0.38, Color32::from_rgb(75, 130, 235));
                    }
                    'g' => {
                        // GPS puck: wide low cylinder + stepped dome cap
                        emit_cyl_z(sc, p, r * 1.12, r * 0.38, 16, col);
                        emit_cyl_z(sc, [p[0], p[1], p[2] + r * 0.28], r * 0.82, r * 0.18, 16, shade_rgb(col, 0.95));
                        emit_cone_z(sc, [p[0], p[1], p[2] + r * 0.36], r * 0.82, r * 0.18, 16, shade_rgb(col, 0.92));
                    }
                    'r' => {
                        // Radar flat patch panel + copper patch array elements
                        emit_box(sc, p, r * 0.20, r * 1.25, r * 0.85, col);
                        let patch = if hc { HL_COL } else { Color32::from_rgb(198, 146, 82) };
                        for sy in [-0.55, 0.0, 0.55] {
                            for sz in [-0.36, 0.36] {
                                emit_box(sc, [p[0] + r * 0.22, p[1] + sy * r, p[2] + sz * r], r * 0.04, r * 0.18, r * 0.18, patch);
                            }
                        }
                    }
                    'f' | 's' => {
                        // Load-cell / force-torque machined disc with central boss
                        emit_cyl_z(sc, p, r * 1.10, r * 0.42, 16, col);
                        emit_cyl_z(sc, [p[0], p[1], p[2] + r * 0.28], r * 0.46, r * 0.16, 12, shade_rgb(col, 0.86));
                    }
                    't' => {
                        // Thermocouple probe sheath + conical sensing tip
                        emit_cyl_z(sc, [p[0], p[1], p[2] + r * 0.25], r * 0.24, r * 1.25, 10, col);
                        emit_cone_z(sc, [p[0], p[1], p[2] - r * 0.38], r * 0.24, -r * 0.65, 10, shade_rgb(col, 1.12));
                    }
                    'm' => {
                        // Microphone capsule: slender cylinder + domed grille cap
                        emit_cyl_z(sc, p, r * 0.36, r * 1.20, 12, col);
                        let cap = if hc { HL_COL } else { Color32::from_rgb(92, 96, 104) };
                        emit_cyl_z(sc, [p[0], p[1], p[2] + r * 0.72], r * 0.38, r * 0.30, 12, cap);
                    }
                    'p' => {
                        if !sc.sphere(p, r, [1.0, 0.0, 0.0, 0.0], [col, shade_rgb(col, 0.84)]) {
                            emit_octa(sc, p, r, col);
                        }
                    }
                    '⌖' => {
                        // Probe 3-axis crosshair
                        let th = r * 0.14;
                        emit_box(sc, p, r * 1.05, th, th, col);
                        emit_box(sc, p, th, r * 1.05, th, col);
                        emit_box(sc, p, th, th, r * 1.05, col);
                    }
                    _ => emit_octa(sc, p, r * 0.75, col),
                }
                if sc.front(p) {
                    sc.anchors.push((*comp, p));
                    if (hc || o.show_names) && !name.is_empty() {
                        sc.labels.push((p, name.clone(), if hc { HL_COL } else { tc }));
                    }
                }
            }
        }
    }
}

impl RenderScene {
    /// Extracts the scene of `visuals` at `snap`. `cam` is the camera of the frame: the light follows it and, with
    /// `lod`, tessellation and culling are decided for it (see the module documentation). The geometry that a field
    /// colors keeps the field value (`WorldTri::val`) next to the color.
    pub fn extract(
        visuals: &[Visual],
        snap: &Snapshot,
        o: &SceneOpts,
        cam: &Cam,
        lod: bool,
        cache: &SceneCache,
    ) -> RenderScene {
        let (reference, dark) = (o.reference, o.dark);
        let mut sc = RenderScene::new(cam, lod, o.cmap);
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };

        // ground grid
        let (lo, hi) = bbox_opts(visuals, reference, o);
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
        let step = 10f64.powf((ext / 4.0).log10().floor());
        let zg = lo[2].min(0.0);
        let n = ((ext * 1.5) / step).ceil().min(60.0) as i32;
        let gc = if dark {
            Color32::from_rgba_unmultiplied(255, 255, 255, 16)
        } else {
            Color32::from_rgba_unmultiplied(0, 0, 0, 22)
        };
        let cx = (o.target[0] / step).round() * step;
        let cy = (o.target[1] / step).round() * step;
        for i in -n..=n {
            let x = cx + i as f64 * step;
            let y = cy + i as f64 * step;
            sc.line(&[[x, cy - n as f64 * step, zg], [x, cy + n as f64 * step, zg]], Stroke::new(1.0, gc));
            sc.line(&[[cx - n as f64 * step, y, zg], [cx + n as f64 * step, y, zg]], Stroke::new(1.0, gc));
        }
        let al = step;
        sc.line(&[[0.0; 3], [al, 0.0, 0.0]], Stroke::new(2.0, Color32::from_rgb(220, 70, 70)));
        sc.line(&[[0.0; 3], [0.0, al, 0.0]], Stroke::new(2.0, Color32::from_rgb(70, 190, 70)));
        sc.line(&[[0.0; 3], [0.0, 0.0, al]], Stroke::new(2.0, Color32::from_rgb(80, 120, 230)));

        // field ranges
        let mut dmax: f32 = 1e-12;
        for (a, b) in snap.nodes.iter().zip(reference.nodes.iter()) {
            dmax = dmax.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
        }
        for (ma, mb) in snap.mp.iter().zip(reference.mp.iter()) {
            for (a, b) in ma.iter().zip(mb.iter()) {
                dmax = dmax.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
            }
        }
        let smax = snap.stress.iter().flatten().cloned().fold(1e-12f32, f32::max);
        let emax = snap.efield.iter().flatten().cloned().filter(|v| v.is_finite()).fold(1e-30f32, f32::max);
        let pmax = snap.plastic.iter().flatten().cloned().filter(|v| v.is_finite()).fold(1e-12f32, f32::max);
        let (mut flo, mut fhi) = snap
            .field
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
        for v in visuals {
            if let Visual::Mesh { src: NodeSrc::Mp(m), nodes, scalar: true, .. } = v
                && let Some(mp) = snap.mp.get(*m)
            {
                for &raw_id in nodes.iter() {
                    if let Some(p) = mp.get(raw_id.max(0) as usize)
                        && p[3].is_finite()
                    {
                        flo = flo.min(p[3]);
                        fhi = fhi.max(p[3]);
                    }
                }
            }
        }
        let has_t = visuals.iter().any(|v| {
            matches!(
                v,
                Visual::Mesh { src: NodeSrc::Mp(m), scalar: false, .. }
                    if snap.mp.get(*m).is_some_and(|mp| mp.iter().any(|p| p[3].is_finite() && p[3] != 0.0))
            )
        });
        let field = o.field;

        // the legend of the field coloring (the last mesh that sets one wins, displacement only if none)
        let mut legend: Option<(&'static str, f32, f32)> = None;
        if o.values.is_none() {
            for v in visuals {
                if let Visual::Mesh { src, stress, scalar, efield, .. } = v {
                    let has_t = matches!(src, NodeSrc::Mp(_)) && !*scalar && has_t;
                    match field {
                        Field::Displacement => {
                            legend.get_or_insert(("|u| [m]", 0.0, dmax));
                        }
                        Field::Stress if stress.is_some() => legend = Some(("σ_vM [Pa]", 0.0, smax)),
                        Field::Temperature if has_t => legend = Some(("T [K]", o.t_range.0, o.t_range.1)),
                        Field::EField if efield.is_some() => legend = Some(("|E| [V/m]", 0.0, emax)),
                        Field::Plastic if stress.is_some() => legend = Some(("ε_p,eq [-]", 0.0, pmax)),
                        Field::Scalar if *scalar && fhi > flo => legend = Some(("\u{1}field", flo, fhi)),
                        _ => {}
                    }
                }
            }
        }
        // bodies sharing a component and a name (granular beds) are labelled once
        let label_ok: Vec<bool> = if o.show_names {
            let mut named: HashSet<(u32, &str)> = HashSet::new();
            visuals
                .iter()
                .map(|v| match v {
                    Visual::Body { comp, name, .. } | Visual::GearMesh { comp, name, .. } => {
                        named.insert((*comp, name.as_str()))
                    }
                    _ => true,
                })
                .collect()
        } else {
            vec![false; visuals.len()]
        };
        let dyn_terrain_comps: HashSet<u32> = visuals
            .iter()
            .filter_map(|v| match v {
                Visual::Terrain { comp, dynamic: Some(_), .. } => Some(*comp),
                _ => None,
            })
            .collect();
        let (body_sizes, fallback_body_size) = cache.body_sizes(visuals, reference);
        let ctx = Ctx {
            cache,
            cam,
            visuals,
            snap,
            reference,
            o,
            dark,
            tc,
            body_sizes,
            fallback_body_size,
            dmax,
            smax,
            emax,
            pmax,
            flo,
            fhi,
            has_t,
            highlight: o.highlight.iter().copied().collect(),
            fixed: o.comp_colors.iter().copied().collect(),
            label_ok,
            dyn_terrain_comps,
        };
        par_build(&mut sc, visuals.len(), 8, |sc, i| ctx.visual(sc, i));

        sc.comp = u32::MAX;
        sc.blend = true;
        for (verts, tris, cols, shade) in o.surfaces.iter() {
            // Unshaded surface layers are result cut/slice planes: they never cast shadows.
            sc.no_shadow = !*shade;
            par_build(&mut sc, tris.len(), 8192, |sc, ti| {
                let t = tris[ti];
                let c = t.map(|k| cols.get(k as usize).copied().unwrap_or(Color32::TRANSPARENT));
                if c.iter().any(|x| x.a() == 0) {
                    return;
                }
                let v = t.map(|k| verts[k as usize]);
                if *shade {
                    let n = cross(sub(v[1], v[0]), sub(v[2], v[0]));
                    sc.tri_smooth(v, [n; 3], c);
                } else {
                    sc.tri_raw(v, c);
                }
            });
        }
        sc.no_shadow = false;
        let prev_mesh_blend = sc.blend;
        for (verts, tris, cols, nrm) in o.meshes.iter() {
            sc.blend = cols.iter().any(|c| c.a() < 255);
            par_build(&mut sc, tris.len(), 8192, |sc, ti| {
                let t = tris[ti];
                let c = t.map(|k| cols.get(k as usize).copied().unwrap_or(Color32::TRANSPARENT));
                if c.iter().any(|x| x.a() == 0) {
                    return;
                }
                let v = t.map(|k| verts[k as usize]);
                let n = if nrm.len() == verts.len() {
                    t.map(|k| nrm[k as usize])
                } else {
                    [cross(sub(v[1], v[0]), sub(v[2], v[0])); 3]
                };
                sc.tri_smooth(v, n, c);
            });
        }
        sc.blend = prev_mesh_blend;
        // streamlines and arrows arrive as thousands of segments: projected in parallel chunks
        par_build(&mut sc, o.lines3d.len(), 4096, |sc, k| {
            let (a, b, c) = &o.lines3d[k];
            sc.line(&[*a, *b], Stroke::new(1.5, *c));
        });
        for (pts, c, w) in o.polylines.iter() {
            sc.line(pts, Stroke::new(*w, *c));
        }
        par_build(&mut sc, o.dots.len(), 8192, |sc, k| {
            let (p, c, d) = &o.dots[k];
            sc.line(&[*p, *p], Stroke::new(*d, *c));
        });
        // spheres of a physical size: analytic sphere, a small octahedron where it reaches the near plane
        let emit_sphere_slice = |sc: &mut RenderScene, slice: &[([f64; 3], f32, Color32)]| {
            par_build(sc, slice.len(), 2048, |sc, k| {
                let (p, rad, col) = &slice[k];
                let (c, r) = (*p, (*rad as f64).max(1e-9));
                if sc.sphere(c, r, [1.0, 0.0, 0.0, 0.0], [*col; 2]) {
                    return;
                }
                let px = [c[0] + r, c[1], c[2]];
                let nx = [c[0] - r, c[1], c[2]];
                let py = [c[0], c[1] + r, c[2]];
                let ny = [c[0], c[1] - r, c[2]];
                let pz = [c[0], c[1], c[2] + r];
                let nz = [c[0], c[1], c[2] - r];
                for (a, b) in [(px, py), (py, nx), (nx, ny), (ny, px)] {
                    sc.tri(a, b, pz, *col, true);
                    sc.tri(b, a, nz, *col, true);
                }
            });
        };
        if !o.spheres.is_empty() {
            emit_sphere_slice(&mut sc, o.spheres);
        }
        for batch in o.sphere_batches {
            if !batch.is_empty() {
                emit_sphere_slice(&mut sc, batch.as_slice());
            }
        }
        if let Some(cad) = o.cad_preview {
            let m = cad.mesh;
            let pick_faces = matches!(cad.pick_mode, None | Some(PickEntityKind::Face));
            let pick_edges = matches!(cad.pick_mode, Some(PickEntityKind::Edge));
            let hl_faces: HashSet<u32> = cad.highlight_faces.iter().copied().collect();
            let hl_edges: HashSet<u32> = cad.highlight_edges.iter().copied().collect();
            let hl_verts: HashSet<u32> = cad.highlight_vertices.iter().copied().collect();
            let face_cols: HashMap<u32, Color32> = cad.face_colors.iter().copied().collect();
            if !m.tris.is_empty() && !m.verts.is_empty() {
                // Vertices at the same position count as one, so that a surface delivered as separate
                // triangles is smooth shaded like an indexed one.
                let mut first: HashMap<[u64; 3], u32> = HashMap::with_capacity(m.verts.len());
                let canon: Vec<u32> = m
                    .verts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| *first.entry(p.map(|x| (x + 0.0).to_bits())).or_insert(i as u32))
                    .collect();
                let welded: Vec<[u32; 3]> =
                    m.tris.iter().map(|t| t.map(|k| canon.get(k as usize).copied().unwrap_or(k))).collect();
                let adj = adjacency(m.verts.len(), &welded);
                let fnorm: Vec<[f64; 3]> = m
                    .tris
                    .iter()
                    .map(|t| {
                        cross(
                            sub(m.verts[t[1] as usize], m.verts[t[0] as usize]),
                            sub(m.verts[t[2] as usize], m.verts[t[0] as usize]),
                        )
                    })
                    .collect();
                let funit: Vec<[f64; 3]> = fnorm.iter().map(|n| norm(*n)).collect();
                for (ti, t) in m.tris.iter().enumerate() {
                    let fid = m.face_ids.get(ti).copied().unwrap_or(0);
                    sc.comp = if pick_faces { PickSubId::new(PickEntityKind::Face, fid).pack() } else { u32::MAX };
                    let col = if hl_faces.contains(&fid) {
                        HL_COL
                    } else {
                        face_cols.get(&fid).copied().unwrap_or(cad.base_color)
                    };
                    let ni = funit[ti];
                    let cn = welded[ti].map(|k| {
                        let mut acc = [0.0; 3];
                        if let (Some(a), Some(b)) = (adj.start.get(k as usize), adj.start.get(k as usize + 1)) {
                            for &j in &adj.list[*a as usize..*b as usize] {
                                let jfid = m.face_ids.get(j as usize).copied().unwrap_or(0);
                                if jfid == fid && dot(ni, funit[j as usize]) > 0.76 {
                                    acc = add(acc, fnorm[j as usize]);
                                }
                            }
                        }
                        if dot(acc, acc) > 0.0 { norm(acc) } else { ni }
                    });
                    sc.tri_smooth(t.map(|k| m.verts[k as usize]), cn, [col; 3]);
                }
            }
            sc.comp = u32::MAX;
            if cad.show_edges && !m.edge_segs.is_empty() {
                // thin dark outlines on solids, as CAD draws them; wireframes are drawn in the part color
                let edge_col = Color32::from_rgb(35, 40, 50);
                let base_w = if m.tris.is_empty() { 2.6 } else { 1.1 };
                for (si, seg) in m.edge_segs.iter().enumerate() {
                    let (Some(&a), Some(&b)) = (m.edge_pts.get(seg[0] as usize), m.edge_pts.get(seg[1] as usize))
                    else {
                        continue;
                    };
                    let eid = m.edge_ids.get(si).copied().unwrap_or(0);
                    let hl = hl_edges.contains(&eid);
                    let c = if hl {
                        HL_COL
                    } else if m.tris.is_empty() {
                        cad.base_color
                    } else {
                        edge_col
                    };
                    let w = if hl { base_w + 1.4 } else { base_w };
                    let pid = if pick_edges { PickSubId::new(PickEntityKind::Edge, eid).pack() } else { u32::MAX };
                    sc.line_id(&[a, b], Stroke::new(w, c), pid);
                }
            }
            if cad.show_vertices {
                let vcol = if dark { Color32::from_rgb(160, 200, 255) } else { Color32::from_rgb(45, 95, 190) };
                for (vi, &p) in m.vertices.iter().enumerate() {
                    let hl = hl_verts.contains(&(vi as u32));
                    let c = if hl { HL_COL } else { vcol };
                    let w = if hl { 8.0 } else { 5.0 };
                    sc.line(&[p, p], Stroke::new(w, c));
                }
            }
        }
        if let Some(m3d) = o.mag_3d
            && !m3d.domains.is_empty()
        {
            let show_mag_surf = o.mag3d.show_surface && (o.field == Field::MagB || visuals.is_empty());
            if show_mag_surf
                || o.mag3d.show_slice
                || o.mag3d.show_vectors
                || o.mag3d.show_streamlines
                || o.mag3d.show_isosurface
            {
                if let Some(ml) = append_mag3d(&mut sc, o, m3d, o.mag_3d_frame, o.mag_3d_phase, show_mag_surf)
                    && legend.is_none()
                {
                    legend = Some(ml);
                }
            }
        }
        sc.legend = legend;
        sc
    }
}

fn append_mag3d(
    sc: &mut RenderScene,
    opts: &SceneOpts,
    m3d: &omp_core::mag::viz::Mag3dViz,
    frame_idx: usize,
    phase_rad: Option<f32>,
    show_surf: bool,
) -> Option<(&'static str, f32, f32)> {
    let mag = &opts.mag3d;
    let field = mag.field;
    fn qfield_of(fr: &omp_core::mag::viz::Mag3dFrame, field: Mag3dField) -> &omp_core::cfd::viz::QField {
        match field {
            Mag3dField::BMag => &fr.b_mag,
            Mag3dField::Bx => &fr.bx,
            Mag3dField::By => &fr.by,
            Mag3dField::Bz => &fr.bz,
            Mag3dField::HMag => &fr.h_mag,
            Mag3dField::Hx => &fr.hx,
            Mag3dField::Hy => &fr.hy,
            Mag3dField::Hz => &fr.hz,
            Mag3dField::JMag => &fr.j_mag,
            Mag3dField::LossDensity => &fr.loss_density,
            Mag3dField::EnergyDensity => &fr.energy_density,
            Mag3dField::Phi => &fr.phi,
        }
    }
    let harm_sc = if mag.animate_harmonic { phase_rad.map(|th| th.sin_cos()) } else { None };
    let decode_harm_comp = |re_q: &omp_core::cfd::viz::QField, im_q: &omp_core::cfd::viz::QField| -> Vec<f32> {
        let re = re_q.decode();
        if let Some((sin_t, cos_t)) = harm_sc
            && !im_q.is_empty()
        {
            let im = im_q.decode();
            re.iter().enumerate().map(|(i, &r)| r * cos_t - im.get(i).copied().unwrap_or(0.0) * sin_t).collect()
        } else {
            re
        }
    };

    let mut f_lo = f32::INFINITY;
    let mut f_hi = f32::NEG_INFINITY;
    let mut bmax = 0.0f32;
    for (di, d) in m3d.domains.iter().enumerate() {
        if let Some(ad) = mag.active_domain
            && ad < m3d.domains.len()
            && di != ad
        {
            continue;
        }
        if mag.global_range {
            for fr in &d.frames {
                let qf = qfield_of(fr, field);
                if !qf.is_empty() {
                    f_lo = f_lo.min(qf.lo);
                    f_hi = f_hi.max(qf.hi);
                }
                bmax = bmax.max(fr.b_mag.hi);
            }
        } else if let Some(fr) = d.frames.get(frame_idx).or_else(|| d.frames.last()) {
            let qf = qfield_of(fr, field);
            if !qf.is_empty() {
                f_lo = f_lo.min(qf.lo);
                f_hi = f_hi.max(qf.hi);
            }
            bmax = bmax.max(fr.b_mag.hi);
        }
    }
    if !bmax.is_finite() || bmax <= 0.0 {
        bmax = 1e-6;
    }
    let (lo, hi) = if !f_lo.is_finite() || !f_hi.is_finite() {
        (0.0, 1e-6)
    } else if field.signed() {
        let m = f_lo.abs().max(f_hi.abs()).max(1e-12);
        (-m, m)
    } else {
        let lo = f_lo.min(0.0);
        let hi = f_hi.max(lo + 1e-12);
        (lo, hi)
    };
    let inv_span = 1.0 / (hi - lo).max(1e-12);
    let cm_a = |v: f32, a: u8| -> Color32 {
        let t = ((v - lo) * inv_span).clamp(0.0, 1.0);
        let c = match opts.cmap {
            Some(cmap) => apply_cmap(Some(cmap), t),
            None if field.signed() => {
                let [r, g, b] =
                    omp_core::colormap::eval_rgb(omp_core::colormap::Colormap::Diverging, 0.08 + 0.84 * t as f64);
                Color32::from_rgb(r, g, b)
            }
            None => colormap(t),
        };
        let [r, g, b, _] = c.to_srgba_unmultiplied();
        Color32::from_rgba_unmultiplied(r, g, b, a)
    };

    sc.comp = u32::MAX;
    let is_nodal = field == Mag3dField::Phi;
    for dom in &m3d.domains {
        let Some(fr) = dom.frames.get(frame_idx).or_else(|| dom.frames.last()) else { continue };
        if dom.verts.is_empty() || dom.tets.is_empty() {
            continue;
        }
        let qf = qfield_of(fr, field);
        let has_im_b = harm_sc.is_some()
            && fr.freq.is_some()
            && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.bz_im.is_empty());
        let vals = if has_im_b && field == Mag3dField::Bx {
            decode_harm_comp(&fr.bx, &fr.bx_im)
        } else if has_im_b && field == Mag3dField::By {
            decode_harm_comp(&fr.by, &fr.by_im)
        } else if has_im_b && field == Mag3dField::Bz {
            decode_harm_comp(&fr.bz, &fr.bz_im)
        } else if qf.is_empty() {
            if is_nodal { vec![0.0f32; dom.verts.len()] } else { vec![0.0f32; dom.tets.len()] }
        } else {
            qf.decode()
        };
        let b_tet = if !fr.b_mag.is_empty() { fr.b_mag.decode() } else { vec![] };

        let mut dlo = [f64::INFINITY; 3];
        let mut dhi = [f64::NEG_INFINITY; 3];
        for p in &dom.verts {
            for ax in 0..3 {
                dlo[ax] = dlo[ax].min(p[ax] as f64);
                dhi[ax] = dhi[ax].max(p[ax] as f64);
            }
        }
        let ext = (dhi[0] - dlo[0]).max(dhi[1] - dlo[1]).max(dhi[2] - dlo[2]).max(1e-4);

        // 1. Surface heatmap
        if show_surf && !dom.surf_tris.is_empty() {
            let mut v_non_air = vec![false; dom.verts.len()];
            let has_non_air = dom.region_names.iter().any(|n| {
                let ln = n.to_ascii_lowercase();
                !ln.contains("air") && !ln.contains("vacuum")
            });
            let v_val: Vec<f32> = if is_nodal {
                for (ti, t) in dom.tets.iter().enumerate() {
                    let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
                    let is_air = dom.region_names.get(rid).is_some_and(|n| {
                        let ln = n.to_ascii_lowercase();
                        ln.contains("air") || ln.contains("vacuum")
                    });
                    if !is_air {
                        for &vi in t {
                            if let Some(slot) = v_non_air.get_mut(vi as usize) {
                                *slot = true;
                            }
                        }
                    }
                }
                vals.clone()
            } else {
                let mut v_sum = vec![0.0f32; dom.verts.len()];
                let mut v_cnt = vec![0u32; dom.verts.len()];
                for (ti, t) in dom.tets.iter().enumerate() {
                    let val = vals.get(ti).copied().unwrap_or(0.0);
                    let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
                    let is_air = dom.region_names.get(rid).is_some_and(|n| {
                        let ln = n.to_ascii_lowercase();
                        ln.contains("air") || ln.contains("vacuum")
                    });
                    for &vi in t {
                        let idx = vi as usize;
                        if idx < v_sum.len() {
                            v_sum[idx] += val;
                            v_cnt[idx] += 1;
                            if !is_air {
                                v_non_air[idx] = true;
                            }
                        }
                    }
                }
                v_sum.iter().zip(&v_cnt).map(|(&s, &c)| if c > 0 { s / c as f32 } else { 0.0 }).collect()
            };
            let alpha = if mag.show_slice { 150 } else { 255 };
            sc.blend = alpha < 255;
            for st in &dom.surf_tris {
                let idx = [st[0] as usize, st[1] as usize, st[2] as usize];
                if idx.iter().any(|&i| i >= dom.verts.len() || i >= v_val.len()) {
                    continue;
                }
                if mag.skip_air_surface && has_non_air && !idx.iter().any(|&i| v_non_air[i]) {
                    continue;
                }
                let v = idx.map(|i| [dom.verts[i][0] as f64, dom.verts[i][1] as f64, dom.verts[i][2] as f64]);
                let n = cross(sub(v[1], v[0]), sub(v[2], v[0]));
                let cols = idx.map(|i| cm_a(v_val[i], alpha));
                sc.tri_smooth(v, [n; 3], cols);
            }
        }

        // 2. Axis-aligned cut slice plane across tets (result slice: never casts shadows)
        if mag.show_slice {
            let ax = mag.slice_axis.min(2);
            let cut = dlo[ax] + (mag.slice_pos.clamp(0.01, 0.99) as f64) * (dhi[ax] - dlo[ax]);
            let alpha = (mag.slice_alpha.clamp(0.05, 1.0) * 255.0).round() as u8;
            sc.blend = alpha < 255;
            sc.no_shadow = true;
            let mut normal = [0.0f64; 3];
            normal[ax] = 1.0;

            for (ti, t) in dom.tets.iter().enumerate() {
                let pts = [0, 1, 2, 3].map(|k| {
                    let p = dom.verts[t[k] as usize];
                    [p[0] as f64, p[1] as f64, p[2] as f64]
                });
                let ds = pts.map(|p| p[ax] - cut);
                let mut neg = [0usize; 4];
                let mut pos = [0usize; 4];
                let (mut nn, mut np) = (0usize, 0usize);
                for (k, &d) in ds.iter().enumerate() {
                    if d < 0.0 {
                        neg[nn] = k;
                        nn += 1;
                    } else {
                        pos[np] = k;
                        np += 1;
                    }
                }
                if nn == 0 || np == 0 {
                    continue;
                }
                let lerp_edge = |i: usize, j: usize| -> ([f64; 3], Color32) {
                    let den = ds[j] - ds[i];
                    let s = if den.abs() > 1e-18 { (-ds[i] / den).clamp(0.0, 1.0) } else { 0.5 };
                    let pt = add(pts[i], scale(sub(pts[j], pts[i]), s));
                    let val = if is_nodal {
                        let vi = vals.get(t[i] as usize).copied().unwrap_or(0.0);
                        let vj = vals.get(t[j] as usize).copied().unwrap_or(0.0);
                        vi + (s as f32) * (vj - vi)
                    } else {
                        vals.get(ti).copied().unwrap_or(0.0)
                    };
                    (pt, cm_a(val, alpha))
                };
                if nn == 1 && np == 3 {
                    let a = neg[0];
                    let e0 = lerp_edge(a, pos[0]);
                    let e1 = lerp_edge(a, pos[1]);
                    let e2 = lerp_edge(a, pos[2]);
                    sc.tri_smooth([e0.0, e1.0, e2.0], [normal; 3], [e0.1, e1.1, e2.1]);
                } else if nn == 3 && np == 1 {
                    let a = pos[0];
                    let e0 = lerp_edge(a, neg[0]);
                    let e1 = lerp_edge(a, neg[1]);
                    let e2 = lerp_edge(a, neg[2]);
                    sc.tri_smooth([e0.0, e1.0, e2.0], [normal; 3], [e0.1, e1.1, e2.1]);
                } else if nn == 2 && np == 2 {
                    let q0 = lerp_edge(neg[0], pos[0]);
                    let q1 = lerp_edge(neg[0], pos[1]);
                    let q2 = lerp_edge(neg[1], pos[1]);
                    let q3 = lerp_edge(neg[1], pos[0]);
                    sc.tri_smooth([q0.0, q1.0, q2.0], [normal; 3], [q0.1, q1.1, q2.1]);
                    sc.tri_smooth([q0.0, q2.0, q3.0], [normal; 3], [q0.1, q2.1, q3.1]);
                }
            }
        }

        sc.no_shadow = false;

        // 3. 3D |B| marching-tetrahedra isosurface(s) colored by field value
        if mag.show_isosurface && b_tet.len() >= dom.tets.len() {
            let mut b_sum = vec![0.0f32; dom.verts.len()];
            let mut b_cnt = vec![0u32; dom.verts.len()];
            for (ti, t) in dom.tets.iter().enumerate() {
                let bv = b_tet[ti];
                for &vi in t {
                    let idx = vi as usize;
                    if idx < b_sum.len() {
                        b_sum[idx] += bv;
                        b_cnt[idx] += 1;
                    }
                }
            }
            let b_node: Vec<f32> =
                b_sum.iter().zip(&b_cnt).map(|(&s, &c)| if c > 0 { s / c as f32 } else { 0.0 }).collect();
            let levels: Vec<f32> = if mag.iso_levels <= 1 {
                vec![mag.iso_frac.clamp(0.02, 0.98)]
            } else {
                let n = mag.iso_levels.clamp(2, 12);
                (0..n).map(|k| 0.15 + 0.70 * (k as f32 / (n - 1) as f32)).collect()
            };
            let prev_iso_blend = sc.blend;
            let base_alpha = mag.iso_alpha.clamp(0.1, 1.0);
            for iso_frac in levels.iter().copied() {
                let iso_val = iso_frac * bmax;
                let level_alpha = if levels.len() > 1 {
                    (base_alpha * (0.45 + 0.55 * iso_frac)).clamp(0.10, 1.0)
                } else {
                    base_alpha
                };
                let alpha = (level_alpha * 255.0).round() as u8;
                let iso_col = if field == Mag3dField::BMag {
                    cm_a(iso_val, alpha)
                } else {
                    let c = colormap(iso_frac);
                    let [r, g, b, _] = c.to_srgba_unmultiplied();
                    Color32::from_rgba_unmultiplied(r, g, b, alpha)
                };
                sc.blend = alpha < 255;

                for t in &dom.tets {
                    let idxs = [t[0] as usize, t[1] as usize, t[2] as usize, t[3] as usize];
                    if idxs.iter().any(|&i| i >= dom.verts.len() || i >= b_node.len()) {
                        continue;
                    }
                    let ds = idxs.map(|i| (b_node[i] - iso_val) as f64);
                    let mut neg = [0usize; 4];
                    let mut pos = [0usize; 4];
                    let (mut nn, mut np) = (0usize, 0usize);
                    for (k, &d) in ds.iter().enumerate() {
                        if d < 0.0 {
                            neg[nn] = k;
                            nn += 1;
                        } else {
                            pos[np] = k;
                            np += 1;
                        }
                    }
                    if nn == 0 || np == 0 {
                        continue;
                    }
                    let pts = idxs.map(|i| {
                        let p = dom.verts[i];
                        [p[0] as f64, p[1] as f64, p[2] as f64]
                    });
                    // Outward orientation points from higher |B| (pos) toward lower |B| (neg)
                    let mut c_neg = [0.0; 3];
                    for &k in &neg[..nn] {
                        c_neg = add(c_neg, scale(pts[k], 1.0 / nn as f64));
                    }
                    let mut c_pos = [0.0; 3];
                    for &k in &pos[..np] {
                        c_pos = add(c_pos, scale(pts[k], 1.0 / np as f64));
                    }
                    let out_dir = sub(c_neg, c_pos);
                    let lerp_pt = |i: usize, j: usize| -> [f64; 3] {
                        let den = ds[j] - ds[i];
                        let s = if den.abs() > 1e-18 { (-ds[i] / den).clamp(0.0, 1.0) } else { 0.5 };
                        add(pts[i], scale(sub(pts[j], pts[i]), s))
                    };
                    let mut emit_iso_tri = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]| {
                        let mut n = cross(sub(p1, p0), sub(p2, p0));
                        if dot(n, out_dir) < 0.0 {
                            n = scale(n, -1.0);
                        }
                        sc.tri_smooth([p0, p1, p2], [n; 3], [iso_col; 3]);
                    };
                    if nn == 1 && np == 3 {
                        let a = neg[0];
                        emit_iso_tri(lerp_pt(a, pos[0]), lerp_pt(a, pos[1]), lerp_pt(a, pos[2]));
                    } else if nn == 3 && np == 1 {
                        let a = pos[0];
                        emit_iso_tri(lerp_pt(a, neg[0]), lerp_pt(a, neg[1]), lerp_pt(a, neg[2]));
                    } else if nn == 2 && np == 2 {
                        let q0 = lerp_pt(neg[0], pos[0]);
                        let q1 = lerp_pt(neg[0], pos[1]);
                        let q2 = lerp_pt(neg[1], pos[1]);
                        let q3 = lerp_pt(neg[1], pos[0]);
                        emit_iso_tri(q0, q1, q2);
                        emit_iso_tri(q0, q2, q3);
                    }
                }
            }
            sc.blend = prev_iso_blend;
        }

        let need_b_vec = ((mag.show_vectors && !mag.vector_h) || mag.show_streamlines)
            && !fr.bx.is_empty()
            && !fr.by.is_empty()
            && !fr.bz.is_empty()
            && b_tet.len() >= dom.tets.len();
        let b_vecs = if need_b_vec {
            if has_im_b {
                Some((
                    decode_harm_comp(&fr.bx, &fr.bx_im),
                    decode_harm_comp(&fr.by, &fr.by_im),
                    decode_harm_comp(&fr.bz, &fr.bz_im),
                ))
            } else {
                Some((fr.bx.decode(), fr.by.decode(), fr.bz.decode()))
            }
        } else {
            None
        };
        let h_vecs = if mag.show_vectors && mag.vector_h && !fr.hx.is_empty() && !fr.hy.is_empty() && !fr.hz.is_empty()
        {
            let hx = fr.hx.decode();
            let hy = fr.hy.decode();
            let hz = fr.hz.decode();
            let hmax = fr.h_mag.hi.max(1e-6);
            Some((hx, hy, hz, hmax))
        } else {
            None
        };
        let b_color = |bm: f32, alpha: u8| -> Color32 {
            if field == Mag3dField::BMag {
                cm_a(bm, alpha)
            } else {
                let t = (bm / bmax).clamp(0.0, 1.0);
                let c = colormap(t);
                let [r, g, b, _] = c.to_srgba_unmultiplied();
                Color32::from_rgba_unmultiplied(r, g, b, alpha)
            }
        };

        // 4. 3D B or H vector glyphs
        if mag.show_vectors {
            let step = (dom.tets.len() / mag.max_vectors.max(1)).max(1);
            let arrow_len = ext * 0.065;
            if let Some((ref hx, ref hy, ref hz, hmax)) = h_vecs {
                for (ti, t) in dom.tets.iter().enumerate().step_by(step) {
                    let hm = (hx[ti] * hx[ti] + hy[ti] * hy[ti] + hz[ti] * hz[ti]).sqrt();
                    if hm < 0.02 * hmax {
                        continue;
                    }
                    let mut c = [0.0f64; 3];
                    for &vi in t {
                        let p = dom.verts[vi as usize];
                        c[0] += p[0] as f64 * 0.25;
                        c[1] += p[1] as f64 * 0.25;
                        c[2] += p[2] as f64 * 0.25;
                    }
                    let dir = [hx[ti] as f64 / hm as f64, hy[ti] as f64 / hm as f64, hz[ti] as f64 / hm as f64];
                    let l = arrow_len * (0.35 + 0.65 * (hm / hmax).sqrt() as f64);
                    let tip = add(c, scale(dir, l));
                    let col = if field == Mag3dField::HMag {
                        cm_a(hm, 235)
                    } else {
                        let tc = colormap((hm / hmax).clamp(0.0, 1.0));
                        let [r, g, b, _] = tc.to_srgba_unmultiplied();
                        Color32::from_rgba_unmultiplied(r, g, b, 235)
                    };
                    sc.line(&[c, tip], Stroke::new(1.5, col));
                    let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    let ortho = norm(cross(dir, up));
                    let head_b = sub(tip, scale(dir, l * 0.28));
                    let w = l * 0.14;
                    sc.line(&[tip, add(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                    sc.line(&[tip, sub(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                }
            } else if let Some((ref bx, ref by, ref bz)) = b_vecs {
                for (ti, t) in dom.tets.iter().enumerate().step_by(step) {
                    let bm =
                        if has_im_b { (bx[ti] * bx[ti] + by[ti] * by[ti] + bz[ti] * bz[ti]).sqrt() } else { b_tet[ti] };
                    if bm < 0.02 * bmax {
                        continue;
                    }
                    let mut c = [0.0f64; 3];
                    for &vi in t {
                        let p = dom.verts[vi as usize];
                        c[0] += p[0] as f64 * 0.25;
                        c[1] += p[1] as f64 * 0.25;
                        c[2] += p[2] as f64 * 0.25;
                    }
                    let dir = [bx[ti] as f64 / bm as f64, by[ti] as f64 / bm as f64, bz[ti] as f64 / bm as f64];
                    let l = arrow_len * (0.35 + 0.65 * (bm / bmax).sqrt() as f64);
                    let tip = add(c, scale(dir, l));
                    let col = b_color(bm, 235);
                    sc.line(&[c, tip], Stroke::new(1.5, col));
                    let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    let ortho = norm(cross(dir, up));
                    let head_b = sub(tip, scale(dir, l * 0.28));
                    let w = l * 0.14;
                    sc.line(&[tip, add(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                    sc.line(&[tip, sub(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                }
            }
        }

        // 5. 3D RK4 B-field streamlines (seeded around magnets/coils/cores or domain box)
        if mag.show_streamlines
            && let Some((ref bx, ref by, ref bz)) = b_vecs
        {
            // Smooth vertex-averaged B field for C0 barycentric interpolation inside tets
            let nv = dom.verts.len();
            let mut bn = vec![[0.0f64; 3]; nv];
            let mut bc = vec![0u32; nv];
            for (ti, t) in dom.tets.iter().enumerate() {
                let b = [bx[ti] as f64, by[ti] as f64, bz[ti] as f64];
                for &vi in t {
                    let idx = vi as usize;
                    if idx < nv {
                        bn[idx][0] += b[0];
                        bn[idx][1] += b[1];
                        bn[idx][2] += b[2];
                        bc[idx] += 1;
                    }
                }
            }
            for i in 0..nv {
                if bc[i] > 0 {
                    let inv = 1.0 / bc[i] as f64;
                    bn[i][0] *= inv;
                    bn[i][1] *= inv;
                    bn[i][2] *= inv;
                }
            }

            // Uniform 12×12×12 spatial hash over domain AABB for fast point-in-tet lookup
            const GN: usize = 12;
            let span = [(dhi[0] - dlo[0]).max(1e-9), (dhi[1] - dlo[1]).max(1e-9), (dhi[2] - dlo[2]).max(1e-9)];
            let cell_idx = |x: f64, lo: f64, sp: f64| -> usize {
                (((x - lo) / sp) * (GN as f64)).floor().clamp(0.0, (GN - 1) as f64) as usize
            };
            let mut grid: Vec<Vec<usize>> = vec![Vec::new(); GN * GN * GN];
            for (ti, t) in dom.tets.iter().enumerate() {
                let mut tlo = [f64::INFINITY; 3];
                let mut thi = [f64::NEG_INFINITY; 3];
                for &vi in t {
                    let p = dom.verts[vi as usize];
                    for ax in 0..3 {
                        tlo[ax] = tlo[ax].min(p[ax] as f64);
                        thi[ax] = thi[ax].max(p[ax] as f64);
                    }
                }
                let ix0 = cell_idx(tlo[0], dlo[0], span[0]);
                let ix1 = cell_idx(thi[0], dlo[0], span[0]);
                let iy0 = cell_idx(tlo[1], dlo[1], span[1]);
                let iy1 = cell_idx(thi[1], dlo[1], span[1]);
                let iz0 = cell_idx(tlo[2], dlo[2], span[2]);
                let iz1 = cell_idx(thi[2], dlo[2], span[2]);
                for iz in iz0..=iz1 {
                    for iy in iy0..=iy1 {
                        for ix in ix0..=ix1 {
                            grid[(iz * GN + iy) * GN + ix].push(ti);
                        }
                    }
                }
            }

            let eval_in_tet = |ti: usize, p: [f64; 3]| -> Option<[f64; 3]> {
                let t = dom.tets[ti];
                let v0 = dom.verts[t[0] as usize];
                let v1 = dom.verts[t[1] as usize];
                let v2 = dom.verts[t[2] as usize];
                let v3 = dom.verts[t[3] as usize];
                let p0 = [v0[0] as f64, v0[1] as f64, v0[2] as f64];
                let e1 = [v1[0] as f64 - p0[0], v1[1] as f64 - p0[1], v1[2] as f64 - p0[2]];
                let e2 = [v2[0] as f64 - p0[0], v2[1] as f64 - p0[1], v2[2] as f64 - p0[2]];
                let e3 = [v3[0] as f64 - p0[0], v3[1] as f64 - p0[1], v3[2] as f64 - p0[2]];
                let det = dot(e1, cross(e2, e3));
                if det.abs() < 1e-24 {
                    return None;
                }
                let inv = 1.0 / det;
                let dp = sub(p, p0);
                let w1 = dot(dp, cross(e2, e3)) * inv;
                let w2 = dot(e1, cross(dp, e3)) * inv;
                let w3 = dot(e1, cross(e2, dp)) * inv;
                let w0 = 1.0 - w1 - w2 - w3;
                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 || w3 < -1e-3 {
                    return None;
                }
                let b0 = bn[t[0] as usize];
                let b1 = bn[t[1] as usize];
                let b2 = bn[t[2] as usize];
                let b3 = bn[t[3] as usize];
                Some([
                    w0 * b0[0] + w1 * b1[0] + w2 * b2[0] + w3 * b3[0],
                    w0 * b0[1] + w1 * b1[1] + w2 * b2[1] + w3 * b3[1],
                    w0 * b0[2] + w1 * b1[2] + w2 * b2[2] + w3 * b3[2],
                ])
            };

            let sample_b = |p: [f64; 3], hint: &mut Option<usize>| -> Option<[f64; 3]> {
                for ax in 0..3 {
                    if p[ax] < dlo[ax] || p[ax] > dhi[ax] {
                        return None;
                    }
                }
                if let Some(ti) = *hint
                    && let Some(b) = eval_in_tet(ti, p)
                {
                    return Some(b);
                }
                let ix = cell_idx(p[0], dlo[0], span[0]);
                let iy = cell_idx(p[1], dlo[1], span[1]);
                let iz = cell_idx(p[2], dlo[2], span[2]);
                for &ti in &grid[(iz * GN + iy) * GN + ix] {
                    if let Some(b) = eval_in_tet(ti, p) {
                        *hint = Some(ti);
                        return Some(b);
                    }
                }
                None
            };

            // Seed selection: prioritize magnets/coils/cores/non-air regions, then high-|B| tets
            let is_source_reg = |rid: usize| -> bool {
                dom.region_names.get(rid).is_some_and(|n| {
                    let ln = n.to_ascii_lowercase();
                    !ln.contains("air") && !ln.contains("vacuum")
                })
            };
            let mut cand_primary: Vec<usize> = Vec::new();
            let mut cand_fallback: Vec<usize> = Vec::new();
            for (ti, &bm) in b_tet.iter().enumerate() {
                if bm < 0.04 * bmax {
                    continue;
                }
                let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
                if is_source_reg(rid) {
                    cand_primary.push(ti);
                } else if bm >= 0.10 * bmax {
                    cand_fallback.push(ti);
                }
            }
            let pool = if cand_primary.len() >= 4 {
                &cand_primary
            } else if !cand_fallback.is_empty() {
                &cand_fallback
            } else {
                &cand_primary
            };
            let n_seeds = mag.n_streamlines.clamp(4, 120);
            let mut seeds: Vec<(usize, [f64; 3])> = Vec::with_capacity(n_seeds);
            if !pool.is_empty() {
                let stride = (pool.len() / n_seeds).max(1);
                for &ti in pool.iter().step_by(stride).take(n_seeds) {
                    let t = dom.tets[ti];
                    let mut c = [0.0f64; 3];
                    for &vi in &t {
                        let p = dom.verts[vi as usize];
                        c[0] += p[0] as f64 * 0.25;
                        c[1] += p[1] as f64 * 0.25;
                        c[2] += p[2] as f64 * 0.25;
                    }
                    seeds.push((ti, c));
                }
            }

            let ds = ext * 0.016;
            let max_steps = 85usize;
            let b_min = (0.005 * bmax as f64).max(1e-12);
            let rk4_dir = |p: [f64; 3], sgn: f64, hint: &mut Option<usize>| -> Option<([f64; 3], f64)> {
                let b = sample_b(p, hint)?;
                let bm = dot(b, b).sqrt();
                if bm < b_min {
                    return None;
                }
                Some((scale(b, sgn / bm), bm))
            };
            let trace_branch = |seed_ti: usize, seed: [f64; 3], sgn: f64| -> Vec<([f64; 3], f32)> {
                let mut pts = Vec::with_capacity(max_steps);
                let mut p = seed;
                let mut hint = Some(seed_ti);
                for step in 0..max_steps {
                    let Some((k1, bm1)) = rk4_dir(p, sgn, &mut hint) else { break };
                    if step == 0 {
                        pts.push((p, bm1 as f32));
                    }
                    let Some((k2, _)) = rk4_dir(add(p, scale(k1, 0.5 * ds)), sgn, &mut hint) else { break };
                    let Some((k3, _)) = rk4_dir(add(p, scale(k2, 0.5 * ds)), sgn, &mut hint) else { break };
                    let Some((k4, bm4)) = rk4_dir(add(p, scale(k3, ds)), sgn, &mut hint) else { break };
                    let dp = scale(add(add(k1, scale(add(k2, k3), 2.0)), k4), ds / 6.0);
                    let pn = add(p, dp);
                    pts.push((pn, bm4 as f32));
                    p = pn;
                    if step >= 8 {
                        let d_seed = sub(p, seed);
                        if dot(d_seed, d_seed) < (1.25 * ds) * (1.25 * ds) {
                            break;
                        }
                    }
                }
                pts
            };

            for (seed_ti, seed) in seeds {
                let mut bwd = trace_branch(seed_ti, seed, -1.0);
                let fwd = trace_branch(seed_ti, seed, 1.0);
                bwd.reverse();
                let mut full = bwd;
                if !full.is_empty() && !fwd.is_empty() {
                    full.extend_from_slice(&fwd[1..]);
                } else {
                    full.extend_from_slice(&fwd);
                }
                if full.len() < 2 {
                    continue;
                }
                for w in full.windows(2) {
                    let bm = 0.5 * (w[0].1 + w[1].1);
                    sc.line(&[w[0].0, w[1].0], Stroke::new(1.7, b_color(bm, 230)));
                }
                // Mid-streamline directional arrowhead along +B
                let mid = full.len() / 2;
                let p0 = full[mid - 1].0;
                let p1 = full[mid].0;
                let seg = sub(p1, p0);
                let sl = dot(seg, seg).sqrt();
                if sl > 1e-12 {
                    let dir = scale(seg, 1.0 / sl);
                    let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    let ortho = norm(cross(dir, up));
                    let hl = ext * 0.024;
                    let base = sub(p1, scale(dir, hl));
                    let col = b_color(full[mid].1, 245);
                    sc.line(&[p1, add(base, scale(ortho, hl * 0.45))], Stroke::new(1.5, col));
                    sc.line(&[p1, sub(base, scale(ortho, hl * 0.45))], Stroke::new(1.5, col));
                }
            }
        }
    }
    sc.blend = false;
    Some((field.label(), lo, hi))
}

/// Projects free-surface liquid meshes into screen-space [`ProjectedLiquids`] primitives with near-plane clipping,
/// spatial shallow-vs-deep cue, and frustum culling, ready for per-pixel GPU liquid shading or CPU software shading.
pub fn project_liquids(liquids: &[LiquidSurfaceSet], cam: &Cam) -> ProjectedLiquids {
    let mut out = ProjectedLiquids::default();
    let pack_u8x4 = |v: [f32; 4]| -> [u8; 4] {
        [
            (v[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (v[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (v[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (v[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    };
    for ls in liquids {
        if ls.tris.is_empty() || ls.verts.is_empty() {
            continue;
        }
        let style = ls.style;
        let base_sh = style.shallow_rgb();
        let deep = style.deep_rgb();
        let foam_rgb = style.foam_rgb();
        let base_alpha = (style.base_alpha() * ls.opacity).clamp(0.05, 0.98);
        let field_blend = ls.field_blend.clamp(0.0, 1.0);
        let has_field = field_blend > 1e-4 && ls.field_colors.len() == ls.verts.len();
        let has_nrm = ls.normals.len() == ls.verts.len();
        let has_foam = ls.foam.len() == ls.verts.len();
        let mat_idx = out.mats.len() as u32;
        out.mats.push(LiquidMat {
            deep_alpha: [deep[0], deep[1], deep[2], base_alpha],
            foam_col: [foam_rgb[0], foam_rgb[1], foam_rgb[2], field_blend],
            optical: [style.ior(), style.roughness(), style.metallic(), ls.foam_strength.clamp(0.0, 1.0)],
        });

        // Compute world bounding box of the liquid volume so flat shallow puddles stay translucent/turquoise
        // even when viewed top-down while deep pools transition smoothly to rich deep tint with elevation.
        let (mut w_lo, mut w_hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in ls.verts.iter() {
            for k in 0..3 {
                if p[k].is_finite() {
                    w_lo[k] = w_lo[k].min(p[k]);
                    w_hi[k] = w_hi[k].max(p[k]);
                }
            }
        }
        let z_span = if w_lo[2].is_finite() && w_hi[2].is_finite() { (w_hi[2] - w_lo[2]).max(0.0) } else { 0.0 };
        let horiz_span = if w_lo[0].is_finite() && w_hi[0].is_finite() && w_lo[1].is_finite() && w_hi[1].is_finite() {
            (w_hi[0] - w_lo[0]).max(w_hi[1] - w_lo[1]).max(1e-6)
        } else {
            1.0
        };
        let aspect_depth = (z_span / (0.25 * horiz_span)).clamp(0.18, 1.0) as f32;
        let z_top = if w_hi[2].is_finite() { w_hi[2] } else { 0.0 };
        let inv_z_span = if z_span > 1e-6 { 1.0 / z_span } else { 0.0 };

        let project_one = |t: &[u32; 3], dst: &mut Vec<LiquidTri>| {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 >= ls.verts.len() || i1 >= ls.verts.len() || i2 >= ls.verts.len() {
                return;
            }
            let w = [ls.verts[i0], ls.verts[i1], ls.verts[i2]];
            let fnrm = cross(sub(w[1], w[0]), sub(w[2], w[0]));
            let fn_len2 = dot(fnrm, fnrm);
            if fn_len2 < 1e-24 {
                return;
            }
            let f_unit = scale(fnrm, 1.0 / fn_len2.sqrt());
            let idxs = [i0, i1, i2];
            let to_cam_p = |p: [f64; 3]| {
                let d = sub(p, cam.eye);
                [dot(d, cam.r), dot(d, cam.u), dot(d, cam.f)]
            };
            let to_cam_v = |v: [f64; 3]| [dot(v, cam.r), dot(v, cam.u), dot(v, cam.f)];
            let cp = w.map(to_cam_p);
            if cp.iter().all(|p| p[2] < NEAR) {
                return;
            }
            let cn = idxs.map(|idx| {
                let wn = if has_nrm {
                    let n = ls.normals[idx];
                    let v = [n[0] as f64, n[1] as f64, n[2] as f64];
                    let l2 = dot(v, v);
                    if l2 > 1e-12 { scale(v, 1.0 / l2.sqrt()) } else { f_unit }
                } else {
                    f_unit
                };
                to_cam_v(wn)
            });
            let sf = idxs.map(|idx| {
                let rgb = if has_field {
                    let [cr, cg, cb, _] = ls.field_colors[idx].to_srgba_unmultiplied();
                    let fc = [cr as f32 / 255.0, cg as f32 / 255.0, cb as f32 / 255.0];
                    [0, 1, 2].map(|c| base_sh[c] * (1.0 - field_blend) + fc[c] * field_blend)
                } else {
                    base_sh
                };
                let fm = if has_foam { ls.foam[idx].clamp(0.0, 1.0) } else { 0.0 };
                [rgb[0], rgb[1], rgb[2], fm]
            });
            let dc = w.map(|p| {
                let h_frac = if inv_z_span > 0.0 { ((z_top - p[2]) * inv_z_span).clamp(0.0, 1.0) as f32 } else { 0.0 };
                (aspect_depth * (0.35 + 0.65 * h_frac)).clamp(0.0, 1.0)
            });

            let proj_pt = |p: [f64; 3]| -> Pos2 {
                if cam.ortho {
                    Pos2::new(
                        (cam.c.x as f64 + p[0] * cam.ortho_scale) as f32,
                        (cam.c.y as f64 - p[1] * cam.ortho_scale) as f32,
                    )
                } else {
                    Pos2::new(
                        (cam.c.x as f64 + p[0] / p[2] * cam.focal) as f32,
                        (cam.c.y as f64 - p[1] / p[2] * cam.focal) as f32,
                    )
                }
            };
            let mut emit = |tp: [[f64; 3]; 3], tn: [[f64; 3]; 3], tsf: [[f32; 4]; 3], tdc: [f32; 3]| {
                let sp = tp.map(proj_pt);
                if !sp.iter().all(|q| q.x.is_finite() && q.y.is_finite()) {
                    return;
                }
                let min_x = sp[0].x.min(sp[1].x).min(sp[2].x);
                let max_x = sp[0].x.max(sp[1].x).max(sp[2].x);
                let min_y = sp[0].y.min(sp[1].y).min(sp[2].y);
                let max_y = sp[0].y.max(sp[1].y).max(sp[2].y);
                if max_x < cam.view.min.x || min_x > cam.view.max.x || max_y < cam.view.min.y || min_y > cam.view.max.y
                {
                    return;
                }
                dst.push(LiquidTri {
                    p: sp,
                    d: tp.map(|q| (q[2] as f32).max(1e-6)),
                    cam_p: tp.map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]),
                    cam_n: tn.map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]),
                    shallow_foam: tsf.map(pack_u8x4),
                    depth_cue: tdc,
                    mat_idx,
                });
            };

            if cp.iter().all(|p| p[2] >= NEAR) {
                emit(cp, cn, sf, dc);
            } else {
                // Sutherland-Hodgman clip against z = NEAR in camera space
                let mut poly: [([f64; 3], [f64; 3], [f32; 4], f32); 4] = [([0.0; 3], [0.0; 3], [0.0; 4], 0.0); 4];
                let mut n_poly = 0usize;
                for i in 0..3 {
                    let j = (i + 1) % 3;
                    let (zi, zj) = (cp[i][2], cp[j][2]);
                    if zi >= NEAR && n_poly < 4 {
                        poly[n_poly] = (cp[i], cn[i], sf[i], dc[i]);
                        n_poly += 1;
                    }
                    if (zi >= NEAR) != (zj >= NEAR) && n_poly < 4 {
                        let t = (NEAR - zi) / (zj - zi);
                        let tf = t as f32;
                        let p = [0, 1, 2].map(|k| cp[i][k] + t * (cp[j][k] - cp[i][k]));
                        let n = [0, 1, 2].map(|k| cn[i][k] + t * (cn[j][k] - cn[i][k]));
                        let c = [0, 1, 2, 3].map(|k| sf[i][k] + tf * (sf[j][k] - sf[i][k]));
                        let d_v = dc[i] + tf * (dc[j] - dc[i]);
                        poly[n_poly] = (p, n, c, d_v);
                        n_poly += 1;
                    }
                }
                for k in 1..n_poly.saturating_sub(1) {
                    emit(
                        [poly[0].0, poly[k].0, poly[k + 1].0],
                        [poly[0].1, poly[k].1, poly[k + 1].1],
                        [poly[0].2, poly[k].2, poly[k + 1].2],
                        [poly[0].3, poly[k].3, poly[k + 1].3],
                    );
                }
            }
        };

        if ls.tris.len() <= 2048 {
            out.tris.reserve(ls.tris.len());
            for t in ls.tris.iter() {
                project_one(t, &mut out.tris);
            }
        } else {
            let parts: Vec<Vec<LiquidTri>> = ls
                .tris
                .as_slice()
                .par_chunks(4096)
                .map(|chunk| {
                    let mut loc = Vec::with_capacity(chunk.len());
                    for t in chunk {
                        project_one(t, &mut loc);
                    }
                    loc
                })
                .collect();
            out.tris.reserve(parts.iter().map(Vec::len).sum());
            for p in parts {
                out.tris.extend(p);
            }
        }
    }
    out
}

#[inline]
fn liq_srgb_to_linear(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| {
        let x = v.clamp(0.0, 1.0);
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    })
}

#[inline]
fn liq_srgb_oetf(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| {
        let x = v.clamp(0.0, 1.0);
        if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
    })
}

#[inline]
fn liq_mat3_mul(cols: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        cols[0][0] * v[0] + cols[1][0] * v[1] + cols[2][0] * v[2],
        cols[0][1] * v[0] + cols[1][1] * v[1] + cols[2][1] * v[2],
        cols[0][2] * v[0] + cols[1][2] * v[1] + cols[2][2] * v[2],
    ]
}

fn liq_agx_tonemap(lin: [f32; 3], expo: f32) -> [f32; 3] {
    const SRGB_TO_2020: [[f32; 3]; 3] = [
        [0.6274039, 0.06909729, 0.01639144],
        [0.32928304, 0.9195404, 0.08801331],
        [0.04331307, 0.011362316, 0.89559525],
    ];
    const TO_SRGB: [[f32; 3]; 3] = [
        [1.660491, -0.12455047, -0.018150763],
        [-0.5876411, 1.1328999, -0.1005789],
        [-0.07284986, -0.008349423, 1.1187297],
    ];
    const INSET: [[f32; 3]; 3] = [
        [0.85662715, 0.13731897, 0.11189821],
        [0.09512124, 0.76124197, 0.07679942],
        [0.048251606, 0.10143904, 0.8113024],
    ];
    const OUTSET: [[f32; 3]; 3] = [
        [1.1271006, -0.14132977, -0.14132977],
        [-0.11060664, 1.1578237, -0.11060664],
        [-0.01649394, -0.01649394, 1.2519364],
    ];
    let scaled = lin.map(|x| (x * expo).max(0.0));
    let mut c = liq_mat3_mul(INSET, liq_mat3_mul(SRGB_TO_2020, scaled));
    for x in &mut c {
        let u = ((x.max(1e-10).log2() + 12.47393) / (4.026069 + 12.47393)).clamp(0.0, 1.0);
        let u2 = u * u;
        let u4 = u2 * u2;
        *x = 15.5 * u4 * u2 - 40.14 * u4 * u + 31.96 * u4 - 6.868 * u2 * u + 0.4298 * u2 + 0.1191 * u - 0.00232;
    }
    let out = liq_mat3_mul(OUTSET, c).map(|x| x.max(0.0).powf(2.2));
    liq_srgb_oetf(liq_mat3_mul(TO_SRGB, out))
}

#[inline]
fn dot3f(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3f(a: [f32; 3]) -> [f32; 3] {
    let l = dot3f(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn eval_ggx_spec_cpu(
    n: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
    ndotv: f32,
    f0: [f32; 3],
    a2: f32,
    rad: [f32; 3],
) -> [f32; 3] {
    let ndotl = dot3f(n, l).max(0.0);
    if ndotl <= 0.0 {
        return [0.0; 3];
    }
    let hv = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
    let hl2 = dot3f(hv, hv);
    if hl2 < 1e-12 {
        return [0.0; 3];
    }
    let inv = 1.0 / hl2.sqrt();
    let h = [hv[0] * inv, hv[1] * inv, hv[2] * inv];
    let ndoth = dot3f(n, h).max(0.0);
    let vdoth = dot3f(v, h).max(0.0);
    let dd = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 * std::f32::consts::FRAC_1_PI / (dd * dd).max(1e-12);
    let gv = ndotl * (ndotv * ndotv * (1.0 - a2) + a2).sqrt();
    let gl = ndotv * (ndotl * ndotl * (1.0 - a2) + a2).sqrt();
    let vis = 0.5 / (gv + gl).max(1e-5);
    let om = 1.0 - vdoth;
    let om5 = om * om * om * om * om;
    [0, 1, 2].map(|c| {
        let f = f0[c] + (1.0 - f0[c]) * om5;
        d * vis * f * rad[c] * ndotl
    })
}

fn shade_liquid_vertex_cpu(
    cam_p: [f32; 3],
    cam_n: [f32; 3],
    sf_u8: [u8; 4],
    depth_cue: f32,
    mat: &LiquidMat,
    l_key: [f32; 3],
    ortho: bool,
) -> Color32 {
    let sf = sf_u8.map(|u| u as f32 / 255.0);
    let deep_alpha = mat.deep_alpha;
    let foam_col = mat.foam_col;
    let optical = mat.optical;
    let v = if ortho { [0.0, 0.0, -1.0] } else { norm3f([-cam_p[0], -cam_p[1], -cam_p[2]]) };
    let mut n = norm3f(cam_n);
    let facing = dot3f(n, v);
    let back_face = facing < 0.0;
    if back_face {
        n = [-n[0], -n[1], -n[2]];
    }
    let ndotv = facing.abs().clamp(1e-4, 1.0);
    let ior = optical[0].max(1.02);
    let base_rough = optical[1].clamp(0.03, 0.95);
    let metallic = optical[2].clamp(0.0, 1.0);
    let foam = (sf[3] * optical[3].clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let field_blend = foam_col[3].clamp(0.0, 1.0);

    let r0_s = (ior - 1.0) / (ior + 1.0);
    let f0_diel = r0_s * r0_s;
    let shallow_lin = liq_srgb_to_linear([sf[0], sf[1], sf[2]]);
    let deep_base = liq_srgb_to_linear([deep_alpha[0], deep_alpha[1], deep_alpha[2]]);
    let deep_lin = [0, 1, 2].map(|c| deep_base[c] * (1.0 - field_blend) + shallow_lin[c] * 0.45 * field_blend);
    let foam_lin = liq_srgb_to_linear([foam_col[0], foam_col[1], foam_col[2]]);

    let f0 = [0, 1, 2].map(|c| f0_diel * (1.0 - metallic) + shallow_lin[c] * metallic);
    let om = 1.0 - ndotv;
    let om5 = om * om * om * om * om;
    let fresnel_vec = [0, 1, 2].map(|c| f0[c] + (1.0 - f0[c]) * om5);
    let fresnel = (f0_diel + (1.0 - f0_diel) * om5).clamp(0.0, 1.0);

    let view_depth = ndotv.powf(0.72);
    let dc = depth_cue.clamp(0.0, 1.0);
    let depth_t = (dc * 0.55 * 0.25 + view_depth * (0.35 + 0.65 * dc) * 0.75).clamp(0.0, 1.0);
    let body_blend = depth_t * (1.0 - 0.65 * foam);
    let body_col = [0, 1, 2].map(|c| shallow_lin[c] * (1.0 - body_blend) + deep_lin[c] * body_blend);

    let r_eff = base_rough * (1.0 - foam) + 0.58 * foam;
    let a = (r_eff * r_eff).max(0.0025);
    let a2 = a * a;
    let diff_albedo = [0, 1, 2].map(|c| body_col[c] * (1.0 - metallic) * (1.0 - foam) + foam_lin[c] * foam);

    let l_fill = norm3f([0.72, -0.12, -0.68]);
    let l_rim = norm3f([0.42, 0.68, 0.60]);
    let wrap_key = ((dot3f(n, l_key) + 0.45) / 1.45).clamp(0.0, 1.0);
    let sss_back = dot3f([-l_key[0], -l_key[1], -l_key[2]], v).clamp(0.0, 1.0).powi(3)
        * (1.0 - ndotv)
        * (1.0 - metallic)
        * (1.0 - foam);
    let hemi_t = 0.5 * n[1] + 0.5;
    let amb_lo = [0.24f32, 0.28, 0.34];
    let amb_hi = [0.58f32, 0.66, 0.78];
    let key_diff = [1.35f32, 1.32, 1.28];
    let mut lin = [0, 1, 2].map(|c| {
        let amb = amb_lo[c] * (1.0 - hemi_t) + amb_hi[c] * hemi_t;
        let kd = 1.0 - fresnel_vec[c] * (1.0 - foam);
        kd * (diff_albedo[c] * (amb + key_diff[c] * wrap_key * std::f32::consts::FRAC_1_PI)
            + shallow_lin[c] * (0.42 * sss_back + 0.16 * (1.0 - depth_t) * (1.0 - metallic)))
    });

    // Suppress specular and sky-dome reflections on interior back faces so tank bottoms never get double glare.
    let mut spec_sum = [0.0f32; 3];
    if !back_face {
        let spec_k = eval_ggx_spec_cpu(n, v, l_key, ndotv, f0, a2, [2.35, 2.28, 2.18]);
        let spec_f = eval_ggx_spec_cpu(n, v, l_fill, ndotv, f0, a2, [0.65, 0.72, 0.85]);
        let spec_r = eval_ggx_spec_cpu(n, v, l_rim, ndotv, f0, a2, [0.85, 0.90, 1.00]);
        spec_sum = [0, 1, 2].map(|c| (spec_k[c] + spec_f[c] + spec_r[c]) * (1.0 - 0.82 * foam));
        for c in 0..3 {
            lin[c] += spec_sum[c];
        }

        // Studio sky dome + softbox reflections
        let rv = 2.0 * dot3f(n, v);
        let refl = [rv * n[0] - v[0], rv * n[1] - v[1], rv * n[2] - v[2]];
        let horizon = (-refl[1].abs() * 5.0).exp();
        let e0 = -0.22 - 0.40 * r_eff;
        let e1 = 0.42 + 0.35 * r_eff;
        let st = ((refl[1] - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
        let sky_t = st * st * (3.0 - 2.0 * st);
        let box1 = norm3f([-0.28, 0.84, -0.46]);
        let box2 = norm3f([0.72, 0.36, -0.20]);
        let box3 = norm3f([0.15, 0.55, 0.82]);
        let lobe1 = dot3f(refl, box1).max(0.0).powf(64.0 * (1.0 - r_eff) + 3.0 * r_eff) * (1.0 - 0.75 * r_eff);
        let lobe2 = dot3f(refl, box2).max(0.0).powf(36.0 * (1.0 - r_eff) + 2.5 * r_eff) * (1.0 - 0.72 * r_eff);
        let lobe3 = dot3f(refl, box3).max(0.0).powf(24.0 * (1.0 - r_eff) + 2.5 * r_eff) * (1.0 - 0.72 * r_eff);
        let sky_lo = [0.10f32, 0.14, 0.19];
        let sky_hi = [0.68f32, 0.79, 0.94];
        let hor_c = [0.24f32, 0.28, 0.34];
        let b1_c = [1.45f32, 1.44, 1.40];
        let b2_c = [0.62f32, 0.72, 0.86];
        let b3_c = [0.45f32, 0.52, 0.64];
        let refl_scale = 1.0 - 0.78 * foam;
        for c in 0..3 {
            let env = sky_lo[c] * (1.0 - sky_t)
                + sky_hi[c] * sky_t
                + hor_c[c] * horizon * (1.0 - 0.5 * r_eff)
                + b1_c[c] * lobe1
                + b2_c[c] * lobe2
                + b3_c[c] * lobe3;
            lin[c] += env * fresnel_vec[c] * refl_scale;
        }
    }
    let ndotl_fill = dot3f(n, l_fill).max(0.0);
    let ndotl_rim = dot3f(n, l_rim).max(0.0);
    let fill_c = [0.58f32, 0.65, 0.78];
    let rim_c = [0.75f32, 0.80, 0.90];
    for c in 0..3 {
        lin[c] += foam * foam_lin[c] * std::f32::consts::FRAC_1_PI * (fill_c[c] * ndotl_fill + rim_c[c] * ndotl_rim);
    }

    let srgb = liq_agx_tonemap(lin, 1.15);
    let base_a = deep_alpha[3].clamp(0.05, 0.98);
    let out_a = if back_face {
        (base_a * 0.22 * (1.0 - metallic)).clamp(0.0, 0.35)
    } else {
        let graze_a = base_a.max(0.96);
        let fresnel_a = base_a + (graze_a - base_a) * (fresnel * 0.85);
        let alpha = (fresnel_a * (1.0 - foam) + 0.96 * foam).clamp(0.05, 0.98);
        let spec_lum = ((0.2126 * spec_sum[0] + 0.7152 * spec_sum[1] + 0.0722 * spec_sum[2]) * 0.45).clamp(0.0, 0.45);
        (alpha + spec_lum * (1.0 - alpha)).clamp(0.05, 0.98)
    };
    Color32::from_rgba_unmultiplied(
        (srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (out_a * 255.0).round() as u8,
    )
}

/// Appends physically-shaded translucent liquid triangles (sorted back-to-front) to `sc.tris` for the CPU software rasterizer.
pub fn append_liquid_cpu_tris(sc: &mut Scene<'_>, liquids: &[LiquidSurfaceSet], cam: &Cam) {
    if liquids.is_empty() {
        return;
    }
    let mut proj = project_liquids(liquids, cam);
    if proj.tris.is_empty() {
        return;
    }
    proj.tris.par_sort_unstable_by_key(|t| !((t.d[0] + t.d[1] + t.d[2]).max(0.0).to_bits()));
    let l_key = norm3f([dot(cam.r, sc.light) as f32, dot(cam.u, sc.light) as f32, dot(cam.f, sc.light) as f32]);
    let ortho = cam.ortho;
    let mats = &proj.mats;
    let shaded: Vec<Tri> = proj
        .tris
        .par_iter()
        .map(|lt| {
            let mat = &mats[(lt.mat_idx as usize).min(mats.len().saturating_sub(1))];
            let colors = [0, 1, 2].map(|k| {
                shade_liquid_vertex_cpu(
                    lt.cam_p[k],
                    lt.cam_n[k],
                    lt.shallow_foam[k],
                    lt.depth_cue[k],
                    mat,
                    l_key,
                    ortho,
                )
            });
            Tri { p: lt.p, d: lt.d, colors, comp: u32::MAX, blend: true }
        })
        .collect();
    sc.tris.extend(shaded);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::{fit_box, orbit_cam};
    use crate::pt_scene::PtGeometry;
    use omp_core::model::Project;
    use omp_core::run::{CaseResult, empty_result};

    fn synthetic_parity_case() -> CaseResult {
        let mut res = empty_result(&Project::default(), 0);
        res.case_name = "RenderParityTest".into();
        res.size = 2.0;

        // 1. MPM particle cloud (`Visual::Particles`), plus an empty cloud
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

        // 2. VBD cloth surface (`NodeSrc::Mp(0)`, empty `tri_elem`, `scalar: true` displacement in p[3])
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

        // 3. VBD cable rod / routed spatial tendon (`NodeSrc::Mp(1)`, empty `tris`, empty `tri_elem`,
        //    non-empty `lines` with `line_radius > 0.0`, `scalar: true` tension in p[3])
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
            line_radius: 0.015,
        });

        // 4. Markers (`'s'` contact sensor, `'c'` hydroelastic contact, `'p'` tendon pinhole)
        res.visuals.push(Visual::Marker {
            at: Anchor { body: -1, local: [0.2, 0.2, 0.3] },
            comp: 30,
            name: "contact_sensor".into(),
            kind: 's',
        });
        res.visuals.push(Visual::Marker {
            at: Anchor { body: -1, local: [0.5, 0.2, 0.3] },
            comp: 31,
            name: "hydroelastic_patch".into(),
            kind: 'c',
        });
        res.visuals.push(Visual::Marker {
            at: Anchor { body: -1, local: [0.8, 0.2, 0.3] },
            comp: 32,
            name: "tendon_pinhole".into(),
            kind: 'p',
        });

        // 5. Mimic / coupler link (`Visual::Link`)
        res.visuals.push(Visual::Link {
            a: Anchor { body: -1, local: [0.0, -0.5, 0.0] },
            b: Anchor { body: -1, local: [0.6, -0.5, 0.2] },
            style: LinkStyle::Rod,
            comp: 40,
            l0: 0.0,
            r: 0.0,
        });

        let snap0 = Snapshot {
            t: 0.0,
            mp: vec![
                vec![[0.0, 0.0, 0.5, 0.0], [0.5, 0.0, 0.5, 0.0], [0.5, 0.5, 0.5, 0.0], [0.0, 0.5, 0.5, 0.0]],
                vec![[0.0, 0.0, 0.0, 10.0], [0.5, 0.0, 0.2, 10.0], [1.0, 0.0, 0.0, 10.0]],
            ],
            particles: vec![vec![[-0.4, -0.2, 0.1], [-0.3, -0.2, 0.1], [-0.35, -0.1, 0.15]], vec![]],
            contacts: vec![[0.5, 0.2, 0.3, 0.0, 0.0, 42.0]],
            ..Default::default()
        };
        let snap1 = Snapshot {
            t: 0.1,
            mp: vec![
                vec![[0.0, 0.0, 0.5, 0.0], [0.5, 0.0, 0.45, 0.05], [0.5, 0.5, 0.4, 0.10], [0.0, 0.5, 0.48, 0.02]],
                vec![[0.0, 0.0, 0.0, 15.0], [0.5, 0.0, 0.25, 45.0], [1.0, 0.0, 0.0, 80.0]],
            ],
            particles: vec![vec![[-0.4, -0.2, 0.08], [-0.3, -0.2, 0.08], [-0.35, -0.1, 0.12]], vec![]],
            contacts: vec![[0.5, 0.2, 0.3, 12.0, -4.0, 85.0]],
            ..Default::default()
        };
        res.frames = vec![snap0, snap1];
        res
    }

    #[test]
    fn scene_extract_parity_vbd_tendon_mpm_markers_contacts() {
        let res = synthetic_parity_case();
        let ref_snap = &res.frames[0];
        let snap = &res.frames[1];

        let (lo, hi) = bbox(&res.visuals, snap);
        assert!(lo.iter().chain(&hi).all(|v| v.is_finite()));
        // Must include NodeSrc::Mp cloth/cable vertices and MPM particles with radius
        assert!(lo[0] <= -0.415 + 1e-6);
        assert!(hi[0] >= 1.015 - 1e-6);
        assert!(hi[2] >= 0.5 - 1e-6);

        let (target, dist) = fit_box(lo, hi);
        let cam = orbit_cam(-0.9, 0.45, dist * 0.62, target, 640, 480);
        let cache = SceneCache::default();

        // Scalar coloring on NodeSrc::Mp with scalar=true even when has_t (thermal) is false
        let mut opts = SceneOpts::new(ref_snap);
        opts.field = Field::Scalar;
        opts.target = target;

        for lod in [false, true] {
            let mut sc = RenderScene::extract(&res.visuals, snap, &opts, &cam, lod, &cache);
            assert!(sc.legend.is_some(), "scalar legend should be populated for NodeSrc::Mp scalar=true");

            // Cloth triangles (comp 20): 2 triangles, finite unit normals, colormapped values
            let cloth_tris: Vec<&WorldTri> = sc.tris.iter().filter(|t| t.comp == 20).collect();
            assert_eq!(cloth_tris.len(), 2);
            for t in &cloth_tris {
                assert!(t.val.iter().all(|v| v.is_finite()), "cloth scalar values must be finite");
                for n in &t.n {
                    let l = dot(*n, *n).sqrt();
                    assert!((l - 1.0).abs() < 1e-6, "cloth normal must be unit length, got {l}");
                }
            }

            // Routed cable/tendon 3D tubes (comp 21): 2 segments * 10 sides * 2 tris = 40 tris
            let tube_tris: Vec<&WorldTri> = sc.tris.iter().filter(|t| t.comp == 21).collect();
            assert_eq!(tube_tris.len(), 40, "1D cable with line_radius > 0 must emit 3D tube tris (lod={lod})");
            for t in &tube_tris {
                assert!(t.val.iter().all(|v| v.is_finite()), "tube scalar values must be finite");
                for n in &t.n {
                    let l = dot(*n, *n).sqrt();
                    assert!((l - 1.0).abs() < 1e-6, "tube normal must be unit length, got {l}");
                }
            }

            // MPM particles (comp 10): 3 analytic spheres; empty cloud (comp 11): 0 spheres
            assert_eq!(sc.spheres.iter().filter(|s| s.comp == 10).count(), 3);
            assert_eq!(sc.spheres.iter().filter(|s| s.comp == 11).count(), 0);

            // Distinct marker shapes & colors for 's' (load-cell disc + boss: 16*4 + 12*4 = 112 tris), 'c' (camera), 'p' (sphere)
            let s_tris: Vec<&WorldTri> = sc.tris.iter().filter(|t| t.comp == 30).collect();
            let c_tris: Vec<&WorldTri> = sc.tris.iter().filter(|t| t.comp == 31).collect();
            let p_sphs: Vec<&WorldSphere> = sc.spheres.iter().filter(|s| s.comp == 32).collect();
            assert_eq!(s_tris.len(), 112);
            assert_eq!(c_tris.len(), 108);
            assert_eq!(p_sphs.len(), 1);
            assert_ne!(s_tris[0].col[0], c_tris[0].col[0]);
            assert_ne!(c_tris[0].col[0], p_sphs[0].colors[0]);
            assert_ne!(s_tris[0].col[0], p_sphs[0].colors[0]);

            // Contact arrows appended cleanly
            let segs_before = sc.segs.len();
            sc.append_contacts(&snap.contacts, 0.25);
            assert!(sc.segs.len() > segs_before);

            // Path tracer geometry conversion succeeds with all primitive categories populated
            if !lod {
                let pt = PtGeometry::from_render_scene(&sc, &cam);
                assert!(!pt.tris.is_empty());
                assert!(pt.spheres.len() >= 4);
                assert!(!pt.capsules.is_empty());
            }
        }
    }

    #[test]
    fn scene_extract_preserves_thermal_mp_and_handles_large_particles() {
        let mut visuals = vec![
            Visual::Mesh {
                comp: 1,
                src: NodeSrc::Mp(0),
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
            },
            Visual::Particles { comp: 2, cloud: 0, radius: 0.005, color: [85, 165, 215], name: "mpm_large".into() },
        ];
        let large_pts: Vec<[f32; 3]> = (0..12_000)
            .map(|i| [(i % 100) as f32 * 0.01, ((i / 100) % 100) as f32 * 0.01, (i / 10_000) as f32 * 0.01])
            .collect();
        let snap = Snapshot {
            t: 0.0,
            mp: vec![vec![[0.0, 0.0, 0.0, 300.0], [1.0, 0.0, 0.0, 350.0], [0.0, 1.0, 0.0, 400.0]]],
            particles: vec![large_pts],
            ..Default::default()
        };
        let (lo, hi) = bbox(&visuals, &snap);
        let (target, dist) = fit_box(lo, hi);
        let cam = orbit_cam(-0.9, 0.45, dist * 0.62, target, 320, 240);
        let mut opts = SceneOpts::new(&snap);
        opts.field = Field::Temperature;
        opts.t_range = (300.0, 400.0);
        opts.target = target;
        let sc = RenderScene::extract(&visuals, &snap, &opts, &cam, false, &SceneCache::default());
        assert_eq!(sc.legend, Some(("T [K]", 300.0, 400.0)));
        assert_eq!(sc.spheres.iter().filter(|s| s.comp == 2).count(), 12_000);
        let thermal_tri = sc.tris.iter().find(|t| t.comp == 1).expect("thermal triangle");
        assert!(thermal_tri.val.iter().all(|v| v.is_finite()));
        // Also ensure empty particle list does not panic
        visuals.push(Visual::Particles {
            comp: 3,
            cloud: 99,
            radius: 0.01,
            color: [200, 200, 200],
            name: "missing_cloud".into(),
        });
        let sc2 = RenderScene::extract(&visuals, &snap, &opts, &cam, true, &SceneCache::default());
        assert_eq!(sc2.spheres.iter().filter(|s| s.comp == 3).count(), 0);
    }
}
