//! Still images of a model or of saved results, without a window: the start of the offline render and export module
//! (`omp-cli render`). The scene is extracted in world space ([`RenderScene::extract`]), a [`StillBackend`] turns it into
//! an image, and the PNG goes with a JSON sidecar (preset, size, samples, times, adapter, counts, camera).
//!
//! `raster` is the software z-buffer of the 3D viewer ([`CpuRaster`], view-dependent extraction off unless a baseline
//! camera asks for the viewer's own). `pt` and `offline` are the compute-shader path tracer ([`PtBackend`], tier T2 / T1,
//! [`super::pt`]), `enhanced` the path tracer of the live view with its a-trous denoiser ([`EnhancedBackend`], [`super::live`]). The GPU raster joins as a further [`StillBackend`] selected in
//! [`select_backend`]; the scene, camera and sidecar code stays as it is.
//!
//! CFD results: the domain boxes are drawn as outlines (also by the raster), and the path tracer draws one scalar volume of
//! the domains (or of the 3D magnetics) and the liquid surfaces of VOF domains ([`VolumeSetting`], [`super::volume`]), so
//! flow-only examples render too.
//!
//! Sequences and files: [`run_export`] renders a set of frames along a [`CameraPath`] (fixed, orbit, keyframes, follow a body) into
//! 8-bit or 16-bit PNG or OpenEXR images (linear RGBA with albedo, normal, depth and field value layers) with a JSON sidecar each,
//! optionally denoised with OIDN ([`super::oidn`]), and encodes them as an MP4 with ffmpeg or a GIF ([`super::gif`]).
//!
//! Cameras: [`CameraSpec::Fit`] (the thumbnail view), [`CameraSpec::Baseline`] (the two fixed cameras of the scripted scene check, see
//! [`super::baseline`]) or [`CameraSpec::Custom`] (eye / target / up / field of view, or an orbit around a point, perspective
//! or orthographic).

use super::accel::BuildQuality;
use super::baseline::{self, BG_LIGHT, MagCase, MagView};
pub use super::camera_path::{CameraKey, CameraPath, PathCtx};
use super::cpu_raster;
use super::denoise::Denoiser;
use super::env::{self, EnvSettings};
use super::live;
use super::project::{Cam, project};
use super::pt::{self, ColorMode, PtAux, PtCamera, PtOptions, Tier};
use super::pt_scene::{self, PtGeometry};
use super::scene::{
    Field, Mag3dField, Mag3dOpts, RenderScene, SceneCache, SceneOpts, WorldSeg, bbox_with, cross, dot, norm, scale, sub,
};
use super::volume::{
    self, CfdQuantity, LiquidMesh, MagQuantity, MediumVolume, SceneMedia, TfShape, TransferFunction, WATER_ABSORPTION,
    WATER_IOR,
};
use ecolor::Color32;
use omp_core::assemble::{NodeSrc, TriSurf, Visual};
use omp_core::cfd::scene::{hub_surf, obj_rgb};
use omp_core::cfd::viz::{CfdViz, ObjKind};
use omp_core::mag::viz::{Mag3dViz, has_mag3d_frames};
use omp_core::model::Project;
use omp_core::result::TerrainTile;
use omp_core::result_store::FrameRef;
use omp_core::run::{CaseResult, Snapshot};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Quality preset of a still.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    /// the rasterizer (software z-buffer today, the GPU raster later)
    Raster,
    /// path-traced lighting terms: the path tracer with two path vertices (direct light, shadows and one bounce) at a fixed sample
    /// count, with the a-trous denoiser of the live view ([`super::live`])
    Enhanced,
    /// progressive path tracer (compute shaders)
    Pt,
    /// path tracer with the sample budget of a final image
    Offline,
    /// physically based spectral path tracer with ISO 12232:2019 camera sensor calibration
    Pbr,
}

impl Preset {
    pub const NAMES: &'static str = "raster|enhanced|pt|offline|pbr";

    pub fn parse(s: &str) -> Result<Preset, String> {
        match s.to_ascii_lowercase().as_str() {
            "raster" => Ok(Preset::Raster),
            "enhanced" => Ok(Preset::Enhanced),
            "pt" => Ok(Preset::Pt),
            "offline" => Ok(Preset::Offline),
            "pbr" | "physical" => Ok(Preset::Pbr),
            _ => Err(format!("unknown preset '{s}' (one of {})", Self::NAMES)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Preset::Raster => "raster",
            Preset::Enhanced => "enhanced",
            Preset::Pt => "pt",
            Preset::Offline => "offline",
            Preset::Pbr => "pbr",
        }
    }
}

/// The folder that relative texture and environment paths of a model are read from: the absolute folder of the model file
/// `path` (relative paths are taken from the current folder), or None when `path` is not a file (an example id).
pub fn model_dir(path: &Path) -> Option<PathBuf> {
    let p = path.canonicalize().ok().filter(|p| p.is_file())?;
    p.parent().map(Path::to_path_buf)
}

/// What to draw: the visuals and the frames (snapshots) of a model preview or of one case of a result.
pub struct StillSource {
    /// label for the sidecar (example id or file name)
    pub name: String,
    pub visuals: Vec<Visual>,
    /// snapshots: one for a preview, the stored frames of a result
    pub frames: Vec<Snapshot>,
    /// name of the scalar node field of the result (empty without)
    pub field_name: String,
    /// the frames are results of a run (field coloring on) and not the initial state
    pub has_results: bool,
    /// 3D magnetics domains of the result (`CaseResult::mag_3d`), drawn with the frames
    pub mag_3d: Option<Mag3dViz>,
    /// CFD domains of the result (`CaseResult::cfd`): box outlines, volumes and liquid surfaces
    pub cfd: Option<Arc<CfdViz>>,
    /// problems met while building the source (a preview that reported an error)
    pub warnings: Vec<String>,
    /// appearance of the components by visual id (`materials::component_appearances`): transmission, emission, textures
    /// for the path tracer (the raster reads only the colors); empty: the default looks
    pub appearances: std::collections::HashMap<u32, omp_core::materials::MaterialAppearance>,
    /// folder that relative texture and HDRI paths are resolved against (the model file's folder)
    pub base_dir: Option<PathBuf>,
    /// optional per-frame extra surfaces (e.g. CFD flow slices) built lazily on the export thread
    pub extra_surfaces: Option<Arc<dyn Fn(usize, &Snapshot) -> Vec<super::scene::SurfaceSet> + Send + Sync>>,
}

impl StillSource {
    /// The initial state of `p` without running it (the path of the example thumbnails).
    pub fn from_preview(name: &str, p: &Project) -> StillSource {
        let pv = omp_core::run::preview(p);
        let warnings = pv.error.iter().map(|e| format!("the preview reported an error: {e}")).collect();
        let appearances = omp_core::materials::component_appearances(p);
        StillSource {
            name: name.to_string(),
            visuals: pv.visuals,
            frames: vec![pv.snap],
            field_name: String::new(),
            has_results: false,
            mag_3d: None,
            cfd: None,
            warnings,
            appearances,
            base_dir: None,
            extra_surfaces: None,
        }
    }

    /// Initial state of `p`, optionally appending unconverted `project.assemblies` and unbound
    /// `project.geometries` as triangle-surface [`Visual::Body`] items so CAD assemblies and
    /// standalone geometries can be rendered before `cad_convert_to_model`.
    pub fn from_project_with_cad(name: &str, p: &Project, include_assemblies: bool) -> StillSource {
        let mut src = Self::from_preview(name, p);
        if !include_assemblies {
            return src;
        }
        if src.frames.is_empty() {
            src.frames.push(Snapshot::default());
        }
        let snap = &mut src.frames[0];
        let mut next_comp = p.components.iter().map(|c| c.id).max().unwrap_or(0).saturating_add(10_000);
        const CAD_PALETTE: [[u8; 3]; 8] = [
            [110, 148, 186],
            [176, 186, 196],
            [196, 142, 92],
            [92, 164, 152],
            [154, 134, 178],
            [196, 118, 108],
            [128, 168, 116],
            [188, 168, 98],
        ];
        let mut color_idx = 0usize;
        let linked_insts: std::collections::HashSet<(&str, &str)> = p
            .components
            .iter()
            .filter_map(|c| {
                let link = c.cad_link.as_ref()?;
                Some((link.assembly_id.as_str(), link.instance_id.as_deref()?))
            })
            .collect();
        let linked_asms: std::collections::HashSet<&str> =
            p.components.iter().filter_map(|c| c.cad_link.as_ref().map(|l| l.assembly_id.as_str())).collect();
        let kit_palette = omp_core::geom::kit::standard_pbr_palette();
        let resolve_cad_app = |mat_id: &str| -> omp_core::materials::MaterialAppearance {
            if let Some(m) = omp_core::materials::find_material(&p.materials, mat_id) {
                return m.effective_appearance();
            }
            if let Some(&rgba) = kit_palette.get(mat_id) {
                let mut app =
                    omp_core::materials::default_appearance_for(mat_id, omp_core::materials::MaterialCategory::Custom);
                let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                app.color = [to_u8(rgba[0]), to_u8(rgba[1]), to_u8(rgba[2]), to_u8(rgba[3])];
                app.opacity = rgba[3].clamp(0.0, 1.0);
                if app.opacity < 0.99 && app.transmission <= 0.0 {
                    app.transmission = (1.0 - app.opacity).clamp(0.35, 0.92);
                }
                return app;
            }
            omp_core::materials::resolve_appearance(&p.materials, mat_id)
        };

        for asm in &p.assemblies {
            let mut solids: std::collections::HashMap<String, omp_cad::EvaluatedSolid> =
                std::collections::HashMap::new();
            for part in &asm.parts {
                if let Ok(s) = omp_cad::evaluate_part_solid(part) {
                    solids.insert(part.id.clone(), s);
                }
            }
            if asm.instances.is_empty()
                && !linked_asms.contains(asm.name.as_str())
                && let Some(js) = asm.solidcraft_json.as_deref()
                && let Ok(mut host) = solidcraft_embed::SolidCraftHost::from_design_json(js)
            {
                for b in host.bodies_si() {
                    if b.verts_m.is_empty() || b.tris.is_empty() {
                        continue;
                    }
                    let verts: Vec<[f32; 3]> =
                        b.verts_m.iter().map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]).collect();
                    let surf = Arc::new(TriSurf { verts, tris: b.tris });
                    let body_id = snap.bodies.len() as i32;
                    snap.bodies.push([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
                    let mat_id = asm
                        .parts
                        .iter()
                        .find(|pt| pt.name.eq_ignore_ascii_case(&b.name) || pt.id.eq_ignore_ascii_case(&b.name))
                        .and_then(|pt| pt.material_id.as_deref())
                        .or_else(|| asm.parts.first().and_then(|pt| pt.material_id.as_deref()))
                        .filter(|s| !s.trim().is_empty());
                    next_comp = next_comp.saturating_add(1);
                    let color = if let Some(id) = mat_id {
                        let app = resolve_cad_app(id);
                        let rgb = [app.color[0], app.color[1], app.color[2]];
                        src.appearances.insert(next_comp, app);
                        rgb
                    } else if let Some(m) = omp_core::materials::find_material(&p.materials, &b.name)
                        .or_else(|| omp_core::materials::find_material(&p.materials, &asm.name))
                    {
                        let app = m.effective_appearance();
                        let rgb = [app.color[0], app.color[1], app.color[2]];
                        src.appearances.insert(next_comp, app);
                        rgb
                    } else {
                        let c = CAD_PALETTE[color_idx % CAD_PALETTE.len()];
                        color_idx += 1;
                        src.appearances.insert(
                            next_comp,
                            omp_core::materials::MaterialAppearance {
                                color: [c[0], c[1], c[2], 255],
                                ..Default::default()
                            },
                        );
                        c
                    };
                    src.visuals.push(Visual::Body {
                        id: body_id,
                        comp: next_comp,
                        shape: 4,
                        dims: [1.0; 3],
                        offset: [0.0; 3],
                        color,
                        name: format!("{}/{}", asm.name, b.name),
                        surf: Some(surf),
                    });
                }
                continue;
            }
            for inst in &asm.instances {
                // Skip only instances already converted into `project.components`; keep visual-only
                // `PhysicsRole::Ignore` parts (e.g. routed wire harnesses) when they have geometry.
                if linked_insts.contains(&(asm.name.as_str(), inst.id.as_str())) {
                    continue;
                }
                let Some(solid) = solids.get(&inst.part_id) else { continue };
                if solid.verts.is_empty() || solid.tris.is_empty() {
                    continue;
                }
                let verts: Vec<[f32; 3]> =
                    solid.verts.iter().map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]).collect();
                let surf = Arc::new(TriSurf { verts, tris: solid.tris.clone() });
                let body_id = snap.bodies.len() as i32;
                snap.bodies.push([
                    inst.transform.pos[0],
                    inst.transform.pos[1],
                    inst.transform.pos[2],
                    inst.transform.quat[0],
                    inst.transform.quat[1],
                    inst.transform.quat[2],
                    inst.transform.quat[3],
                ]);
                let mat_id = inst.material_override.as_deref().filter(|s| !s.trim().is_empty()).or_else(|| {
                    asm.part(&inst.part_id).and_then(|pt| pt.material_id.as_deref()).filter(|s| !s.trim().is_empty())
                });
                next_comp = next_comp.saturating_add(1);
                let color = if let Some(id) = mat_id {
                    let app = resolve_cad_app(id);
                    let rgb = [app.color[0], app.color[1], app.color[2]];
                    src.appearances.insert(next_comp, app);
                    rgb
                } else {
                    let c = CAD_PALETTE[color_idx % CAD_PALETTE.len()];
                    color_idx += 1;
                    c
                };
                src.visuals.push(Visual::Body {
                    id: body_id,
                    comp: next_comp,
                    shape: 4,
                    dims: [1.0; 3],
                    offset: [0.0; 3],
                    color,
                    name: format!("{}/{}", asm.name, inst.name),
                    surf: Some(surf),
                });
            }
        }

        // Unbound project.geometries (those already bound to a component are drawn by `from_preview`).
        let bound_assets: std::collections::HashSet<u32> =
            p.components.iter().filter_map(|c| c.geom.as_ref().map(|g| g.asset_id)).collect();
        let env = omp_core::geom::eval::case_env(&p.cases, 0);
        for asset in &p.geometries {
            if bound_assets.contains(&asset.id) {
                continue;
            }
            let Ok(prev) = omp_core::geom::eval::eval_preview(asset, &env, Some(&p.geometries)) else {
                continue;
            };
            if prev.verts.is_empty() || prev.tris.is_empty() {
                continue;
            }
            let verts: Vec<[f32; 3]> = prev.verts.iter().map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]).collect();
            let surf = Arc::new(TriSurf { verts, tris: prev.tris });
            let body_id = snap.bodies.len() as i32;
            snap.bodies.push([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
            next_comp = next_comp.saturating_add(1);
            let region_app = asset.regions.iter().find_map(|r| {
                let rname = r.name.trim();
                if rname.is_empty() {
                    return None;
                }
                if omp_core::materials::find_material(&p.materials, rname).is_some() || kit_palette.contains_key(rname)
                {
                    return Some(resolve_cad_app(rname));
                }
                let def =
                    omp_core::materials::default_appearance_for(rname, omp_core::materials::MaterialCategory::Custom);
                (def != omp_core::materials::MaterialAppearance::default()).then_some(def)
            });
            let color = if let Some(app) = region_app {
                let rgb = [app.color[0], app.color[1], app.color[2]];
                src.appearances.insert(next_comp, app);
                rgb
            } else {
                asset.regions.first().and_then(|r| r.color).unwrap_or_else(|| {
                    let c = CAD_PALETTE[color_idx % CAD_PALETTE.len()];
                    color_idx += 1;
                    c
                })
            };
            src.visuals.push(Visual::Body {
                id: body_id,
                comp: next_comp,
                shape: 4,
                dims: [1.0; 3],
                offset: [0.0; 3],
                color,
                name: asset.name.clone(),
                surf: Some(surf),
            });
        }

        src
    }

    /// Builds a single-frame [`StillSource`] directly from named world-space triangle meshes.
    pub fn from_meshes(name: &str, meshes: Vec<(String, Vec<[f64; 3]>, Vec<[u32; 3]>, [u8; 3])>) -> StillSource {
        let mut snap = Snapshot::default();
        let mut visuals = Vec::with_capacity(meshes.len());
        for (i, (mname, verts_f64, tris, color)) in meshes.into_iter().enumerate() {
            if verts_f64.is_empty() || tris.is_empty() {
                continue;
            }
            let verts: Vec<[f32; 3]> = verts_f64.into_iter().map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]).collect();
            let body_id = snap.bodies.len() as i32;
            snap.bodies.push([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
            visuals.push(Visual::Body {
                id: body_id,
                comp: (i as u32) + 1,
                shape: 4,
                dims: [1.0; 3],
                offset: [0.0; 3],
                color,
                name: mname,
                surf: Some(Arc::new(TriSurf { verts, tris })),
            });
        }
        StillSource {
            name: name.to_string(),
            visuals,
            frames: vec![snap],
            field_name: String::new(),
            has_results: false,
            mag_3d: None,
            cfd: None,
            warnings: Vec::new(),
            appearances: Default::default(),
            base_dir: None,
            extra_surfaces: None,
        }
    }

    /// Merges the component appearances of `p` (a result stores no project) into `self.appearances`
    /// without discarding CAD assembly / unbound geometry appearances, and sets the folder for
    /// relative texture paths (an empty path is the current folder; use [`model_dir`] to get the
    /// folder of a model file).
    pub fn with_materials(mut self, p: &Project, base_dir: Option<&Path>) -> StillSource {
        self.appearances.extend(omp_core::materials::component_appearances(p));
        self.base_dir = base_dir.map(|d| if d.as_os_str().is_empty() { PathBuf::from(".") } else { d.to_path_buf() });
        self
    }

    /// The stored frames of one case. A magnetics frequency sweep stores at most one snapshot for its frequencies: the frames
    /// are padded (with the last snapshot, or an empty one) to one per magnetics frame; a flow-only CFD case gets one empty
    /// snapshot per CFD frame. Err when the case has none of these.
    pub fn from_result(name: &str, r: &CaseResult) -> Result<StillSource, String> {
        let mut frames = if !r.frames.is_empty() {
            r.frames.clone()
        } else {
            (0..r.frame_count()).filter_map(|i| r.frame_at(i).map(|f| f.into_owned())).collect()
        };
        if has_mag3d_frames(&r.mag_3d) {
            let n = r.mag_3d.as_ref().map_or(0, |m| m.domains.iter().map(|d| d.frames.len()).max().unwrap_or(0));
            let fill = frames.last().cloned().unwrap_or_default();
            while frames.len() < n {
                frames.push(fill.clone());
            }
        }
        // a flow-only result (no bodies or parts) stores no snapshots: one empty snapshot per frame of its longest CFD domain, at
        // that frame's time, so the frames, --frame and --all-frames follow the flow
        if frames.is_empty()
            && let Some(d) =
                r.cfd.as_ref().and_then(|c| c.domains.iter().filter(|d| d.size[0] > 0.0).max_by_key(|d| d.frames.len()))
        {
            frames = d.frames.iter().map(|f| Snapshot { t: f.t, ..Default::default() }).collect();
        }
        if frames.is_empty() {
            return Err(match &r.error {
                Some(e) => format!("the case has no frames (it failed: {e})"),
                None => "the case has no stored frames".to_string(),
            });
        }
        let mut visuals = r.visuals.clone();
        if let Some(cfd) = &r.cfd {
            let mut extra_slots: Vec<(usize, usize)> = vec![];
            let base = frames.iter().map(|f| f.bodies.len()).max().unwrap_or(0);
            for f in &mut frames {
                if f.bodies.len() < base {
                    f.bodies.resize(base, [0.0, 0.0, -1e9, 1.0, 0.0, 0.0, 0.0]);
                }
            }
            for (di, d) in cfd.domains.iter().enumerate() {
                if d.size[0] <= 0.0 || d.frames.is_empty() {
                    continue;
                }
                for (si, s) in d.shapes.iter().enumerate() {
                    let (surf, color) = match s.kind {
                        ObjKind::Disk => match &s.surf {
                            Some(m) => (Some(m.clone()), obj_rgb(ObjKind::Disk)),
                            None => (Some(hub_surf(s.hub, 0.5 * s.hub)), [70, 74, 82]),
                        },
                        _ => (s.surf.clone(), obj_rgb(s.kind)),
                    };
                    let Some(surf) = surf else { continue };
                    let reach = surf
                        .verts
                        .iter()
                        .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt())
                        .fold(s.radius, f64::max);
                    visuals.push(Visual::Body {
                        id: (base + extra_slots.len()) as i32,
                        comp: s.id,
                        shape: 4,
                        dims: [reach; 3],
                        offset: [0.0; 3],
                        color,
                        name: s.comp.clone(),
                        surf: Some(Arc::new(surf)),
                    });
                    extra_slots.push((di, si));
                }
            }
            if !extra_slots.is_empty() {
                for f in &mut frames {
                    for &(di, si) in &extra_slots {
                        let d = &cfd.domains[di];
                        let fi = volume::cfd_frame_at(d, f.t);
                        let p = d.frames.get(fi).and_then(|fr| fr.poses.get(si)).map(|p| {
                            [p[0] as f64, p[1] as f64, p[2] as f64, p[3] as f64, p[4] as f64, p[5] as f64, p[6] as f64]
                        });
                        f.bodies.push(p.unwrap_or([0.0, 0.0, -1e9, 1.0, 0.0, 0.0, 0.0]));
                    }
                }
            }
        }
        Ok(StillSource {
            name: name.to_string(),
            visuals,
            frames,
            field_name: r.field_name.clone(),
            has_results: true,
            mag_3d: r.mag_3d.clone(),
            cfd: r.cfd.clone().filter(|c| !c.domains.is_empty()).map(Arc::new),
            warnings: vec![],
            appearances: Default::default(),
            base_dir: None,
            extra_surfaces: None,
        })
    }

    /// Whether the source has CFD domains with a 3D box and frames (drawn even without other visuals).
    pub fn has_cfd(&self) -> bool {
        self.cfd.as_ref().is_some_and(|c| c.domains.iter().any(|d| d.size[0] > 0.0 && !d.frames.is_empty()))
    }

    /// Number of frames.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }
}

/// Shared reference to a [`CaseResult`] used by [`LazyStillSource`] to fetch animation snapshots
/// on demand without copying every frame up front on the UI thread.
#[derive(Clone)]
pub enum OnDemandCase {
    Single(Arc<CaseResult>),
    Indexed { results: Arc<Vec<CaseResult>>, case_idx: usize },
}

impl OnDemandCase {
    #[inline]
    pub fn get(&self) -> Option<&CaseResult> {
        match self {
            Self::Single(r) => Some(r.as_ref()),
            Self::Indexed { results, case_idx } => results.get(*case_idx),
        }
    }
}

/// On-demand render/export source holding an `Arc`-backed [`CaseResult`] (or an existing
/// [`StillSource`]) and decoding/assembling each [`Snapshot`] only when a frame is rendered.
pub struct LazyStillSource {
    meta: StillSource,
    backing: Option<OnDemandCase>,
    frame_count: usize,
    raw_frame_count: usize,
    base_bodies: usize,
    cfd_extra_slots: Vec<(usize, usize)>,
    cfd_only_times: Vec<f64>,
    cached_field: Option<Field>,
}

impl LazyStillSource {
    /// Wraps an already-materialized [`StillSource`] (e.g. a model preview).
    pub fn from_still_source(src: StillSource) -> Self {
        let frame_count = src.frames.len();
        Self {
            meta: src,
            backing: None,
            frame_count,
            raw_frame_count: frame_count,
            base_bodies: 0,
            cfd_extra_slots: Vec::new(),
            cfd_only_times: Vec::new(),
            cached_field: None,
        }
    }

    /// Builds an on-demand source directly from an `Arc<CaseResult>` without cloning any frames.
    pub fn from_arc_result(name: &str, r: Arc<CaseResult>) -> Result<Self, String> {
        Self::from_backing(name, OnDemandCase::Single(r))
    }

    /// Builds an on-demand source from a shared `Arc<Vec<CaseResult>>` and case index without
    /// cloning any frames on the calling (UI) thread.
    pub fn from_results_arc(name: &str, results: Arc<Vec<CaseResult>>, case_idx: usize) -> Result<Self, String> {
        if case_idx >= results.len() {
            return Err(format!("case index {case_idx} out of range (have {})", results.len()));
        }
        Self::from_backing(name, OnDemandCase::Indexed { results, case_idx })
    }

    fn from_backing(name: &str, backing: OnDemandCase) -> Result<Self, String> {
        let r = backing.get().ok_or_else(|| "case result unavailable".to_string())?;
        let raw_frame_count = r.frame_count();
        let mut frame_count = raw_frame_count;
        if has_mag3d_frames(&r.mag_3d) {
            let n = r.mag_3d.as_ref().map_or(0, |m| m.domains.iter().map(|d| d.frames.len()).max().unwrap_or(0));
            frame_count = frame_count.max(n);
        }
        let mut cfd_only_times = Vec::new();
        if frame_count == 0
            && let Some(d) =
                r.cfd.as_ref().and_then(|c| c.domains.iter().filter(|d| d.size[0] > 0.0).max_by_key(|d| d.frames.len()))
        {
            cfd_only_times = d.frames.iter().map(|f| f.t).collect();
            frame_count = cfd_only_times.len();
        }
        if frame_count == 0 {
            return Err(match &r.error {
                Some(e) => format!("the case has no frames (it failed: {e})"),
                None => "the case has no stored frames".to_string(),
            });
        }

        let mut visuals = r.visuals.clone();
        let mut cfd_extra_slots: Vec<(usize, usize)> = Vec::new();
        let mut base_bodies = 0usize;
        if let Some(cfd) = &r.cfd {
            if !r.frames.is_empty() {
                base_bodies = r.frames.iter().map(|f| f.bodies.len()).max().unwrap_or(0);
            } else {
                let vis_max = visuals
                    .iter()
                    .filter_map(|v| match v {
                        Visual::Body { id, .. } if *id >= 0 => Some(*id as usize + 1),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0);
                let first_bodies = r.frame_at(0).map_or(0, |f| f.bodies.len());
                base_bodies = vis_max.max(first_bodies);
            }
            for (di, d) in cfd.domains.iter().enumerate() {
                if d.size[0] <= 0.0 || d.frames.is_empty() {
                    continue;
                }
                for (si, s) in d.shapes.iter().enumerate() {
                    let (surf, color) = match s.kind {
                        ObjKind::Disk => match &s.surf {
                            Some(m) => (Some(m.clone()), obj_rgb(ObjKind::Disk)),
                            None => (Some(hub_surf(s.hub, 0.5 * s.hub)), [70, 74, 82]),
                        },
                        _ => (s.surf.clone(), obj_rgb(s.kind)),
                    };
                    let Some(surf) = surf else { continue };
                    let reach = surf
                        .verts
                        .iter()
                        .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt())
                        .fold(s.radius, f64::max);
                    visuals.push(Visual::Body {
                        id: (base_bodies + cfd_extra_slots.len()) as i32,
                        comp: s.id,
                        shape: 4,
                        dims: [reach; 3],
                        offset: [0.0; 3],
                        color,
                        name: s.comp.clone(),
                        surf: Some(Arc::new(surf)),
                    });
                    cfd_extra_slots.push((di, si));
                }
            }
        }

        let cached_field = Some(result_field_for_case(r, &visuals));
        let meta = StillSource {
            name: name.to_string(),
            visuals,
            frames: Vec::new(),
            field_name: r.field_name.clone(),
            has_results: true,
            mag_3d: r.mag_3d.clone(),
            cfd: r.cfd.clone().filter(|c| !c.domains.is_empty()).map(Arc::new),
            warnings: vec![],
            appearances: Default::default(),
            base_dir: None,
            extra_surfaces: None,
        };
        Ok(Self {
            meta,
            backing: Some(backing),
            frame_count,
            raw_frame_count,
            base_bodies,
            cfd_extra_slots,
            cfd_only_times,
            cached_field,
        })
    }

    /// Borrows the lightweight metadata [`StillSource`] (visuals, appearances, CFD/mag metadata).
    #[inline]
    pub fn meta(&self) -> &StillSource {
        &self.meta
    }

    /// Mutably borrows the lightweight metadata [`StillSource`] (e.g. to set appearances, hidden
    /// parts, `base_dir`, or `extra_surfaces`).
    #[inline]
    pub fn meta_mut(&mut self) -> &mut StillSource {
        &mut self.meta
    }

    /// Borrows the underlying [`CaseResult`] when backed by an `Arc`.
    #[inline]
    pub fn case_result(&self) -> Option<&CaseResult> {
        self.backing.as_ref().and_then(OnDemandCase::get)
    }

    /// Number of frames available.
    #[inline]
    pub fn frame_count(&self) -> usize {
        if self.backing.is_some() { self.frame_count } else { self.meta.frames.len() }
    }

    /// Whether the source has CFD domains with a 3D box and frames.
    #[inline]
    pub fn has_cfd(&self) -> bool {
        self.meta.has_cfd()
    }

    /// Fetches frame `idx` on demand (zero-copy borrow when in-memory without extra CFD body
    /// slots, or single-frame decode from the paged [`ResultStore`]).
    pub fn frame_at(&self, idx: usize) -> Option<Cow<'_, Snapshot>> {
        let Some(backing) = &self.backing else {
            return self.meta.frames.get(idx).map(Cow::Borrowed);
        };
        if idx >= self.frame_count {
            return None;
        }
        let case = backing.get()?;
        let base_snap: Cow<'_, Snapshot> = if self.raw_frame_count > 0 {
            let src_idx = idx.min(self.raw_frame_count - 1);
            match case.frame_at(src_idx)? {
                FrameRef::Borrowed(s) => Cow::Borrowed(s),
                FrameRef::Shared(arc) => Cow::Owned((*arc).clone()),
            }
        } else if let Some(&t) = self.cfd_only_times.get(idx) {
            Cow::Owned(Snapshot { t, ..Default::default() })
        } else {
            Cow::Owned(Snapshot::default())
        };
        if self.cfd_extra_slots.is_empty() {
            return Some(base_snap);
        }
        let mut snap = base_snap.into_owned();
        if snap.bodies.len() < self.base_bodies {
            snap.bodies.resize(self.base_bodies, [0.0, 0.0, -1e9, 1.0, 0.0, 0.0, 0.0]);
        }
        if let Some(cfd) = &self.meta.cfd {
            for &(di, si) in &self.cfd_extra_slots {
                let d = &cfd.domains[di];
                let fi = volume::cfd_frame_at(d, snap.t);
                let p = d.frames.get(fi).and_then(|fr| fr.poses.get(si)).map(|p| {
                    [p[0] as f64, p[1] as f64, p[2] as f64, p[3] as f64, p[4] as f64, p[5] as f64, p[6] as f64]
                });
                snap.bodies.push(p.unwrap_or([0.0, 0.0, -1e9, 1.0, 0.0, 0.0, 0.0]));
            }
        }
        Some(Cow::Owned(snap))
    }

    /// Reconstructs deformable terrain tiles at `idx` using `CaseResult::soil_at` when backed.
    fn soil_at(&self, idx: usize) -> Vec<Vec<TerrainTile>> {
        if let Some(case) = self.case_result() {
            if self.raw_frame_count > 0 {
                return case.soil_at(idx.min(self.raw_frame_count - 1));
            }
            return Vec::new();
        }
        omp_core::run::soil_at(&self.meta.frames, idx)
    }
}

/// Internal unified view over an eager [`StillSource`] or an on-demand [`LazyStillSource`].
#[derive(Clone, Copy)]
enum SourceRef<'a> {
    Eager(&'a StillSource),
    Lazy(&'a LazyStillSource),
}

impl<'a> SourceRef<'a> {
    #[inline]
    fn meta(self) -> &'a StillSource {
        match self {
            Self::Eager(s) => s,
            Self::Lazy(s) => &s.meta,
        }
    }

    #[inline]
    fn frame_count(self) -> usize {
        match self {
            Self::Eager(s) => s.frame_count(),
            Self::Lazy(s) => s.frame_count(),
        }
    }

    fn frame_at(self, idx: usize) -> Option<Cow<'a, Snapshot>> {
        match self {
            Self::Eager(s) => s.frames.get(idx).map(Cow::Borrowed),
            Self::Lazy(s) => s.frame_at(idx),
        }
    }

    fn soil_at(self, idx: usize) -> Vec<Vec<TerrainTile>> {
        match self {
            Self::Eager(s) => omp_core::run::soil_at(&s.frames, idx),
            Self::Lazy(s) => s.soil_at(idx),
        }
    }

    fn result_field(self) -> Field {
        match self {
            Self::Eager(s) => result_field(s),
            Self::Lazy(s) => s.cached_field.unwrap_or_else(|| result_field(&s.meta)),
        }
    }
}

/// Determines default field coloring for a [`CaseResult`] without decoding every disk frame.
fn result_field_for_case(r: &CaseResult, visuals: &[Visual]) -> Field {
    let has_stress_vis = visuals.iter().any(|v| matches!(v, Visual::Mesh { stress: Some(_), .. }));
    if !r.frames.is_empty() {
        let has_stress = visuals.iter().any(|v| {
            matches!(v, Visual::Mesh { stress: Some(si), .. }
                if r.frames.iter().any(|f| f.stress.get(*si).is_some_and(|s| !s.is_empty())))
        });
        if has_stress {
            return Field::Stress;
        }
        if r.frames.iter().any(|f| !f.field.is_empty()) {
            return Field::Scalar;
        }
    } else if let Some(st) = r.store_stats() {
        if has_stress_vis && st.has_stress {
            return Field::Stress;
        }
        if st.field_range.is_some() {
            return Field::Scalar;
        }
    } else if let Some(f0) = r.frame_at(0) {
        let has_stress = visuals.iter().any(|v| {
            matches!(v, Visual::Mesh { stress: Some(si), .. }
                if f0.stress.get(*si).is_some_and(|s| !s.is_empty()))
        });
        if has_stress {
            return Field::Stress;
        }
        if !f0.field.is_empty() {
            return Field::Scalar;
        }
    }
    if has_mag3d_frames(&r.mag_3d) { Field::MagB } else { Field::Displacement }
}

/// Orthographic window of a custom camera: `true` fits the model, a number is the visible height [m] of the smaller
/// image side.
#[derive(Clone, Copy, Deserialize, Serialize, Debug, PartialEq)]
#[serde(untagged)]
pub enum Ortho {
    Fit(bool),
    Height(f64),
}

/// A custom camera as JSON (`omp-cli render --camera`). Either `eye` (looking at `target`, default: the model center,
/// with `up`, default +Z) or an orbit around `target` (`yaw`, `pitch` [deg], `dist` [m]; the defaults are the thumbnail
/// view). `fov` [deg] is the field of view of the smaller image side (default 45.8), `ortho` switches to an orthographic
/// view.
#[derive(Clone, Default, Deserialize, Serialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct CameraParams {
    pub eye: Option<[f64; 3]>,
    pub target: Option<[f64; 3]>,
    pub up: Option<[f64; 3]>,
    pub fov: Option<f64>,
    pub ortho: Option<Ortho>,
    pub yaw: Option<f64>,
    pub pitch: Option<f64>,
    pub dist: Option<f64>,
}

impl CameraParams {
    /// Parses inline JSON (text starting with `{`) or the JSON file at that path.
    pub fn parse(arg: &str) -> Result<CameraParams, String> {
        let text = if arg.trim_start().starts_with('{') {
            arg.to_string()
        } else {
            std::fs::read_to_string(arg).map_err(|e| format!("cannot read camera file '{arg}': {e}"))?
        };
        serde_json::from_str(&text).map_err(|e| format!("bad camera JSON: {e}"))
    }
}

/// Display of the 3D magnetics domains of a result (`--mag3d`): the options of the viewer's magnetics panel and the
/// harmonic phase.
#[derive(Clone, Debug)]
pub struct MagDisplay {
    pub opts: Mag3dOpts,
    /// harmonic phase [rad] of the frame when `opts.animate_harmonic` is on (default 0)
    pub phase: Option<f32>,
}

/// Whether and how the magnetics domains of the source are drawn.
#[derive(Clone, Debug, Default)]
pub enum MagSetting {
    /// the viewer's default display (surface, slice and vectors) when the source has 3D magnetics frames
    #[default]
    Default,
    Off,
    Custom(MagDisplay),
}

/// The display options as JSON (`omp-cli render --mag3d '{...}'`): the fields of [`Mag3dOpts`] by name; `field` is one of
/// `bmag bx by bz hmag hx hy hz jmag loss energy phi`; `phase` [rad] is the harmonic phase.
#[derive(Clone, Default, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct MagParams {
    pub field: Option<String>,
    pub active_domain: Option<usize>,
    pub global_range: Option<bool>,
    pub show_surface: Option<bool>,
    pub skip_air_surface: Option<bool>,
    pub show_slice: Option<bool>,
    pub slice_axis: Option<usize>,
    pub slice_pos: Option<f32>,
    pub slice_alpha: Option<f32>,
    pub show_vectors: Option<bool>,
    pub vector_h: Option<bool>,
    pub max_vectors: Option<usize>,
    pub show_streamlines: Option<bool>,
    pub n_streamlines: Option<usize>,
    pub show_isosurface: Option<bool>,
    pub iso_frac: Option<f32>,
    pub iso_alpha: Option<f32>,
    pub animate_harmonic: Option<bool>,
    pub phase: Option<f32>,
}

impl MagParams {
    /// The options these parameters make from the defaults of the viewer.
    pub fn display(&self) -> Result<MagDisplay, String> {
        let mut o = Mag3dOpts::default();
        if let Some(f) = &self.field {
            o.field =
                Mag3dField::ALL.into_iter().find(|m| baseline::field_tag(*m) == f.to_ascii_lowercase()).ok_or_else(
                    || format!("unknown mag3d field '{f}' (one of bmag bx by bz hmag hx hy hz jmag loss energy phi)"),
                )?;
        }
        if let Some(v) = self.active_domain {
            o.active_domain = Some(v);
        }
        macro_rules! set {
            ($($k:ident),*) => { $(if let Some(v) = self.$k { o.$k = v; })* };
        }
        set!(
            global_range,
            show_surface,
            skip_air_surface,
            show_slice,
            slice_axis,
            slice_pos,
            slice_alpha,
            show_vectors,
            vector_h,
            max_vectors,
            show_streamlines,
            n_streamlines,
            show_isosurface,
            iso_frac,
            iso_alpha,
            animate_harmonic
        );
        let phase = self.phase.or(o.animate_harmonic.then_some(0.0));
        Ok(MagDisplay { opts: o, phase })
    }
}

impl MagSetting {
    /// Parses `--mag3d`: `none` (hide the magnetics), `default`, JSON (inline or a file, see [`MagParams`]) or a comma list of the
    /// layers to show, from `surface slice vectors streamlines isosurface`.
    pub fn parse(arg: &str) -> Result<MagSetting, String> {
        let a = arg.trim();
        if matches!(a, "none" | "off") {
            return Ok(MagSetting::Off);
        }
        if a == "default" {
            return Ok(MagSetting::Default);
        }
        if a.starts_with('{') || Path::new(a).is_file() {
            let text = if a.starts_with('{') {
                a.to_string()
            } else {
                std::fs::read_to_string(a).map_err(|e| format!("cannot read mag3d file '{a}': {e}"))?
            };
            let p: MagParams = serde_json::from_str(&text).map_err(|e| format!("bad mag3d JSON: {e}"))?;
            return p.display().map(MagSetting::Custom);
        }
        let mut o = Mag3dOpts {
            show_surface: false,
            show_slice: false,
            show_vectors: false,
            show_streamlines: false,
            show_isosurface: false,
            ..Default::default()
        };
        for layer in a.split(',').map(str::trim).filter(|l| !l.is_empty()) {
            match layer {
                "surface" => o.show_surface = true,
                "slice" => o.show_slice = true,
                "vectors" => o.show_vectors = true,
                "streamlines" => o.show_streamlines = true,
                "isosurface" => o.show_isosurface = true,
                _ => {
                    return Err(format!(
                        "unknown mag3d layer '{layer}' (none, JSON, or a list of surface slice vectors streamlines isosurface)"
                    ));
                }
            }
        }
        Ok(MagSetting::Custom(MagDisplay { opts: o, phase: None }))
    }
}

/// Which scalar the path tracer renders as a volume.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum VolumeChoice {
    /// vorticity magnitude of the CFD domains without a free surface; nothing otherwise
    #[default]
    Auto,
    None,
    Cfd(CfdQuantity),
    Mag(MagQuantity),
}

/// Volume rendering of a still (`omp-cli render --volume`, path tracer presets only; the raster draws the CFD box outlines).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VolumeSetting {
    pub choice: VolumeChoice,
    /// factor on the extinction of the transfer function (`--volume-opacity`)
    pub opacity: f32,
    /// transfer function (None: the default of the quantity)
    pub tf: Option<TransferFunction>,
    /// liquid surfaces of free-surface VOF / SPH domains (None: on)
    pub liquid: Option<bool>,
    /// multiplier on the liquid's Beer-Lambert absorption (1: physical preset absorption, e.g. pure water Pope & Fry 1997)
    pub liquid_absorption: f32,
    /// the volume also attenuates secondary rays and casts shadows (off: it is seen along camera rays only)
    pub shadows: bool,
}

impl Default for VolumeSetting {
    fn default() -> Self {
        VolumeSetting {
            choice: VolumeChoice::Auto,
            opacity: 1.0,
            tf: None,
            liquid: None,
            liquid_absorption: 1.0,
            shadows: false,
        }
    }
}

/// `--volume` as JSON: `field` (as the plain argument), `opacity`, `tf` ([`TransferFunction`]), `liquid`, `liquid_absorption`,
/// `shadows`.
#[derive(Clone, Default, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct VolumeParams {
    pub field: Option<String>,
    pub opacity: Option<f32>,
    pub tf: Option<TransferFunction>,
    pub liquid: Option<bool>,
    pub liquid_absorption: Option<f32>,
    pub shadows: Option<bool>,
}

impl Serialize for VolumeChoice {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.name())
    }
}

impl<'de> Deserialize<'de> for VolumeChoice {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        Ok(VolumeChoice::parse(&name))
    }
}

impl VolumeChoice {
    /// The name [`parse`](Self::parse) turns back into this choice (the settings files of the viewer store it).
    pub fn name(&self) -> String {
        match self {
            VolumeChoice::Auto => "auto".to_string(),
            VolumeChoice::None => "none".to_string(),
            VolumeChoice::Cfd(CfdQuantity::Speed) => "speed".to_string(),
            VolumeChoice::Cfd(CfdQuantity::Vorticity) => "vorticity".to_string(),
            VolumeChoice::Cfd(CfdQuantity::QCriterion) => "qcrit".to_string(),
            VolumeChoice::Cfd(CfdQuantity::Temperature) => "temperature".to_string(),
            VolumeChoice::Cfd(CfdQuantity::Pressure) => "pressure".to_string(),
            VolumeChoice::Cfd(CfdQuantity::Extra(n)) => n.clone(),
            VolumeChoice::Mag(MagQuantity::BMag) => "bmag".to_string(),
            VolumeChoice::Mag(MagQuantity::HMag) => "hmag".to_string(),
            VolumeChoice::Mag(MagQuantity::JMag) => "jmag".to_string(),
        }
    }

    /// `auto`, `none`, `speed`, `vorticity`, `qcrit`, `temperature`, `pressure`, `bmag`, `hmag`, `jmag`, or the name of an extra
    /// field of the CFD domains (species, `phi` for the fill fraction).
    pub fn parse(s: &str) -> VolumeChoice {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => VolumeChoice::Auto,
            "none" | "off" => VolumeChoice::None,
            x => match MagQuantity::parse(x) {
                Some(m) => VolumeChoice::Mag(m),
                None => VolumeChoice::Cfd(CfdQuantity::parse(s)),
            },
        }
    }
}

impl VolumeSetting {
    /// Parses `--volume`: a quantity name (see [`VolumeChoice::parse`]) or JSON (inline or a file, see [`VolumeParams`]).
    pub fn parse(arg: &str) -> Result<VolumeSetting, String> {
        let a = arg.trim();
        if !(a.starts_with('{') || (a.ends_with(".json") && Path::new(a).is_file())) {
            return Ok(VolumeSetting { choice: VolumeChoice::parse(a), ..Default::default() });
        }
        let text = if a.starts_with('{') {
            a.to_string()
        } else {
            std::fs::read_to_string(a).map_err(|e| format!("cannot read volume file '{a}': {e}"))?
        };
        let p: VolumeParams = serde_json::from_str(&text).map_err(|e| format!("bad volume JSON: {e}"))?;
        if let Some(tf) = &p.tf {
            tf.colormap(false)?;
        }
        Ok(VolumeSetting {
            choice: p.field.as_deref().map_or(VolumeChoice::Auto, VolumeChoice::parse),
            opacity: p.opacity.unwrap_or(1.0).max(0.0),
            tf: p.tf,
            liquid: p.liquid,
            liquid_absorption: p.liquid_absorption.unwrap_or(1.0).max(0.0),
            shadows: p.shadows.unwrap_or(false),
        })
    }
}

/// Which camera a still is taken from.
#[derive(Clone, Debug)]
pub enum CameraSpec {
    /// the thumbnail view of the whole model
    Fit,
    /// one of the fixed cameras of the scripted scene check (0 or 1), with the extra geometry of camera 1 and the viewer's extraction
    Baseline(u8),
    Custom(CameraParams),
}

/// One still to render.
#[derive(Clone, Debug)]
pub struct StillRequest {
    /// frame index (None: the last)
    pub frame: Option<usize>,
    pub preset: Preset,
    pub width: usize,
    pub height: usize,
    /// samples per pixel of the path tracer presets (ignored by `raster`)
    pub spp: u32,
    pub camera: CameraSpec,
    /// display of the 3D magnetics domains of the source
    pub mag3d: MagSetting,
    /// path tracer: color pipeline (None: data-faithful when the scene has colormapped surfaces, else cinematic)
    pub color_mode: Option<ColorMode>,
    /// path tracer: path vertices that receive direct light (None: 2 for `enhanced`, 6 for `pt`, 16 for `offline`)
    pub max_depth: Option<u32>,
    /// path tracer: seed of the random numbers
    pub seed: u32,
    /// path tracer: stop adding samples after this time [ms]
    pub time_budget_ms: Option<f64>,
    /// path tracer, cinematic mode: exposure [EV]
    pub exposure_ev: f32,
    /// enable 4-wavelength hero spectral transport across 380–780 nm (`FLAG_SPECTRAL`)
    pub spectral: bool,
    /// physical camera exposure settings used when `color_mode == PhysicalSensor` or `preset == Preset::Pbr`
    pub phys_cam: pt::PhysicalCameraSettings,
    /// path tracer: volume and liquid surfaces of CFD / magnetics results
    pub volume: VolumeSetting,
    /// path tracer: lighting environment (preset, HDRI, intensity, rotation, sun, ground); the default is the key light of
    /// the viewer, bit for bit. The raster ignores it.
    pub env: EnvSettings,
    /// whether to draw the twelve outline edges of each CFD domain box (default: true; `--no-cfd-box` hides them)
    pub show_cfd_box: bool,
}

impl StillRequest {
    /// Samples per pixel when the user gives none: 1 for the raster, 16 for `enhanced`, 64 for `pt`, 256 for `offline`.
    pub fn default_spp(preset: Preset) -> u32 {
        match preset {
            Preset::Raster => 1,
            Preset::Enhanced => 16,
            Preset::Pt | Preset::Pbr => 64,
            Preset::Offline => 256,
        }
    }
}

impl Default for StillRequest {
    fn default() -> Self {
        StillRequest {
            frame: None,
            preset: Preset::Raster,
            width: 1280,
            height: 720,
            spp: 1,
            camera: CameraSpec::Fit,
            mag3d: MagSetting::Default,
            color_mode: None,
            max_depth: None,
            seed: 1,
            time_budget_ms: None,
            exposure_ev: 0.0,
            spectral: false,
            phys_cam: pt::PhysicalCameraSettings::default(),
            volume: VolumeSetting::default(),
            env: EnvSettings::default(),
            show_cfd_box: true,
        }
    }
}

/// An image made by a backend.
pub struct BackendImage {
    /// RGBA, 8 bits, row by row from the top left
    pub rgba: Vec<u8>,
    /// projection (raster) or scene conversion, BVH build and upload (path tracer) [ms]
    pub project_ms: f64,
    /// rasterization or the path-traced render [ms]
    pub raster_ms: f64,
    /// samples per pixel actually rendered
    pub spp: u32,
    /// backend details for the sidecar (path tracer: adapter, BVH, rays, color mode)
    pub info: Option<serde_json::Value>,
    /// the other outputs asked for in [`StillOutputs`]
    pub extra: StillExtra,
}

/// Which outputs besides the 8-bit image a backend shall make (they cost time and memory, so they are asked for).
#[derive(Clone, Debug, Default)]
pub struct StillOutputs {
    /// display-encoded float image (16-bit PNG)
    pub display: bool,
    /// linear float image (OpenEXR)
    pub linear: bool,
    /// first-hit albedo, normal, depth and field value (path tracer presets)
    pub aux: bool,
    /// denoise the path-traced image with OIDN (the caller has checked that it is available)
    pub oidn: bool,
    /// optional cancellation flag polled mid-frame to abort a long render promptly
    pub cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// Float outputs of a still ([`StillOutputs`]); `None` where the backend does not make them.
#[derive(Default)]
pub struct StillExtra {
    /// display-encoded sRGB, `rgb` as `f32` in 0..1 per pixel, composited over the background (the 16-bit PNG)
    pub display: Option<Vec<f32>>,
    /// linear premultiplied `rgba` per pixel. Path tracer presets `pt` and `offline`: the scene-referred radiance (the accumulator
    /// before the tone curve, `a` the covered fraction of the pixel, transparent background). `enhanced`: the display image of the
    /// denoiser decoded to linear light (display-referred). `raster`: the 8-bit image decoded to linear light.
    pub linear: Option<Vec<f32>>,
    /// the linear image is scene-referred radiance (the tone curve and the exposure of the preset are not applied)
    pub scene_referred: bool,
    /// first-hit albedo, normal (world axes), depth [m] and field value; the value is in the units of the legend of the still
    pub aux: Option<PtAux>,
    /// OIDN denoised the image
    pub oidn: bool,
}

/// A renderer of extracted scenes.
pub trait StillBackend {
    fn name(&self) -> &'static str;
    /// the graphics adapter in use (None for the CPU)
    fn adapter(&self) -> Option<String> {
        None
    }
    /// Whether the extraction shall make view-dependent decisions for the camera (see [`RenderScene::extract`]).
    fn lod(&self) -> bool {
        false
    }
    fn render(&self, scene: &RenderScene, cam: &Cam, bg: Color32, req: &StillRequest) -> Result<BackendImage, String> {
        self.render_with(scene, cam, bg, req, &StillOutputs::default())
    }
    /// The image and the float outputs of `want`.
    fn render_with(
        &self,
        scene: &RenderScene,
        cam: &Cam,
        bg: Color32,
        req: &StillRequest,
        want: &StillOutputs,
    ) -> Result<BackendImage, String>;
}

/// sRGB 8-bit RGBA to premultiplied linear RGBA (alpha 1).
pub(crate) fn decode_rgba8(rgba: &[u8]) -> Vec<f32> {
    let lut = pt_scene::srgb_u8_lut();
    rgba.chunks_exact(4).flat_map(|p| [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], 1.0]).collect()
}

/// The software z-buffer of the 3D viewer ([`cpu_raster::rasterize`]).
pub struct CpuRaster;

impl StillBackend for CpuRaster {
    fn name(&self) -> &'static str {
        "cpu_raster"
    }
    fn render_with(
        &self,
        scene: &RenderScene,
        cam: &Cam,
        bg: Color32,
        req: &StillRequest,
        want: &StillOutputs,
    ) -> Result<BackendImage, String> {
        let t0 = Instant::now();
        let sc = project(scene, cam);
        let project_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let r = cpu_raster::rasterize(&sc, emath::Pos2::ZERO, req.width, req.height, 1.0, bg, false);
        let rgba = r.rgba_bytes();
        let extra = StillExtra {
            linear: want.linear.then(|| decode_rgba8(&rgba)),
            scene_referred: false,
            ..Default::default()
        };
        Ok(BackendImage { rgba, project_ms, raster_ms: t1.elapsed().as_secs_f64() * 1e3, spp: 1, info: None, extra })
    }
}

/// The compute-shader path tracer (tier T2 with ray queries when the adapter has them, else T1) behind the presets `enhanced`, `pt` and `offline`.
pub struct PtBackend {
    preset: Preset,
    tracer: std::sync::Arc<pt::PathTracer>,
    scene_cache: std::sync::Mutex<Option<pt::PtScene>>,
}

impl PtBackend {
    /// Path vertices that receive direct light.
    fn depth(&self, req: &StillRequest) -> u32 {
        req.max_depth.unwrap_or(match self.preset {
            Preset::Enhanced => 2,
            Preset::Offline => 16,
            Preset::Pbr => 8,
            _ => 6,
        })
    }
}

impl StillBackend for PtBackend {
    fn name(&self) -> &'static str {
        match self.preset {
            Preset::Enhanced => "pt_enhanced",
            Preset::Offline => "pt_offline",
            Preset::Pbr => "pt_pbr",
            _ => "pt",
        }
    }
    fn adapter(&self) -> Option<String> {
        Some(self.tracer.adapter())
    }
    fn render_with(
        &self,
        scene: &RenderScene,
        cam: &Cam,
        bg: Color32,
        req: &StillRequest,
        want: &StillOutputs,
    ) -> Result<BackendImage, String> {
        let t0 = Instant::now();
        let geom = PtGeometry::from_render_scene(scene, cam);
        if geom.tris.is_empty() && geom.spheres.is_empty() && geom.capsules.is_empty() {
            return Err("the scene has no geometry to trace".to_string());
        }
        let lighting = env::lighting(&req.env, scene.light, scene.base_dir.as_deref())?;
        let mut sc_guard = self.scene_cache.lock().unwrap_or_else(|e| e.into_inner());
        let sc = match sc_guard.as_mut() {
            Some(sc) => {
                self.tracer.update_scene_blocking(sc, &geom, &lighting, BuildQuality::Medium)?;
                sc
            }
            None => sc_guard.insert(self.tracer.prepare(&geom, &lighting, BuildQuality::Medium)?),
        };
        let camera = PtCamera::from_cam(cam, &sc.space(), req.width as u32, req.height as u32);
        let mode = if self.preset == Preset::Pbr {
            req.color_mode.unwrap_or(ColorMode::PhysicalSensor)
        } else {
            req.color_mode.unwrap_or(if geom.has_colormapped() {
                ColorMode::DataFaithful
            } else {
                ColorMode::Cinematic
            })
        };
        let opts = PtOptions {
            spp: req.spp.max(1),
            max_depth: self.depth(req),
            seed: req.seed,
            mode,
            exposure_ev: req.exposure_ev,
            spectral: req.spectral || req.preset == Preset::Pbr,
            phys_cam: req.phys_cam,
            time_budget_ms: req.time_budget_ms,
            cancel: want.cancel.clone(),
            ..Default::default()
        };
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let r = self.tracer.render(sc, &camera, &opts)?;
        if want.cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(pt::CANCELLED.to_string());
        }
        let bgc = [bg.r(), bg.g(), bg.b()];
        let mut extra = StillExtra { scene_referred: true, ..Default::default() };
        // the first-hit images of the path tracer (also the guides of the OIDN filter); the tier is the one that made the image
        let tier = if r.stats.tier == "T2" { Tier::T2 } else { Tier::T1 };
        if want.aux || want.oidn {
            extra.aux = Some(self.tracer.render_aux(sc, &camera, &opts, tier)?);
        }
        let mut lin = (want.linear || want.display || want.oidn).then(|| r.to_linear_rgba());
        let mut rgba = None;
        let mut oidn_note = serde_json::Value::Null;
        if want.oidn
            && let Some(l) = lin.as_mut()
        {
            let n = l.len() / 4;
            let mut color: Vec<f32> = (0..n).flat_map(|i| [l[4 * i], l[4 * i + 1], l[4 * i + 2]]).collect();
            let aux = extra.aux.as_ref();
            let t_oidn = Instant::now();
            match super::oidn::denoise(
                &mut color,
                aux.map(|a| a.albedo.as_slice()),
                aux.map(|a| a.normal.as_slice()),
                r.width,
                r.height,
            ) {
                Ok(()) => {
                    for i in 0..n {
                        l[4 * i..4 * i + 3].copy_from_slice(&color[3 * i..3 * i + 3]);
                    }
                    extra.oidn = true;
                    oidn_note = serde_json::json!({ "ms": t_oidn.elapsed().as_secs_f64() * 1e3, "albedo": true, "normal": true });
                }
                Err(e) => oidn_note = serde_json::json!({ "error": e }),
            }
        }
        if extra.oidn || want.display {
            let l = lin.as_ref().ok_or("internal: no linear image")?;
            let disp = pt::display_from_linear_phys_sized(l, r.width, r.height, bgc, mode, req.exposure_ev, &req.phys_cam);
            if extra.oidn {
                rgba = Some(
                    disp.chunks_exact(4)
                        .flat_map(|p| [p[0], p[1], p[2], 1.0].map(|c| (c * 255.0 + 0.5) as u8))
                        .collect::<Vec<u8>>(),
                );
            }
            if want.display {
                extra.display = Some(disp.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect());
            }
        }
        let mut rgba = rgba.unwrap_or_else(|| r.to_rgba8_phys(bgc, mode, req.exposure_ev, &req.phys_cam));
        if mode == ColorMode::PhysicalSensor && req.phys_cam.show_hud {
            super::hud::draw_exposure_badge(
                &mut rgba,
                req.width as u32,
                req.height as u32,
                &req.phys_cam.hud_label(),
                super::hud::HudAnchor::BottomRight,
            );
        }
        if want.linear {
            extra.linear = lin;
        }
        if !want.aux {
            extra.aux = None;
        }
        let render_ms = t1.elapsed().as_secs_f64() * 1e3;
        let bvh = sc.stats();
        let info = serde_json::json!({
            "tier": r.stats.tier,
            "tier_note": r.stats.tier_note,
            "rq_build_ms": sc.rq_build_ms(),
            "preset_note": match self.preset {
                Preset::Enhanced => "enhanced = the path tracer with 2 path vertices (direct light with shadows, one bounce)",
                Preset::Offline => "offline = fixed sample count, 16 path vertices, no denoiser",
                Preset::Pbr => "pbr = spectral hero-wavelength path tracer with ISO 12232:2019 physical camera sensor",
                _ => "pt = progressive path tracer, 6 path vertices",
            },
            "color_mode": mode,
            "max_depth": opts.max_depth,
            "seed": opts.seed,
            "bvh": { "triangles": bvh.triangles, "spheres": bvh.spheres, "capsules": bvh.capsules, "nodes": bvh.nodes, "max_depth": bvh.max_depth, "sah_cost": bvh.sah_cost, "build_ms": bvh.bvh_ms, "scene_build_ms": bvh.total_ms },
            "upload_ms": sc.upload_ms,
            "render_space": { "center": sc.space().center, "radius": sc.space().radius },
            "light": sc.light,
            "features": pt::feature_summary(&geom),
            "env": req.env.label(),
            "gpu_ms": r.stats.gpu_ms,
            "ms_per_spp": r.stats.ms_per_spp_median,
            "mrays_per_s": r.stats.mrays_per_s,
            "rays": r.stats.rays,
            "samples": r.stats.samples,
            "tile": r.stats.tile,
            "tile_changes": r.stats.tile_changes,
            "max_dispatch_ms": r.stats.max_dispatch_ms,
            "dispatches": r.stats.dispatches,
            "bad_samples": r.stats.bad_samples,
            "clipped_samples": r.stats.clipped_samples,
            "device_errors": r.stats.device_errors,
            "oidn": oidn_note,
        });
        Ok(BackendImage { rgba, project_ms: prep_ms, raster_ms: render_ms, spp: r.spp, info: Some(info), extra })
    }
}

/// The `enhanced` preset: the path tracer of the live view at a fixed sample count, headless. One frame of `spp` samples with two path
/// vertices, filtered by the edge-avoiding a-trous denoiser ([`live::render_denoised`]: five iterations
/// guided by normal, position, color and field value; the albedo and the colormapped surfaces are not filtered, so legend colors
/// and value edges stay exact).
pub struct EnhancedBackend {
    tracer: std::sync::Arc<pt::PathTracer>,
    denoiser: Denoiser,
    scene_cache: std::sync::Mutex<Option<pt::PtScene>>,
    targets_cache: std::sync::Mutex<Option<live::DenoisedTargets>>,
}

impl StillBackend for EnhancedBackend {
    fn name(&self) -> &'static str {
        "pt_enhanced"
    }
    fn adapter(&self) -> Option<String> {
        Some(self.tracer.adapter())
    }
    fn render_with(
        &self,
        scene: &RenderScene,
        cam: &Cam,
        bg: Color32,
        req: &StillRequest,
        want: &StillOutputs,
    ) -> Result<BackendImage, String> {
        let t0 = Instant::now();
        let geom = PtGeometry::from_render_scene(scene, cam);
        if geom.tris.is_empty() && geom.spheres.is_empty() && geom.capsules.is_empty() {
            return Err("the scene has no geometry to trace".to_string());
        }
        let lighting = env::lighting(&req.env, scene.light, scene.base_dir.as_deref())?;
        let mut sc_guard = self.scene_cache.lock().unwrap_or_else(|e| e.into_inner());
        let sc = match sc_guard.as_mut() {
            Some(sc) => {
                self.tracer.update_scene_blocking(sc, &geom, &lighting, BuildQuality::Medium)?;
                sc
            }
            None => sc_guard.insert(self.tracer.prepare(&geom, &lighting, BuildQuality::Medium)?),
        };
        let camera = PtCamera::from_cam(cam, &sc.space(), req.width as u32, req.height as u32);
        let mode = req.color_mode.unwrap_or(if geom.has_colormapped() {
            ColorMode::DataFaithful
        } else {
            ColorMode::Cinematic
        });
        let max_depth = req.max_depth.unwrap_or(2);
        let opts = PtOptions {
            spp: req.spp.max(1),
            max_depth,
            seed: req.seed,
            mode,
            exposure_ev: req.exposure_ev,
            spectral: req.spectral || req.preset == Preset::Pbr,
            phys_cam: req.phys_cam,
            cancel: want.cancel.clone(),
            ..Default::default()
        };
        if want.cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(pt::CANCELLED.to_string());
        }
        let prep_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let frame = {
            let mut targets_guard = self.targets_cache.lock().unwrap_or_else(|e| e.into_inner());
            live::render_denoised_cached(&self.tracer, &self.denoiser, sc, &camera, &opts, true, &mut targets_guard)?
        };
        let mut rgba = frame.to_rgba8([bg.r(), bg.g(), bg.b()]);
        if mode == ColorMode::PhysicalSensor && req.phys_cam.show_hud {
            super::hud::draw_exposure_badge(
                &mut rgba,
                req.width as u32,
                req.height as u32,
                &req.phys_cam.hud_label(),
                super::hud::HudAnchor::BottomRight,
            );
        }
        let mut extra = StillExtra::default();
        if want.display {
            let bgf = [bg.r(), bg.g(), bg.b()].map(|c| c as f32 / 255.0);
            extra.display = Some(
                frame
                    .rgba
                    .chunks_exact(4)
                    .flat_map(|p| {
                        let a = p[3].clamp(0.0, 1.0);
                        [0, 1, 2].map(|k| (p[k].clamp(0.0, 1.0) + (1.0 - a) * bgf[k]).clamp(0.0, 1.0))
                    })
                    .collect(),
            );
        }
        if want.linear {
            // the denoiser delivers display-encoded premultiplied colors: decode them (display-referred, not scene radiance)
            extra.linear = Some(
                frame
                    .rgba
                    .chunks_exact(4)
                    .flat_map(|p| {
                        let a = p[3].clamp(0.0, 1.0);
                        let l =
                            |c: f32| if a > 0.0 { pt_scene::srgb_to_linear((c / a).clamp(0.0, 1.0)) * a } else { 0.0 };
                        [l(p[0]), l(p[1]), l(p[2]), a]
                    })
                    .collect(),
            );
        }
        if want.aux {
            let tier = frame.tier;
            extra.aux = Some(self.tracer.render_aux(sc, &camera, &opts, tier)?);
        }
        let render_ms = t1.elapsed().as_secs_f64() * 1e3;
        let bvh = sc.stats();
        let info = serde_json::json!({
            "tier": frame.tier.label(),
            "rq_build_ms": sc.rq_build_ms(),
            "preset_note": "enhanced = the path tracer of the live view with 2 path vertices (direct light with shadows, one bounce) at a fixed sample count, filtered by the edge-avoiding a-trous denoiser (Dammertz et al. 2010: 5 iterations with fixed color, normal and position edge-stopping weights; none of it is applied to a participating medium)",
            "denoiser": { "kind": "atrous", "iterations": super::denoise::ATROUS_ITERATIONS, "volume_filtered": false },
            "color_mode": mode,
            "max_depth": opts.max_depth,
            "seed": opts.seed,
            "bvh": { "triangles": bvh.triangles, "spheres": bvh.spheres, "capsules": bvh.capsules, "nodes": bvh.nodes, "max_depth": bvh.max_depth, "sah_cost": bvh.sah_cost, "build_ms": bvh.bvh_ms, "scene_build_ms": bvh.total_ms },
            "upload_ms": sc.upload_ms,
            "render_space": { "center": sc.space().center, "radius": sc.space().radius },
            "light": sc.light,
            "features": pt::feature_summary(&geom),
            "env": req.env.label(),
            "samples": opts.spp,
            "time_budget_ms": "ignored (fixed sample count)",
        });
        Ok(BackendImage { rgba, project_ms: prep_ms, raster_ms: render_ms, spp: opts.spp, info: Some(info), extra })
    }
}

/// The backend of a preset, or why there is none (no graphics adapter for the path tracer presets).
pub fn select_backend(preset: Preset) -> Result<Box<dyn StillBackend>, String> {
    match preset {
        Preset::Raster => Ok(Box::new(CpuRaster)),
        Preset::Enhanced => {
            let tracer = pt::shared().map_err(|e| {
                format!("preset 'enhanced' needs a graphics adapter with compute shaders: {e}; use --preset raster")
            })?;
            let denoiser = Denoiser::new(&tracer.rd)
                .map_err(|e| format!("preset 'enhanced': the denoiser failed to compile: {e}; use --preset pt"))?;
            Ok(Box::new(EnhancedBackend {
                tracer,
                denoiser,
                scene_cache: std::sync::Mutex::new(None),
                targets_cache: std::sync::Mutex::new(None),
            }))
        }
        p => {
            let tracer = pt::shared().map_err(|e| {
                format!("preset '{}' needs a graphics adapter with compute shaders: {e}; use --preset raster", p.name())
            })?;
            Ok(Box::new(PtBackend { preset: p, tracer, scene_cache: std::sync::Mutex::new(None) }))
        }
    }
}

/// The JSON sidecar of a still.
#[derive(Serialize)]
pub struct StillSidecar {
    pub source: String,
    pub preset: &'static str,
    pub backend: &'static str,
    pub width: usize,
    pub height: usize,
    pub spp: u32,
    pub frame: usize,
    pub frames: usize,
    /// simulation time of the frame [s]
    pub t: f64,
    pub extract_ms: f64,
    pub project_ms: f64,
    pub raster_ms: f64,
    /// extraction plus image
    pub time_ms: f64,
    /// graphics adapter (null when the CPU made the image)
    pub adapter: Option<String>,
    pub tris: usize,
    pub spheres: usize,
    pub segs: usize,
    pub lod: bool,
    pub camera: serde_json::Value,
    /// display of the 3D magnetics domains (null without)
    pub mag3d: Option<serde_json::Value>,
    /// field coloring legend: label, lower, upper end of the range
    pub legend: Option<(String, f32, f32)>,
    /// path tracer details: color mode, path depth, BVH build time and size, GPU time, rays per second (null for the raster)
    pub path_tracer: Option<serde_json::Value>,
    /// volume and liquid surfaces drawn by the path tracer: quantity, range, colormap, opacity curve, cells (null without)
    pub volume: Option<serde_json::Value>,
    pub warnings: Vec<String>,
    /// file format of the image the sidecar belongs to: `png`, `png16` or `exr` (set by the writer; `png` for a plain still)
    pub format: &'static str,
    /// layers of the OpenEXR file besides the color: albedo, normal, depth, value
    pub aovs: Vec<&'static str>,
    /// OIDN denoised the image
    pub oidn: bool,
}

/// A rendered still and its sidecar.
pub struct Still {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub sidecar: StillSidecar,
    /// float outputs asked for with [`StillOutputs`]
    pub extra: StillExtra,
}

/// Field coloring of a frame: none for the initial state, otherwise the quantity the viewer shows first.
fn result_field(src: &StillSource) -> Field {
    if !src.has_results {
        return Field::None;
    }
    let has_stress = src.visuals.iter().any(|v| matches!(v, Visual::Mesh { stress: Some(si), .. } if src.frames.iter().any(|f| f.stress.get(*si).is_some_and(|s| !s.is_empty()))));
    if has_stress {
        Field::Stress
    } else if src.frames.iter().any(|f| !f.field.is_empty()) {
        Field::Scalar
    } else if has_mag3d_frames(&src.mag_3d) {
        Field::MagB
    } else {
        Field::Displacement
    }
}

/// The magnetics display of a request for `src`: its fields and options, or None when nothing is drawn.
fn mag_view<'a>(src: &'a StillSource, req: &StillRequest, frame: usize, field: Field) -> Option<MagView<'a>> {
    let viz = src.mag_3d.as_ref().filter(|m| has_mag3d_frames(&src.mag_3d) && !m.domains.is_empty())?;
    let d = match &req.mag3d {
        MagSetting::Off => return None,
        MagSetting::Default => MagDisplay { opts: Mag3dOpts::default(), phase: None },
        MagSetting::Custom(d) => d.clone(),
    };
    Some(MagView { viz, frame, phase: d.phase, opts: d.opts, field })
}

fn mag_json(m: &MagView) -> serde_json::Value {
    let o = &m.opts;
    serde_json::json!({
        "field": baseline::field_tag(o.field), "frame": m.frame, "phase": m.phase, "active_domain": o.active_domain, "global_range": o.global_range,
        "show_surface": o.show_surface, "skip_air_surface": o.skip_air_surface, "show_slice": o.show_slice, "slice_axis": o.slice_axis,
        "slice_pos": o.slice_pos, "slice_alpha": o.slice_alpha, "show_vectors": o.show_vectors, "vector_h": o.vector_h, "max_vectors": o.max_vectors,
        "show_streamlines": o.show_streamlines, "n_streamlines": o.n_streamlines, "show_isosurface": o.show_isosurface, "iso_frac": o.iso_frac,
        "iso_alpha": o.iso_alpha, "animate_harmonic": o.animate_harmonic,
    })
}

/// The camera of `params` for a model with the bounding box `lo`, `hi`, in an image of `w` x `h`.
fn custom_cam(p: &CameraParams, lo: [f64; 3], hi: [f64; 3], w: usize, h: usize) -> Result<Cam, String> {
    let rect = baseline::viewport(w, h);
    let (center, fit_dist) = baseline::fit_box(lo, hi);
    let target = p.target.unwrap_or(center);
    let fov = p.fov.unwrap_or(0.8f64.to_degrees());
    if !(fov > 0.0 && fov < 179.0) {
        return Err(format!("camera fov must be in (0, 179) degrees (got {fov})"));
    }
    let focal = rect.width().min(rect.height()) as f64 * 0.5 / (0.5 * fov.to_radians()).tan();
    let ortho = match p.ortho {
        None | Some(Ortho::Fit(false)) => None,
        Some(Ortho::Fit(true)) => Some(2.0 * (0.4f64).tan() * fit_dist * 0.8),
        Some(Ortho::Height(v)) if v > 0.0 => Some(v),
        Some(Ortho::Height(v)) => return Err(format!("camera ortho height must be positive (got {v})")),
    };
    let up = p.up.unwrap_or([0.0, 0.0, 1.0]);
    let (r, u, f, mut eye) = match p.eye {
        Some(eye) => {
            let d = sub(target, eye);
            if dot(d, d) < 1e-24 {
                return Err("camera eye and target coincide".to_string());
            }
            let f = norm(d);
            let rr = cross(f, up);
            if dot(rr, rr) < 1e-18 {
                return Err("camera up is parallel to the view direction".to_string());
            }
            let r = norm(rr);
            (r, cross(r, f), f, eye)
        }
        None => {
            let dist = p.dist.unwrap_or(fit_dist * 0.62);
            if !(dist > 0.0) {
                return Err(format!("camera dist must be positive (got {dist})"));
            }
            Cam::basis(p.yaw.map_or(-0.9, f64::to_radians), p.pitch.map_or(0.45, f64::to_radians), dist, target)
        }
    };
    let Some(height) = ortho else {
        return Ok(Cam {
            eye,
            r,
            u,
            f,
            focal,
            ortho: false,
            ortho_scale: 0.0,
            ortho_inv_far: 0.0,
            c: rect.center(),
            view: rect,
        });
    };
    // an orthographic eye sits far enough back that the whole model is in front of it
    let rad = 0.5 * dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-4);
    let eye_dist = dot(sub(target, eye), f).max(rad * 4.0 + rad.max(1e-3));
    eye = sub(target, scale(f, eye_dist));
    Ok(Cam {
        eye,
        r,
        u,
        f,
        focal,
        ortho: true,
        ortho_scale: rect.width().min(rect.height()) as f64 / height,
        ortho_inv_far: 0.5 / eye_dist,
        c: rect.center(),
        view: rect,
    })
}

fn camera_json(cam: &Cam) -> serde_json::Value {
    let size = cam.view.width().min(cam.view.height()) as f64;
    let mut v =
        serde_json::json!({ "eye": cam.eye, "right": cam.r, "up": cam.u, "forward": cam.f, "ortho": cam.ortho });
    if cam.ortho {
        v["ortho_height"] = serde_json::json!(size / cam.ortho_scale);
    } else {
        v["fov"] = serde_json::json!(2.0 * (0.5 * size / cam.focal).atan().to_degrees());
    }
    v
}

/// An extracted scene and what the sidecar says about it.
struct Extracted {
    cam: Cam,
    scene: RenderScene,
    bg: Color32,
    lod: bool,
    frame: usize,
    frames: usize,
    t: f64,
    mag: Option<serde_json::Value>,
    t0: Instant,
}

/// Runs the backend on an extracted scene and fills the sidecar.
fn finish(
    name: &str,
    warnings: &[String],
    backend: &dyn StillBackend,
    req: &StillRequest,
    want: &StillOutputs,
    x: Extracted,
) -> Result<Still, String> {
    let extract_ms = x.t0.elapsed().as_secs_f64() * 1e3;
    // the path tracer presets run on the shared device: one headless job at a time (its error list is device-wide)
    let job = (req.preset != Preset::Raster).then(pt::job_lock);
    let mut img = backend.render_with(&x.scene, &x.cam, x.bg, req, want)?;
    drop(job);
    // problems of the path tracer's scene conversion (textures that could not be read, too many texture layers)
    let mut warnings = warnings.to_vec();
    if let Some(w) = img.info.as_ref().and_then(|i| i["features"]["warnings"].as_array()) {
        warnings.extend(
            w.iter()
                .filter_map(|v| v.as_str())
                .map(str::to_string)
                .filter(|w| !warnings.contains(w))
                .collect::<Vec<_>>(),
        );
    }
    // the field value of the first hit: the colormap parameter (0..1) in the units of the legend
    if let (Some(aux), Some((_, lo, hi))) = (img.extra.aux.as_mut(), x.scene.legend) {
        for v in aux.value.iter_mut() {
            *v = lo + *v * (hi - lo);
        }
    }
    let sidecar = StillSidecar {
        source: name.to_string(),
        preset: req.preset.name(),
        backend: backend.name(),
        width: req.width,
        height: req.height,
        spp: img.spp,
        frame: x.frame,
        frames: x.frames,
        t: x.t,
        extract_ms,
        project_ms: img.project_ms,
        raster_ms: img.raster_ms,
        time_ms: x.t0.elapsed().as_secs_f64() * 1e3,
        adapter: backend.adapter(),
        tris: x.scene.tris.len(),
        spheres: x.scene.spheres.len(),
        segs: x.scene.segs.len(),
        lod: x.lod,
        camera: camera_json(&x.cam),
        mag3d: x.mag,
        legend: x.scene.legend.map(|(l, a, b)| (l.to_string(), a, b)),
        path_tracer: img.info,
        volume: x.scene.media.as_ref().filter(|_| req.preset != Preset::Raster).map(|m| media_json(m)),
        warnings,
        format: "png",
        aovs: vec![],
        oidn: img.extra.oidn,
    };
    Ok(Still { width: req.width, height: req.height, rgba: img.rgba, sidecar, extra: img.extra })
}

/// Renders one still of `src` as `req` says. Err for presets without a backend, a frame out of range or a bad camera.
pub fn render_still(src: &StillSource, req: &StillRequest) -> Result<Still, String> {
    let backend = select_backend(req.preset)?;
    render_still_with(backend.as_ref(), src, req, &StillOutputs::default())
}

/// The bounds of the scene of frame `frame` as the fit camera sees them: the visuals, the CFD boxes and the 3D magnetics domains.
fn fit_bounds_ref(src: SourceRef<'_>, req: &StillRequest, frame: usize, snap: &Snapshot) -> Option<([f64; 3], [f64; 3])> {
    let meta = src.meta();
    let mag = mag_view(meta, req, frame, src.result_field());
    let expand_2d = req.preset != Preset::Raster && req.volume.liquid.unwrap_or(true);
    let boxes = cfd_boxes(meta, snap.t, expand_2d);
    let box_bounds = if req.show_cfd_box || meta.visuals.is_empty() {
        boxes.iter().fold(None, |acc: Option<([f64; 3], [f64; 3])>, b| {
            Some(match acc {
                None => (b.2, b.3),
                Some((lo, hi)) => ([0, 1, 2].map(|k| lo[k].min(b.2[k])), [0, 1, 2].map(|k| hi[k].max(b.3[k]))),
            })
        })
    } else {
        None
    };
    bbox_with(&meta.visuals, snap, box_bounds, None, mag.as_ref().map(|m| m.viz))
}

/// Resolves the exact [`Cam`] that [`render_still_with`] uses for `(src, req)`, so callers can
/// project 3D annotations (such as B-rep face IDs) into the rendered image coordinates.
pub fn resolve_still_camera(src: &StillSource, req: &StillRequest) -> Result<Cam, String> {
    resolve_still_camera_ref(SourceRef::Eager(src), req)
}

/// As [`resolve_still_camera`] for an on-demand [`LazyStillSource`].
pub fn resolve_still_camera_lazy(src: &LazyStillSource, req: &StillRequest) -> Result<Cam, String> {
    resolve_still_camera_ref(SourceRef::Lazy(src), req)
}

fn resolve_still_camera_ref(src: SourceRef<'_>, req: &StillRequest) -> Result<Cam, String> {
    if req.width == 0 || req.height == 0 {
        return Err("image size must be positive".to_string());
    }
    let meta = src.meta();
    let n = src.frame_count();
    if n == 0 {
        return Err("nothing to render: no frames".to_string());
    }
    let frame = req.frame.unwrap_or(n - 1);
    let raw_snap = src.frame_at(frame).ok_or_else(|| format!("frame {frame} out of range (the source has {n})"))?;
    let has_dyn_soil = meta.visuals.iter().any(|v| matches!(v, Visual::Terrain { dynamic: Some(_), .. }));
    let snap: Cow<'_, Snapshot> = if has_dyn_soil {
        let mut s = raw_snap.into_owned();
        s.soil = src.soil_at(frame);
        Cow::Owned(s)
    } else {
        raw_snap
    };
    let snap = snap.as_ref();
    match &req.camera {
        CameraSpec::Baseline(v) if *v < baseline::VARIANTS => {
            let field = src.result_field();
            let mag = mag_view(meta, req, frame, field);
            let mag = mag.as_ref().filter(|_| matches!(req.mag3d, MagSetting::Custom(_)));
            let b = baseline::baseline_scene_mag(&meta.visuals, snap, *v, req.width, req.height, true, mag);
            Ok(b.cam)
        }
        CameraSpec::Baseline(v) => Err(format!("baseline camera {v} does not exist (0 or 1)")),
        spec => {
            let (lo, hi) = fit_bounds_ref(src, req, frame, snap).unwrap_or(([-1.0; 3], [1.0; 3]));
            let (target, dist) = baseline::fit_box(lo, hi);
            match spec {
                CameraSpec::Custom(p) => custom_cam(p, lo, hi, req.width, req.height),
                _ => Ok(baseline::orbit_cam(-0.9, 0.45, dist * 0.62, target, req.width, req.height)),
            }
        }
    }
}

/// As [`render_still`] with a backend the caller keeps (a sequence makes it once) and the outputs of `want`.
pub fn render_still_with(
    backend: &dyn StillBackend,
    src: &StillSource,
    req: &StillRequest,
    want: &StillOutputs,
) -> Result<Still, String> {
    render_still_ref(backend, SourceRef::Eager(src), req, want)
}

/// As [`render_still_with`] for an on-demand [`LazyStillSource`], fetching only the requested
/// frame (and frame 0 reference) without cloning the full trajectory.
pub fn render_still_lazy(
    backend: &dyn StillBackend,
    src: &LazyStillSource,
    req: &StillRequest,
    want: &StillOutputs,
) -> Result<Still, String> {
    render_still_ref(backend, SourceRef::Lazy(src), req, want)
}

fn render_still_ref(
    backend: &dyn StillBackend,
    src: SourceRef<'_>,
    req: &StillRequest,
    want: &StillOutputs,
) -> Result<Still, String> {
    render_still_ref_cached(backend, src, req, want, &SceneCache::default())
}

fn render_still_ref_cached(
    backend: &dyn StillBackend,
    src: SourceRef<'_>,
    req: &StillRequest,
    want: &StillOutputs,
    scene_cache: &SceneCache,
) -> Result<Still, String> {
    if req.width == 0 || req.height == 0 {
        return Err("image size must be positive".to_string());
    }
    let meta = src.meta();
    let n = src.frame_count();
    if n == 0 {
        return Err("nothing to render: no frames".to_string());
    }
    let frame = req.frame.unwrap_or(n - 1);
    let raw_snap = src.frame_at(frame).ok_or_else(|| format!("frame {frame} out of range (the source has {n})"))?;
    let has_dyn_soil = meta.visuals.iter().any(|v| matches!(v, Visual::Terrain { dynamic: Some(_), .. }));
    let snap: Cow<'_, Snapshot> = if has_dyn_soil {
        let mut s = raw_snap.into_owned();
        s.soil = src.soil_at(frame);
        Cow::Owned(s)
    } else {
        raw_snap
    };
    let snap = snap.as_ref();
    let t0 = Instant::now();
    let mut warnings = meta.warnings.clone();
    if req.preset == Preset::Raster && !req.env.is_default() {
        warnings.push(format!(
            "the raster preset ignores the environment '{}' (path tracer presets only)",
            req.env.label()
        ));
    }
    let field = src.result_field();
    let mag = mag_view(meta, req, frame, field);
    let mag_info = mag.as_ref().map(mag_json);
    let (cam, scene, bg, lod) = match &req.camera {
        // the fixed cameras of the scripted scene check draw the magnetics only when the request asks for them
        CameraSpec::Baseline(v) if *v < baseline::VARIANTS => {
            let mag = mag.as_ref().filter(|_| matches!(req.mag3d, MagSetting::Custom(_)));
            let b = baseline::baseline_scene_mag(&meta.visuals, snap, *v, req.width, req.height, true, mag);
            (b.cam, b.scene, b.bg, true)
        }
        CameraSpec::Baseline(v) => return Err(format!("baseline camera {v} does not exist (0 or 1)")),
        spec => {
            // the CFD boxes of the frame join the bounds (flow-only results have no other visuals)
            let expand_2d = req.preset != Preset::Raster && req.volume.liquid.unwrap_or(true);
            let boxes = cfd_boxes(meta, snap.t, expand_2d);
            let (lo, hi) = fit_bounds_ref(src, req, frame, snap).unwrap_or(([-1.0; 3], [1.0; 3]));
            let (target, dist) = baseline::fit_box(lo, hi);
            let cam = match spec {
                CameraSpec::Custom(p) => custom_cam(p, lo, hi, req.width, req.height)?,
                _ => baseline::orbit_cam(-0.9, 0.45, dist * 0.62, target, req.width, req.height),
            };
            let ref_holder = if frame == 0 { None } else { src.frame_at(0) };
            let reference: &Snapshot = ref_holder.as_deref().unwrap_or(snap);
            let mut o = SceneOpts::new(reference);
            o.field = field;
            o.target = target;
            // the material appearances as in the 3D viewer: colors for every backend, transmission, emission and textures
            // for the path tracer
            o.appearances = (!meta.appearances.is_empty()).then_some(&meta.appearances);
            if let Some(m) = &mag {
                o.mag3d = m.opts;
                o.mag_3d = Some(m.viz);
                o.mag_3d_frame = m.frame;
                o.mag_3d_phase = m.phase;
            }
            let extra_surfs = meta.extra_surfaces.as_ref().map(|f| f(frame, snap)).unwrap_or_default();
            if !extra_surfs.is_empty() {
                o.surfaces = &extra_surfs;
            }
            let lod = backend.lod();
            let mut scene = RenderScene::extract(&meta.visuals, snap, &o, &cam, lod, scene_cache);
            scene.base_dir = meta.base_dir.clone();
            if req.show_cfd_box {
                add_box_outlines(&mut scene, &boxes);
            }
            if req.preset != Preset::Raster {
                scene.media = build_media(meta, req, frame, &boxes, &mut warnings).map(Arc::new);
            }
            (cam, scene, BG_LIGHT, lod)
        }
    };
    let mag_info = if matches!(req.camera, CameraSpec::Baseline(_)) && !matches!(req.mag3d, MagSetting::Custom(_)) {
        None
    } else {
        mag_info
    };
    finish(
        &meta.name,
        &warnings,
        backend,
        req,
        want,
        Extracted { cam, scene, bg, lod, frame, frames: n, t: snap.t, mag: mag_info, t0 },
    )
}

/// The CFD domains of `src` with a 3D box at time `t`: (domain, frame, lower corner, upper corner).
/// When `expand_2d_liquid` is true, 2D free-surface / SPH domains expand along their plane normal to match
/// the extruded glass-tank slab thickness ([`volume::liquid_slab_thickness`]).
fn cfd_boxes(src: &StillSource, t: f64, expand_2d_liquid: bool) -> Vec<(usize, usize, [f64; 3], [f64; 3])> {
    let Some(c) = &src.cfd else { return vec![] };
    c.domains
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.frames.is_empty())
        .filter_map(|(i, d)| {
            let fi = volume::cfd_frame_at(d, t);
            volume::cfd_box(d, fi).map(|(mut lo, mut hi)| {
                let is_liq = d.free_surface || d.is_sph || d.part_sets.iter().any(|p| p.is_liquid);
                if expand_2d_liquid && !d.dim3 && is_liq {
                    let thick = volume::liquid_slab_thickness(d);
                    let ax = d.axes[2];
                    let center_n = lo[ax] + d.plane_at;
                    lo[ax] = center_n - 0.5 * thick;
                    hi[ax] = center_n + 0.5 * thick;
                }
                (i, fi, lo, hi)
            })
        })
        .collect()
}

/// The twelve edges of every CFD box as dark lines (both the raster and the path tracer draw them).
fn add_box_outlines(scene: &mut RenderScene, boxes: &[(usize, usize, [f64; 3], [f64; 3])]) {
    for (_, _, lo, hi) in boxes {
        let c = |i: usize| {
            [
                if i & 1 == 0 { lo[0] } else { hi[0] },
                if i & 2 == 0 { lo[1] } else { hi[1] },
                if i & 4 == 0 { lo[2] } else { hi[2] },
            ]
        };
        for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)] {
            scene.segs.push(WorldSeg { a: c(a), b: c(b), half: 0.75, rgba: [70, 70, 70, 255], id: u32::MAX });
        }
    }
}

/// The volume and the liquid surfaces of a still (path tracer presets): the quantity of `req.volume` from the first CFD domain
/// that has it (or from the 3D magnetics), its transfer function and range, and the fill-fraction isosurface of every VOF
/// domain. Problems become warnings; None when there is nothing to draw.
fn build_media(
    src: &StillSource,
    req: &StillRequest,
    frame: usize,
    boxes: &[(usize, usize, [f64; 3], [f64; 3])],
    warnings: &mut Vec<String>,
) -> Option<SceneMedia> {
    let set = &req.volume;
    let domains = src.cfd.as_ref().map(|c| c.domains.as_slice()).unwrap_or(&[]);
    let with_volume =
        |di: usize, fi: usize| domains[di].dim3 && domains[di].frames.get(fi).is_some_and(|f| f.vol.is_some());
    // the grid and the shape of its transfer function
    let picked: Option<(volume::VolumeGrid, TfShape)> = match &set.choice {
        VolumeChoice::None => None,
        VolumeChoice::Auto => {
            boxes.iter().filter(|b| with_volume(b.0, b.1) && !domains[b.0].free_surface).find_map(|b| {
                volume::cfd_volume(&domains[b.0], b.1, &CfdQuantity::Vorticity).ok().map(|g| (g, TfShape::Magnitude))
            })
        }
        VolumeChoice::Cfd(q) => {
            let mut errors = vec![];
            let mut found = None;
            let mut found_di = 0;
            for b in boxes.iter().filter(|b| with_volume(b.0, b.1)) {
                match volume::cfd_volume(&domains[b.0], b.1, q) {
                    Ok(g) if found.is_none() => {
                        found = Some(g);
                        found_di = b.0;
                    }
                    Ok(_) => warnings.push(format!(
                        "volume: only the first CFD domain with '{q:?}' is drawn (also in '{}')",
                        domains[b.0].comp
                    )),
                    Err(e) => errors.push(e),
                }
            }
            if found.is_none() {
                warnings.push(if errors.is_empty() {
                    "volume: no 3D CFD domain with a volume output in this result".to_string()
                } else {
                    format!("volume: {}", errors.join("; "))
                });
            }
            let shape = match q {
                // an extra field: a fill fraction, a signed field or a magnitude, from its description in the domain
                CfdQuantity::Extra(name) if found.is_some() => match volume::cfd_extra_index(&domains[found_di], name)
                    .and_then(|k| domains[found_di].extras.get(k))
                {
                    Some(m) if m.group == "Free surface" => TfShape::Fraction,
                    Some(m) if m.signed => TfShape::Signed,
                    _ => TfShape::Magnitude,
                },
                q => q.shape(),
            };
            found.map(|g| (g, shape))
        }
        VolumeChoice::Mag(q) => match src.mag_3d.as_ref().and_then(|m| volume::mag_volume(m, frame, *q, 128)) {
            Some(g) => Some((g, TfShape::Magnitude)),
            None => {
                warnings.push(format!("volume: the result has no 3D magnetics field {}", q.label()));
                None
            }
        },
    };
    let abs_scale = if set.liquid_absorption.is_finite() { set.liquid_absorption.max(0.0) } else { 1.0 };
    let mut media = SceneMedia {
        liquid_ior: WATER_IOR,
        liquid_absorption: WATER_ABSORPTION.map(|a| a * abs_scale),
        liquid_absorption_scale: abs_scale,
        ..Default::default()
    };
    if let Some((grid, shape)) = picked {
        let mut tf = set.tf.clone().unwrap_or_else(|| TransferFunction::default_for(shape));
        tf.density_scale *= set.opacity;
        let signed = matches!(shape, TfShape::Signed | TfShape::PositiveHalf);
        match tf.colormap(signed) {
            Ok(cmap) => {
                let range = tf.auto_range(&grid, shape);
                media.volume = Some(MediumVolume { grid: Arc::new(grid), tf, range, cmap, shadows: set.shadows });
            }
            Err(e) => warnings.push(format!("volume: {e}")),
        }
    }
    if set.liquid.unwrap_or(true) {
        for b in boxes.iter() {
            let d = &domains[b.0];
            let has_sph_parts = d.is_sph || d.part_sets.iter().any(|p| p.is_liquid);
            if !d.free_surface && !has_sph_parts {
                continue;
            }
            let m: LiquidMesh = if !d.dim3 {
                let Some((phi, speed)) = volume::build_2d_liquid_grids(d, b.1, 96) else {
                    continue;
                };
                volume::liquid_surface_with(&phi, 0.5, 2_000_000, 5, Some(&speed), d.liquid_style)
            } else if has_sph_parts && let Some((phi, speed)) = volume::sph_color_field(d, b.1, 96) {
                volume::liquid_surface_with(&phi, 0.5, 2_000_000, 5, Some(&speed), d.liquid_style)
            } else if with_volume(b.0, b.1)
                && let Some(phi) = volume::cfd_fill_fraction(d, b.1)
            {
                let speed = volume::cfd_volume(d, b.1, &CfdQuantity::Speed).ok();
                volume::liquid_surface_with(&phi, 0.5, 2_000_000, 5, speed.as_ref(), d.liquid_style)
            } else {
                continue;
            };
            if !m.tris.is_empty() {
                media.liquids.push(m);
            }
        }
        if let Some(first) = media.liquids.first() {
            media.liquid_ior = first.style.ior();
            media.liquid_absorption = first.style.absorption().map(|a| a * abs_scale);
        }
    }
    (media.volume.is_some() || !media.liquids.is_empty()).then_some(media)
}

/// What the sidecar says about the media of a scene.
fn media_json(m: &SceneMedia) -> serde_json::Value {
    let vol = m.volume.as_ref().map(|v| {
        serde_json::json!({
            "quantity": v.grid.name, "range": v.range, "data_range": v.grid.range, "cells": v.grid.n, "cell_size": v.grid.h, "lower_corner": v.grid.lo,
            "transfer_function": v.tf, "unit_distance": v.tf.unit_distance_for(&v.grid), "shadows": v.shadows,
        })
    });
    let liquid_style = m.liquids.first().map(|l| l.style.label());
    serde_json::json!({
        "volume": vol,
        "liquid_surfaces": m.liquids.len(),
        "liquid_triangles": m.liquids.iter().map(|l| l.tris.len()).sum::<usize>(),
        "liquid_ior": m.liquid_ior,
        "liquid_absorption_per_m": m.liquid_absorption,
        "liquid_style": liquid_style,
    })
}

/// Renders magnetics baseline case `case` (see [`baseline::mag_cases`]) of the scenario `sc` with baseline camera `variant`.
pub fn render_mag_case(
    sc: &baseline::MagScenario,
    case: &MagCase,
    variant: u8,
    req: &StillRequest,
) -> Result<Still, String> {
    let backend = select_backend(req.preset)?;
    let t0 = Instant::now();
    let b = baseline::mag_case_scene(sc, case, variant, req.width, req.height, true)
        .ok_or("the result has no 3D magnetics frames")?;
    let info = serde_json::json!({ "case": case.name, "field": format!("{:?}", case.field), "with_visuals": case.with_visuals, "phase": case.phase, "frame": case.frame, "opts": format!("{:?}", case.opts) });
    let r = &sc.result;
    finish(
        sc.kind.id(),
        &[],
        backend.as_ref(),
        req,
        &StillOutputs::default(),
        Extracted {
            cam: b.cam,
            scene: b.scene,
            bg: b.bg,
            lod: true,
            frame: case.frame,
            frames: r.frame_count(),
            t: r.frame_at(0).map_or(0.0, |f| f.t),
            mag: Some(info),
            t0,
        },
    )
}

/// Output path of frame `i` of a sequence written with `--all-frames`: `<stem>_0000.png`.
pub fn frame_path(out: &Path, i: usize) -> PathBuf {
    frame_path_ext(out, i, "png")
}

/// As [`frame_path`] with the extension `ext`: `<stem>_0000.<ext>` next to `out`.
pub fn frame_path_ext(out: &Path, i: usize, ext: &str) -> PathBuf {
    let stem = out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frame".into());
    out.with_file_name(format!("{stem}_{i:04}.{ext}"))
}

/// Writes an 8-bit RGBA buffer as a PNG (alpha dropped).
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let img = image::RgbImage::from_raw(w, h, rgb).ok_or("image buffer size mismatch")?;
    write_atomic(path, |tmp| img.save(tmp).map_err(|e| format!("cannot write {}: {e}", path.display())))
}

/// The temporary name next to `path` that [`write_atomic`] writes first: `<stem>.partial.<ext>` (the extension is kept, so that
/// writers that pick the format by the extension still work).
pub fn partial_path(path: &Path) -> PathBuf {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match path.extension() {
        Some(e) => path.with_file_name(format!("{stem}.partial.{}", e.to_string_lossy())),
        None => path.with_file_name(format!("{stem}.partial")),
    }
}

/// Writes `path` through a temporary file next to it ([`partial_path`]): `write` writes the temporary file, which is renamed to
/// `path` when it succeeds and removed when it fails, so that no reader ever sees a half-written file.
pub fn write_atomic(path: &Path, write: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    let tmp = partial_path(path);
    let res = write(&tmp)
        .and_then(|()| std::fs::rename(&tmp, path).map_err(|e| format!("cannot write {}: {e}", path.display())));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Writes the PNG at `png` and the sidecar at `<png>.json`; returns the sidecar path.
pub fn write_still(png: &Path, still: &Still) -> Result<PathBuf, String> {
    if let Some(dir) = png.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    write_png(png, still.width as u32, still.height as u32, &still.rgba)?;
    write_sidecar(png, still)
}

/// Writes the sidecar of the image file `image` at `<image>.json`; returns its path.
pub fn write_sidecar(image: &Path, still: &Still) -> Result<PathBuf, String> {
    let mut side = image.as_os_str().to_owned();
    side.push(".json");
    let side = PathBuf::from(side);
    let text = serde_json::to_string_pretty(&still.sidecar).map_err(|e| e.to_string())?;
    write_atomic(&side, |tmp| std::fs::write(tmp, &text).map_err(|e| format!("cannot write {}: {e}", side.display())))?;
    Ok(side)
}

// ------------------------------------------------------------------------------------------------ files and sequences

// the source of a job crosses threads (the dialog of the viewer and the MCP server run exports on their own)
const _: fn() = || {
    fn send<T: Send>() {}
    send::<StillSource>();
    send::<LazyStillSource>();
};

/// File format of the images of an export.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum ImageFormat {
    /// 8-bit PNG (sRGB)
    #[default]
    #[serde(rename = "png")]
    Png8,
    /// 16-bit PNG: the display image (tone curve and sRGB encoding applied) in 16 bits
    #[serde(rename = "png16")]
    Png16,
    /// OpenEXR, 32-bit float: linear RGBA and the layers of [`Aovs`]
    #[serde(rename = "exr")]
    Exr,
}

impl ImageFormat {
    pub const NAMES: &'static str = "png|png16|exr";

    pub fn parse(s: &str) -> Result<ImageFormat, String> {
        match s.to_ascii_lowercase().as_str() {
            "png" | "png8" => Ok(ImageFormat::Png8),
            "png16" | "png-16" => Ok(ImageFormat::Png16),
            "exr" | "openexr" => Ok(ImageFormat::Exr),
            _ => Err(format!("unknown image format '{s}' (one of {})", Self::NAMES)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ImageFormat::Png8 => "png",
            ImageFormat::Png16 => "png16",
            ImageFormat::Exr => "exr",
        }
    }

    /// File extension.
    pub fn ext(self) -> &'static str {
        match self {
            ImageFormat::Exr => "exr",
            _ => "png",
        }
    }
}

/// Layers of an OpenEXR file besides the color (path tracer presets): `albedo` (`albedo.R`, `.G`, `.B`: linear albedo of the first
/// hit), `normal` (`normal.X`, `.Y`, `.Z`: shading normal in world axes), `depth` (`depth.Z`: distance from the camera [m], infinite
/// where nothing is hit) and `value` (`value.V`: the field scalar of the first hit in the units of the legend, NaN where the surface
/// has no field). They come from one sample per pixel through the pixel center (no anti-aliasing).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct Aovs {
    pub albedo: bool,
    pub normal: bool,
    pub depth: bool,
    pub value: bool,
}

impl Aovs {
    /// All four layers.
    pub const ALL: Aovs = Aovs { albedo: true, normal: true, depth: true, value: true };

    pub fn any(&self) -> bool {
        self.albedo || self.normal || self.depth || self.value
    }

    /// The names of the layers that are on.
    pub fn names(&self) -> Vec<&'static str> {
        [("albedo", self.albedo), ("normal", self.normal), ("depth", self.depth), ("value", self.value)]
            .into_iter()
            .filter(|(_, on)| *on)
            .map(|(n, _)| n)
            .collect()
    }

    /// Parses a comma list of `albedo normal depth value` (or `all`, `none`).
    pub fn parse(s: &str) -> Result<Aovs, String> {
        let mut a = Aovs::default();
        for part in s.split(',').map(|p| p.trim().to_ascii_lowercase()).filter(|p| !p.is_empty()) {
            match part.as_str() {
                "albedo" => a.albedo = true,
                "normal" => a.normal = true,
                "depth" => a.depth = true,
                "value" => a.value = true,
                "all" => a = Aovs::ALL,
                "none" => {}
                _ => return Err(format!("unknown AOV '{part}' (a list of albedo, normal, depth, value)")),
            }
        }
        Ok(a)
    }
}

/// Which frames of the source an export renders.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FrameSel {
    /// one frame by index
    One(usize),
    /// the last frame
    #[default]
    Last,
    All,
    /// frames `first`, `first + step`, ... up to `last` (clamped to the last frame of the source)
    Range {
        first: usize,
        last: usize,
        step: usize,
    },
}

impl FrameSel {
    /// The frame indices for a source of `n` frames; Err when the selection is empty or outside the source.
    pub fn resolve(&self, n: usize) -> Result<Vec<usize>, String> {
        if n == 0 {
            return Err("nothing to render: no frames".to_string());
        }
        match *self {
            FrameSel::One(i) if i < n => Ok(vec![i]),
            FrameSel::One(i) => Err(format!("frame {i} out of range (the source has {n})")),
            FrameSel::Last => Ok(vec![n - 1]),
            FrameSel::All => Ok((0..n).collect()),
            FrameSel::Range { first, last, step } => {
                if first >= n {
                    return Err(format!("frame {first} out of range (the source has {n})"));
                }
                let last = last.min(n - 1);
                if last < first {
                    return Err(format!("empty frame range {first}:{last}"));
                }
                Ok((first..=last).step_by(step.max(1)).collect())
            }
        }
    }

    /// Whether the selection is a sequence (the files are numbered, and a video is possible), even when it has one frame.
    pub fn is_sequence(&self) -> bool {
        !matches!(self, FrameSel::One(_) | FrameSel::Last)
    }

    /// Parses `--frames`: `last`, `all`, `N` or `first:last[:step]`.
    pub fn parse(s: &str) -> Result<FrameSel, String> {
        let a = s.trim();
        let num = |t: &str| {
            t.trim()
                .parse::<usize>()
                .map_err(|_| format!("--frames expects last, all, N or first:last[:step] (got '{s}')"))
        };
        match a {
            "last" => Ok(FrameSel::Last),
            "all" => Ok(FrameSel::All),
            _ if a.contains(':') => {
                let p: Vec<&str> = a.split(':').collect();
                if p.len() > 3 {
                    return Err(format!("--frames expects first:last[:step] (got '{s}')"));
                }
                let step = p.get(2).map_or(Ok(1), |t| num(t))?;
                if step == 0 {
                    return Err("--frames: the step must be at least 1".to_string());
                }
                Ok(FrameSel::Range { first: num(p[0])?, last: num(p[1])?, step })
            }
            _ => Ok(FrameSel::One(num(a)?)),
        }
    }
}

/// Video made of the frames of a sequence: MP4 by ffmpeg ([`ffmpeg_path`]), GIF by [`super::gif`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum VideoFormat {
    #[default]
    None,
    /// H.264 in MP4 (yuv420p, even size); `crf` is the quality of libx264 (0 best, 51 worst, 18 near lossless)
    Mp4 { fps: f64, crf: u8 },
    /// animated GIF with an optimized palette (wider than 960 px: scaled down)
    Gif { fps: f64 },
}

/// A set of images to render: the frames, the request (preset, size, samples, ...), the file format, the camera path, where to write
/// and the video of the sequence.
///
/// `request.frame` is ignored (the frames come from `frames`). The camera of the frames is `camera_path`, except that the default
/// path (`Fixed(Fit)`) leaves the camera of `request.camera`.
#[derive(Clone, Debug, Default)]
pub struct ExportJob {
    pub frames: FrameSel,
    pub request: StillRequest,
    pub format: ImageFormat,
    /// layers of an OpenEXR file (path tracer presets)
    pub aovs: Aovs,
    pub camera_path: CameraPath,
    /// the image file of a single frame (the extension follows `format`); for a sequence (`FrameSel::All` or `Range`) the files are
    /// `<stem>_0000.<ext>`, `<stem>_0001.<ext>`, ... next to it, numbered in the order of the sequence
    pub out: PathBuf,
    /// video of the sequence, written to `<stem>.mp4` or `<stem>.gif` next to `out`
    pub video: VideoFormat,
    /// denoise the path-traced presets (`pt`, `offline`) with OIDN when it is available ([`super::oidn`])
    pub oidn: bool,
}

/// Optional synchronized telemetry HUD overlay and MP4 audio muxing for an animation export.
///
/// All fields default to `None` so existing [`ExportJob`] callers remain source-compatible; pass
/// this struct to [`run_export_with_options`] to composite HUD panels per frame and/or mux a WAV
/// audio track into MP4 output.
#[derive(Clone, Debug, Default)]
pub struct AnimationOptions {
    /// Synchronized telemetry HUD / PiP compositor overlaid onto every rendered frame before
    /// encoding PNG, GIF, or MP4.
    pub hud: Option<crate::hud::HudConfig>,
    /// Optional audio file (e.g., 16-bit PCM WAV from [`omp_core::audio::synthesize_case_impact_wav`])
    /// muxed into MP4 video via `ffmpeg -i <audio_wav> -c:a aac -shortest`.
    pub audio_wav: Option<PathBuf>,
    /// When `true` and a video format (`Mp4` or `Gif`) is requested, render intermediate frames into
    /// a temporary directory that is automatically deleted after encoding so only the video file is
    /// written to the destination folder (no permanent `.png`/`.json` sequence files).
    pub video_only: bool,
}

/// Progress of [`run_export`]: images done of the total (the video encoding counts as one more step).
#[derive(Clone, Debug, Default)]
pub struct ExportProgress {
    pub done: usize,
    pub total: usize,
    /// estimated remaining time [s]
    pub eta_s: Option<f64>,
    /// the image written last
    pub last_file: Option<PathBuf>,
    pub stage: String,
}

/// What [`run_export`] wrote.
#[derive(Clone, Debug, Default)]
pub struct ExportReport {
    /// the image files, in order (every one has a `<file>.json` sidecar)
    pub files: Vec<PathBuf>,
    pub video: Option<PathBuf>,
    pub seconds: f64,
    /// everything that was not as asked: missing ffmpeg or OIDN, layers that need the path tracer, a cancelled run
    pub warnings: Vec<String>,
}

/// The `ffmpeg` of the package or the system ([`omp_core::versions::find_ffmpeg`]).
pub fn ffmpeg_path() -> Option<PathBuf> {
    omp_core::versions::find_ffmpeg()
}

fn ensure_parent(path: &Path) -> Result<(), String> {
    match path.parent().filter(|d| !d.as_os_str().is_empty()) {
        Some(dir) => std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display())),
        None => Ok(()),
    }
}

/// Writes a 16-bit PNG from display-encoded `rgb` floats (0..1, three per pixel).
pub fn write_png16(path: &Path, w: u32, h: u32, rgb: &[f32]) -> Result<(), String> {
    ensure_parent(path)?;
    let data: Vec<u16> = rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).collect();
    let img =
        image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(w, h, data).ok_or("image buffer size mismatch")?;
    write_atomic(path, |tmp| img.save(tmp).map_err(|e| format!("cannot write {}: {e}", path.display())))
}

/// Writes an OpenEXR file with 32-bit float channels: `R G B A` from the premultiplied linear `rgba` (four floats per pixel) and the
/// layers of `aovs` from `aux` ([`Aovs`] names the channels). Err when a layer is on without `aux`.
pub fn write_exr(path: &Path, w: usize, h: usize, rgba: &[f32], aux: Option<&PtAux>, aovs: Aovs) -> Result<(), String> {
    use exr::prelude::{
        AnyChannel, AnyChannels, Encoding, FlatSamples, Image, Layer, LayerAttributes, SmallVec, WritableImage,
    };
    let px = w * h;
    if rgba.len() != 4 * px {
        return Err("image buffer size mismatch".to_string());
    }
    if aovs.any() && aux.is_none() {
        return Err("the AOV layers need the auxiliary images of a path tracer preset".to_string());
    }
    ensure_parent(path)?;
    let mut list: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    let mut add = |name: &str, data: Vec<f32>| list.push(AnyChannel::new(name, FlatSamples::F32(data)));
    let split = |src: &[f32], k: usize, c: usize| -> Vec<f32> { (0..px).map(|i| src[k * i + c]).collect() };
    for (c, name) in ["R", "G", "B", "A"].into_iter().enumerate() {
        add(name, split(rgba, 4, c));
    }
    if let Some(a) = aux {
        if a.albedo.len() != 3 * px || a.depth.len() != px {
            return Err("auxiliary images do not match the image size".to_string());
        }
        if aovs.albedo {
            for (c, name) in ["albedo.R", "albedo.G", "albedo.B"].into_iter().enumerate() {
                add(name, split(&a.albedo, 3, c));
            }
        }
        if aovs.normal {
            for (c, name) in ["normal.X", "normal.Y", "normal.Z"].into_iter().enumerate() {
                add(name, split(&a.normal, 3, c));
            }
        }
        if aovs.depth {
            add("depth.Z", a.depth.clone());
        }
        if aovs.value {
            add("value.V", a.value.clone());
        }
    }
    let layer = Layer::new((w, h), LayerAttributes::default(), Encoding::SMALL_LOSSLESS, AnyChannels::sort(list));
    write_atomic(path, |tmp| {
        Image::from_layer(layer).write().to_file(tmp).map_err(|e| format!("cannot write {}: {e}", path.display()))
    })
}

/// The channels of the first layer of an OpenEXR file as `f32` by name (what [`write_exr`] wrote), with the image size.
pub fn read_exr(path: &Path) -> Result<((usize, usize), Vec<(String, Vec<f32>)>), String> {
    let img = exr::prelude::read_first_flat_layer_from_file(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let size = (img.layer_data.size.0, img.layer_data.size.1);
    let chans = img
        .layer_data
        .channel_data
        .list
        .iter()
        .map(|c| (c.name.to_string(), c.sample_data.values_as_f32().collect::<Vec<f32>>()))
        .collect();
    Ok((size, chans))
}

// ------------------------------------------------------------------------------------------------ followed objects

/// Names of the bodies, meshes and particle clouds of the source (what [`CameraPath::Follow`] accepts).
fn follow_names(src: &StillSource) -> Vec<String> {
    let mut names: Vec<String> = src
        .visuals
        .iter()
        .filter_map(|v| match v {
            Visual::Body { name, .. } | Visual::Mesh { name, .. } | Visual::Particles { name, .. } => {
                Some(name.clone())
            }
            _ => None,
        })
        .filter(|n| !n.is_empty())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Position of the body, mesh (centroid of its nodes) or particle cloud (centroid) called `name` in the frame `snap`. The name is
/// matched exactly first, then without regard to case.
pub fn follow_body_pos(visuals: &[Visual], snap: &Snapshot, name: &str) -> Option<[f64; 3]> {
    let mean = |pts: &mut dyn Iterator<Item = [f64; 3]>| -> Option<[f64; 3]> {
        let (mut s, mut n) = ([0.0; 3], 0usize);
        for p in pts {
            for k in 0..3 {
                s[k] += p[k];
            }
            n += 1;
        }
        (n > 0).then(|| s.map(|v| v / n as f64))
    };
    for exact in [true, false] {
        let hit = |n: &str| if exact { n == name } else { n.eq_ignore_ascii_case(name) };
        for v in visuals {
            let p = match v {
                Visual::Body { id, name: n, .. } if hit(n) => {
                    usize::try_from(*id).ok().and_then(|i| snap.bodies.get(i)).map(|b| [b[0], b[1], b[2]])
                }
                Visual::Mesh { src: ns, nodes, name: n, .. } if hit(n) => {
                    let at = |id: &i32| -> Option<[f64; 3]> {
                        let i = usize::try_from(*id).ok()?;
                        match ns {
                            NodeSrc::Global => snap.nodes.get(i).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
                            NodeSrc::Mp(m) => {
                                snap.mp.get(*m).and_then(|v| v.get(i)).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
                            }
                        }
                    };
                    mean(&mut nodes.iter().filter_map(at))
                }
                Visual::Particles { cloud, name: n, .. } if hit(n) => snap
                    .particles
                    .get(*cloud)
                    .and_then(|c| mean(&mut c.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]))),
                _ => None,
            };
            if p.is_some() {
                return p;
            }
        }
    }
    None
}

/// World position of a followable body, mesh, particle cloud, or CFD immersed body at `frame` of `case`.
pub fn follow_case_pos(case: &CaseResult, frame: usize, name: &str) -> Option<[f64; 3]> {
    let nf = case.frame_count();
    let snap = (nf > 0).then(|| case.frame_at(frame.min(nf - 1))).flatten();
    if let Some(ref s) = snap
        && let Some(p) = follow_body_pos(&case.visuals, s, name)
    {
        return Some(p);
    }
    let t = snap.as_ref().map(|s| s.t).unwrap_or(0.0);
    if let Some(cfd) = &case.cfd {
        for exact in [true, false] {
            let hit = |n: &str| if exact { n == name } else { n.eq_ignore_ascii_case(name) };
            for d in &cfd.domains {
                if d.size[0] <= 0.0 || d.frames.is_empty() {
                    continue;
                }
                let fi = volume::cfd_frame_at(d, t);
                let Some(fr) = d.frames.get(fi) else { continue };
                for (si, sh) in d.shapes.iter().enumerate() {
                    if hit(&sh.comp)
                        && let Some(p) = fr.poses.get(si)
                    {
                        return Some([p[0] as f64, p[1] as f64, p[2] as f64]);
                    }
                }
            }
        }
    }
    None
}

fn follow_pos(src: &StillSource, snap: &Snapshot, name: &str) -> Option<[f64; 3]> {
    follow_body_pos(&src.visuals, snap, name)
}

// ------------------------------------------------------------------------------------------------ video

/// Runs ffmpeg for `args`, polling `alive` (it returns false to cancel: ffmpeg is killed and `dest` removed); Ok(true) when it
/// finished, Ok(false) when cancelled, Err with the last line of ffmpeg's messages when it failed.
fn run_ffmpeg(ffmpeg: &Path, args: &[String], dest: &Path, alive: &mut dyn FnMut() -> bool) -> Result<bool, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut c = Command::new(ffmpeg);
    c.args(["-y", "-nostdin", "-loglevel", "error", "-nostats"])
        .args(args)
        .arg(dest)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = c.spawn().map_err(|e| format!("could not start {}: {e}", ffmpeg.display()))?;
    let mut err = child.stderr.take();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(e) = err.as_mut() {
            let _ = e.read_to_string(&mut text);
        }
        text
    });
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if !alive() {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    let _ = std::fs::remove_file(dest);
                    return Ok(false);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            Err(e) => return Err(format!("ffmpeg: {e}")),
        }
    };
    let text = reader.join().unwrap_or_default();
    if status.success() {
        Ok(true)
    } else {
        let _ = std::fs::remove_file(dest);
        Err(text.lines().last().unwrap_or("ffmpeg failed").to_string())
    }
}

/// Encodes the numbered images `pattern` (`<dir>/<stem>_%04d.png`) as `video` at `dest`, optionally muxing
/// `audio_wav` into MP4 output via `-i <audio_wav> -c:a aac -shortest`. MP4: H.264 from libx264 or, without it,
/// the encoder of the platform (VideoToolbox, Media Foundation), OpenH264, and last the MPEG-4 encoder every
/// ffmpeg has; yuv420p with an even size (a last odd row or column is cropped). Ok(false) when `alive` cancelled it.
pub fn encode_video(
    ffmpeg: &Path,
    pattern: &Path,
    count: usize,
    video: VideoFormat,
    audio_wav: Option<&Path>,
    dest: &Path,
    alive: &mut dyn FnMut() -> bool,
) -> Result<bool, String> {
    // All -i inputs must appear before output options (-frames:v, -vf, -c:v, -c:a, -shortest).
    let input = |fps: f64| -> Vec<String> {
        let mut v = vec![
            "-framerate".into(),
            format!("{fps}"),
            "-start_number".into(),
            "0".into(),
            "-i".into(),
            pattern.to_string_lossy().into_owned(),
        ];
        if let Some(wav) = audio_wav {
            v.extend(["-i".into(), wav.to_string_lossy().into_owned()]);
        }
        v.extend(["-frames:v".into(), count.to_string()]);
        v
    };
    match video {
        VideoFormat::None => Ok(true),
        VideoFormat::Gif { .. } => Err("GIF is written by render::gif, not ffmpeg".to_string()),
        VideoFormat::Mp4 { fps, crf } => {
            let crf = crf.min(51).to_string();
            let codecs: [Vec<&str>; 5] = [
                vec!["-c:v", "libx264", "-crf", &crf],
                vec!["-c:v", "h264_videotoolbox", "-q:v", "70"],
                vec!["-c:v", "h264_mf", "-b:v", "8M"],
                vec!["-c:v", "libopenh264", "-b:v", "8M"],
                vec!["-q:v", "3"],
            ];
            let mut last = String::new();
            for codec in codecs {
                let mut a = input(fps);
                a.extend(["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p"].map(String::from));
                a.extend(codec.into_iter().map(String::from));
                if audio_wav.is_some() {
                    a.extend(["-c:a", "aac", "-shortest"].map(String::from));
                }
                a.extend(["-movflags", "+faststart"].map(String::from));
                match run_ffmpeg(ffmpeg, &a, dest, alive) {
                    Ok(done) => return Ok(done),
                    Err(e) if e.starts_with("could not start") => return Err(e),
                    Err(e) => last = e,
                }
            }
            Err(format!("ffmpeg failed: {last}"))
        }
    }
}

/// Muxes an existing audio file (e.g. WAV) into an existing MP4 video without re-encoding video
/// (`-i <video_mp4> -i <audio_wav> -c:v copy -c:a aac -shortest`).
pub fn mux_mp4_audio(ffmpeg: &Path, video_mp4: &Path, audio_wav: &Path, dest: &Path) -> Result<(), String> {
    let args = vec![
        "-i".into(),
        video_mp4.to_string_lossy().into_owned(),
        "-i".into(),
        audio_wav.to_string_lossy().into_owned(),
        "-c:v".into(),
        "copy".into(),
        "-c:a".into(),
        "aac".into(),
        "-shortest".into(),
        "-movflags".into(),
        "+faststart".into(),
    ];
    let partial = partial_path(dest);
    let res = run_ffmpeg(ffmpeg, &args, &partial, &mut || true);
    match res {
        Ok(true) => std::fs::rename(&partial, dest).map_err(|e| format!("cannot write {}: {e}", dest.display())),
        Ok(false) => {
            let _ = std::fs::remove_file(&partial);
            Err("cancelled while muxing audio".into())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&partial);
            Err(e)
        }
    }
}

// ------------------------------------------------------------------------------------------------ the export

/// The path of the image of frame `k` of the job.
fn image_file(job: &ExportJob, k: usize) -> PathBuf {
    let ext = job.format.ext();
    if job.frames.is_sequence() {
        return frame_path_ext(&job.out, k, ext);
    }
    let right = job.out.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext));
    if right { job.out.clone() } else { job.out.with_extension(ext) }
}

/// Renders the frames of `src` as `job` says and writes the images (with their sidecars) and the video. `progress` is called before
/// the first image and after every image (and while the video is encoded); when it returns false the run stops after the image in
/// progress and the report holds the files written so far with the warning "cancelled after n of m frames" (a partial video is
/// removed). Err for a bad job or a render error.
///
/// The backend is made once for all frames. Without a video the images stay where they are; with a video of an OpenEXR or 16-bit
/// sequence the 8-bit frames for ffmpeg are made in a temporary folder next to the images and removed again. A missing ffmpeg is a
/// warning, and the images are kept.
pub fn run_export(
    src: &StillSource,
    job: &ExportJob,
    progress: &mut dyn FnMut(&ExportProgress) -> bool,
) -> Result<ExportReport, String> {
    run_export_cancellable(src, job, None, progress)
}

/// As [`run_export`], with an optional `cancel` flag that aborts a long path-traced frame mid-render between tile dispatches.
pub fn run_export_cancellable(
    src: &StillSource,
    job: &ExportJob,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    progress: &mut dyn FnMut(&ExportProgress) -> bool,
) -> Result<ExportReport, String> {
    run_export_with_options(src, job, &AnimationOptions::default(), None, cancel, progress)
}

/// As [`run_export_cancellable`], with optional synchronized telemetry HUD compositing (`opts.hud`,
/// reading telemetry & raw camera/LiDAR captures from `case_result`) and MP4 audio muxing
/// (`opts.audio_wav`).
pub fn run_export_with_options(
    src: &StillSource,
    job: &ExportJob,
    opts: &AnimationOptions,
    case_result: Option<&CaseResult>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    progress: &mut dyn FnMut(&ExportProgress) -> bool,
) -> Result<ExportReport, String> {
    run_export_ref(SourceRef::Eager(src), job, opts, case_result, cancel, progress)
}

/// On-demand animation / still export using a [`LazyStillSource`]: fetches each frame lazily
/// via `CaseResult::frame_at` on the export worker thread instead of cloning all snapshots up front.
pub fn run_export_lazy(
    src: &LazyStillSource,
    job: &ExportJob,
    opts: &AnimationOptions,
    case_result: Option<&CaseResult>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    progress: &mut dyn FnMut(&ExportProgress) -> bool,
) -> Result<ExportReport, String> {
    run_export_ref(SourceRef::Lazy(src), job, opts, case_result.or_else(|| src.case_result()), cancel, progress)
}

fn run_export_ref(
    src: SourceRef<'_>,
    job: &ExportJob,
    opts: &AnimationOptions,
    case_result: Option<&CaseResult>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    progress: &mut dyn FnMut(&ExportProgress) -> bool,
) -> Result<ExportReport, String> {
    let meta = src.meta();
    let is_cancelled = || cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    let t_start = Instant::now();
    let frames = job.frames.resolve(src.frame_count())?;
    let count = frames.len();
    let req = &job.request;
    if req.width == 0 || req.height == 0 {
        return Err("image size must be positive".to_string());
    }
    if job.out.as_os_str().is_empty() {
        return Err("no output file".to_string());
    }
    job.camera_path.validate()?;
    let mut report = ExportReport::default();
    let warn = |report: &mut ExportReport, msg: String| {
        if !report.warnings.contains(&msg) {
            report.warnings.push(msg);
        }
    };
    for w in &meta.warnings {
        warn(&mut report, w.clone());
    }
    let preset = req.preset;
    let tracing = preset != Preset::Raster;
    // what the format and the options ask of the backend, and what the preset cannot give
    let mut want = StillOutputs {
        display: job.format == ImageFormat::Png16,
        linear: job.format == ImageFormat::Exr,
        aux: false,
        oidn: false,
        cancel: cancel.clone(),
    };
    let mut aovs = Aovs::default();
    if job.aovs.any() {
        if job.format != ImageFormat::Exr {
            warn(&mut report, "AOV layers are written to OpenEXR files only (--format exr)".to_string());
        } else if !tracing {
            warn(
                &mut report,
                "AOV layers need a path tracer preset (enhanced, pt or offline); the EXR holds the color only"
                    .to_string(),
            );
        } else {
            aovs = job.aovs;
            want.aux = true;
        }
    }
    if job.format == ImageFormat::Exr {
        match preset {
            Preset::Raster => warn(&mut report, "raster: the EXR holds the 8-bit image decoded to linear light, not scene radiance (use --preset pt or offline)".to_string()),
            Preset::Enhanced => warn(&mut report, "enhanced: the EXR holds the denoised display image decoded to linear light, not scene radiance (use --preset pt or offline)".to_string()),
            _ => {}
        }
    }
    if job.format == ImageFormat::Png16 && preset == Preset::Raster {
        warn(
            &mut report,
            "raster: the 16-bit PNG holds the 8-bit image (use a path tracer preset for 16 bits of tone)".to_string(),
        );
    }
    if job.oidn {
        if !matches!(preset, Preset::Pt | Preset::Offline | Preset::Pbr) {
            if preset == Preset::Raster {
                warn(
                    &mut report,
                    "OIDN needs a path tracer preset (pt or offline); the raster image is not denoised".to_string(),
                );
            } // enhanced is denoised by its own a-trous filter
        } else if super::oidn::available() {
            want.oidn = true;
        } else {
            warn(&mut report, "OIDN is not available in this build or on this machine; the image is not denoised (use --preset enhanced for the built-in denoiser)".to_string());
        }
    }
    // video: needs a sequence, and ffmpeg for MP4 (GIF is written by [`super::gif`])
    let mut video = job.video;
    let mut ffmpeg = None;
    if video != VideoFormat::None {
        if !job.frames.is_sequence() || count < 2 {
            warn(
                &mut report,
                "a video needs a sequence of at least two frames (--frames all or first:last); no video was made"
                    .to_string(),
            );
            video = VideoFormat::None;
        } else if matches!(video, VideoFormat::Gif { .. }) {
        } else if let Some(f) = ffmpeg_path() {
            ffmpeg = Some(f);
        } else {
            warn(&mut report, "ffmpeg was not found (macOS: brew install ffmpeg, Linux: your package manager, Windows: winget install ffmpeg); the image sequence is kept and no video was made".to_string());
            video = VideoFormat::None;
        }
        let fps = match video {
            VideoFormat::Mp4 { fps, .. } | VideoFormat::Gif { fps } => fps,
            VideoFormat::None => 1.0,
        };
        if !(fps.is_finite() && fps > 0.0) {
            return Err(format!("the frame rate of the video must be positive (got {fps})"));
        }
    }
    // the camera path: the bounds of all frames fix the target and the distance of an animated path
    let path = if matches!(&job.camera_path, CameraPath::Fixed(CameraSpec::Fit)) {
        CameraPath::Fixed(req.camera.clone())
    } else {
        job.camera_path.clone()
    };
    let ctx = if path.needs_bounds() {
        let mut b: Option<([f64; 3], [f64; 3])> = None;
        for &i in &frames {
            if let Some(snap) = src.frame_at(i)
                && let Some((lo, hi)) = fit_bounds_ref(src, req, i, snap.as_ref())
            {
                b = Some(match b {
                    None => (lo, hi),
                    Some((l, h)) => ([0, 1, 2].map(|k| l[k].min(lo[k])), [0, 1, 2].map(|k| h[k].max(hi[k]))),
                });
            }
        }
        let (lo, hi) = b.unwrap_or(([-1.0; 3], [1.0; 3]));
        PathCtx::from_bounds(lo, hi)
    } else {
        PathCtx::from_bounds([-1.0; 3], [1.0; 3])
    };
    if let Some(name) = path.follow_name() {
        let found = frames.iter().any(|&i| src.frame_at(i).is_some_and(|s| follow_pos(meta, s.as_ref(), name).is_some()));
        if !found {
            let names = follow_names(meta);
            let shown: Vec<&str> = names.iter().take(12).map(String::as_str).collect();
            return Err(format!(
                "camera path follow: no body, mesh or particle cloud called '{name}' in the selected frames (available: {}{})",
                shown.join(", "),
                if names.len() > shown.len() { ", ..." } else { "" }
            ));
        }
    }
    let video_only = opts.video_only && video != VideoFormat::None;
    let backend = select_backend(preset)?;
    let total = count + usize::from(video != VideoFormat::None);
    // 8-bit frames for ffmpeg when the images are not kept on disk (`video_only`) or are OpenEXR;
    // removed when the export ends, also on an error (a stale folder of an interrupted run is
    // cleared first, so that no old frame joins the video)
    let tmp_dir = (video != VideoFormat::None && (video_only || job.format == ImageFormat::Exr)).then(|| {
        let stem = job.out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frames".into());
        job.out.with_file_name(format!(".{stem}_video_frames"))
    });
    struct TmpDir(Option<PathBuf>);
    impl Drop for TmpDir {
        fn drop(&mut self) {
            if let Some(d) = &self.0 {
                let _ = std::fs::remove_dir_all(d);
            }
        }
    }
    if let Some(d) = &tmp_dir {
        let _ = std::fs::remove_dir_all(d);
    }
    let _tmp_guard = TmpDir(tmp_dir.clone());
    let scene_cache = SceneCache::default();
    struct WriteJob {
        still: Still,
        file: PathBuf,
        video_only: bool,
        tmp_png: Option<PathBuf>,
        format: ImageFormat,
        aovs: Aovs,
    }
    let (w_tx, w_rx) = std::sync::mpsc::sync_channel::<WriteJob>(4);
    let writer = std::thread::spawn(move || -> Result<(), String> {
        while let Ok(wjob) = w_rx.recv() {
            let (w, h) = (wjob.still.width, wjob.still.height);
            if wjob.video_only {
                let png_path = wjob.tmp_png.ok_or("missing temporary video frame directory")?;
                ensure_parent(&png_path)?;
                write_png(&png_path, w as u32, h as u32, &wjob.still.rgba)?;
                continue;
            }
            ensure_parent(&wjob.file)?;
            let layers = match wjob.format {
                ImageFormat::Png8 => {
                    write_png(&wjob.file, w as u32, h as u32, &wjob.still.rgba)?;
                    vec![]
                }
                ImageFormat::Png16 => {
                    match wjob.still.extra.display.as_ref() {
                        Some(d) => write_png16(&wjob.file, w as u32, h as u32, d)?,
                        None => {
                            let d: Vec<f32> = wjob
                                .still
                                .rgba
                                .chunks_exact(4)
                                .flat_map(|p| [p[0], p[1], p[2]].map(|c| c as f32 / 255.0))
                                .collect();
                            write_png16(&wjob.file, w as u32, h as u32, &d)?;
                        }
                    }
                    vec![]
                }
                ImageFormat::Exr => {
                    let lin = wjob.still.extra.linear.as_ref().ok_or("the backend made no linear image")?;
                    let a = if wjob.aovs.any() { wjob.still.extra.aux.as_ref() } else { None };
                    write_exr(&wjob.file, w, h, lin, a, wjob.aovs)?;
                    if let Some(png_path) = wjob.tmp_png {
                        ensure_parent(&png_path)?;
                        write_png(&png_path, w as u32, h as u32, &wjob.still.rgba)?;
                    }
                    if wjob.aovs.any() { wjob.aovs.names() } else { vec![] }
                }
            };
            let mut still = wjob.still;
            still.sidecar.format = wjob.format.name();
            still.sidecar.aovs = layers;
            write_sidecar(&wjob.file, &still)?;
        }
        Ok(())
    });
    let mut state = ExportProgress { done: 0, total, eta_s: None, last_file: None, stage: "starting".to_string() };
    let mut cancelled = !progress(&state);
    let mut done = 0usize;
    let mut writer_closed = false;
    let loop_res: Result<(), String> = (|| {
        for (k, &i) in frames.iter().enumerate() {
            if cancelled || is_cancelled() {
                cancelled = true;
                break;
            }
            let snap = src.frame_at(i).ok_or_else(|| format!("frame {i} out of range"))?;
            let s = path.param(k, count);
            let follow = path.follow_name().and_then(|n| follow_pos(meta, snap.as_ref(), n));
            let spec = path.spec_at(&ctx, s, snap.t, follow)?;
            let frame_req = StillRequest { frame: Some(i), camera: spec, ..req.clone() };
            let mut still = match render_still_ref_cached(backend.as_ref(), src, &frame_req, &want, &scene_cache) {
                Ok(s) => s,
                Err(_) if is_cancelled() => {
                    cancelled = true;
                    break;
                }
                Err(e) => return Err(format!("frame {i}: {e}")),
            };
            for w in still.sidecar.warnings.clone() {
                warn(&mut report, w);
            }
            let (w, h) = (still.width, still.height);
            if let Some(hud_cfg) = opts.hud.as_ref() {
                let fallback;
                let res_ref = match case_result {
                    Some(r) => r,
                    None => {
                        fallback = omp_core::run::empty_result(&omp_core::model::Project::default(), 0);
                        &fallback
                    }
                };
                crate::hud::composite_hud_rgba(&mut still.rgba, w as u32, h as u32, snap.t, hud_cfg, res_ref);
                if job.format == ImageFormat::Png16 && !video_only {
                    // Encode 16-bit PNG from the HUD-composited RGBA buffer so panels appear in the file.
                    still.extra.display = None;
                }
            }
            if want.oidn && !still.extra.oidn {
                let msg = if video_only {
                    "OIDN failed on at least one frame; those frames are not denoised"
                } else {
                    "OIDN failed on at least one frame; those images are not denoised (see the sidecar)"
                };
                warn(&mut report, msg.to_string());
            }
            let file = if video_only { PathBuf::new() } else { image_file(job, k) };
            let last_written = if video_only {
                None
            } else {
                report.files.push(file.clone());
                Some(file.clone())
            };
            let tmp_png = tmp_dir.as_ref().map(|d| d.join(format!("f_{k:04}.png")));
            if w_tx
                .send(WriteJob { still, file, video_only, tmp_png, format: job.format, aovs })
                .is_err()
            {
                writer_closed = true;
                break;
            }
            done = k + 1;
            let el = t_start.elapsed().as_secs_f64();
            state = ExportProgress {
                done,
                total,
                eta_s: Some(el / done as f64 * (total - done) as f64),
                last_file: last_written,
                stage: format!("rendered frame {i} ({done} of {count})"),
            };
            cancelled = !progress(&state);
        }
        Ok(())
    })();
    drop(w_tx);
    let write_res = writer.join().map_err(|_| "background frame writer thread panicked".to_string())?;
    loop_res?;
    if writer_closed {
        write_res?;
        return Err("background frame writer stopped unexpectedly".to_string());
    }
    write_res?;
    if cancelled {
        warn(&mut report, format!("cancelled after {done} of {count} frames"));
        report.seconds = t_start.elapsed().as_secs_f64();
        return Ok(report);
    }
    if video != VideoFormat::None {
        let ext = if matches!(video, VideoFormat::Gif { .. }) { "gif" } else { "mp4" };
        let dest = job.out.with_extension(ext);
        ensure_parent(&dest)?;
        let pattern = match &tmp_dir {
            Some(d) => d.join("f_%04d.png"),
            None => job.out.with_file_name(format!(
                "{}_%04d.png",
                job.out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frame".into())
            )),
        };
        state.stage = format!("encoding {}", dest.display());
        let mut alive = || {
            state.eta_s = None;
            progress(&state)
        };
        // written to a temporary file next to the video and renamed when complete (no half-written video on an error or cancel)
        let partial = partial_path(&dest);
        let audio_wav = match opts.audio_wav.as_deref() {
            Some(p) if matches!(video, VideoFormat::Mp4 { .. }) && p.is_file() => Some(p),
            Some(p) if matches!(video, VideoFormat::Mp4 { .. }) => {
                warn(&mut report, format!("audio file '{}' was not found; encoding MP4 without audio", p.display()));
                None
            }
            Some(_) if matches!(video, VideoFormat::Gif { .. }) => {
                warn(&mut report, "audio_wav is supported for MP4 video only (ignored for GIF)".to_string());
                None
            }
            _ => None,
        };
        let res = match (video, &ffmpeg) {
            (VideoFormat::Gif { fps }, _) => {
                let frames: Vec<PathBuf> = match &tmp_dir {
                    Some(d) => (0..count).map(|k| d.join(format!("f_{k:04}.png"))).collect(),
                    None => report.files.clone(),
                };
                super::gif::write_gif(&frames, fps as f32, &partial, &mut alive)
            }
            (_, Some(ff)) => encode_video(ff, &pattern, count, video, audio_wav, &partial, &mut alive),
            (_, None) => Err("ffmpeg was not found".to_string()),
        };
        let res = match res {
            Ok(true) => std::fs::rename(&partial, &dest)
                .map(|()| true)
                .map_err(|e| format!("cannot write {}: {e}", dest.display())),
            r => r,
        };
        if !matches!(res, Ok(true)) {
            let _ = std::fs::remove_file(&partial);
        }
        match res {
            Ok(true) => {
                report.video = Some(dest);
                done += 1;
                state.done = done;
                state.stage = "done".to_string();
                progress(&state);
            }
            Ok(false) => warn(
                &mut report,
                if video_only {
                    "cancelled while encoding the video".to_string()
                } else {
                    format!("cancelled while encoding the video; the {count} images are kept")
                },
            ),
            Err(e) => warn(
                &mut report,
                if video_only {
                    format!("the video was not made ({e})")
                } else {
                    format!("the video was not made ({e}); the image sequence is kept")
                },
            ),
        }
    }
    report.seconds = t_start.elapsed().as_secs_f64();
    Ok(report)
}

#[cfg(test)]
mod lazy_source_tests {
    use super::*;
    use omp_core::result_store::InMemoryStore;

    #[test]
    fn lazy_still_source_fetches_store_backed_frames_without_eager_copy() {
        let frames = vec![
            Snapshot { t: 0.0, bodies: vec![[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], ..Default::default() },
            Snapshot { t: 0.5, bodies: vec![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], ..Default::default() },
            Snapshot { t: 1.0, bodies: vec![[2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], ..Default::default() },
        ];
        let store = Arc::new(InMemoryStore::from_parts(vec![0.0, 0.5, 1.0], vec![], frames));
        let mut cr = omp_core::run::empty_result(&Project::default(), 0);
        cr.case_name = "lazy".into();
        cr.visuals.push(Visual::Body {
            id: 0,
            comp: 1,
            shape: 0,
            dims: [0.2, 0.2, 0.2],
            offset: [0.0; 3],
            color: [180, 120, 90],
            name: "box".into(),
            surf: None,
        });
        cr.attach_store(store);
        assert!(cr.frames.is_empty(), "frames must live only in ResultStore");

        let results = Arc::new(vec![cr]);
        let lazy = LazyStillSource::from_results_arc("lazy", Arc::clone(&results), 0).expect("lazy source");
        assert!(lazy.meta().frames.is_empty(), "LazyStillSource must not clone frames eagerly");
        assert_eq!(lazy.frame_count(), 3);
        let f1 = lazy.frame_at(1).expect("frame 1");
        assert!((f1.t - 0.5).abs() < 1e-12);
        assert!((f1.bodies[0][0] - 1.0).abs() < 1e-12);

        let req = StillRequest { width: 64, height: 48, frame: Some(2), preset: Preset::Raster, ..Default::default() };
        let backend = select_backend(Preset::Raster).expect("raster backend");
        let still = render_still_lazy(backend.as_ref(), &lazy, &req, &StillOutputs::default()).expect("render lazy");
        assert_eq!((still.width, still.height), (64, 48));
        assert!((still.sidecar.t - 1.0).abs() < 1e-12);
    }
}
