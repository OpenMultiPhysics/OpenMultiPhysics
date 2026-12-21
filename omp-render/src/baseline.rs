//! The two fixed cameras of the scripted scene check (the scripted scene check), shared by the
//! viewer's `OMP_SCENE_BASELINE` tool and `omp-cli render --baseline-cam`.
//!
//! * Camera 0 is the camera of the example thumbnails: a perspective view of the whole model from a fixed direction, no
//!   field coloring, on a light background.
//! * Camera 1 is an orthographic view on a dark background with field coloring, part names, joint axes, per-component
//!   materials and highlights, and a synthetic extra of every kind that [`SceneOpts`] can draw (surfaces, meshes, lines,
//!   dots, spheres, polylines, a CAD preview and a painted body), so that every generator of the extraction runs. The
//!   displaced reference, element stresses and node field are deterministic stand-ins for results.
//!
//! Both are built from the model's visuals and one snapshot; nothing here depends on the egui widget.
//!
//! The 3D magnetics display has no example that shows it without a run, so it has its own cases: [`mag_cases`] lists
//! display variants of a `mag_domain_3d` result (every kind of field, slice, vector, streamline and isosurface branch of
//! the extraction, with and without model visuals, a harmonic phase), each taken with both cameras through
//! [`baseline_scene_mag`]. [`mag_helmholtz_result`] provides the result (the Helmholtz coil pair example, run once and
//! cached as a results file).

use super::project::Cam;
use super::scene::{
    BodyPaint, CadPreview, Field, Mag3dField, Mag3dOpts, PickEntityKind, RenderScene, SceneCache, SceneOpts, bbox,
    bbox_opts, bbox_with, colormap, dot, scale, sub,
};
use ecolor::Color32;
use emath::{Pos2, Rect, Vec2};
use omp_core::assemble::Visual;
use omp_core::cfd::viz::QField;
use omp_core::mag::viz::Mag3dViz;
use omp_core::run::{CaseResult, Snapshot};
use std::collections::HashMap;
use std::path::Path;

/// Number of fixed cameras.
pub const VARIANTS: u8 = 2;

/// Background of the thumbnail camera (light theme).
pub const BG_LIGHT: Color32 = Color32::from_rgb(236, 238, 242);
/// Background of the dark theme.
pub const BG_DARK: Color32 = Color32::from_gray(26);

/// The viewport rectangle of an image of `w` x `h` pixels (one point per pixel).
pub fn viewport(w: usize, h: usize) -> Rect {
    Rect::from_min_size(Pos2::ZERO, Vec2::new(w as f32, h as f32))
}

/// Center and distance of the viewer's "fit" of a bounding box: the center of the box, 1.6 diagonals away.
pub fn fit_box(lo: [f64; 3], hi: [f64; 3]) -> ([f64; 3], f64) {
    let target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    (target, dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-4) * 1.6)
}

/// Perspective orbit camera of the viewer (field of view 0.8 rad over the smaller image side) for an image of `w` x `h`.
pub fn orbit_cam(yaw: f64, pitch: f64, dist: f64, target: [f64; 3], w: usize, h: usize) -> Cam {
    let rect = viewport(w, h);
    let (r, u, f, eye) = Cam::basis(yaw, pitch, dist, target);
    Cam {
        eye,
        r,
        u,
        f,
        focal: Cam::default_focal(rect),
        ortho: false,
        ortho_scale: 0.0,
        ortho_inv_far: 0.0,
        c: rect.center(),
        view: rect,
    }
}

/// The camera of the example thumbnails for the model at `snap`: where the viewer's "fit" looks at it from the
/// default direction, a little closer than the fit distance.
pub fn thumbnail_cam(visuals: &[Visual], snap: &Snapshot, w: usize, h: usize) -> Cam {
    let (lo, hi) = bbox(visuals, snap);
    let (target, dist) = fit_box(lo, hi);
    orbit_cam(-0.9, 0.45, dist * 0.62, target, w, h)
}

/// One extracted baseline frame.
pub struct BaselineScene {
    pub cam: Cam,
    pub scene: RenderScene,
    /// background color of the image
    pub bg: Color32,
}

/// Extracts camera `variant` (0 or 1) of the baseline for `visuals` at `snap`, for an image of `w` x `h` pixels. `lod`
/// is the view-dependent extraction of the viewer (facet counts from the size on screen, culling); the baseline is taken
/// with it on.
pub fn baseline_scene(
    visuals: &[Visual],
    snap: &Snapshot,
    variant: u8,
    w: usize,
    h: usize,
    lod: bool,
) -> BaselineScene {
    baseline_scene_mag(visuals, snap, variant, w, h, lod, None)
}

/// 3D magnetics display of a baseline frame: the fields of a `mag_domain_3d` result and how they are shown.
pub struct MagView<'a> {
    pub viz: &'a Mag3dViz,
    /// frame of the magnetics result
    pub frame: usize,
    /// harmonic phase [rad] (used with `opts.animate_harmonic`)
    pub phase: Option<f32>,
    pub opts: Mag3dOpts,
    /// coloring field of the scene (`Field::MagB` draws the surface heat map of the domains next to model visuals)
    pub field: Field,
}

fn apply_mag<'a, 'v: 'a>(o: &mut SceneOpts<'a>, mag: Option<&MagView<'v>>) {
    if let Some(m) = mag {
        o.field = m.field;
        o.mag3d = m.opts;
        o.mag_3d = Some(m.viz);
        o.mag_3d_frame = m.frame;
        o.mag_3d_phase = m.phase;
    }
}

/// [`baseline_scene`] with the 3D magnetics display `mag` (also in the extent that the cameras fit to).
pub fn baseline_scene_mag(
    visuals: &[Visual],
    snap: &Snapshot,
    variant: u8,
    w: usize,
    h: usize,
    lod: bool,
    mag: Option<&MagView>,
) -> BaselineScene {
    let cache = SceneCache::default();
    let appearances: HashMap<u32, omp_core::materials::MaterialAppearance> = HashMap::new();
    let mag_viz = mag.map(|m| m.viz);
    // the extent the cameras fit to
    let extent = |snap: &Snapshot| match mag_viz {
        Some(_) => bbox_with(visuals, snap, None, None, mag_viz).unwrap_or(([-1.0; 3], [1.0; 3])),
        None => bbox(visuals, snap),
    };
    if variant == 0 {
        let (lo, hi) = extent(snap);
        let (target, dist) = fit_box(lo, hi);
        let cam = orbit_cam(-0.9, 0.45, dist * 0.62, target, w, h);
        let mut o = SceneOpts::new(snap);
        o.field = Field::None;
        o.target = target;
        o.appearances = Some(&appearances);
        apply_mag(&mut o, mag);
        let scene = RenderScene::extract(visuals, snap, &o, &cam, lod, &cache);
        return BaselineScene { cam, scene, bg: BG_LIGHT };
    }
    let rect = viewport(w, h);
    let focal = Cam::default_focal(rect);
    // deterministic stand-ins for results: a displaced reference, element stresses and a node field
    let mut snap2 = snap.clone();
    let mut reference = snap.clone();
    let mut field = Field::Displacement;
    for (i, n) in reference.nodes.iter_mut().enumerate() {
        n[0] += 2e-3 * (i as f32 * 0.7).sin();
        n[1] += 1e-3 * (i as f32 * 1.3).cos();
    }
    for part in reference.mp.iter_mut() {
        for (i, n) in part.iter_mut().enumerate() {
            n[0] += 2e-3 * (i as f32 * 0.7).sin();
            n[2] += 1e-3 * (i as f32 * 0.9).cos();
        }
    }
    for v in visuals {
        if let Visual::Mesh { stress, scalar, tri_elem, .. } = v {
            if let Some(si) = *stress {
                let ne = tri_elem.iter().copied().max().map_or(0, |m| m as usize + 1);
                if snap2.stress.len() <= si {
                    snap2.stress.resize(si + 1, vec![]);
                }
                snap2.stress[si] = (0..ne).map(|e| ((e * 7919) % 101) as f32 + 1.0).collect();
                field = Field::Stress;
            }
            if *scalar && field == Field::Displacement {
                snap2.field = (0..snap2.nodes.len()).map(|i| (i % 37) as f32 * 0.5).collect();
                field = Field::Scalar;
            }
        }
    }
    let (lo, hi) = extent(&snap2);
    let (target, dist) = fit_box(lo, hi);
    let dist = dist * 0.8;
    let mut comps: Vec<u32> = vec![];
    let mut body_id = None;
    for vis in visuals {
        if let Visual::Body { id, comp, .. } = vis {
            if !comps.contains(comp) {
                comps.push(*comp);
            }
            body_id.get_or_insert(*id);
        }
    }
    let mut appearances = appearances;
    if let Some(c) = comps.first() {
        appearances.insert(
            *c,
            omp_core::materials::MaterialAppearance {
                color: [200, 120, 60, 255],
                metallic: 0.8,
                roughness: 0.3,
                opacity: 0.6,
                ..Default::default()
            },
        );
    }
    if let Some(c) = comps.get(1) {
        appearances.insert(
            *c,
            omp_core::materials::MaterialAppearance {
                color: [90, 140, 200, 255],
                metallic: 0.3,
                roughness: 0.7,
                opacity: 1.0,
                ..Default::default()
            },
        );
    }
    let (lo, hi) = {
        let mut o = SceneOpts::new(&reference);
        o.mag_3d = mag_viz;
        bbox_opts(visuals, &reference, &o)
    };
    let c = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let e = ((hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2])).max(0.05) * 0.25;
    let p = |x: f64, y: f64, z: f64| [c[0] + e * x, c[1] + e * y, c[2] + e * z];
    let preview = omp_core::geom::PreviewMesh {
        verts: vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0), p(0.0, 0.0, 1.0)],
        tris: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        face_ids: vec![0, 1, 2, 3],
        edge_pts: vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
        edge_segs: vec![[0, 1], [1, 2]],
        edge_ids: vec![0, 1],
        vertices: vec![p(0.0, 0.0, 0.0), p(1.0, 1.0, 1.0)],
        ..Default::default()
    };
    let faces = [(1u32, Color32::from_rgb(40, 180, 90))];
    let cad = CadPreview {
        mesh: &preview,
        base_color: Color32::from_rgb(150, 160, 190),
        face_colors: &faces,
        highlight_faces: &[2],
        highlight_edges: &[1],
        highlight_vertices: &[1],
        pick_mode: Some(PickEntityKind::Face),
        show_edges: true,
        show_vertices: true,
    };
    let paint = body_id.map(|id| BodyPaint {
        bodies: [id].into_iter().collect(),
        step: e * 0.5,
        color: Box::new(|p: [f64; 3], _n: [f64; 3]| {
            ((p[0] + p[1]).sin() > 0.0).then(|| colormap(((p[2] * 10.0).sin() * 0.5 + 0.5) as f32))
        }),
        key: 7,
    });
    let highlight: Vec<u32> = comps.get(2).copied().into_iter().collect();
    let comp_colors: Vec<(u32, Color32)> =
        comps.get(3).map(|c| (*c, Color32::from_rgb(210, 60, 160))).into_iter().collect();
    let surfaces = vec![
        (
            vec![p(0.0, 0.0, 2.0), p(1.0, 0.0, 2.0), p(1.0, 1.0, 2.0), p(0.0, 1.0, 2.0)],
            vec![[0, 1, 2], [0, 2, 3]],
            vec![
                Color32::from_rgba_unmultiplied(200, 50, 50, 140),
                Color32::from_rgba_unmultiplied(50, 200, 50, 140),
                Color32::from_rgba_unmultiplied(50, 50, 200, 140),
                Color32::from_rgba_unmultiplied(220, 220, 50, 140),
            ],
            true,
        ),
        (
            vec![p(0.0, 0.0, 2.5), p(1.0, 0.0, 2.5), p(1.0, 1.0, 2.5)],
            vec![[0, 1, 2]],
            vec![
                Color32::from_rgba_unmultiplied(200, 50, 50, 255),
                Color32::from_rgba_unmultiplied(50, 200, 50, 255),
                Color32::from_rgba_unmultiplied(50, 50, 200, 255),
            ],
            false,
        ),
    ];
    let lines3d: Vec<([f64; 3], [f64; 3], Color32)> = (0..40)
        .map(|i| {
            (p(i as f64 * 0.05, 0.0, -1.0), p(i as f64 * 0.05, 1.0, -1.0 + 0.01 * i as f64), colormap(i as f32 / 40.0))
        })
        .collect();
    let meshes = vec![(
        vec![p(2.0, 0.0, 0.0), p(3.0, 0.0, 0.0), p(2.5, 1.0, 0.5), p(2.5, 0.5, 1.0)],
        vec![[0, 1, 2], [0, 2, 3], [1, 3, 2]],
        vec![colormap(0.1), colormap(0.5), colormap(0.9), colormap(0.7)],
        vec![[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )];
    let dots: Vec<([f64; 3], Color32, f32)> = (0..30)
        .map(|i| (p(-1.0, i as f64 * 0.04, 0.2), Color32::from_rgba_unmultiplied(255, 120, 0, 180), 6.0))
        .collect();
    let spheres: Vec<([f64; 3], f32, Color32)> = (0..20)
        .map(|i| {
            (p(-2.0, i as f64 * 0.05, 0.1 * (i % 3) as f64), 0.02 * e as f32 + 0.01, Color32::from_rgb(60, 160, 220))
        })
        .collect();
    let polylines =
        vec![(vec![p(0.0, -1.0, 0.0), p(0.5, -1.0, 0.5), p(1.0, -1.2, 0.2)], Color32::from_rgb(20, 20, 20), 3.0)];
    let mut o = SceneOpts {
        field,
        show_names: true,
        show_axes: true,
        dark: true,
        target,
        appearances: Some(&appearances),
        t_range: (250.0, 400.0),
        highlight: &highlight,
        comp_colors: &comp_colors,
        bounds: Some((p(-3.0, -3.0, -3.0), p(4.0, 4.0, 4.0))),
        surfaces: &surfaces,
        meshes: &meshes,
        lines3d: &lines3d,
        polylines: &polylines,
        dots: &dots,
        spheres: &spheres,
        cad_preview: Some(&cad),
        paint: paint.as_ref(),
        ..SceneOpts::new(&reference)
    };
    apply_mag(&mut o, mag);
    let (r, u, f, _) = Cam::basis(2.2, 0.25, dist, target);
    let (blo, bhi) = bbox_opts(visuals, &reference, &o);
    let rad = 0.5 * dot(sub(bhi, blo), sub(bhi, blo)).sqrt().max(1e-4);
    let eye_dist = dist.max(rad * 4.0 + rad.max(1e-3));
    let eye = sub(target, scale(f, eye_dist));
    let cam = Cam {
        eye,
        r,
        u,
        f,
        focal,
        ortho: true,
        ortho_scale: focal / dist.max(1e-9),
        ortho_inv_far: 0.5 / eye_dist,
        c: rect.center(),
        view: rect,
    };
    let scene = RenderScene::extract(visuals, &snap2, &o, &cam, lod, &cache);
    BaselineScene { cam, scene, bg: BG_DARK }
}

/// The 3D magnetics results of the baseline: the Helmholtz coil pair example, and two scratch models that take the
/// branches the example cannot (an iron core and a permanent magnet in a coil field; eddy currents in a conductor under
/// the harmonic edge solver).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MagKind {
    /// `mag_helmholtz_3d`: scalar potential, air only, static; its harmonic cases use [`mag_harmonic_viz`]
    Helmholtz,
    /// scalar two-potential solver, static: Helmholtz pair around a silicon-steel sphere and a permanent-magnet block
    CoreMagnet,
    /// H(curl) A-V solver, frequency sweep: a ring coil around a solid copper disc
    AcEddy,
}

impl MagKind {
    pub const ALL: [MagKind; 3] = [MagKind::Helmholtz, MagKind::CoreMagnet, MagKind::AcEddy];

    /// Prefix of the image and index names.
    pub fn id(self) -> &'static str {
        match self {
            MagKind::Helmholtz => "mag_helmholtz_3d",
            MagKind::CoreMagnet => "mag_core_magnet",
            MagKind::AcEddy => "mag_ac_eddy",
        }
    }
}

/// One display variant of the 3D magnetics baseline.
pub struct MagCase {
    pub name: String,
    pub opts: Mag3dOpts,
    /// coloring field of the scene: `Field::MagB` shows the domain surfaces, any other field leaves them to the visuals
    pub field: Field,
    /// draw model visuals as well ([`stand_in`]; the examples have none; without visuals the surfaces are drawn whatever
    /// the field)
    pub with_visuals: bool,
    /// harmonic phase [rad] with `opts.animate_harmonic`; the case reads the fields of the scenario's `harmonic` set
    /// ([`mag_harmonic_viz`] for the Helmholtz example, the real result otherwise)
    pub phase: Option<f32>,
    /// frame of the magnetics result
    pub frame: usize,
}

/// Short name of a magnetics field (case names, `--mag3d` JSON).
pub fn field_tag(f: Mag3dField) -> &'static str {
    match f {
        Mag3dField::BMag => "bmag",
        Mag3dField::Bx => "bx",
        Mag3dField::By => "by",
        Mag3dField::Bz => "bz",
        Mag3dField::HMag => "hmag",
        Mag3dField::Hx => "hx",
        Mag3dField::Hy => "hy",
        Mag3dField::Hz => "hz",
        Mag3dField::JMag => "jmag",
        Mag3dField::LossDensity => "loss",
        Mag3dField::EnergyDensity => "energy",
        Mag3dField::Phi => "phi",
    }
}

/// The display options with every layer off.
fn mag_off() -> Mag3dOpts {
    Mag3dOpts {
        show_surface: false,
        show_slice: false,
        show_vectors: false,
        show_streamlines: false,
        show_isosurface: false,
        ..Default::default()
    }
}

/// The display variants of the 3D magnetics baseline for the result `viz` of `kind`. Common to all: the surface of every field
/// that the first frame carries (nodal and element, signed and unsigned), slices with and without blending, B and H vectors,
/// streamlines, isosurfaces, everything at once, the default display, the display without model visuals and a field other
/// than `MagB` (surface hidden behind the visuals). Per kind:
/// * Helmholtz: the harmonic phase of [`mag_harmonic_viz`].
/// * CoreMagnet (regions named `ironcore` and `magnet`): the surfaces with air skipped and kept, slices and isosurfaces
///   through the iron and the magnet, streamlines seeded with region priority.
/// * AcEddy: the current density and loss density (surface, slices), and `Bz` at the harmonic phases 0, pi/4 and pi/2 of the
///   real result (phase 0 equals the non-animated display).
pub fn mag_cases(kind: MagKind, viz: &Mag3dViz) -> Vec<MagCase> {
    let avail = |f: Mag3dField| viz.domains.iter().any(|d| d.frames.first().is_some_and(|fr| f.available(fr)));
    // the last frame is the highest frequency of a sweep
    let frame = if kind == MagKind::AcEddy {
        viz.domains.iter().map(|d| d.frames.len()).max().unwrap_or(1).saturating_sub(1)
    } else {
        0
    };
    let case = |name: &str, opts: Mag3dOpts| MagCase {
        name: name.to_string(),
        opts,
        field: Field::MagB,
        with_visuals: true,
        phase: None,
        frame,
    };
    let mut v = vec![];
    for f in Mag3dField::ALL.into_iter().filter(|f| avail(*f)) {
        v.push(case(
            &format!("surface_{}", field_tag(f)),
            Mag3dOpts { show_surface: true, skip_air_surface: false, field: f, ..mag_off() },
        ));
    }
    v.push(case("default", Mag3dOpts::default()));
    for f in [Mag3dField::BMag, Mag3dField::Bz, Mag3dField::Phi, Mag3dField::JMag, Mag3dField::LossDensity]
        .into_iter()
        .filter(|f| avail(*f))
    {
        v.push(case(&format!("slice_{}", field_tag(f)), Mag3dOpts { show_slice: true, field: f, ..mag_off() }));
    }
    v.push(case("slice_x", Mag3dOpts { show_slice: true, slice_axis: 0, slice_pos: 0.45, ..mag_off() }));
    v.push(case(
        "slice_y_opaque",
        Mag3dOpts { show_slice: true, slice_axis: 1, slice_pos: 0.5, slice_alpha: 1.0, ..mag_off() },
    ));
    v.push(case("vectors_b", Mag3dOpts { show_vectors: true, ..mag_off() }));
    v.push(case("vectors_b_few", Mag3dOpts { show_vectors: true, max_vectors: 40, ..mag_off() }));
    if avail(Mag3dField::HMag) {
        v.push(case("vectors_h", Mag3dOpts { show_vectors: true, vector_h: true, ..mag_off() }));
    }
    v.push(case("streamlines", Mag3dOpts { show_streamlines: true, ..mag_off() }));
    v.push(case("streamlines_many", Mag3dOpts { show_streamlines: true, n_streamlines: 60, ..mag_off() }));
    // isosurface levels (fractions of the peak |B|) inside the range of each result
    let levels = match kind {
        // the peak is 2.94 mT near the coils, the field in the middle 2.25 mT
        MagKind::Helmholtz => [0.78, 0.68, 0.6],
        // the peak is in the iron sphere and the magnet block; the coil field in the middle is a fraction of it
        MagKind::CoreMagnet => [0.5, 0.2, 0.05],
        MagKind::AcEddy => [0.8, 0.5, 0.3],
    };
    v.push(case("iso", Mag3dOpts { show_isosurface: true, iso_levels: 1, iso_frac: levels[0], ..mag_off() }));
    v.push(case("iso_mid", Mag3dOpts { show_isosurface: true, iso_levels: 1, iso_frac: levels[1], iso_alpha: 0.3, ..mag_off() }));
    v.push(case("iso_opaque", Mag3dOpts { show_isosurface: true, iso_levels: 1, iso_frac: levels[2], iso_alpha: 1.0, ..mag_off() }));
    v.push(case(
        "all",
        Mag3dOpts {
            show_surface: true,
            show_slice: true,
            show_vectors: true,
            show_streamlines: true,
            show_isosurface: true,
            skip_air_surface: false,
            global_range: false,
            active_domain: Some(0),
            ..Default::default()
        },
    ));
    v.push(MagCase { name: "novis_default".to_string(), with_visuals: false, ..case("", Mag3dOpts::default()) });
    v.push(MagCase {
        name: "novis_surface_bz".to_string(),
        with_visuals: false,
        ..case("", Mag3dOpts { show_surface: true, field: Mag3dField::Bz, ..mag_off() })
    });
    v.push(MagCase { name: "field_none".to_string(), field: Field::None, ..case("", Mag3dOpts::default()) });
    match kind {
        MagKind::Helmholtz => {
            v.push(MagCase {
                name: "harmonic_bz".to_string(),
                phase: Some(0.7),
                ..case(
                    "",
                    Mag3dOpts {
                        show_surface: true,
                        show_slice: true,
                        field: Mag3dField::Bz,
                        animate_harmonic: true,
                        ..mag_off()
                    },
                )
            });
            v.push(MagCase {
                name: "harmonic_vectors".to_string(),
                phase: Some(0.7),
                ..case(
                    "",
                    Mag3dOpts { show_vectors: true, show_streamlines: true, animate_harmonic: true, ..mag_off() },
                )
            });
        }
        MagKind::CoreMagnet => {
            // the domain surface touches only air regions: skipped with `skip_air_surface`, drawn without
            v.push(case("surface_skip_air", Mag3dOpts { show_surface: true, skip_air_surface: true, ..mag_off() }));
            v.push(case("surface_keep_air", Mag3dOpts { show_surface: true, skip_air_surface: false, ..mag_off() }));
            v.push(case(
                "surface_skip_air_with_slice",
                Mag3dOpts { show_surface: true, show_slice: true, skip_air_surface: true, ..mag_off() },
            ));
            // x = 0 holds the iron sphere and the magnet block (y = 75 mm), y = 0 only the iron, y = 75 mm only the magnet
            v.push(case(
                "slice_x_iron_magnet",
                Mag3dOpts { show_slice: true, slice_axis: 0, slice_pos: 0.5, slice_alpha: 1.0, ..mag_off() },
            ));
            v.push(case(
                "slice_x_hmag",
                Mag3dOpts {
                    show_slice: true,
                    slice_axis: 0,
                    slice_pos: 0.5,
                    slice_alpha: 1.0,
                    field: Mag3dField::HMag,
                    ..mag_off()
                },
            ));
            v.push(case(
                "slice_y_iron",
                Mag3dOpts { show_slice: true, slice_axis: 1, slice_pos: 0.5, slice_alpha: 1.0, ..mag_off() },
            ));
            v.push(case(
                "slice_y_magnet",
                Mag3dOpts { show_slice: true, slice_axis: 1, slice_pos: 0.8125, slice_alpha: 1.0, ..mag_off() },
            ));
            v.push(case("streamlines_regions", Mag3dOpts { show_streamlines: true, n_streamlines: 40, ..mag_off() }));
            v.push(case(
                "streamlines_regions_many",
                Mag3dOpts { show_streamlines: true, n_streamlines: 120, ..mag_off() },
            ));
            v.push(case(
                "vectors_h_many",
                Mag3dOpts { show_vectors: true, vector_h: true, max_vectors: 900, ..mag_off() },
            ));
        }
        MagKind::AcEddy => {
            for (tag, ph) in
                [("phase0", 0.0f32), ("phase45", std::f32::consts::FRAC_PI_4), ("phase90", std::f32::consts::FRAC_PI_2)]
            {
                v.push(MagCase {
                    name: format!("surface_bz_{tag}"),
                    phase: Some(ph),
                    ..case(
                        "",
                        Mag3dOpts {
                            show_surface: true,
                            field: Mag3dField::Bz,
                            skip_air_surface: false,
                            animate_harmonic: true,
                            ..mag_off()
                        },
                    )
                });
                v.push(MagCase {
                    name: format!("slice_bz_{tag}"),
                    phase: Some(ph),
                    ..case(
                        "",
                        Mag3dOpts {
                            show_slice: true,
                            slice_axis: 1,
                            slice_alpha: 1.0,
                            field: Mag3dField::Bz,
                            animate_harmonic: true,
                            ..mag_off()
                        },
                    )
                });
                v.push(MagCase {
                    name: format!("vectors_{tag}"),
                    phase: Some(ph),
                    ..case("", Mag3dOpts { show_vectors: true, max_vectors: 600, animate_harmonic: true, ..mag_off() })
                });
            }
            v.push(MagCase {
                name: "streamlines_phase45".to_string(),
                phase: Some(std::f32::consts::FRAC_PI_4),
                ..case("", Mag3dOpts { show_streamlines: true, animate_harmonic: true, ..mag_off() })
            });
            // the same, not animated: phase 0 is the real part of the phasor
            v.push(case(
                "slice_bz_static",
                Mag3dOpts { show_slice: true, slice_axis: 1, slice_alpha: 1.0, field: Mag3dField::Bz, ..mag_off() },
            ));
            v.push(case(
                "slice_jmag_y",
                Mag3dOpts { show_slice: true, slice_axis: 1, slice_alpha: 1.0, field: Mag3dField::JMag, ..mag_off() },
            ));
            v.push(case(
                "slice_loss_y",
                Mag3dOpts {
                    show_slice: true,
                    slice_axis: 1,
                    slice_alpha: 1.0,
                    field: Mag3dField::LossDensity,
                    ..mag_off()
                },
            ));
            v.push(MagCase {
                name: "slice_jmag_f0".to_string(),
                frame: 0,
                ..case("", Mag3dOpts { show_slice: true, field: Mag3dField::JMag, ..mag_off() })
            });
        }
    }
    v
}

/// `viz` as a harmonic MQS result: every frame gets a frequency and imaginary parts of B (half of the real parts), so
/// that the harmonic phase of the display ([`MagView::phase`] with `animate_harmonic`) has something to rotate. Only for
/// results of static studies; the frequency sweep of [`MagKind::AcEddy`] has real imaginary parts.
pub fn mag_harmonic_viz(viz: &Mag3dViz) -> Mag3dViz {
    let mut out = viz.clone();
    for d in &mut out.domains {
        for fr in &mut d.frames {
            fr.freq = Some(50.0);
            let half = |q: &QField| QField::new(&q.decode().iter().map(|x| 0.5 * x).collect::<Vec<f32>>());
            fr.bx_im = half(&fr.bx);
            fr.by_im = half(&fr.by);
            fr.bz_im = half(&fr.bz);
        }
    }
    out
}

/// A torus as a triangle surface body (major radius, tube radius [m]).
fn torus_surf(big: f32, small: f32) -> std::sync::Arc<omp_core::assemble::TriSurf> {
    let (nu, nv) = (48usize, 10usize);
    let mut verts = vec![];
    for i in 0..nu {
        let a = std::f32::consts::TAU * i as f32 / nu as f32;
        for j in 0..nv {
            let b = std::f32::consts::TAU * j as f32 / nv as f32;
            let rho = big + small * b.cos();
            verts.push([rho * a.cos(), rho * a.sin(), small * b.sin()]);
        }
    }
    let mut tris = vec![];
    for i in 0..nu {
        for j in 0..nv {
            let (i1, j1) = ((i + 1) % nu, (j + 1) % nv);
            let q = |a: usize, b: usize| (a * nv + b) as u32;
            tris.push([q(i, j), q(i1, j), q(i1, j1)]);
            tris.push([q(i, j), q(i1, j1), q(i, j1)]);
        }
    }
    std::sync::Arc::new(omp_core::assemble::TriSurf { verts, tris })
}

/// Model visuals for the cases with visuals (the examples have none) and the snapshot that places them: the two coils of
/// the Helmholtz pair as tori of radius 80 mm and tube radius 4 mm at z = -40 mm and +40 mm (Helmholtz and CoreMagnet), or
/// the ring coil of the eddy-current model (R = 40 mm, a = 12 mm).
pub fn stand_in(kind: MagKind) -> (Vec<Visual>, Snapshot) {
    let body = |id: i32, name: &str, surf: &std::sync::Arc<omp_core::assemble::TriSurf>| Visual::Body {
        id,
        comp: 1 + id as u32,
        shape: 4,
        dims: [1.0; 3],
        offset: [0.0; 3],
        color: [200, 120, 60],
        name: name.to_string(),
        surf: Some(surf.clone()),
    };
    match kind {
        MagKind::AcEddy => {
            let ring = torus_surf(0.04, 0.012);
            (
                vec![body(0, "RingCoil", &ring)],
                Snapshot { bodies: vec![[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], ..Default::default() },
            )
        }
        _ => {
            let ring = torus_surf(0.08, 0.004);
            let snap = Snapshot {
                bodies: vec![[0.0, 0.0, -0.04, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0]],
                ..Default::default()
            };
            (vec![body(0, "BottomCoil", &ring), body(1, "TopCoil", &ring)], snap)
        }
    }
}

/// A 3D magnetics result of the baseline, with the field set that its harmonic cases read.
pub struct MagScenario {
    pub kind: MagKind,
    pub result: CaseResult,
    /// the fields of the harmonic cases: [`mag_harmonic_viz`] of a static result, the result's own for a sweep
    pub harmonic: Mag3dViz,
}

/// A result from a model file: loaded from `cache` when that exists, otherwise `model` is run (case 0) and the result saved to
/// `cache`. The caller bounds the time of the run.
fn cached_run(model: &Path, cache: &Path) -> Result<CaseResult, String> {
    if cache.is_file() {
        let (_, results, _, _) = omp_core::run::load_file_full(cache)?;
        return results.into_iter().next().ok_or_else(|| format!("{} holds no result", cache.display()));
    }
    let (p, _, _, _) = omp_core::run::load_file_full(model)?;
    let r = omp_core::run::run_case(&p, 0, &std::sync::atomic::AtomicBool::new(false), &mut |_| {});
    if let Some(e) = &r.error {
        return Err(format!("{} failed: {e}", model.display()));
    }
    if let Some(dir) = cache.parent().filter(|d| !d.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(dir);
    }
    omp_core::run::save_file(cache, &p, Some(std::slice::from_ref(&r)))?;
    Ok(r)
}

/// The results of the magnetics baseline kept in `dir`: `mag_helmholtz_3d.ompr` (the example, run when missing), and the
/// scratch models `mag_core_magnet.omp.json` and `mag_ac_eddy.omp.json` with their cached results `<name>.ompr` (kinds
/// whose model file and cache are both missing are left out). The scratch models are not part of the repository.
pub fn mag_scenarios(dir: &Path) -> Result<Vec<MagScenario>, String> {
    let mut out = vec![mag_scenario(MagKind::Helmholtz, mag_helmholtz_result(&dir.join("mag_helmholtz_3d.ompr"))?)?];
    for kind in [MagKind::CoreMagnet, MagKind::AcEddy] {
        let model = dir.join(format!("{}.omp.json", kind.id()));
        let cache = dir.join(format!("{}.ompr", kind.id()));
        if !model.is_file() && !cache.is_file() {
            continue;
        }
        out.push(mag_scenario(kind, cached_run(&model, &cache)?)?);
    }
    Ok(out)
}

fn mag_scenario(kind: MagKind, result: CaseResult) -> Result<MagScenario, String> {
    let viz = result.mag_3d.as_ref().ok_or_else(|| format!("the {} result has no 3D magnetics data", kind.id()))?;
    let harmonic = if kind == MagKind::Helmholtz { mag_harmonic_viz(viz) } else { viz.clone() };
    Ok(MagScenario { kind, result, harmonic })
}

/// The 3D Helmholtz coil pair example (`mag_helmholtz_3d`, the only example with a `mag_domain_3d`) as a result: loaded
/// from `cache` when that file exists, otherwise run once (a static study of a few seconds) and saved there.
pub fn mag_helmholtz_result(cache: &Path) -> Result<CaseResult, String> {
    if cache.is_file() {
        let (_, results, _, _) = omp_core::run::load_file_full(cache)?;
        return results.into_iter().next().ok_or_else(|| format!("{} holds no result", cache.display()));
    }
    let p = omp_core::demo_registry::build_demo("mag_helmholtz_3d")?;
    let r = omp_core::run::run_case(&p, 0, &std::sync::atomic::AtomicBool::new(false), &mut |_| {});
    if let Some(e) = &r.error {
        return Err(format!("mag_helmholtz_3d failed: {e}"));
    }
    if let Some(dir) = cache.parent().filter(|d| !d.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(dir);
    }
    omp_core::run::save_file(cache, &p, Some(std::slice::from_ref(&r)))?;
    Ok(r)
}

/// Extracts one magnetics case of `sc` with camera `variant`; cases with visuals draw [`stand_in`].
pub fn mag_case_scene(
    sc: &MagScenario,
    case: &MagCase,
    variant: u8,
    w: usize,
    h: usize,
    lod: bool,
) -> Option<BaselineScene> {
    let viz = if case.phase.is_some() { &sc.harmonic } else { sc.result.mag_3d.as_ref()? };
    let (stand_visuals, stand_snap) = stand_in(sc.kind);
    let empty = Snapshot::default();
    let (visuals, snap): (&[Visual], &Snapshot) =
        if case.with_visuals { (&stand_visuals, &stand_snap) } else { (&[], &empty) };
    let mag = MagView { viz, frame: case.frame, phase: case.phase, opts: case.opts, field: case.field };
    Some(baseline_scene_mag(visuals, snap, variant, w, h, lod, Some(&mag)))
}
