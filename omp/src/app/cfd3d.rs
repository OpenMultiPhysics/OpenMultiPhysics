//! CFD domains in the 3D animation: the outline of every fluid box, its immersed bodies, rotors (resolved
//! blades, or the hub, disk and blade lines of an actuator disk) and probes at their poses of the shown
//! frame, and the flow in the whole volume:
//!
//! * slices: any number of planes across the box (x, y or z at any position, or the high-resolution output
//!   plane), each with its own quantity, smooth-shaded at a chosen resolution (trilinear / bilinear
//!   interpolation of the stored blocks / pixels), with a read-out under the pointer;
//! * the volume: an isosurface of a quantity (optionally colored by another one) or a translucent point
//!   cloud of it;
//! * streamlines and velocity arrows throughout the volume and tracer particles carried by the flow from
//!   frame to frame (seeded in the volume or released at the upstream face), colored by a quantity.
//!
//! The volume features use the volume output of the domains (`vol_cells`, 3D) or the plane of a 2D domain
//! (which is the whole lattice). The bodies, rotors and probes become extra rigid-body visuals of the scene
//! (shaded, labeled and pickable like the Chrono bodies): their poses are appended to the snapshot.

use super::cfd_view::{self, Lines, Overlay};
use super::icons::{ui as ui_icons, views as view_icons};
use super::render_panel::{self, MediaInput, VolumeUi};
use super::theme;
use super::view3d::{BodyPaint, LiquidSurfaceSet, NodeValues};
use super::viewkit::{FieldVis, Severity, UnitSel, fmt2};
use eframe::egui::{self, Color32, RichText};
use omp::assemble::{Anchor, Visual};
use omp::cfd::scene::{box_edges, box_rgba, disk_lines, disk_rgba, disk_rim, disk_rim_rgba, hub_surf, obj_rgb};
use omp::cfd::viz::{DomainViz, ExtraMeta, FieldFrame, LiquidAppearance, ObjKind, QField, VolFrame};
use omp::render::export::VolumeChoice;
use omp::render::volume::{self, CfdQuantity, TfShape};
use omp::run::{CaseResult, Snapshot};
use rayon::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};
use omp_core::math::{v3_add as add, v3_cross as cross};

// ---- quantities ---------------------------------------------------------------------------------------------------

/// A flow quantity of the 3D view (world components).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VField {
    Speed,
    Ux,
    Uy,
    Uz,
    Pressure,
    Vorticity,
    QCriterion,
    Temperature,
    /// extra scalar field `i` of the shown result (chemistry: species mass / mole fractions, mixture molar mass), by its
    /// place in the per-instance catalogue of the extra fields of all its domains
    Extra(u16),
}

fn collect_extras(ds: &[DomainViz]) -> Vec<ExtraMeta> {
    let mut v: Vec<ExtraMeta> = vec![];
    for m in ds.iter().flat_map(|d| d.extras.iter()) {
        if !v.iter().any(|x| x.name == m.name) {
            v.push(m.clone());
        }
    }
    v
}

/// Index of the extra field `f` in a domain's own list (None: not an extra field, or not in this domain).
fn extra_index(f: VField, d: &DomainViz, extras: &[ExtraMeta]) -> Option<usize> {
    let VField::Extra(i) = f else { return None };
    let m = extras.get(i as usize)?;
    d.extras.iter().position(|x| x.name == m.name)
}

impl VField {
    pub const ALL: [VField; 8] = [
        VField::Speed,
        VField::Ux,
        VField::Uy,
        VField::Uz,
        VField::Pressure,
        VField::Vorticity,
        VField::QCriterion,
        VField::Temperature,
    ];
    /// The flow quantities and the extra fields of the shown result.
    fn fields(extras: &[ExtraMeta]) -> Vec<VField> {
        VField::ALL
            .iter()
            .copied()
            .chain((0..extras.len().min(u16::MAX as usize)).map(|i| VField::Extra(i as u16)))
            .collect()
    }
    pub fn name(self, extras: &[ExtraMeta]) -> String {
        match self {
            VField::Speed => "speed |u|".into(),
            VField::Ux => "velocity u_x".into(),
            VField::Uy => "velocity u_y".into(),
            VField::Uz => "velocity u_z".into(),
            VField::Pressure => "gauge pressure".into(),
            VField::Vorticity => "vorticity |ω|".into(),
            VField::QCriterion => "Q-criterion".into(),
            VField::Temperature => "temperature".into(),
            VField::Extra(i) => {
                extras.get(i as usize).map(|m| m.name.clone()).unwrap_or_else(|| "(not in this result)".into())
            }
        }
    }
    pub fn unit(self, extras: &[ExtraMeta]) -> String {
        match self {
            VField::Speed | VField::Ux | VField::Uy | VField::Uz => "m/s".into(),
            VField::Pressure => "Pa".into(),
            VField::Vorticity => "1/s".into(),
            VField::QCriterion => "1/s²".into(),
            VField::Temperature => "K".into(),
            VField::Extra(i) => extras.get(i as usize).map(|m| m.unit.clone()).unwrap_or_default(),
        }
    }
    pub fn signed(self, extras: &[ExtraMeta]) -> bool {
        match self {
            VField::Extra(i) => extras.get(i as usize).is_some_and(|m| m.signed),
            _ => matches!(self, VField::Ux | VField::Uy | VField::Uz | VField::Pressure | VField::QCriterion),
        }
    }
    pub fn available(self, d: &DomainViz, extras: &[ExtraMeta]) -> bool {
        match self {
            VField::Uz => d.dim3,
            VField::Temperature => d.thermal,
            VField::Extra(_) => extra_index(self, d, extras).is_some(),
            _ => true,
        }
    }
    fn label_ui(self, ctx: &egui::Context, extras: &[ExtraMeta]) -> String {
        let u = self.unit(extras);
        if u.is_empty() || u == "-" {
            self.name(extras)
        } else {
            let us = UnitSel::get(ctx, &u);
            format!("{} [{}]", self.name(extras), us.shown)
        }
    }
}

// ---- settings -----------------------------------------------------------------------------------------------------

/// Where a slice lies: the stored output plane (full resolution) or across the volume at a fraction of the box.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SliceAxis {
    Plane,
    X,
    Y,
    Z,
}

impl SliceAxis {
    fn name(self) -> &'static str {
        match self {
            SliceAxis::Plane => "output plane",
            SliceAxis::X => "x",
            SliceAxis::Y => "y",
            SliceAxis::Z => "z",
        }
    }
    fn axis(self) -> Option<usize> {
        match self {
            SliceAxis::Plane => None,
            SliceAxis::X => Some(0),
            SliceAxis::Y => Some(1),
            SliceAxis::Z => Some(2),
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct SliceCfg {
    pub on: bool,
    pub axis: SliceAxis,
    /// position along the axis as a fraction of the box (0 … 1)
    pub pos: f64,
    pub field: VField,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VolMode {
    None,
    Iso,
    Cloud,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Seed {
    /// spread over the fluid of the whole box
    Volume,
    /// released at the face the flow comes from (the whole volume when the flow has no clear direction)
    Upstream,
}

/// Display mode for meshless SPH liquid domains.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SphVizMode {
    /// smooth reconstructed liquid surface plus isolated airborne spray/splash droplets
    #[default]
    SurfaceAndSplash,
    /// smooth reconstructed liquid surface only
    SurfaceOnly,
    /// glossy liquid spheres for all SPH particles
    GlossyParticles,
    /// both smooth liquid surface and all SPH particles
    SurfaceAndParticles,
}

impl SphVizMode {
    pub const ALL: [SphVizMode; 4] = [
        SphVizMode::SurfaceAndSplash,
        SphVizMode::SurfaceOnly,
        SphVizMode::GlossyParticles,
        SphVizMode::SurfaceAndParticles,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SphVizMode::SurfaceAndSplash => "surface + splash droplets",
            SphVizMode::SurfaceOnly => "smooth surface only",
            SphVizMode::GlossyParticles => "glossy particles",
            SphVizMode::SurfaceAndParticles => "surface + all particles",
        }
    }
}

/// Quantity that colors the Lagrangian particles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LagScalar {
    Speed,
    Pressure,
    Temperature,
}

impl LagScalar {
    fn label(self) -> &'static str {
        match self {
            LagScalar::Speed => "Speed",
            LagScalar::Pressure => "Pressure",
            LagScalar::Temperature => "Temperature",
        }
    }
    fn unit(self) -> &'static str {
        match self {
            LagScalar::Speed => "m/s",
            LagScalar::Pressure => "Pa",
            LagScalar::Temperature => "K",
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Cfg {
    /// domain outlines, bodies, rotors and probes
    pub show: bool,
    /// Cartesian sub-domain partition bounding boxes
    pub subdomains: bool,
    /// automatic smooth translucent liquid surface for free-surface VOF & SPH domains
    pub liquid_show: bool,
    /// optical appearance override (None: auto from the domain's `liquid_style`)
    pub liquid_preset: Option<LiquidAppearance>,
    /// optional field colormap blended with Fresnel/specular sheen (None: pure optical liquid)
    pub liquid_color_by: Option<VField>,
    /// user opacity multiplier on the liquid surface (0.2..=1.5)
    pub liquid_opacity: f32,
    /// Taubin smoothing iterations for free-surface liquid meshes (0..=10)
    pub liquid_smooth: usize,
    /// whitewater crest / splash foam intensity (0..=1)
    pub liquid_foam: f32,
    /// display mode for SPH liquid domains
    pub sph_mode: SphVizMode,
    /// SPH liquid surface reconstruction grid resolution (`0` = Auto: domain `VolFrame` fill fraction if present,
    /// else `72`; explicit values `48` / `72` / `112` / `160` reconstruct directly from stored SPH particles)
    pub sph_surface_res: u32,
    /// splash score cutoff (`0.05..=0.85`) for detached glossy spray droplets in `SphVizMode::SurfaceAndSplash`
    pub sph_splash_thresh: f32,
    /// Lagrangian particles from `FieldFrame::particles`
    pub lag_particles: bool,
    pub lag_part_size: f32,
    pub lag_part_by_speed: bool,
    /// quantity the particles are colored by while `lag_part_by_speed` is on
    pub lag_part_scalar: LagScalar,
    /// draw the particles as spheres of their physical diameter (else dots of `lag_part_size` pixels)
    pub lag_true_size: bool,
    /// factor on the physical diameter (particles far smaller than a cell are hard to see)
    pub lag_size_scale: f32,
    /// slices show the time average of the stored frames (second half of the run) instead of the frame at the shown time
    pub mean: bool,
    pub slices: Vec<SliceCfg>,
    /// nodes along the longer side of a slice
    pub res: usize,
    /// color scales over the whole run (else per frame)
    pub fixed: bool,
    /// in-plane arrows or streamlines on the output plane
    pub overlay: Overlay,
    /// immersed bodies, rotors and coupled flexible FE parts colored by this quantity of the fluid on their surface
    /// (None: their own colors)
    pub surf_field: Option<VField>,
    pub vol_mode: VolMode,
    pub vol_field: VField,
    /// number of evenly spaced isosurface contour levels
    pub iso_levels: usize,
    /// base opacity for nested isosurfaces (higher levels appear more opaque)
    pub iso_opacity: f32,
    /// color of the isosurface by another quantity (None: the color of its level's field value)
    pub iso_color: Option<VField>,
    /// point cloud: shown from this fraction of the range (magnitude for signed quantities), dot size, opacity
    pub cloud_min: f32,
    pub cloud_size: f32,
    pub cloud_alpha: f32,
    pub streams: bool,
    pub stream_n: usize,
    pub stream_seed: Seed,
    pub arrows: bool,
    /// arrows along the longest side of the box
    pub arrows_n: usize,
    pub arrows_scale: f32,
    pub particles: bool,
    pub part_n: usize,
    pub part_size: f32,
    pub part_seed: Seed,
    /// stored frames drawn as a fading trail behind each tracer particle (0: no trails)
    pub part_trail: usize,
    /// color of streamlines, arrows and particles (None: plain)
    pub flow_color: Option<VField>,
    /// the primary field visuals (volume isosurface / point cloud, pressure on the flexible parts) can be hidden to
    /// see the slices, flow lines and particles; opacity of the slices
    pub vis: FieldVis,
    /// quantity of the volume drawn by the Enhanced and Path traced presets
    pub live_field: VField,
    /// transfer function of that volume
    pub volume: VolumeUi,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg {
            show: true,
            subdomains: false,
            liquid_show: true,
            liquid_preset: None,
            liquid_color_by: None,
            liquid_opacity: 1.0,
            liquid_smooth: 4,
            liquid_foam: 0.7,
            sph_mode: SphVizMode::SurfaceAndSplash,
            sph_surface_res: 0,
            sph_splash_thresh: 0.35,
            lag_particles: true,
            lag_part_size: 5.0,
            lag_part_by_speed: true,
            lag_part_scalar: LagScalar::Speed,
            mean: false,
            lag_true_size: true,
            lag_size_scale: 1.0,
            slices: vec![SliceCfg { on: true, axis: SliceAxis::Plane, pos: 0.5, field: VField::Speed }],
            res: 200,
            fixed: true,
            overlay: Overlay::None,
            surf_field: Some(VField::Pressure),
            vol_mode: VolMode::None,
            vol_field: VField::Vorticity,
            iso_levels: 5,
            iso_opacity: 0.45,
            iso_color: None,
            cloud_min: 0.35,
            cloud_size: 4.0,
            cloud_alpha: 0.35,
            streams: false,
            stream_n: 150,
            stream_seed: Seed::Upstream,
            arrows: false,
            arrows_n: 12,
            arrows_scale: 1.0,
            particles: false,
            part_n: 2000,
            part_size: 3.0,
            part_trail: 0,
            part_seed: Seed::Upstream,
            flow_color: Some(VField::Speed),
            vis: FieldVis::default(),
            live_field: VField::Vorticity,
            volume: VolumeUi::default(),
        }
    }
}

// ---- sampled field data -------------------------------------------------------------------------------------------

/// The flow of one domain frame on a regular grid of block centers (the volume output, or the plane of a 2D
/// domain with one layer), decoded for sampling.
struct Grid {
    n: [usize; 3],
    /// world position of the box's lower corner, block size
    lo: [f64; 3],
    h: [f64; 3],
    u: [Vec<f32>; 3],
    p: Vec<f32>,
    t: Vec<f32>,
    /// solid fraction 0 … 1
    solid: Vec<f32>,
    speed: OnceLock<Vec<f32>>,
    vort: OnceLock<Vec<f32>>,
    qcrit: OnceLock<Vec<f32>>,
    zeros: OnceLock<Vec<f32>>,
    /// values with the solid blocks filled from the fluid next to them, by quantity
    filled: Mutex<HashMap<VField, Arc<Vec<f32>>>>,
    /// extra scalar fields of the domain (its own order of `DomainViz::extras`), by name
    extra: Vec<(String, Vec<f32>)>,
}

/// Position in a grid: base node and fractions along the axes.
#[derive(Clone, Copy)]
struct Loc {
    i: [usize; 3],
    f: [f32; 3],
}

impl Grid {
    fn new(
        n: [usize; 3],
        lo: [f64; 3],
        size: [f64; 3],
        u: [Vec<f32>; 3],
        p: Vec<f32>,
        t: Vec<f32>,
        solid: Vec<f32>,
    ) -> Grid {
        let h = [0, 1, 2].map(|k| size[k] / n[k].max(1) as f64);
        Grid {
            n,
            lo,
            h,
            u,
            p,
            t,
            solid,
            speed: OnceLock::new(),
            vort: OnceLock::new(),
            qcrit: OnceLock::new(),
            zeros: OnceLock::new(),
            filled: Default::default(),
            extra: vec![],
        }
    }

    fn from_vol(v: &VolFrame, lo: [f64; 3], size: [f64; 3], extras: &[ExtraMeta]) -> Grid {
        // the quantities decoded side by side
        let ((ux, uy), (uz, (p, t))) = rayon::join(
            || rayon::join(|| v.ux.decode(), || v.uy.decode()),
            || rayon::join(|| v.uz.decode(), || rayon::join(|| v.p.decode(), || v.temp.decode())),
        );
        let mut g = Grid::new(v.n, lo, size, [ux, uy, uz], p, t, v.solid.iter().map(|s| *s as f32 / 255.0).collect());
        g.extra = extras.iter().zip(&v.extra).map(|(m, q)| (m.name.clone(), q.decode())).collect();
        g
    }

    /// The flow only (velocities and solids; no pressure or temperature): what tracing needs.
    fn flow(d: &DomainViz, fi: usize) -> Option<Grid> {
        let fr = d.frames.get(fi)?;
        if !d.dim3 {
            return Some(Grid::from_plane(fr, d));
        }
        let v = fr.vol.as_ref()?;
        let ((ux, uy), uz) = rayon::join(|| rayon::join(|| v.ux.decode(), || v.uy.decode()), || v.uz.decode());
        Some(Grid::new(
            v.n,
            fr.lo(d.axes),
            d.size,
            [ux, uy, uz],
            vec![],
            vec![],
            v.solid.iter().map(|s| *s as f32 / 255.0).collect(),
        ))
    }

    /// A 2D domain: its plane (x, y) is the whole lattice.
    fn from_plane(fr: &FieldFrame, d: &DomainViz) -> Grid {
        let np = fr.w * fr.h;
        let lo = fr.lo(d.axes);
        let size = [d.extent[0], d.extent[1], d.size[2].max(1e-9)];
        let temp = if fr.temp.len() == np { fr.temp.clone() } else { vec![] };
        let mut g = Grid::new(
            [fr.w, fr.h, 1],
            lo,
            size,
            [fr.ua.clone(), fr.ub.clone(), vec![0.0; np]],
            fr.p.clone(),
            temp,
            fr.solid.iter().map(|s| *s as f32 / 255.0).collect(),
        );
        g.extra = d.extras.iter().zip(&fr.extra).map(|(m, e)| (m.name.clone(), e.v.clone())).collect();
        g
    }

    /// Time average of the frames of the second half of the run (at most 24 of them, evenly spread). None when
    /// a frame has no volume output.
    fn mean_of(d: &DomainViz) -> Option<Grid> {
        let last = d.frames.len().checked_sub(1)?;
        let t_half = 0.5 * (d.frames[0].t + d.frames[last].t);
        let idx: Vec<usize> = (0..=last).filter(|&i| d.frames[i].t >= t_half).collect();
        let step = idx.len().div_ceil(24).max(1);
        let idx: Vec<usize> = idx.into_iter().step_by(step).collect();
        let add = |a: &mut Vec<f32>, b: &[f32]| {
            if a.len() == b.len() {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += *y;
                }
            }
        };
        let (mut sum, count) = idx
            .par_iter()
            .filter_map(|&i| {
                let fr = &d.frames[i];
                let g = if d.dim3 {
                    Grid::from_vol(fr.vol.as_ref()?, fr.lo(d.axes), d.size, &d.extras)
                } else {
                    Grid::from_plane(fr, d)
                };
                Some((g, 1usize))
            })
            .reduce_with(|(mut a, na), (b, nb)| {
                if a.n != b.n {
                    return (a, na);
                }
                for k in 0..3 {
                    add(&mut a.u[k], &b.u[k]);
                }
                add(&mut a.p, &b.p);
                add(&mut a.t, &b.t);
                add(&mut a.solid, &b.solid);
                for (x, y) in a.extra.iter_mut().zip(&b.extra) {
                    add(&mut x.1, &y.1);
                }
                (a, na + nb)
            })?;
        let k = 1.0 / count.max(1) as f32;
        let scale = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x *= k);
        for c in 0..3 {
            scale(&mut sum.u[c]);
        }
        scale(&mut sum.p);
        scale(&mut sum.t);
        scale(&mut sum.solid);
        for e in &mut sum.extra {
            scale(&mut e.1);
        }
        Some(sum)
    }

    fn len(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    #[inline]
    fn id(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.n[1] + j) * self.n[0] + i
    }

    fn node(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.lo[0] + (i as f64 + 0.5) * self.h[0],
            self.lo[1] + (j as f64 + 0.5) * self.h[1],
            self.lo[2] + (k as f64 + 0.5) * self.h[2],
        ]
    }

    fn center(&self) -> [f64; 3] {
        [0, 1, 2].map(|k| self.lo[k] + 0.5 * self.n[k] as f64 * self.h[k])
    }

    fn hi(&self) -> [f64; 3] {
        [0, 1, 2].map(|k| self.lo[k] + self.n[k] as f64 * self.h[k])
    }

    /// Location of a point (None outside the box; a one-layer axis is not checked).
    fn locate(&self, p: [f64; 3]) -> Option<Loc> {
        locate(self.n, self.lo, self.h, p)
    }

    /// Trilinear interpolation of node values.
    #[inline]
    fn at(&self, v: &[f32], l: Loc) -> f32 {
        interp(self.n, v, l)
    }

    fn vel(&self, l: Loc) -> [f32; 3] {
        [self.at(&self.u[0], l), self.at(&self.u[1], l), self.at(&self.u[2], l)]
    }

    fn values(&self, f: VField, extras: &[ExtraMeta]) -> &[f32] {
        match f {
            VField::Ux => &self.u[0],
            VField::Uy => &self.u[1],
            VField::Uz => &self.u[2],
            VField::Pressure => &self.p,
            VField::Temperature if self.t.len() == self.len() => &self.t,
            VField::Temperature => self.zeros.get_or_init(|| vec![0.0; self.len()]),
            VField::Speed => self.speed.get_or_init(|| {
                (0..self.len())
                    .map(|i| (self.u[0][i].powi(2) + self.u[1][i].powi(2) + self.u[2][i].powi(2)).sqrt())
                    .collect()
            }),
            VField::Vorticity => self.vort.get_or_init(|| self.vorticity()),
            VField::QCriterion => self.qcrit.get_or_init(|| self.q_criterion()),
            VField::Extra(i) => {
                let name = extras.get(i as usize).map(|m| m.name.as_str()).unwrap_or("");
                match self.extra.iter().find(|(n, v)| n == name && v.len() == self.len()) {
                    Some((_, v)) => v,
                    None => self.zeros.get_or_init(|| vec![0.0; self.len()]),
                }
            }
        }
    }

    /// Values with the solid blocks filled from the fluid next to them (interpolation at walls keeps the fluid's colors).
    fn fluid(&self, f: VField, extras: &[ExtraMeta]) -> Arc<Vec<f32>> {
        if let Some(v) = self.filled.lock().unwrap().get(&f) {
            return v.clone();
        }
        let v = Arc::new(fill_solids_3d(self, self.values(f, extras)));
        self.filled.lock().unwrap().insert(f, v.clone());
        v
    }

    /// Largest speed in the fluid, without keeping the speed field.
    fn umax_flow(&self) -> f32 {
        (0..self.len())
            .filter(|i| self.solid[*i] < 0.5)
            .map(|i| (self.u[0][i].powi(2) + self.u[1][i].powi(2) + self.u[2][i].powi(2)).sqrt())
            .fold(1e-12, f32::max)
    }

    /// |ω| by central differences (one-sided at the border; a one-layer axis has no derivative).
    fn vorticity(&self) -> Vec<f32> {
        let n = self.n;
        let mut o = vec![0.0f32; self.len()];
        let d = |c: usize, k: usize, i: usize, j: usize, m: usize| -> f32 {
            if n[k] < 2 {
                return 0.0;
            }
            let mut a = [i, j, m];
            let mut b = [i, j, m];
            let x = a[k];
            a[k] = x.saturating_sub(1);
            b[k] = (x + 1).min(n[k] - 1);
            let dist = (b[k] - a[k]) as f64 * self.h[k];
            ((self.u[c][self.id(b[0], b[1], b[2])] - self.u[c][self.id(a[0], a[1], a[2])]) as f64 / dist) as f32
        };
        for m in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let wx = d(2, 1, i, j, m) - d(1, 2, i, j, m);
                    let wy = d(0, 2, i, j, m) - d(2, 0, i, j, m);
                    let wz = d(1, 0, i, j, m) - d(0, 1, i, j, m);
                    o[self.id(i, j, m)] = (wx * wx + wy * wy + wz * wz).sqrt();
                }
            }
        }
        o
    }

    /// Q-criterion ½(‖Ω‖² − ‖S‖²) by central differences.
    fn q_criterion(&self) -> Vec<f32> {
        let n = self.n;
        let mut o = vec![0.0f32; self.len()];
        let d = |c: usize, k: usize, i: usize, j: usize, m: usize| -> f64 {
            if n[k] < 2 {
                return 0.0;
            }
            let mut a = [i, j, m];
            let mut b = [i, j, m];
            let x = a[k];
            a[k] = x.saturating_sub(1);
            b[k] = (x + 1).min(n[k] - 1);
            let dist = ((b[k] - a[k]) as f64 * self.h[k]).max(1e-12);
            (self.u[c][self.id(b[0], b[1], b[2])] - self.u[c][self.id(a[0], a[1], a[2])]) as f64 / dist
        };
        for m in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let id = self.id(i, j, m);
                    if self.solid[id] > 0.5 {
                        continue;
                    }
                    let jmat = [
                        [d(0, 0, i, j, m), d(0, 1, i, j, m), d(0, 2, i, j, m)],
                        [d(1, 0, i, j, m), d(1, 1, i, j, m), d(1, 2, i, j, m)],
                        [d(2, 0, i, j, m), d(2, 1, i, j, m), d(2, 2, i, j, m)],
                    ];
                    let (mut norm_s2, mut norm_w2) = (0.0, 0.0);
                    for a in 0..3 {
                        for b in 0..3 {
                            let s = 0.5 * (jmat[a][b] + jmat[b][a]);
                            let w = 0.5 * (jmat[a][b] - jmat[b][a]);
                            norm_s2 += s * s;
                            norm_w2 += w * w;
                        }
                    }
                    o[id] = (0.5 * (norm_w2 - norm_s2)) as f32;
                }
            }
        }
        o
    }

    /// Fluid blocks next to a solid one (the flow at the walls of the bodies).
    fn near_wall(&self) -> Vec<usize> {
        let n = self.n;
        let solid = |i: usize, j: usize, k: usize| self.solid[self.id(i, j, k)] >= 0.5;
        let mut out = vec![];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    if solid(i, j, k) {
                        continue;
                    }
                    let q = [i, j, k];
                    let touches = (0..3).any(|a| {
                        let mut lo = q;
                        let mut hi = q;
                        lo[a] = q[a].wrapping_sub(1);
                        hi[a] = q[a] + 1;
                        (q[a] > 0 && solid(lo[0], lo[1], lo[2])) || (hi[a] < n[a] && solid(hi[0], hi[1], hi[2]))
                    });
                    if touches {
                        out.push(self.id(i, j, k));
                    }
                }
            }
        }
        out
    }

    /// Mean velocity of the fluid.
    fn mean_u(&self) -> [f64; 3] {
        let mut s = [0.0; 3];
        let mut c = 0usize;
        for i in 0..self.len() {
            if self.solid[i] < 0.5 {
                for k in 0..3 {
                    s[k] += self.u[k][i] as f64;
                }
                c += 1;
            }
        }
        s.map(|x| x / c.max(1) as f64)
    }

    fn umax(&self) -> f32 {
        self.values(VField::Speed, &[])
            .iter()
            .zip(&self.solid)
            .filter(|(_, s)| **s < 0.5)
            .map(|(v, _)| *v)
            .fold(1e-12, f32::max)
    }
}

/// Location of a point in a grid of `n` blocks of size `h` from `lo` (None outside; a one-layer axis is not checked).
fn locate(n: [usize; 3], lo: [f64; 3], h: [f64; 3], p: [f64; 3]) -> Option<Loc> {
    let mut l = Loc { i: [0; 3], f: [0.0; 3] };
    for k in 0..3 {
        let c = (p[k] - lo[k]) / h[k];
        if n[k] > 1 && (c < 0.0 || c > n[k] as f64) {
            return None;
        }
        let c = (c - 0.5).clamp(0.0, (n[k] - 1) as f64);
        let i = (c.floor() as usize).min(n[k].saturating_sub(2));
        l.i[k] = i;
        l.f[k] = if n[k] > 1 { (c - i as f64) as f32 } else { 0.0 };
    }
    Some(l)
}

/// Trilinear interpolation of the node values `v` of a grid of `n` blocks.
#[inline]
fn interp(n: [usize; 3], v: &[f32], l: Loc) -> f32 {
    let di = if n[0] > 1 { 1 } else { 0 };
    let dj = if n[1] > 1 { n[0] } else { 0 };
    let dk = if n[2] > 1 { n[0] * n[1] } else { 0 };
    let b = (l.i[2] * n[1] + l.i[1]) * n[0] + l.i[0];
    let [fx, fy, fz] = l.f;
    let lx = |o: usize| v[o] * (1.0 - fx) + v[o + di] * fx;
    let ly = |o: usize| lx(o) * (1.0 - fy) + lx(o + dj) * fy;
    ly(b) * (1.0 - fz) + ly(b + dk) * fz
}

/// A quantity of one domain frame at the walls of the bodies in it: the values with the solid blocks filled from the
/// fluid next to them, sampled on the fluid side of a surface point (shared with the render workers).
struct WallField {
    n: [usize; 3],
    lo: [f64; 3],
    h: [f64; 3],
    v: Arc<Vec<f32>>,
    solid: Arc<Vec<f32>>,
}

impl WallField {
    fn new(g: &Grid, f: VField, extras: &[ExtraMeta]) -> WallField {
        WallField { n: g.n, lo: g.lo, h: g.h, v: g.fluid(f, extras), solid: Arc::new(g.solid.clone()) }
    }

    /// The value at a surface point with normal `nrm` (either side): half a block off the surface on the side with
    /// less solid. None outside the box.
    fn at(&self, p: [f64; 3], nrm: [f64; 3]) -> Option<f32> {
        let off = 0.5 * (0..3).filter(|k| self.n[*k] > 1).map(|k| self.h[k]).fold(f64::INFINITY, f64::min);
        let off = if off.is_finite() { off } else { 0.0 };
        let at = |s: f64| locate(self.n, self.lo, self.h, [0, 1, 2].map(|k| p[k] + s * off * nrm[k]));
        let l = match (at(1.0), at(-1.0)) {
            (Some(a), Some(b)) => {
                if interp(self.n, &self.solid, a) <= interp(self.n, &self.solid, b) {
                    a
                } else {
                    b
                }
            }
            (a, b) => a.or(b).or_else(|| at(0.0))?,
        };
        Some(interp(self.n, &self.v, l))
    }

    /// Solid fraction at a point (None outside the box).
    fn solid_at(&self, p: [f64; 3]) -> Option<f32> {
        locate(self.n, self.lo, self.h, p).map(|l| interp(self.n, &self.solid, l))
    }
}

/// Values of a quantity on the output plane of a frame (world components).
fn plane_values(f: VField, fr: &FieldFrame, d: &DomainViz, extras: &[ExtraMeta]) -> Vec<f32> {
    let comp = |c: usize| {
        if d.axes[0] == c {
            fr.ua.clone()
        } else if d.axes[1] == c {
            fr.ub.clone()
        } else {
            fr.normal()
        }
    };
    match f {
        VField::Speed => fr.speed(),
        VField::Ux => comp(0),
        VField::Uy => comp(1),
        VField::Uz => comp(2),
        VField::Pressure => fr.p.clone(),
        // the plane has the in-plane derivatives only: its normal component
        VField::Vorticity => fr.vorticity(d.extent).into_iter().map(f32::abs).collect(),
        VField::QCriterion => cfd_view::q_criterion_2d(fr, d.extent),
        VField::Temperature => {
            if fr.temp.is_empty() {
                vec![0.0; fr.w * fr.h]
            } else {
                fr.temp.clone()
            }
        }
        VField::Extra(_) => match extra_index(f, d, extras).and_then(|k| fr.extra.get(k)) {
            Some(e) if e.v.len() == fr.w * fr.h => e.v.clone(),
            _ => vec![0.0; fr.w * fr.h],
        },
    }
}

/// Bilinear sample of plane pixels at pixel coordinates (centers at integers).
fn bilinear(v: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (i, j) = ((x as usize).min(w.saturating_sub(2)), (y as usize).min(h.saturating_sub(2)));
    let (fx, fy) = (x - i as f32, y - j as f32);
    let (i1, j1) = ((i + 1).min(w - 1), (j + 1).min(h - 1));
    let a = v[j * w + i] * (1.0 - fx) + v[j * w + i1] * fx;
    let b = v[j1 * w + i] * (1.0 - fx) + v[j1 * w + i1] * fx;
    a * (1.0 - fy) + b * fy
}

/// Deterministic pseudo-random numbers (xorshift).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The face the flow comes from: (axis, at the lower side), None without a clear direction.
fn upstream_face(g: &Grid) -> Option<(usize, bool)> {
    let m = g.mean_u();
    let dims: Vec<usize> = (0..3).filter(|k| g.n[*k] > 1).collect();
    let k = *dims.iter().max_by(|a, b| m[**a].abs().partial_cmp(&m[**b].abs()).unwrap_or(std::cmp::Ordering::Equal))?;
    let um = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    if um < 0.05 * g.umax() as f64 || m[k].abs() < 0.5 * um {
        return None;
    }
    Some((k, m[k] > 0.0))
}

/// A seed point: in the fluid of the box, or on the upstream face (a fraction `depth` of a block inside).
fn seed_point(g: &Grid, seed: Seed, face: Option<(usize, bool)>, rng: &mut Rng) -> [f64; 3] {
    let hi = g.hi();
    for _ in 0..30 {
        let mut p = [0, 1, 2].map(|k| if g.n[k] > 1 { g.lo[k] + rng.f() * (hi[k] - g.lo[k]) } else { g.center()[k] });
        if let (Seed::Upstream, Some((k, low))) = (seed, face) {
            let inset = (0.5 + rng.f()) * g.h[k];
            p[k] = if low { g.lo[k] + inset } else { hi[k] - inset };
        }
        if let Some(l) = g.locate(p)
            && g.at(&g.solid, l) < 0.5
        {
            return p;
        }
    }
    g.center()
}

/// A streamline through `seed` (both ways, RK2, steps of half a block; stops in solids, at stagnation and at
/// the border): points with the speed at each.
fn streamline(g: &Grid, seed: [f64; 3], umax: f32) -> (Vec<[f64; 3]>, Vec<f32>) {
    let step = 0.5 * g.h.iter().zip(&g.n).filter(|(_, n)| **n > 1).map(|(h, _)| *h).fold(f64::INFINITY, f64::min);
    let max_n = 2 * (g.n[0] + g.n[1] + g.n[2]);
    let dir_at = |p: [f64; 3]| -> Option<([f64; 3], f32)> {
        let l = g.locate(p)?;
        if g.at(&g.solid, l) > 0.5 {
            return None;
        }
        let u = g.vel(l);
        let s = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        if s < 1e-3 * umax {
            return None;
        }
        Some(([u[0] as f64 / s as f64, u[1] as f64 / s as f64, u[2] as f64 / s as f64], s))
    };
    let mut halves: [Vec<([f64; 3], f32)>; 2] = [vec![], vec![]];
    for (hk, sgn) in [1.0f64, -1.0].iter().enumerate() {
        let mut p = seed;
        for _ in 0..max_n {
            let Some((d0, _)) = dir_at(p) else { break };
            let mid = [0, 1, 2].map(|k| p[k] + 0.5 * sgn * step * d0[k]);
            let Some((d1, s1)) = dir_at(mid) else { break };
            p = [0, 1, 2].map(|k| p[k] + sgn * step * d1[k]);
            halves[hk].push((p, s1));
        }
    }
    let s0 = dir_at(seed).map(|x| x.1).unwrap_or(0.0);
    let mut pts: Vec<([f64; 3], f32)> = halves[1].iter().rev().copied().collect();
    pts.push((seed, s0));
    pts.extend(halves[0].iter().copied());
    pts.into_iter().unzip()
}

// ---- isosurface (marching tetrahedra) -----------------------------------------------------------------------------

type Mesh = (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<[f64; 3]>);

/// Normalized contour level fractions in `(0, 1)` for multi-level isosurfaces.
fn iso_level_fractions(n: usize, signed: bool) -> Vec<f32> {
    let n = n.clamp(2, 10);
    if !signed {
        return (0..n).map(|k| 0.15 + 0.70 * (k as f32 / (n - 1) as f32)).collect();
    }
    let pairs = (n / 2).max(1);
    let mut fracs = Vec::with_capacity(pairs * 2);
    for j in 0..pairs {
        let offset = if pairs == 1 {
            0.25
        } else {
            0.14 + 0.24 * (j as f32 / (pairs - 1) as f32)
        };
        fracs.push(0.5 - offset);
        fracs.push(0.5 + offset);
    }
    fracs.sort_by(|a, b| a.total_cmp(b));
    fracs
}

/// Values with the blocks within two blocks of a solid or of a box face replaced by `fill` (below the level of an isosurface).
fn away_from_walls(g: &Grid, v: &[f32], fill: f32) -> Vec<f32> {
    let n = g.n;
    const M: usize = 2;
    let at = |id: usize| -> [usize; 3] { [id % n[0], (id / n[0]) % n[1], id / (n[0] * n[1])] };
    // box faces
    let near: Vec<bool> = (0..v.len())
        .into_par_iter()
        .map(|id| {
            let c = at(id);
            (0..3).any(|a| n[a] > 2 * M && (c[a] < M || c[a] + M >= n[a]))
        })
        .collect();
    // dilation of the solid by M blocks (one axis at a time, M times: a cube neighbourhood)
    let mut mark: Vec<bool> = g.solid.iter().map(|s| *s > 0.0).collect();
    for _ in 0..M {
        let prev = std::mem::take(&mut mark);
        mark = (0..prev.len())
            .into_par_iter()
            .map(|id| {
                if prev[id] {
                    return true;
                }
                let [i, j, k] = at(id);
                for dk in -1i64..=1 {
                    for dj in -1i64..=1 {
                        for di in -1i64..=1 {
                            let (a, b, c) = (i as i64 + di, j as i64 + dj, k as i64 + dk);
                            if a >= 0
                                && b >= 0
                                && c >= 0
                                && (a as usize) < n[0]
                                && (b as usize) < n[1]
                                && (c as usize) < n[2]
                                && prev[g.id(a as usize, b as usize, c as usize)]
                            {
                                return true;
                            }
                        }
                    }
                }
                false
            })
            .collect();
    }
    v.iter().enumerate().map(|(i, x)| if near[i] || mark[i] { fill } else { *x }).collect()
}

/// Isosurface `v = level` of node values over the fluid blocks: vertices, triangles and normals (gradient).
/// The grid is cut into slabs along z that are meshed in parallel; vertices are shared within a slab, so the
/// surface has a few duplicate vertices (same position and normal) on the slab borders.
fn isosurface(g: &Grid, v: &[f32], level: f32) -> Mesh {
    const MAX_TRIS: usize = 400_000;
    let nk = g.n[2].saturating_sub(1);
    if g.n[0] < 2 || g.n[1] < 2 || nk == 0 {
        return (vec![], vec![], vec![]);
    }
    let slabs = (rayon::current_num_threads() * 2).clamp(1, nk);
    let per = nk.div_ceil(slabs);
    // a slab stops at its share of the cap (with margin; the merge truncates to the cap)
    let cap = (MAX_TRIS.div_ceil(slabs) * 2).min(MAX_TRIS);
    let parts: Vec<Mesh> = (0..slabs)
        .into_par_iter()
        .map(|s| isosurface_slab_cap(g, v, level, (s * per).min(nk)..((s + 1) * per).min(nk), cap))
        .collect();
    let (mut verts, mut tris, mut nrm): Mesh = (vec![], vec![], vec![]);
    for (pv, pt, pn) in parts {
        let off = verts.len() as u32;
        verts.extend(pv);
        nrm.extend(pn);
        tris.extend(pt.into_iter().map(|t| t.map(|i| i + off)));
        if tris.len() > MAX_TRIS {
            tris.truncate(MAX_TRIS);
            break;
        }
    }
    (verts, tris, nrm)
}

/// The cells of the z layers `ks` of [`isosurface`].
#[cfg(test)]
fn isosurface_slab(g: &Grid, v: &[f32], level: f32, ks: std::ops::Range<usize>) -> Mesh {
    isosurface_slab_cap(g, v, level, ks, 400_000)
}

/// [`isosurface_slab`] stopping once it holds more than `max_tris` triangles.
fn isosurface_slab_cap(g: &Grid, v: &[f32], level: f32, ks: std::ops::Range<usize>, max_tris: usize) -> Mesh {
    const TETS: [[usize; 4]; 6] = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
    let n = g.n;
    let (mut verts, mut tris, mut nrm): (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<[f64; 3]>) = (vec![], vec![], vec![]);
    if n[0] < 2 || n[1] < 2 || n[2] < 2 {
        return (verts, tris, nrm);
    }
    let grad = |i: usize, j: usize, k: usize| -> [f64; 3] {
        let c = [i, j, k];
        [0, 1, 2].map(|a| {
            let (mut lo, mut hi) = (c, c);
            lo[a] = c[a].saturating_sub(1);
            hi[a] = (c[a] + 1).min(n[a] - 1);
            (v[g.id(hi[0], hi[1], hi[2])] - v[g.id(lo[0], lo[1], lo[2])]) as f64
                / ((hi[a] - lo[a]).max(1) as f64 * g.h[a])
        })
    };
    let mut edges: HashMap<(usize, usize), u32> = HashMap::new();
    let mut vertex =
        |a: (usize, [usize; 3]), b: (usize, [usize; 3]), verts: &mut Vec<[f64; 3]>, nrm: &mut Vec<[f64; 3]>| -> u32 {
            // canonical orientation: the same edge gives the same bits from either side (slab borders)
            let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
            let key = (a.0, b.0);
            *edges.entry(key).or_insert_with(|| {
                let (va, vb) = (v[a.0], v[b.0]);
                let t = if (vb - va).abs() > 1e-30 { ((level - va) / (vb - va)).clamp(0.0, 1.0) as f64 } else { 0.5 };
                let (pa, pb) = (g.node(a.1[0], a.1[1], a.1[2]), g.node(b.1[0], b.1[1], b.1[2]));
                let (ga, gb) = (grad(a.1[0], a.1[1], a.1[2]), grad(b.1[0], b.1[1], b.1[2]));
                verts.push([0, 1, 2].map(|k| pa[k] + t * (pb[k] - pa[k])));
                nrm.push([0, 1, 2].map(|k| ga[k] + t * (gb[k] - ga[k])));
                verts.len() as u32 - 1
            })
        };
    for k in ks {
        for j in 0..n[1] - 1 {
            for i in 0..n[0] - 1 {
                let c: [(usize, [usize; 3]); 8] = std::array::from_fn(|b| {
                    let q = [i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)];
                    (g.id(q[0], q[1], q[2]), q)
                });
                if c.iter().any(|x| g.solid[x.0] > 0.5) {
                    continue;
                }
                let inside: [bool; 8] = c.map(|x| v[x.0] >= level);
                if inside.iter().all(|x| *x) || inside.iter().all(|x| !*x) {
                    continue;
                }
                for t in TETS {
                    let ins: Vec<usize> = t.iter().copied().filter(|q| inside[*q]).collect();
                    let out: Vec<usize> = t.iter().copied().filter(|q| !inside[*q]).collect();
                    match ins.len() {
                        1 | 3 => {
                            let (lone, rest) = if ins.len() == 1 { (ins[0], out) } else { (out[0], ins) };
                            let p =
                                rest.iter().map(|r| vertex(c[lone], c[*r], &mut verts, &mut nrm)).collect::<Vec<u32>>();
                            tris.push([p[0], p[1], p[2]]);
                        }
                        2 => {
                            let a = vertex(c[ins[0]], c[out[0]], &mut verts, &mut nrm);
                            let b = vertex(c[ins[0]], c[out[1]], &mut verts, &mut nrm);
                            let e = vertex(c[ins[1]], c[out[1]], &mut verts, &mut nrm);
                            let f = vertex(c[ins[1]], c[out[0]], &mut verts, &mut nrm);
                            tris.push([a, b, e]);
                            tris.push([a, e, f]);
                        }
                        _ => {}
                    }
                }
                if tris.len() > max_tris {
                    return (verts, tris, nrm);
                }
            }
        }
    }
    (verts, tris, nrm)
}

// ---- tracer particles -----------------------------------------------------------------------------------------------

/// A random stream of its own per particle (the particles are traced in parallel).
fn particle_rng(i: usize) -> Rng {
    let mut z = (i as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    Rng((z ^ (z >> 31)) | 1)
}

/// Tracer particles of a domain, traced frame by frame. Each UI frame advances them for a few
/// milliseconds (the particles in parallel), so switching them on or changing their count never
/// stalls the view; the frames traced so far are shown at once.
struct Tracers {
    /// (domain, count, seeding)
    key: (usize, usize, Seed),
    face: Option<(usize, bool)>,
    /// frame at which each particle is released
    release: Vec<usize>,
    pos: Vec<[f64; 3]>,
    rng: Vec<Rng>,
    /// positions at the traced frames (x, y, z per particle; NaN: not released yet)
    out: Vec<Vec<f32>>,
    /// flow of the last traced frame
    g0: Option<Grid>,
    /// nothing more to trace
    done: bool,
}

impl Tracers {
    fn new(key: (usize, usize, Seed), d: &DomainViz) -> Tracers {
        let (n, seed) = (key.1, key.2);
        let nf = d.frames.len();
        let mut tr =
            Tracers { key, face: None, release: vec![], pos: vec![], rng: vec![], out: vec![], g0: None, done: true };
        let Some(g0) = Grid::flow(d, 0) else { return tr };
        let face = Grid::flow(d, nf - 1).and_then(|g| upstream_face(&g));
        // released over the first half of the run (from the upstream face), all at once in the volume
        tr.release = (0..n)
            .map(|i| if seed == Seed::Upstream && face.is_some() { i * (nf / 2).max(1) / n.max(1) } else { 0 })
            .collect();
        tr.rng = (0..n).map(particle_rng).collect();
        tr.pos = tr.rng.par_iter_mut().map(|r| seed_point(&g0, seed, face, r)).collect();
        tr.face = face;
        tr.out.push(tr.pack(0));
        tr.g0 = Some(g0);
        tr.done = nf < 2;
        tr
    }

    fn pack(&self, fi: usize) -> Vec<f32> {
        self.pos
            .iter()
            .zip(&self.release)
            .flat_map(|(p, r)| if *r <= fi { [p[0] as f32, p[1] as f32, p[2] as f32] } else { [f32::NAN; 3] })
            .collect()
    }

    /// Traces further frames until `until` (at least one).
    fn advance(&mut self, d: &DomainViz, until: std::time::Instant) {
        let nf = d.frames.len();
        let seed = self.key.2;
        while !self.done {
            let fi = self.out.len();
            let (Some(g0), Some(g1)) = (self.g0.as_ref(), Grid::flow(d, fi)) else {
                self.done = true;
                break;
            };
            let dt = d.frames[fi].t - d.frames[fi - 1].t;
            let umax = g0.umax_flow().max(g1.umax_flow()) as f64;
            let hmin = g1.h.iter().zip(&g1.n).filter(|(_, n)| **n > 1).map(|(h, _)| *h).fold(f64::INFINITY, f64::min);
            let sub = ((umax * dt / (0.5 * hmin)).ceil() as usize).clamp(1, 12);
            let h = dt / sub as f64;
            // velocity at time fraction s of the interval
            let vel = |p: [f64; 3], s: f64| -> Option<[f64; 3]> {
                let (l0, l1) = (g0.locate(p)?, g1.locate(p)?);
                if g1.at(&g1.solid, l1) > 0.5 {
                    return None;
                }
                let (a, b) = (g0.vel(l0), g1.vel(l1));
                Some([0, 1, 2].map(|k| a[k] as f64 * (1.0 - s) + b[k] as f64 * s))
            };
            let (face, release) = (self.face, &self.release);
            self.pos.par_iter_mut().zip(self.rng.par_iter_mut()).enumerate().for_each(|(i, (p, rng))| {
                if release[i] > fi {
                    return;
                }
                if release[i] == fi {
                    *p = seed_point(&g1, seed, face, rng);
                    return;
                }
                let mut q = *p;
                let mut lost = false;
                for m in 0..sub {
                    let s = m as f64 / sub as f64;
                    let Some(u0) = vel(q, s) else {
                        lost = true;
                        break;
                    };
                    let mid = [0, 1, 2].map(|k| q[k] + 0.5 * h * u0[k]);
                    let Some(u1) = vel(mid, s + 0.5 / sub as f64) else {
                        lost = true;
                        break;
                    };
                    q = [0, 1, 2].map(|k| q[k] + h * u1[k]);
                }
                // a particle that left the box or ran into a solid starts again
                *p = if lost || g1.locate(q).is_none() { seed_point(&g1, seed, face, rng) } else { q };
            });
            let packed = self.pack(fi);
            self.out.push(packed);
            self.g0 = Some(g1);
            if self.out.len() >= nf {
                self.done = true;
                self.g0 = None;
            }
            if std::time::Instant::now() >= until {
                break;
            }
        }
    }
}

// ---- the view -------------------------------------------------------------------------------------------------------

/// Extra body of the scene: an object or a probe of a domain.
#[derive(Clone, Copy)]
enum Slot {
    Shape(usize, usize),
    Probe(usize, usize),
}

/// Upper bound of the line segments of the tracer trails of one domain.
const MAX_TRAIL_SEGMENTS: usize = 60_000;

/// `fi` of a slice drawn from the time average of the run.
const MEAN: usize = usize::MAX;

/// Where a drawn slice is (for the read-out).
#[derive(Clone)]
struct DrawnSlice {
    di: usize,
    fi: usize,
    /// None: the output plane; else the axis and the coordinate
    at: Option<(usize, f64)>,
    field: VField,
}

/// Keys of the cached colorings: what the colors depend on besides the geometry. The colormap is probed at three
/// points (the draw function receives it as a closure).
type CmProbe = [[u8; 4]; 3];
type IsoColKey = ((usize, usize, VField, u32), Option<VField>, (u32, u32), u8, CmProbe);
type LiquidMeshKey = (usize, usize, usize, LiquidAppearance, u32);
type LiquidColKey = (LiquidMeshKey, VField, (u32, u32), CmProbe);
type SphSphereKey =
    (usize, usize, SphVizMode, bool, LiquidAppearance, Option<VField>, (u32, u32), u32, u32, u32, CmProbe);
type StreamSegKey = ((usize, usize, usize, Seed), Option<VField>, (u32, u32), [u8; 4], CmProbe);

/// Reference-counted liquid mesh buffers shared between raster (`LiquidSurfaceSet`) and path-traced (`SceneMedia`)
/// paths so frozen frames avoid megabyte deep clones on repaint.
struct CachedLiquidMesh {
    verts: Arc<Vec<[f64; 3]>>,
    tris: Arc<Vec<[u32; 3]>>,
    normals: Arc<Vec<[f32; 3]>>,
    foam: Arc<Vec<f32>>,
    speed: Arc<Vec<f32>>,
    style: LiquidAppearance,
    max_tris: usize,
    rev: u64,
}

impl CachedLiquidMesh {
    fn from_mesh(m: volume::LiquidMesh, max_tris: usize, rev: u64) -> Self {
        Self {
            verts: Arc::new(m.verts),
            tris: Arc::new(m.tris),
            normals: Arc::new(m.normals),
            foam: Arc::new(m.foam),
            speed: Arc::new(m.speed),
            style: m.style,
            max_tris,
            rev,
        }
    }

    fn to_liquid_mesh(&self) -> volume::LiquidMesh {
        volume::LiquidMesh {
            verts: (*self.verts).clone(),
            normals: (*self.normals).clone(),
            tris: (*self.tris).clone(),
            foam: (*self.foam).clone(),
            speed: (*self.speed).clone(),
            style: self.style,
        }
    }
}

/// Hard byte budgets across 3D CFD streamline caches (128 MiB combined cap).
const STREAM_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
const STREAM_SEG_CACHE_MAX_BYTES: usize = 48 * 1024 * 1024;
const PLANE_LINE_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

use crate::app::viewkit::ByteLruCache as CfdByteLru;

struct Cache {
    /// result (case, samples, visuals, domains ptr, domains len) the defaults and caches are for
    init: Option<(usize, usize, usize, usize, usize)>,
    /// the result's visuals with the CFD objects and probes, and their body slots
    scene: Option<(Vec<Visual>, Vec<Slot>)>,
    /// recently decoded grids by (domain, frame)
    grids: Vec<((usize, usize), Rc<Grid>)>,
    /// time-averaged grids (second half of the run) by domain
    mean_grids: HashMap<usize, Option<Rc<Grid>>>,
    /// time-averaged output planes by domain
    mean_planes: HashMap<usize, Option<Rc<FieldFrame>>>,
    /// run-wide ranges
    ranges: HashMap<VField, (f32, f32)>,
    /// run-wide range of the surface pressure of the coupled FE surfaces
    surf_range: Option<(f32, f32)>,
    /// run-wide ranges of the quantities in the fluid at the walls of the bodies (None: no walls)
    wall_ranges: HashMap<VField, Option<(f32, f32)>>,
    /// the quantity of the body surface coloring at the walls of the shown frames: ((quantity, (domain, frame)…), fields)
    walls: Option<((VField, Vec<(usize, usize)>), Arc<Vec<WallField>>)>,
    /// in-plane streamlines of the output plane by (domain, frame) (16 MiB LRU cap)
    plane_lines: CfdByteLru<(usize, usize), Lines>,
    /// 3D streamlines by (domain, frame, count, seeding) (64 MiB LRU cap)
    streams: CfdByteLru<(usize, usize, usize, Seed), Rc<Vec<(Vec<[f64; 3]>, Vec<f32>)>>>,
    /// isosurfaces by (domain, frame, quantity, level bits)
    iso: HashMap<(usize, usize, VField, u32), Rc<Mesh>>,
    /// isosurface vertex colors by (isosurface key, coloring quantity, its range bits, colormap probe)
    iso_cols: HashMap<IsoColKey, Rc<Vec<Color32>>>,
    /// smooth free-surface liquid meshes by (domain, frame, smooth iters, appearance style, SPH surface res)
    liquids: HashMap<LiquidMeshKey, Arc<CachedLiquidMesh>>,
    /// field-colored liquid vertex tints by (liquid mesh key, coloring quantity, its range bits, colormap probe)
    liquid_cols: HashMap<LiquidColKey, Arc<Vec<Color32>>>,
    /// shared empty color buffer so uncolored liquid meshes keep a stable Arc pointer
    empty_cols: Arc<Vec<Color32>>,
    /// monotonic revision counter for newly built liquid meshes
    next_liquid_rev: u64,
    /// cached SPH droplet sphere batches (zero-clone & zero-rescan on frozen frames)
    sph_spheres: HashMap<SphSphereKey, Arc<Vec<([f64; 3], f32, Color32)>>>,
    /// cached per-domain SPH particle scalar ranges by (domain, frame, field)
    sph_part_ranges: HashMap<(usize, usize, VField), Option<(f32, f32)>>,
    /// colored segments of the 3D streamlines by (streamline key, coloring quantity, its range bits, plain color, colormap probe) (48 MiB LRU cap)
    stream_segs: CfdByteLru<StreamSegKey, Rc<Vec<([f64; 3], [f64; 3], Color32)>>>,
    /// tracer particles by domain
    tracers: HashMap<usize, Tracers>,
    /// the scalar volume of the traced presets by the hash of what it was built from
    media: Option<(u64, Option<MediaInput>)>,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            init: None,
            scene: None,
            grids: Vec::new(),
            mean_grids: HashMap::new(),
            mean_planes: HashMap::new(),
            ranges: HashMap::new(),
            surf_range: None,
            wall_ranges: HashMap::new(),
            walls: None,
            plane_lines: CfdByteLru::new(PLANE_LINE_CACHE_MAX_BYTES),
            streams: CfdByteLru::new(STREAM_CACHE_MAX_BYTES),
            iso: HashMap::new(),
            iso_cols: HashMap::new(),
            liquids: HashMap::new(),
            liquid_cols: HashMap::new(),
            empty_cols: Arc::new(Vec::new()),
            next_liquid_rev: 0,
            sph_spheres: HashMap::new(),
            sph_part_ranges: HashMap::new(),
            stream_segs: CfdByteLru::new(STREAM_SEG_CACHE_MAX_BYTES),
            tracers: HashMap::new(),
            media: None,
        }
    }
}

pub struct Cfd3d {
    pub cfg: Cfg,
    cache: Cache,
    extras: Vec<ExtraMeta>,
    /// slice row being edited: spread n slices along an axis
    spread: (usize, SliceAxis, VField),
    /// whether the 3D view used Enhanced / Path traced preset on the last frame
    last_live_on: bool,
    /// cached user unit selections refreshed from `egui::Context` in `tree()`
    units: HashMap<String, UnitSel>,
    /// last computed `(min, max)` per active field (for physical readouts on 0..1 sliders)
    last_ranges: HashMap<VField, (f32, f32)>,
    /// filter cards in the list, indexed by [`Filter`]
    added: [bool; 4],
}

impl Default for Cfd3d {
    fn default() -> Self {
        Cfd3d {
            cfg: Cfg::default(),
            cache: Cache::default(),
            extras: vec![],
            spread: (3, SliceAxis::X, VField::Speed),
            last_live_on: false,
            units: HashMap::new(),
            last_ranges: HashMap::new(),
            added: [false; 4],
        }
    }
}

/// A filter that has its own card in the results inspector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Filter {
    Slices,
    Particles,
    Iso,
    Streamlines,
}

impl Filter {
    const ALL: [Filter; 4] = [Filter::Slices, Filter::Particles, Filter::Iso, Filter::Streamlines];

    fn label(self) -> &'static str {
        match self {
            Filter::Slices => "Slices",
            Filter::Particles => "Particles",
            Filter::Iso => "Iso-surface and volume",
            Filter::Streamlines => "Streamlines",
        }
    }

    fn salt(self) -> &'static str {
        match self {
            Filter::Slices => "r3d_card_slices",
            Filter::Particles => "r3d_card_particles",
            Filter::Iso => "r3d_card_iso",
            Filter::Streamlines => "r3d_card_streamlines",
        }
    }
}

/// What the result can offer to the filters.
#[derive(Clone, Copy)]
struct Offers {
    volume: bool,
    three_d: bool,
    liquid: bool,
    parts: bool,
}

impl Offers {
    fn of(ds: &[DomainViz]) -> Offers {
        Offers {
            volume: ds.iter().any(has_volume),
            three_d: ds.iter().any(|d| d.dim3),
            liquid: ds.iter().any(is_liquid_domain),
            parts: ds.iter().any(|d| {
                d.part_sets.iter().any(|p| !p.is_liquid)
                    || (!is_sph_domain(d) && d.frames.iter().any(|f| !f.particles.is_empty()))
            }),
        }
    }

    fn has(self, f: Filter) -> bool {
        match f {
            Filter::Slices => true,
            Filter::Particles => self.volume || self.liquid || self.parts,
            Filter::Iso | Filter::Streamlines => self.volume,
        }
    }
}

/// Request of the buttons at the top of a filter card.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CardAction {
    Reset,
    Remove,
}

pub(super) fn card_actions(ui: &mut egui::Ui, action: &mut Option<CardAction>) {
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
        if super::viewkit::row_action(ui, ui_icons::TRASH, "Remove this filter from the list").clicked() {
            *action = Some(CardAction::Remove);
        }
        if super::viewkit::row_action(ui, ui_icons::RESET, "Reset this filter to its default settings").clicked() {
            *action = Some(CardAction::Reset);
        }
    });
}

/// Segments of the tracer trails at frame `fi`, newest first: `history[j]` holds x, y, z per particle at frame `j`
/// (NaN: not released). A trail ends where a step is longer than `max_step[j]` (the particle was released again).
/// `push` receives (start, end, age in frames from 0).
fn trail_segments(
    history: &[Vec<f32>],
    fi: usize,
    len: usize,
    stride: usize,
    max_step: impl Fn(usize) -> f64,
    mut push: impl FnMut([f64; 3], [f64; 3], usize),
) {
    let Some(now) = history.get(fi) else { return };
    let at = |j: usize, i: usize| [0, 1, 2].map(|k| history[j][3 * i + k] as f64);
    for i in (0..now.len() / 3).step_by(stride.max(1)) {
        for age in 0..len.min(fi) {
            let j = fi - age;
            let (a, b) = (at(j - 1, i), at(j, i));
            let d2: f64 = (0..3).map(|k| (b[k] - a[k]).powi(2)).sum();
            let lim = max_step(j);
            // NaN positions fail the comparison and end the trail too
            if !(d2 <= lim * lim) {
                break;
            }
            push(a, b, age);
        }
    }
}

/// What the CFD domains add to one frame of the animation.
#[derive(Default)]
pub struct Frame {
    /// snapshot with the poses of the extra bodies appended (None: nothing to add)
    pub snap: Option<Snapshot>,
    pub surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    pub meshes: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, Vec<[f64; 3]>)>,
    /// smooth translucent free-surface liquid meshes (VOF LBM and SPH)
    pub liquids: Vec<LiquidSurfaceSet>,
    pub lines: Vec<([f64; 3], [f64; 3], Color32)>,
    pub dots: Vec<([f64; 3], Color32, f32)>,
    /// spheres of a physical size (Lagrangian particles): center, radius [m], color
    pub spheres: Vec<([f64; 3], f32, Color32)>,
    /// shared cached batches of physical-size spheres (SPH droplets)
    pub sphere_batches: Vec<Arc<Vec<([f64; 3], f32, Color32)>>>,
    /// first legend, further legends
    pub legend: Option<(String, f32, f32)>,
    pub legends: Vec<(String, f32, f32)>,
    /// coloring of the flexible FE meshes by the fluid on their surface (None: off or no coupled surface)
    pub values: Option<NodeValues>,
    /// coloring of the immersed rigid bodies and rotors by the fluid on their surface (None: off or nothing to color)
    pub paint: Option<BodyPaint>,
    /// the fields the surfaces are colored by (read-out)
    walls: Option<(VField, Arc<Vec<WallField>>)>,
    extras: Vec<ExtraMeta>,
    pub bounds: Option<([f64; 3], [f64; 3])>,
    drawn: Vec<DrawnSlice>,
    /// tracer particles still being traced: (frames traced, frames) of the slowest domain
    pub tracing: Option<(usize, usize)>,
    /// scalar volume (and liquid surfaces) for the Enhanced and Path traced presets; the raster draws the slices and isosurfaces
    pub media: Option<MediaInput>,
}

fn domains(r: &CaseResult) -> &[DomainViz] {
    r.cfd.as_ref().map(|c| c.domains.as_slice()).unwrap_or(&[])
}

/// Domains of a result that can be drawn in 3D (results from before the 3D view have no box size).
pub fn has_data(r: &CaseResult) -> bool {
    domains(r).iter().any(|d| d.size[0] > 0.0 && !d.frames.is_empty())
}

/// Whether a domain has the flow of its whole volume (a 3D volume output, or a 2D lattice).
fn has_volume(d: &DomainViz) -> bool {
    !d.dim3 || d.frames.iter().any(|f| f.vol.is_some())
}

fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    omp::assemble::qrot(q, v)
}

fn pose(p: &[f32; 7]) -> ([f64; 3], [f64; 4]) {
    ([p[0] as f64, p[1] as f64, p[2] as f64], [p[3] as f64, p[4] as f64, p[5] as f64, p[6] as f64])
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-300);
    a.map(|x| x / l)
}

/// A slice across the volume through the immersed bodies of the first 3D domain with volume output, when the stored
/// output plane misses them: the axis (y, else x or z) and the position as a fraction of the box. None: keep the plane.
pub(super) fn body_slice(ds: &[DomainViz]) -> Option<(SliceAxis, f64)> {
    let d = ds.iter().find(|d| d.dim3 && d.size[0] > 0.0 && has_volume(d))?;
    let fr = d.frames.first()?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for (sh, p) in d.shapes.iter().zip(&fr.poses) {
        let Some(surf) = sh.surf.as_ref() else { continue };
        let (c, q) = pose(p);
        for v in &surf.verts {
            let w = add(c, qrot(q, [v[0] as f64, v[1] as f64, v[2] as f64]));
            for k in 0..3 {
                lo[k] = lo[k].min(w[k]);
                hi[k] = hi[k].max(w[k]);
            }
        }
    }
    if !lo[0].is_finite() {
        return None;
    }
    let n = d.axes[2];
    let plane = fr.lo(d.axes)[n] + d.plane_at;
    if plane >= lo[n] && plane <= hi[n] {
        return None;
    }
    let a = [1usize, 0, 2].into_iter().find(|a| *a != n)?;
    let org = fr.lo(d.axes);
    let pos = (0.5 * (lo[a] + hi[a]) - org[a]) / d.size[a];
    let axis = [SliceAxis::X, SliceAxis::Y, SliceAxis::Z][a];
    Some((axis, pos.clamp(0.0, 1.0)))
}

/// Normalized position of a value in a range (0 … 1).
fn norm_in(v: f32, rg: (f32, f32)) -> f32 {
    ((v - rg.0) / (rg.1 - rg.0).max(1e-30)).clamp(0.0, 1.0)
}

/// The quantities the traced volume can show: the flow quantities of the volume output and the extra fields.
fn live_fields(extras: &[ExtraMeta]) -> Vec<VField> {
    VField::fields(extras).into_iter().filter(|f| !matches!(f, VField::Ux | VField::Uy | VField::Uz)).collect()
}

fn cfd_quantity(f: VField, extras: &[ExtraMeta]) -> Option<CfdQuantity> {
    Some(match f {
        VField::Speed => CfdQuantity::Speed,
        VField::Vorticity => CfdQuantity::Vorticity,
        VField::QCriterion => CfdQuantity::QCriterion,
        VField::Temperature => CfdQuantity::Temperature,
        VField::Pressure => CfdQuantity::Pressure,
        VField::Extra(i) => CfdQuantity::Extra(extras.get(i as usize)?.name.clone()),
        _ => return None,
    })
}

/// The shape of the opacity curve of a quantity (an extra field: a fill fraction, a signed field or a magnitude).
fn tf_shape(q: &CfdQuantity, d: &DomainViz) -> TfShape {
    match q {
        CfdQuantity::Extra(name) => match volume::cfd_extra_index(d, name).and_then(|k| d.extras.get(k)) {
            Some(m) if m.group == "Free surface" => TfShape::Fraction,
            Some(m) if m.signed => TfShape::Signed,
            _ => TfShape::Magnitude,
        },
        q => q.shape(),
    }
}

fn combo_live_field(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    v: &mut VField,
    ds: &[DomainViz],
    extras: &[ExtraMeta],
) {
    let ctx = ui.ctx().clone();
    egui::ComboBox::from_id_salt(id).selected_text(v.name(extras)).width(114.0).show_ui(ui, |ui| {
        for f in live_fields(extras) {
            if ds.iter().any(|d| d.dim3 && has_volume(d) && f.available(d, extras)) {
                ui.selectable_value(v, f, f.label_ui(&ctx, extras));
            }
        }
    });
}

fn combo_field(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    v: &mut VField,
    ds: &[DomainViz],
    extras: &[ExtraMeta],
) {
    let ctx = ui.ctx().clone();
    egui::ComboBox::from_id_salt(id).selected_text(v.name(extras)).width(108.0).show_ui(ui, |ui| {
        let mut group = String::new();
        for f in VField::fields(extras) {
            if ds.iter().any(|d| f.available(d, extras)) {
                // extra fields under the heading of their group (e.g. "Species")
                if let VField::Extra(i) = f
                    && let Some(m) = extras.get(i as usize)
                    && m.group != group
                {
                    group = m.group.clone();
                    ui.label(RichText::new(&group).size(theme::FONT_MIN).strong());
                }
                ui.selectable_value(v, f, f.label_ui(&ctx, extras));
            }
        }
    });
}

fn combo_opt_field(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    v: &mut Option<VField>,
    ds: &[DomainViz],
    extras: &[ExtraMeta],
    none: &str,
) {
    let ctx = ui.ctx().clone();
    egui::ComboBox::from_id_salt(id)
        .selected_text(v.map(|f| f.name(extras)).unwrap_or_else(|| none.to_string()))
        .width(114.0)
        .show_ui(ui, |ui| {
            ui.selectable_value(v, None, none);
            let mut group = String::new();
            for f in VField::fields(extras) {
                if ds.iter().any(|d| f.available(d, extras)) {
                    if let VField::Extra(i) = f
                        && let Some(m) = extras.get(i as usize)
                        && m.group != group
                    {
                        group = m.group.clone();
                        ui.label(RichText::new(&group).size(theme::FONT_MIN).strong());
                    }
                    ui.selectable_value(v, Some(f), f.label_ui(&ctx, extras));
                }
            }
        });
}

impl Cfd3d {
    pub fn reset(&mut self) {
        self.cache = Cache::default();
        self.extras.clear();
        self.last_ranges.clear();
    }

    fn sync_units(&mut self, ctx: &egui::Context) {
        for &u in &["m", "m/s", "Pa", "1/s", "1/s²", "K"] {
            self.units.insert(u.into(), UnitSel::get(ctx, u));
        }
        for m in &self.extras {
            if !m.unit.is_empty() && m.unit != "-" && !self.units.contains_key(&m.unit) {
                self.units.insert(m.unit.clone(), UnitSel::get(ctx, &m.unit));
            }
        }
    }

    fn unit_sel(&self, native: &str) -> UnitSel {
        self.units.get(native).cloned().unwrap_or_else(|| UnitSel::none(native))
    }

    fn legend_entry(&self, name: &str, native_unit: &str, lo: f32, hi: f32) -> (String, f32, f32) {
        if native_unit.is_empty() || native_unit == "-" {
            return (name.to_string(), lo, hi);
        }
        let u = self.unit_sel(native_unit);
        let lo_u = u.v(lo as f64) as f32;
        let hi_u = u.v(hi as f64) as f32;
        let title =
            if u.shown.is_empty() || u.shown == "-" { name.to_string() } else { format!("{name} [{}]", u.shown) };
        (title, lo_u, hi_u)
    }

    fn field_range_hint(&self, f: VField) -> Option<(f32, f32)> {
        self.last_ranges.get(&f).copied().or_else(|| self.cache.ranges.get(&f).copied())
    }

    /// True when the active primary CFD visualization field is signed (e.g. pressure, velocity
    /// component, Q-criterion, or signed extra scalar), so automatic colormapping selects Coolwarm.
    pub fn primary_field_signed(&self) -> bool {
        if let Some(s) = self.cfg.slices.iter().find(|s| s.on) {
            return s.field.signed(&self.extras);
        }
        if self.cfg.vol_mode != VolMode::None {
            return self.cfg.iso_color.unwrap_or(self.cfg.vol_field).signed(&self.extras);
        }
        if let Some(f) = self.cfg.surf_field {
            return f.signed(&self.extras);
        }
        if let Some(f) = self.cfg.flow_color {
            return f.signed(&self.extras);
        }
        false
    }

    /// True when at least one CFD domain carries 3D volume output (or 2D full-lattice data).
    pub fn has_volume_data(&self, r: &CaseResult) -> bool {
        domains(r).iter().any(has_volume)
    }

    /// Shared CFD display controls (domain boxes/bodies/probes, sub-domains, shared color scale,
    /// primary field toggle, body surface coloring, and optional floating pop-out window).
    pub fn shared_display_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        if !has_data(r) {
            return;
        }
        let ds = domains(r);
        self.extras = collect_extras(ds);
        self.sync_units(ui.ctx());
        let extras = self.extras.clone();
        let extras = &extras;
        let c = &mut self.cfg;
        ui.checkbox(&mut c.show, "Boxes, bodies, rotors and probes")
            .on_hover_text("Outline of every fluid domain with its immersed bodies, rotors and probes");
        if ds.iter().any(|d| !d.subdomains.is_empty()) {
            ui.checkbox(&mut c.subdomains, "Sub-domain partitions")
                .on_hover_text("Wireframe bounding boxes of the multi-GPU / intra-GPU sub-domains");
        }
        ui.checkbox(&mut c.fixed, "One color scale for the whole run")
            .on_hover_text("Share one run-wide color scale across slices, volume, flow lines and body surfaces; off rescales per frame");
        ui.checkbox(&mut c.vis.primary, "Volume field and body surfaces")
            .on_hover_text("Hide the primary colored body / volume field to view slices, particles and outlines unobstructed");
        if ds.iter().any(|d| d.shapes.iter().any(|s| s.kind != ObjKind::Disk)) {
            ui.horizontal_wrapped(|ui| {
                ui.label("Body surfaces");
                combo_opt_field(ui, "cfd3d_surf", &mut c.surf_field, ds, extras, "Own colors");
            })
            .response
            .on_hover_text(
                "Color immersed bodies, resolved rotors and coupled flexible FE parts by a fluid quantity on their surface.",
            );
            if c.surf_field.is_some() && ds.iter().any(|d| d.dim3 && !has_volume(d)) {
                ui.label(
                    RichText::new("Bodies in 3D domains without volume output keep their colors.")
                        .size(theme::FONT_MIN)
                        .weak(),
                );
            }
        }
    }

    /// Whether the filter draws something now.
    fn filter_active(&self, f: Filter, offers: Offers) -> bool {
        let c = &self.cfg;
        match f {
            Filter::Slices => c.slices.iter().any(|s| s.on),
            Filter::Particles => {
                c.particles || (offers.parts && c.lag_particles) || (offers.liquid && c.liquid_show)
            }
            Filter::Iso => c.vol_mode != VolMode::None || (self.last_live_on && c.volume.on),
            Filter::Streamlines => c.streams,
        }
    }

    /// Switches a filter on or off without changing its settings.
    fn set_filter(&mut self, f: Filter, on: bool, offers: Offers) {
        let c = &mut self.cfg;
        match f {
            Filter::Slices => {
                if on && c.slices.is_empty() {
                    let axis = if offers.three_d { SliceAxis::Y } else { SliceAxis::Plane };
                    c.slices.push(SliceCfg { on: true, axis, pos: 0.5, field: VField::Speed });
                }
                for s in &mut c.slices {
                    s.on = on;
                }
            }
            Filter::Particles => {
                if !on {
                    c.particles = false;
                    c.lag_particles = false;
                    if offers.liquid {
                        c.liquid_show = false;
                    }
                } else if offers.liquid {
                    c.liquid_show = true;
                } else if offers.parts {
                    c.lag_particles = true;
                } else if offers.volume {
                    c.particles = true;
                }
            }
            Filter::Iso => {
                if !on {
                    c.vol_mode = VolMode::None;
                    c.volume.on = false;
                } else if c.vol_mode == VolMode::None {
                    c.vol_mode = if offers.three_d { VolMode::Iso } else { VolMode::Cloud };
                }
            }
            Filter::Streamlines => c.streams = on,
        }
    }

    /// Default settings of one filter; whether it is on stays as it is.
    fn reset_filter(&mut self, f: Filter) {
        let d = Cfg::default();
        let c = &mut self.cfg;
        match f {
            Filter::Slices => {
                c.slices = d.slices;
                c.res = d.res;
                c.overlay = d.overlay;
                c.mean = d.mean;
                c.vis.slice_alpha = d.vis.slice_alpha;
            }
            Filter::Particles => {
                c.part_n = d.part_n;
                c.part_size = d.part_size;
                c.part_seed = d.part_seed;
                c.part_trail = d.part_trail;
                c.lag_part_size = d.lag_part_size;
                c.lag_part_by_speed = d.lag_part_by_speed;
                c.lag_part_scalar = d.lag_part_scalar;
                c.lag_true_size = d.lag_true_size;
                c.lag_size_scale = d.lag_size_scale;
                c.liquid_preset = d.liquid_preset;
                c.liquid_color_by = d.liquid_color_by;
                c.liquid_opacity = d.liquid_opacity;
                c.liquid_smooth = d.liquid_smooth;
                c.liquid_foam = d.liquid_foam;
                c.sph_mode = d.sph_mode;
                c.sph_surface_res = d.sph_surface_res;
                c.sph_splash_thresh = d.sph_splash_thresh;
                c.flow_color = d.flow_color;
            }
            Filter::Iso => {
                c.vol_field = d.vol_field;
                c.iso_levels = d.iso_levels;
                c.iso_opacity = d.iso_opacity;
                c.iso_color = d.iso_color;
                c.cloud_min = d.cloud_min;
                c.cloud_size = d.cloud_size;
                c.cloud_alpha = d.cloud_alpha;
            }
            Filter::Streamlines => {
                c.stream_n = d.stream_n;
                c.stream_seed = d.stream_seed;
                c.flow_color = d.flow_color;
            }
        }
    }

    /// Whether the card of a filter is listed: added from the menu, drawing something, or asked for by the caller.
    fn card_listed(&mut self, f: Filter, offers: Offers, force: bool) -> bool {
        let active = self.filter_active(f, offers);
        let listed = &mut self.added[f as usize];
        *listed |= active || force;
        *listed
    }

    fn apply_card_action(&mut self, f: Filter, action: Option<CardAction>, offers: Offers) {
        match action {
            Some(CardAction::Reset) => self.reset_filter(f),
            Some(CardAction::Remove) => {
                self.set_filter(f, false, offers);
                self.reset_filter(f);
                if f == Filter::Slices {
                    self.cfg.slices.clear();
                }
                self.added[f as usize] = false;
            }
            None => {}
        }
    }

    /// "Add filter" menu listing the filters of this result that have no card yet.
    fn add_filter_menu(&mut self, ui: &mut egui::Ui, offers: Offers) {
        let missing: Vec<Filter> = Filter::ALL
            .into_iter()
            .filter(|f| offers.has(*f) && !self.added[*f as usize] && !self.filter_active(*f, offers))
            .collect();
        let mut chosen = None;
        ui.add_enabled_ui(!missing.is_empty(), |ui| {
            ui.menu_button("+ Add filter", |ui| {
                for f in &missing {
                    if ui.button(f.label()).clicked() {
                        chosen = Some(*f);
                        ui.close();
                    }
                }
            })
            .response
            .on_disabled_hover_text("Every filter of this result is already listed");
        });
        if let Some(f) = chosen {
            self.added[f as usize] = true;
            self.set_filter(f, true, offers);
            let oid = ui.make_persistent_id(f.salt()).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
    }

    /// The "Add filter" menu and the collapsible `Slices` filter card for the Results 3D right inspector.
    pub fn slices_card_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult, force_open: bool) {
        if !has_data(r) {
            return;
        }
        let ds = domains(r);
        self.extras = collect_extras(ds);
        self.sync_units(ui.ctx());
        let extras = self.extras.clone();
        let extras = &extras;
        let any3 = ds.iter().any(|d| d.dim3);
        let all_liquid = !ds.is_empty() && ds.iter().all(is_liquid_domain);
        let u_m = UnitSel::get(ui.ctx(), "m");
        let first_3d_box: Option<([f64; 3], [f64; 3])> = ds
            .iter()
            .find(|d| d.dim3 && d.size[0] > 0.0 && !d.frames.is_empty())
            .map(|d| (d.frames[0].lo(d.axes), d.size));

        let offers = Offers::of(ds);
        self.add_filter_menu(ui, offers);
        let card_salt = Filter::Slices.salt();
        if force_open {
            let oid = ui.make_persistent_id(card_salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
            // a chip asks to see the flow: make sure a slice is shown
            if !self.cfg.slices.iter().any(|s| s.on) {
                if self.cfg.slices.is_empty() {
                    self.cfg.slices.push(SliceCfg {
                        on: true,
                        axis: if any3 { SliceAxis::Y } else { SliceAxis::Plane },
                        pos: 0.5,
                        field: VField::Speed,
                    });
                } else {
                    self.cfg.slices[0].on = true;
                }
            }
        }
        if !self.card_listed(Filter::Slices, offers, force_open) {
            return;
        }
        let active_n = self.cfg.slices.iter().filter(|s| s.on).count();
        let mut enabled = active_n > 0;
        let title = if active_n > 0 { format!("Slices ({active_n})") } else { "Slices".into() };
        let mut action = None;
        let toggled = super::viewkit::filter_card(
            ui,
            card_salt,
            view_icons::SLICE_SQUARE,
            &title,
            &mut enabled,
            !all_liquid,
            |ui| {
                card_actions(ui, &mut action);
                let c = &mut self.cfg;
                let mut remove = None;
                let mut duplicate = None;
                for (i, s) in c.slices.iter_mut().enumerate() {
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut s.on, "");
                        egui::ComboBox::from_id_salt(("cfd3d_sax", i))
                            .selected_text(s.axis.name())
                            .width(86.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut s.axis, SliceAxis::Plane, "Output plane")
                                    .on_hover_text("Stored output plane of the domain at full resolution");
                                if any3 {
                                    for a in [SliceAxis::X, SliceAxis::Y, SliceAxis::Z] {
                                        ui.selectable_value(&mut s.axis, a, format!("{} = const", a.name()));
                                    }
                                }
                            });
                        combo_field(ui, ("cfd3d_sf", i), &mut s.field, ds, extras);
                        if super::viewkit::row_action(ui, ui_icons::COPY, "Duplicate slice").clicked() {
                            duplicate = Some(i);
                        }
                        if super::viewkit::row_action(ui, ui_icons::CLOSE, "Remove slice").clicked() {
                            remove = Some(i);
                        }
                    });
                    if let Some(ax_i) = s.axis.axis() {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::Slider::new(&mut s.pos, 0.0..=1.0).text("Position").max_decimals(2))
                                .on_hover_text("Position across the domain box (0: lower face, 1: upper face)");
                            if let Some((blo, bsz)) = first_3d_box {
                                let phys = blo[ax_i] + s.pos.clamp(0.0, 1.0) * bsz[ax_i];
                                ui.label(
                                    RichText::new(format!("{} = {} {}", s.axis.name(), fmt2(u_m.v(phys)), u_m.shown))
                                        .size(theme::FONT_MIN)
                                        .weak(),
                                );
                            }
                        });
                    }
                }
                if let Some(i) = duplicate {
                    let copy = c.slices[i].clone();
                    c.slices.insert(i + 1, copy);
                }
                if let Some(i) = remove {
                    c.slices.remove(i);
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.button("+ Add slice").clicked() {
                        let field = c.slices.last().map(|s| s.field).unwrap_or(VField::Speed);
                        c.slices.push(SliceCfg {
                            on: true,
                            axis: if any3 { SliceAxis::Z } else { SliceAxis::Plane },
                            pos: 0.5,
                            field,
                        });
                    }
                    if !c.slices.is_empty() && ui.button("Clear").clicked() {
                        c.slices.clear();
                    }
                });
                if any3 {
                    let sp = &mut self.spread;
                    ui.horizontal_wrapped(|ui| {
                        super::numfield::bounded_drag(ui, &mut sp.0, 1.0, 40.0, |dv| dv)
                            .on_hover_text("Number of evenly spaced slices");
                        ui.label("along");
                        egui::ComboBox::from_id_salt("cfd3d_spread_ax")
                            .selected_text(sp.1.name())
                            .width(48.0)
                            .show_ui(ui, |ui| {
                                for a in [SliceAxis::X, SliceAxis::Y, SliceAxis::Z] {
                                    ui.selectable_value(&mut sp.1, a, a.name());
                                }
                            });
                        combo_field(ui, "cfd3d_spread_f", &mut sp.2, ds, extras);
                        if ui.button("Set").on_hover_text("Replace slices along this axis with evenly spaced ones").clicked() {
                            c.slices.retain(|s| s.axis != sp.1);
                            for k in 0..sp.0 {
                                c.slices.push(SliceCfg {
                                    on: true,
                                    axis: sp.1,
                                    pos: (k as f64 + 0.5) / sp.0 as f64,
                                    field: sp.2,
                                });
                            }
                        }
                    });
                }
                ui.checkbox(&mut c.mean, "Time average (second half of the run)").on_hover_text(
                    "Show the average of the stored frames of the second half of the run (the developed flow: mean wake, mean temperature field) instead of the frame at the shown time",
                );
                ui.add(egui::Slider::new(&mut c.res, 40..=480).text("Resolution"))
                    .on_hover_text("Grid points per side along each slice's longer axis");
                super::viewkit::opacity_slider(ui, &mut c.vis.slice_alpha, "Opacity")
                    .on_hover_text("Opacity of flow slices (lower values reveal immersed geometry behind slices)");
                ui.horizontal_wrapped(|ui| {
                    ui.label("In-plane overlay");
                    ui.selectable_value(&mut c.overlay, Overlay::None, "None");
                    ui.selectable_value(&mut c.overlay, Overlay::Arrows, "Arrows");
                    ui.selectable_value(&mut c.overlay, Overlay::Streamlines, "Streamlines");
                });
            },
        );
        if toggled {
            self.set_filter(Filter::Slices, enabled, offers);
        }
        self.apply_card_action(Filter::Slices, action, offers);
    }

    /// Collapsible `Particles` filter card (tracers, Lagrangian particles, and SPH / VOF liquid surface).
    pub fn particles_card_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult, force_open: bool) {
        if !has_data(r) {
            return;
        }
        let ds = domains(r);
        self.extras = collect_extras(ds);
        let extras = self.extras.clone();
        let extras = &extras;
        let any_vol = ds.iter().any(has_volume);
        let any_liquid = ds.iter().any(is_liquid_domain);
        let any_sph = ds.iter().any(is_sph_domain);
        let all_liquid = !ds.is_empty() && ds.iter().all(is_liquid_domain);
        let any_non_liq_parts = ds.iter().any(|d| {
            d.part_sets.iter().any(|p| !p.is_liquid)
                || (!is_sph_domain(d) && d.frames.iter().any(|f| !f.particles.is_empty()))
        });
        if !any_vol && !any_liquid && !any_non_liq_parts {
            return;
        }
        let offers = Offers::of(ds);
        if !self.card_listed(Filter::Particles, offers, force_open) {
            return;
        }
        let card_salt = Filter::Particles.salt();
        if force_open {
            let oid = ui.make_persistent_id(card_salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
        let mut enabled = self.filter_active(Filter::Particles, offers);
        let title = if any_liquid { "Particles & liquid" } else { "Particles" };
        let mut action = None;
        let toggled = super::viewkit::filter_card(
            ui,
            card_salt,
            ui_icons::DOT,
            title,
            &mut enabled,
            all_liquid,
            |ui| {
                card_actions(ui, &mut action);
                let c = &mut self.cfg;
                if any_vol {
                    ui.checkbox(&mut c.particles, "Tracer particles")
                        .on_hover_text("Massless tracer particles advected by the flow from frame to frame");
                    if c.particles {
                        ui.add(egui::Slider::new(&mut c.part_n, 100..=20000).logarithmic(true).text("Count"));
                        ui.add(egui::Slider::new(&mut c.part_size, 1.0..=10.0).text("Size"));
                        ui.add(egui::Slider::new(&mut c.part_trail, 0..=20).text("Trail frames"))
                            .on_hover_text("Stored frames drawn as a fading trail behind each particle (0: no trails)");
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Seed");
                            ui.selectable_value(&mut c.part_seed, Seed::Upstream, "Upstream face");
                            ui.selectable_value(&mut c.part_seed, Seed::Volume, "Whole volume");
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Color by");
                            combo_opt_field(ui, "cfd3d_part_fc", &mut c.flow_color, ds, extras, "Plain");
                        });
                    }
                }
                if any_non_liq_parts {
                    if any_vol {
                        ui.separator();
                    }
                    ui.checkbox(&mut c.lag_particles, "Lagrangian particles");
                    if c.lag_particles {
                        ui.checkbox(&mut c.lag_true_size, "Physical size")
                            .on_hover_text("Render each particle as a sphere of its physical diameter; off uses fixed screen-space dots");
                        if c.lag_true_size {
                            ui.add(egui::Slider::new(&mut c.lag_size_scale, 0.25..=20.0).logarithmic(true).text("Size ×"));
                        } else {
                            ui.add(egui::Slider::new(&mut c.lag_part_size, 2.0..=14.0).text("Size"));
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Color");
                            ui.selectable_value(&mut c.lag_part_by_speed, false, "By set");
                            for sc in [LagScalar::Speed, LagScalar::Pressure, LagScalar::Temperature] {
                                if ui
                                    .selectable_label(c.lag_part_by_speed && c.lag_part_scalar == sc, sc.label())
                                    .clicked()
                                {
                                    c.lag_part_by_speed = true;
                                    c.lag_part_scalar = sc;
                                }
                            }
                        });
                    }
                }
                if any_liquid {
                    if any_vol || any_non_liq_parts {
                        ui.separator();
                    }
                    let auto_style = ds.iter().find(|d| is_liquid_domain(d)).map(|d| d.liquid_style).unwrap_or_default();
                    ui.checkbox(&mut c.liquid_show, "Free-surface liquid (SPH / VOF)")
                        .on_hover_text("Render smooth translucent free-surface liquids with Fresnel reflections and crest foam");
                    if c.liquid_show {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Appearance");
                            let cur_label = match c.liquid_preset {
                                None => format!("Auto ({})", auto_style.label()),
                                Some(s) => s.label().to_string(),
                            };
                            egui::ComboBox::from_id_salt("cfd3d_liq_style").selected_text(cur_label).width(135.0).show_ui(ui, |ui| {
                                ui.selectable_value(&mut c.liquid_preset, None, format!("Auto ({})", auto_style.label()));
                                for &st in &LiquidAppearance::ALL {
                                    ui.selectable_value(&mut c.liquid_preset, Some(st), st.label());
                                }
                            });
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Color by");
                            combo_opt_field(ui, "cfd3d_liq_col", &mut c.liquid_color_by, ds, extras, "Realistic optical");
                        });
                        ui.add(egui::Slider::new(&mut c.liquid_opacity, 0.2..=1.5).text("Opacity").max_decimals(2));
                        ui.add(egui::Slider::new(&mut c.liquid_smooth, 0..=10).text("Smoothness"));
                        ui.add(egui::Slider::new(&mut c.liquid_foam, 0.0..=1.0).text("Crest foam").max_decimals(2));
                        render_panel::liquid_absorption_ui(ui, &mut c.volume.liquid_absorption);
                        if any_sph {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("SPH display");
                                egui::ComboBox::from_id_salt("cfd3d_sph_mode").selected_text(c.sph_mode.label()).width(135.0).show_ui(ui, |ui| {
                                    for &m in &SphVizMode::ALL {
                                        ui.selectable_value(&mut c.sph_mode, m, m.label());
                                    }
                                });
                            });
                            const SPH_RES_PRESETS: [(u32, &str); 5] = [
                                (0, "Auto (domain grid)"),
                                (48, "Coarse (48)"),
                                (72, "Standard (72)"),
                                (112, "Fine (112)"),
                                (160, "Ultra (160)"),
                            ];
                            let res_label = SPH_RES_PRESETS
                                .iter()
                                .find(|&&(v, _)| v == c.sph_surface_res)
                                .map(|&(_, s)| s.to_string())
                                .unwrap_or_else(|| format!("Custom ({})", c.sph_surface_res));
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Surface detail");
                                egui::ComboBox::from_id_salt("cfd3d_sph_surface_res").selected_text(res_label).width(135.0).show_ui(ui, |ui| {
                                    for &(val, lbl) in &SPH_RES_PRESETS {
                                        ui.selectable_value(&mut c.sph_surface_res, val, lbl);
                                    }
                                });
                            });
                            if c.sph_mode == SphVizMode::SurfaceAndSplash {
                                ui.add(egui::Slider::new(&mut c.sph_splash_thresh, 0.05..=0.85).text("Splash threshold").max_decimals(2));
                            }
                            if c.sph_mode != SphVizMode::SurfaceOnly {
                                ui.add(egui::Slider::new(&mut c.lag_size_scale, 0.25..=4.0).logarithmic(true).text("Droplet size ×"));
                            }
                        }
                    }
                }
            },
        );
        if toggled {
            self.set_filter(Filter::Particles, enabled, offers);
        }
        self.apply_card_action(Filter::Particles, action, offers);
    }

    /// Collapsible `Iso-surface & volume` filter card for the Results 3D right inspector.
    pub fn volume_card_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult, force_open: bool) {
        if !has_data(r) {
            return;
        }
        let ds = domains(r);
        self.extras = collect_extras(ds);
        let extras = self.extras.clone();
        let extras = &extras;
        let any_vol = ds.iter().any(has_volume);
        let any3 = ds.iter().any(|d| d.dim3);
        let vol_rg = self.field_range_hint(self.cfg.vol_field);
        let live_on = self.last_live_on;

        let offers = Offers::of(ds);
        if !self.card_listed(Filter::Iso, offers, force_open) {
            return;
        }
        let card_salt = Filter::Iso.salt();
        if force_open {
            let oid = ui.make_persistent_id(card_salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
        let mut enabled = self.filter_active(Filter::Iso, offers);
        let mut action = None;
        let toggled = super::viewkit::filter_card(
            ui,
            card_salt,
            view_icons::ISO,
            "Iso-surface & volume",
            &mut enabled,
            false,
            |ui| {
                card_actions(ui, &mut action);
                if !any_vol {
                    super::viewkit::status_banner(
                        ui,
                        Severity::Info,
                        "Volume slices, isosurfaces, streamlines and tracers need 'Volume output' enabled on 3D domains.",
                    );
                    return;
                }
                let c = &mut self.cfg;
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut c.vol_mode, VolMode::None, "None");
                    if any3 {
                        ui.selectable_value(&mut c.vol_mode, VolMode::Iso, "Iso-surface");
                    }
                    ui.selectable_value(&mut c.vol_mode, VolMode::Cloud, "Point cloud");
                });
                if c.vol_mode != VolMode::None {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Field");
                        combo_field(ui, "cfd3d_vf", &mut c.vol_field, ds, extras);
                    });
                }
                let vf_unit_native = c.vol_field.unit(extras);
                let vf_unit = UnitSel::get(ui.ctx(), &vf_unit_native);
                let vf_unit_suffix = if vf_unit.shown.is_empty() || vf_unit.shown == "-" {
                    String::new()
                } else {
                    format!(" {}", vf_unit.shown)
                };
                match c.vol_mode {
                    VolMode::Iso => {
                        let is_phi = matches!(c.vol_field, VField::Extra(i) if extras.get(i as usize).is_some_and(|m| m.name == "fill fraction φ"));
                        let signed = c.vol_field.signed(extras) && !is_phi;
                        let fracs = iso_level_fractions(c.iso_levels, signed);
                        ui.add(egui::Slider::new(&mut c.iso_levels, 2..=10).text("Levels"))
                            .on_hover_text("Number of nested contour surfaces colored by field value");
                        super::viewkit::opacity_slider(ui, &mut c.iso_opacity, "Opacity")
                            .on_hover_text("Base opacity for nested isosurfaces (stronger contours stay more opaque)");
                        if let (Some(&f0), Some(&f1)) = (fracs.first(), fracs.last()) {
                            if is_phi {
                                ui.label(RichText::new(format!("φ = {} … {}", fmt2(f0 as f64), fmt2(f1 as f64))).size(theme::FONT_MIN).weak());
                            } else if let Some(rg) = vol_rg {
                                let p0 = rg.0 + f0 * (rg.1 - rg.0);
                                let p1 = rg.0 + f1 * (rg.1 - rg.0);
                                ui.label(
                                    RichText::new(format!(
                                        "{} … {}{}",
                                        fmt2(vf_unit.v(p0 as f64)),
                                        fmt2(vf_unit.v(p1 as f64)),
                                        vf_unit_suffix
                                    ))
                                    .size(theme::FONT_MIN)
                                    .weak(),
                                );
                            }
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Color by");
                            combo_opt_field(ui, "cfd3d_ic", &mut c.iso_color, ds, extras, "Field value");
                        });
                    }
                    VolMode::Cloud => {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::Slider::new(&mut c.cloud_min, 0.0..=0.99).text("Min").max_decimals(2))
                                .on_hover_text("Show points where the field exceeds this fraction of its range");
                            if let Some(rg) = vol_rg {
                                if c.vol_field.signed(extras) {
                                    let m = rg.0.abs().max(rg.1.abs());
                                    let thresh = c.cloud_min * m;
                                    let shown_mag = (vf_unit.a * thresh as f64).abs();
                                    ui.label(RichText::new(format!("|v| ≥ {}{}", fmt2(shown_mag), vf_unit_suffix)).size(theme::FONT_MIN).weak());
                                } else {
                                    let thresh = rg.0 + c.cloud_min * (rg.1 - rg.0);
                                    ui.label(RichText::new(format!("≥ {}{}", fmt2(vf_unit.v(thresh as f64)), vf_unit_suffix)).size(theme::FONT_MIN).weak());
                                }
                            }
                        });
                        ui.add(egui::Slider::new(&mut c.cloud_size, 1.0..=12.0).text("Point size"));
                        super::viewkit::opacity_slider(ui, &mut c.cloud_alpha, "Opacity");
                    }
                    VolMode::None => {}
                }
                if any3 {
                    ui.separator();
                    if live_on {
                        ui.label(theme::semibold("Live volume transfer function").size(11.5));
                        if !ds.iter().any(|d| d.dim3 && has_volume(d) && c.live_field.available(d, extras)) {
                            c.live_field = VField::Vorticity;
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Field");
                            combo_live_field(ui, "cfd3d_lf", &mut c.live_field, ds, extras);
                        });
                        let q = cfd_quantity(c.live_field, extras);
                        let dom = ds.iter().find(|d| d.dim3 && has_volume(d) && c.live_field.available(d, extras));
                        if let (Some(q), Some(d)) = (&q, dom) {
                            let unit = c.live_field.unit(extras);
                            let us = UnitSel::get(ui.ctx(), &unit);
                            c.volume.ui_with_liquid(ui, "cfd3d_tf", tf_shape(q, d), &us.shown, false);
                        }
                    } else {
                        ui.label(
                            RichText::new("Live volume transfer function activates in Enhanced or Path traced mode (set in the viewport toolbar).")
                                .size(theme::FONT_MIN)
                                .weak(),
                        );
                    }
                }
            },
        );
        if toggled && any_vol {
            self.set_filter(Filter::Iso, enabled, offers);
        }
        self.apply_card_action(Filter::Iso, action, offers);
    }

    /// Collapsible `Streamlines` filter card for the Results 3D right inspector.
    pub fn streamlines_card_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult, force_open: bool) {
        if !has_data(r) {
            return;
        }
        let ds = domains(r);
        if !ds.iter().any(has_volume) {
            return;
        }
        self.extras = collect_extras(ds);
        let extras = self.extras.clone();
        let extras = &extras;

        let offers = Offers::of(ds);
        if !self.card_listed(Filter::Streamlines, offers, force_open) {
            return;
        }
        let card_salt = Filter::Streamlines.salt();
        if force_open {
            let oid = ui.make_persistent_id(card_salt).with("open");
            ui.ctx().data_mut(|d| d.insert_temp(oid, true));
        }
        let c = &mut self.cfg;
        let mut action = None;
        super::viewkit::filter_card(
            ui,
            card_salt,
            view_icons::STREAM,
            "Streamlines",
            &mut c.streams,
            false,
            |ui| {
                card_actions(ui, &mut action);
                ui.add(egui::Slider::new(&mut c.stream_n, 10..=2000).logarithmic(true).text("Lines"));
                ui.horizontal_wrapped(|ui| {
                    ui.label("Seed");
                    ui.selectable_value(&mut c.stream_seed, Seed::Upstream, "Upstream face");
                    ui.selectable_value(&mut c.stream_seed, Seed::Volume, "Whole volume");
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("Color by");
                    combo_opt_field(ui, "cfd3d_st_fc", &mut c.flow_color, ds, extras, "Plain");
                });
            },
        );
        self.apply_card_action(Filter::Streamlines, action, offers);
    }

    /// CFD 3D velocity arrows controls rendered inside the unified `Vectors` filter card.
    pub fn vectors_inline_ui(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        if !has_data(r) {
            return;
        }
        let ds = domains(r);
        if !ds.iter().any(has_volume) {
            return;
        }
        self.extras = collect_extras(ds);
        let extras = self.extras.clone();
        let extras = &extras;
        let c = &mut self.cfg;
        ui.horizontal(|ui| {
            ui.checkbox(&mut c.arrows, "CFD velocity arrows");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if super::viewkit::row_action(ui, ui_icons::RESET, "Reset the velocity arrows to their defaults").clicked() {
                    let d = Cfg::default();
                    (c.arrows_n, c.arrows_scale, c.flow_color) = (d.arrows_n, d.arrows_scale, d.flow_color);
                }
            });
        });
        if c.arrows {
            ui.add(egui::Slider::new(&mut c.arrows_n, 3..=40).text("Count along side"));
            ui.add(egui::Slider::new(&mut c.arrows_scale, 0.1..=5.0).logarithmic(true).text("Length ×"));
            ui.horizontal_wrapped(|ui| {
                ui.label("Color by");
                combo_opt_field(ui, "cfd3d_vec_fc", &mut c.flow_color, ds, extras, "Plain");
            });
        }
    }

    /// Defaults and the extra visuals for a result shown for the first time (temperature for heat transfer).
    pub fn prepare(&mut self, case: usize, r: &CaseResult) {
        let key = (
            case,
            r.sample_count(),
            r.visuals.len(),
            r.cfd.as_ref().map_or(0, |c| c.domains.as_ptr() as usize),
            r.cfd.as_ref().map_or(0, |c| c.domains.len()),
        );
        if self.cache.init == Some(key) {
            return;
        }
        let new_case = self.cache.init.is_none_or(|k| k.0 != case);
        self.cache = Cache { init: Some(key), ..Default::default() };
        if !has_data(r) {
            self.extras.clear();
            return;
        }
        let ds = domains(r);
        self.extras = collect_extras(ds);
        if new_case {
            self.cfg.subdomains = ds.iter().any(|d| d.subdomains.len() > 1);
            self.cfg.liquid_preset = None;
            if ds.iter().any(|d| d.thermal) {
                for s in self.cfg.slices.iter_mut().filter(|s| s.field == VField::Speed) {
                    s.field = VField::Temperature;
                }
            }
            if ds.iter().all(is_liquid_domain) {
                // Free-surface VOF/SPH domains render automatically as smooth translucent liquids;
                // leave slices off by default so they do not cut opaquely through the water, and keep vol_mode None.
                for s in &mut self.cfg.slices {
                    s.on = false;
                }
                self.cfg.vol_mode = VolMode::None;
                self.cfg.vol_field = VField::Vorticity;
                self.cfg.iso_levels = 5;
            } else if !ds.iter().any(|d| self.cfg.vol_field.available(d, &self.extras)) {
                self.cfg.vol_mode = VolMode::None;
                self.cfg.vol_field = VField::Vorticity;
                self.cfg.iso_levels = 5;
            }
        }
        // the default slice is the stored output plane: when it misses the immersed bodies (a body on the ground in a
        // box taller than it), cut across the volume through the bodies instead
        if new_case && self.cfg.slices.len() == 1 && self.cfg.slices[0].axis == SliceAxis::Plane {
            if let Some((axis, pos)) = body_slice(ds) {
                self.cfg.slices[0].axis = axis;
                self.cfg.slices[0].pos = pos;
            }
        }
        let mut vis = r.visuals.clone();
        let mut slots = vec![];
        let base = r.frame_at(0).map(|f| f.bodies.len()).unwrap_or(0);
        for (di, d) in ds.iter().enumerate() {
            if d.size[0] <= 0.0 {
                continue;
            }
            for (si, s) in d.shapes.iter().enumerate() {
                let (surf, color) = match s.kind {
                    ObjKind::Disk => match &s.surf {
                        Some(m) => (Some(m.clone()), obj_rgb(ObjKind::Disk)),
                        // legacy saved results without a stored blade mesh fall back to the hub cylinder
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
                vis.push(Visual::Body {
                    id: (base + slots.len()) as i32,
                    comp: s.id,
                    shape: 4,
                    dims: [reach; 3],
                    offset: [0.0; 3],
                    color,
                    name: s.comp.clone(),
                    surf: Some(Arc::new(surf)),
                });
                slots.push(Slot::Shape(di, si));
            }
            for (pi, p) in d.probes3.iter().enumerate() {
                vis.push(Visual::Marker {
                    at: Anchor { body: (base + slots.len()) as i32, local: [0.0; 3] },
                    comp: p.id,
                    name: p.comp.clone(),
                    kind: '⌖',
                });
                slots.push(Slot::Probe(di, pi));
            }
        }
        self.cache.scene = Some((vis, slots));
    }

    /// The result's visuals, with the CFD objects and probes when they are shown (after [`Self::prepare`]).
    pub fn visuals<'a>(&'a self, r: &'a CaseResult) -> &'a [Visual] {
        match &self.cache.scene {
            Some((v, _)) if self.cfg.show && has_data(r) => v,
            _ => &r.visuals,
        }
    }

    /// Snapshot of the active CFD slice settings for thread-safe offline Render Export.
    pub fn slice_export_cfg(&self) -> SliceExportCfg {
        SliceExportCfg {
            slices: self.cfg.slices.clone(),
            slice_alpha: self.cfg.vis.slice_alpha,
            fixed: self.cfg.fixed,
            res: self.cfg.res.max(8),
        }
    }

    /// The flow of a domain frame on its grid (None: a 3D domain without volume output).
    fn grid(&mut self, d: &DomainViz, di: usize, fi: usize) -> Option<Rc<Grid>> {
        if fi == MEAN {
            return self.cache.mean_grids.entry(di).or_insert_with(|| Grid::mean_of(d).map(Rc::new)).clone();
        }
        if let Some((_, g)) = self.cache.grids.iter().find(|(k, _)| *k == (di, fi)) {
            return Some(g.clone());
        }
        let fr = &d.frames[fi];
        let g = Rc::new(if d.dim3 {
            Grid::from_vol(fr.vol.as_ref()?, fr.lo(d.axes), d.size, &d.extras)
        } else {
            Grid::from_plane(fr, d)
        });
        self.cache.grids.push(((di, fi), g.clone()));
        if self.cache.grids.len() > 6 {
            self.cache.grids.remove(0);
        }
        Some(g)
    }

    /// The output plane of a domain averaged over the second half of the run (None: no frames to average).
    fn mean_plane(&mut self, d: &DomainViz, di: usize) -> Option<Rc<FieldFrame>> {
        self.cache.mean_planes.entry(di).or_insert_with(|| cfd_view::mean_frame(d, None).map(Rc::new)).clone()
    }

    /// Run-wide range of a quantity over the fluid of all domains (the volumes where there are, else the planes).
    /// Decodes only the quantized field(s) required for `f` and scans frames in parallel with Rayon.
    fn range(&mut self, r: &CaseResult, f: VField, now: &[(usize, usize)]) -> (f32, f32) {
        let ds = domains(r);
        let extras = self.extras.clone();
        let extras = &extras;
        let signed = f.signed(extras);
        let mut acc = (f32::INFINITY, f32::NEG_INFINITY);
        let mut merge = |x: (f32, f32)| acc = (acc.0.min(x.0), acc.1.max(x.1));
        if self.cfg.fixed {
            if let Some(rg) = self.cache.ranges.get(&f) {
                return *rg;
            }
            for d in ds.iter().filter(|d| f.available(d, extras) && d.size[0] > 0.0) {
                // skip the start-up frame (impulsive start) when there are enough frames
                let skip = if d.frames.len() > 4 { 1 } else { 0 };
                let dom_mm = d.frames[skip..]
                    .par_iter()
                    .filter_map(|fr| match (&fr.vol, d.dim3) {
                        (Some(v), true) => vol_field_minmax(v, d.size, f, d, extras),
                        _ => {
                            let vals = plane_values(f, fr, d, extras);
                            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                            for (&x, &s) in vals.iter().zip(&fr.solid) {
                                if s < 128 && x.is_finite() {
                                    lo = lo.min(x);
                                    hi = hi.max(x);
                                }
                            }
                            lo.is_finite().then_some((lo, hi))
                        }
                    })
                    .reduce_with(|a, b| (a.0.min(b.0), a.1.max(b.1)));
                if let Some(mm) = dom_mm {
                    merge(mm);
                }
            }
        } else {
            for (di, fi) in now {
                let d = &ds[*di];
                if !f.available(d, extras) {
                    continue;
                }
                let fr = &d.frames[*fi];
                match (&fr.vol, d.dim3) {
                    (Some(v), true) => {
                        if let Some(mm) = vol_field_minmax(v, d.size, f, d, extras) {
                            merge(mm);
                        }
                    }
                    _ => {
                        let vals = plane_values(f, fr, d, extras);
                        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                        for (&x, &s) in vals.iter().zip(&fr.solid) {
                            if s < 128 && x.is_finite() {
                                lo = lo.min(x);
                                hi = hi.max(x);
                            }
                        }
                        if lo.is_finite() {
                            merge((lo, hi));
                        }
                    }
                }
            }
        }
        let rg = if !acc.0.is_finite() {
            (0.0, 1.0)
        } else if signed {
            let m = acc.0.abs().max(acc.1.abs()).max(1e-12);
            (-m, m)
        } else if acc.1 - acc.0 < 1e-12 {
            (acc.0, acc.0 + 1.0)
        } else {
            acc
        };
        if self.cfg.fixed {
            self.cache.ranges.insert(f, rg);
        }
        rg
    }

    /// Run-wide range of the surface pressure of the coupled FE surfaces over all frames.
    fn surf_range(&mut self, ds: &[DomainViz]) -> (f32, f32) {
        if let Some(rg) = self.cache.surf_range {
            return rg;
        }
        let mut acc = (f32::INFINITY, f32::NEG_INFINITY);
        for p in ds.iter().flat_map(|d| &d.frames).flat_map(|f| &f.surf_p).flat_map(|s| &s.p).filter(|p| p.is_finite())
        {
            acc = (acc.0.min(*p), acc.1.max(*p));
        }
        let rg = if acc.0.is_finite() && acc.1 > acc.0 {
            acc
        } else if acc.0.is_finite() {
            (acc.0 - 0.5, acc.0 + 0.5)
        } else {
            (0.0, 1.0)
        };
        self.cache.surf_range = Some(rg);
        rg
    }

    /// Range of a quantity in the fluid at the walls of the bodies: over the whole run (one color scale for the run) or
    /// the shown frames. None without solid blocks in the volume output.
    /// Reads only the required quantized field(s) at near-wall cells and parallelizes across frames with Rayon.
    fn wall_range(&mut self, r: &CaseResult, f: VField, now: &[(usize, usize)]) -> Option<(f32, f32)> {
        let ds = domains(r);
        let extras = self.extras.clone();
        let extras = &extras;
        let mut acc = (f32::INFINITY, f32::NEG_INFINITY);
        let mut merge_mm = |mm: (f32, f32)| acc = (acc.0.min(mm.0), acc.1.max(mm.1));
        let plane_wall_mm = |fr: &FieldFrame, d: &DomainViz| -> Option<(f32, f32)> {
            let g = Grid::from_plane(fr, d);
            let v = g.values(f, extras);
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for i in g.near_wall() {
                if v[i].is_finite() {
                    lo = lo.min(v[i]);
                    hi = hi.max(v[i]);
                }
            }
            lo.is_finite().then_some((lo, hi))
        };
        if self.cfg.fixed {
            if let Some(rg) = self.cache.wall_ranges.get(&f) {
                return *rg;
            }
            for d in ds.iter().filter(|d| f.available(d, extras) && d.size[0] > 0.0) {
                // skip the start-up (the pressure pulse of an impulsive start hits the walls in the first frames)
                let skip = if d.frames.len() > 4 { (d.frames.len() / 10).max(1) } else { 0 };
                let dom_mm = d.frames[skip..]
                    .par_iter()
                    .filter_map(|fr| match (&fr.vol, d.dim3) {
                        (Some(v), true) => vol_wall_minmax(v, d.size, f, d, extras),
                        (_, false) => plane_wall_mm(fr, d),
                        _ => None,
                    })
                    .reduce_with(|a, b| (a.0.min(b.0), a.1.max(b.1)));
                if let Some(mm) = dom_mm {
                    merge_mm(mm);
                }
            }
        } else {
            for (di, fi) in now {
                let d = &ds[*di];
                if !f.available(d, extras) {
                    continue;
                }
                let fr = &d.frames[*fi];
                let mm = match (&fr.vol, d.dim3) {
                    (Some(v), true) => vol_wall_minmax(v, d.size, f, d, extras),
                    (_, false) => plane_wall_mm(fr, d),
                    _ => None,
                };
                if let Some(mm) = mm {
                    merge_mm(mm);
                }
            }
        }
        let rg = acc.0.is_finite().then(|| {
            if f.signed(extras) {
                let m = acc.0.abs().max(acc.1.abs()).max(1e-12);
                (-m, m)
            } else if acc.1 - acc.0 < 1e-12 {
                (acc.0, acc.0 + 1.0)
            } else {
                acc
            }
        });
        if self.cfg.fixed {
            self.cache.wall_ranges.insert(f, rg);
        }
        rg
    }

    /// Cached free-surface liquid mesh shared between raster and live path-traced paths.
    /// Reuses an existing cached mesh whenever it was built with at least `max_tris` budget (or did not hit its cap).
    fn get_liquid_mesh(
        &mut self,
        d: &DomainViz,
        di: usize,
        fi: usize,
        liq_style: LiquidAppearance,
        max_tris: usize,
    ) -> Arc<CachedLiquidMesh> {
        let sph_res = if is_sph_domain(d) { self.cfg.sph_surface_res } else { 0 };
        let lkey: LiquidMeshKey = (di, fi, self.cfg.liquid_smooth, liq_style, sph_res);
        if let Some(existing) = self.cache.liquids.get(&lkey)
            && (existing.max_tris >= max_tris || existing.tris.len() < existing.max_tris)
        {
            return Arc::clone(existing);
        }
        let raw = extract_liquid_mesh(d, fi, self.cfg.liquid_smooth, liq_style, max_tris, sph_res).unwrap_or_default();
        self.cache.next_liquid_rev = self.cache.next_liquid_rev.wrapping_add(1).max(1);
        let cached = Arc::new(CachedLiquidMesh::from_mesh(raw, max_tris, self.cache.next_liquid_rev));
        self.cache.liquids.insert(lkey, Arc::clone(&cached));
        if self.cache.liquids.len() > 12 {
            self.cache.liquids.retain(|k, _| k.1 == fi);
        }
        cached
    }

    /// The fields of quantity `f` at the walls of the shown frames (domains without the quantity or without volume
    /// output have none).
    fn walls(&mut self, ds: &[DomainViz], f: VField, shown: &[(usize, usize)]) -> Arc<Vec<WallField>> {
        let key = (f, shown.to_vec());
        if let Some((k, w)) = &self.cache.walls
            && *k == key
        {
            return w.clone();
        }
        let extras = self.extras.clone();
        let mut ws = vec![];
        for (di, fi) in shown {
            let d = &ds[*di];
            if f.available(d, &extras)
                && let Some(g) = self.grid(d, *di, *fi)
            {
                ws.push(WallField::new(&g, f, &extras));
            }
        }
        let ws = Arc::new(ws);
        self.cache.walls = Some((key, ws.clone()));
        ws
    }

    /// Coloring of the bodies, rotors and flexible FE parts immersed in the shown frames by quantity `f` of the fluid on
    /// their surface: the rigid bodies point by point while they are drawn, the FE parts by node (the pressure on the
    /// FE surfaces of the detailed coupling as the fluid exerts it). Adds the legend.
    fn surface_colors(
        &mut self,
        r: &CaseResult,
        f: VField,
        shown: &[(usize, usize)],
        snap: &Snapshot,
        cm: &dyn Fn(f32) -> Color32,
        legends: &mut Vec<(String, f32, f32)>,
        out: &mut Frame,
    ) {
        let ds = domains(r);
        let walls = self.walls(ds, f, shown);
        let ibm_p = f == VField::Pressure && shown.iter().any(|(di, _)| !ds[*di].surfs.is_empty());
        if walls.is_empty() && !ibm_p {
            return;
        }
        // the color scale of the flow at the walls (the whole fluid when no body is voxelized), with the pressure the
        // fluid exerts on the FE surfaces of the detailed coupling
        let mut rg = match (self.wall_range(r, f, shown), ibm_p) {
            (Some(w), true) => {
                let s = self.surf_range(ds);
                (w.0.min(s.0), w.1.max(s.1))
            }
            (None, true) => self.surf_range(ds),
            (Some(w), false) => w,
            (None, false) => self.range(r, f, shown),
        };
        if f.signed(&self.extras) {
            let m = rg.0.abs().max(rg.1.abs());
            rg = (-m, m);
        }
        // flexible FE parts: the fluid at their nodes, the pressure of the detailed coupling where there is
        let max_id = shown
            .iter()
            .flat_map(|(di, _)| {
                ds[*di]
                    .shapes
                    .iter()
                    .flat_map(|s| s.nodes.iter())
                    .chain(ds[*di].surfs.iter().flat_map(|s| s.nodes.iter()))
            })
            .copied()
            .max()
            .unwrap_or(-1);
        if max_id >= 0 {
            let mut global = vec![f32::NAN; max_id as usize + 1];
            let mut any = false;
            for (di, fi) in shown {
                let d = &ds[*di];
                for n in d.shapes.iter().flat_map(|s| s.nodes.iter()).filter(|n| **n >= 0) {
                    let Some(x) = snap.nodes.get(*n as usize) else { continue };
                    let x = x.map(|c| c as f64);
                    if let Some(v) = walls.iter().find_map(|w| w.at(x, [0.0; 3])) {
                        global[*n as usize] = v;
                        any = true;
                    }
                }
                if f == VField::Pressure {
                    for (s, fp) in d.surfs.iter().zip(&d.frames[*fi].surf_p) {
                        for (n, p) in s.nodes.iter().zip(&fp.p) {
                            if *n >= 0 {
                                global[*n as usize] = *p;
                                any = true;
                            }
                        }
                    }
                }
            }
            if any {
                out.values = Some(NodeValues { global, range: rg, ..Default::default() });
            }
        }
        // rigid bodies: the CFD objects drawn as extra bodies (after the snapshot's own) and the wired bodies
        let mut bodies = std::collections::HashSet::new();
        if !walls.is_empty() {
            let base = snap.bodies.len() as i32;
            if let Some((_, slots)) = &self.cache.scene {
                for (k, slot) in slots.iter().enumerate() {
                    if let Slot::Shape(di, si) = *slot
                        && shown.iter().any(|x| x.0 == di)
                        && ds[di].shapes[si].kind != ObjKind::Disk
                    {
                        bodies.insert(base + k as i32);
                    }
                }
            }
            for (di, _) in shown {
                bodies.extend(ds[*di].shapes.iter().filter_map(|s| s.body));
            }
        }
        if !bodies.is_empty() {
            use std::hash::{Hash, Hasher};
            let step =
                walls.iter().flat_map(|w| (0..3).filter(|k| w.n[*k] > 1).map(|k| w.h[k])).fold(f64::INFINITY, f64::min);
            let lut: Vec<Color32> = (0..256).map(|i| cm(i as f32 / 255.0)).collect();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (f, shown, rg.0.to_bits(), rg.1.to_bits(), step.to_bits()).hash(&mut h);
            let mut ids: Vec<i32> = bodies.iter().copied().collect();
            ids.sort_unstable();
            ids.hash(&mut h);
            for c in [0, 128, 255] {
                lut[c].to_array().hash(&mut h);
            }
            let ws = walls.clone();
            out.paint = Some(BodyPaint {
                bodies,
                step: if step.is_finite() { step } else { 1.0 },
                color: Box::new(move |p, n| {
                    ws.iter()
                        .find_map(|w| w.at(p, n))
                        .filter(|v| v.is_finite())
                        .map(|v| lut[(norm_in(v, rg) * 255.0).round() as usize])
                }),
                key: h.finish(),
            });
        }
        if out.values.is_some() || out.paint.is_some() {
            legends.push(self.legend_entry(
                &format!("surface {}", f.name(&self.extras)),
                &f.unit(&self.extras),
                rg.0,
                rg.1,
            ));
            out.walls = Some((f, walls));
        }
    }

    /// The CFD part of the frame at the snapshot's time: object poses, domain outlines, slices, the volume, flow
    /// lines and particles. When `live_on` is true (Enhanced / Path traced presets), skips raster liquid extraction
    /// and shares the liquid mesh cache with `volume_media`.
    pub fn frame(
        &mut self,
        r: &CaseResult,
        snap: &Snapshot,
        t: f64,
        cm: &dyn Fn(f32) -> Color32,
        dark: bool,
        live_on: bool,
    ) -> Frame {
        self.last_live_on = live_on;
        let mut out = Frame::default();
        if !has_data(r) {
            return out;
        }
        let ds = domains(r);
        self.extras = collect_extras(ds);
        out.extras = self.extras.clone();
        let extras = self.extras.clone();
        let shown: Vec<(usize, usize)> = ds
            .iter()
            .enumerate()
            .filter(|(_, d)| d.size[0] > 0.0 && !d.frames.is_empty())
            .map(|(i, d)| (i, cfd_view::frame_at(d, t)))
            .collect();
        // extent of all boxes over the run (camera fit, ground grid)
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (di, _) in &shown {
            let d = &ds[*di];
            for fr in [&d.frames[0], d.frames.last().unwrap()] {
                let mut a = fr.lo(d.axes);
                let mut sz = d.size;
                if !d.dim3 && is_liquid_domain(d) && self.cfg.liquid_show {
                    let thick = volume::liquid_slab_thickness(d);
                    let ax = d.axes[2];
                    a[ax] = a[ax] + d.plane_at - 0.5 * thick;
                    sz[ax] = thick;
                }
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(a[k] + sz[k]);
                }
            }
        }
        if lo[0].is_finite() {
            out.bounds = Some((lo, hi));
        }
        if live_on && (self.cfg.volume.on || (self.cfg.liquid_show && ds.iter().any(is_liquid_domain))) {
            out.media = self.volume_media(ds, &shown);
        } else {
            self.cache.media = None;
        }
        let line_c = if dark { Color32::from_white_alpha(170) } else { Color32::from_black_alpha(150) };
        if self.cfg.show {
            self.objects(ds, &shown, snap, dark, &mut out);
        }
        // ranges of the quantities in use, in the order of their legends
        let mut used: Vec<VField> = vec![];
        let mut use_f = |f: VField| {
            if !used.contains(&f) {
                used.push(f);
            }
        };
        for s in self.cfg.slices.iter().filter(|s| s.on) {
            use_f(s.field);
        }
        if self.cfg.liquid_show && shown.iter().any(|(di, _)| is_liquid_domain(&ds[*di])) {
            if let Some(f) = self.cfg.liquid_color_by {
                use_f(f);
            }
        }
        let any_vol = shown.iter().any(|(di, _)| has_volume(&ds[*di]));
        // a hidden primary field needs no range or legend
        let vmode = if self.cfg.vis.primary { self.cfg.vol_mode } else { VolMode::None };
        if any_vol {
            match vmode {
                VolMode::Iso => {
                    use_f(self.cfg.vol_field);
                    if let Some(f) = self.cfg.iso_color {
                        use_f(f);
                    }
                }
                VolMode::Cloud => use_f(self.cfg.vol_field),
                VolMode::None => {}
            }
            if self.cfg.streams || self.cfg.arrows || self.cfg.particles {
                if let Some(f) = self.cfg.flow_color {
                    use_f(f);
                }
            }
        }
        let mut ranges: HashMap<VField, (f32, f32)> = HashMap::new();
        for f in &used {
            let rg = self.range(r, *f, &shown);
            ranges.insert(*f, rg);
        }
        self.last_ranges = ranges.clone();
        let solid_c = if dark { [70.0f32, 72.0, 78.0] } else { [150.0, 152.0, 158.0] };
        let shade = |c: Color32, sf: f32| -> Color32 {
            let mix = |a: u8, b: f32| (a as f32 * (1.0 - sf) + b * sf).round() as u8;
            Color32::from_rgb(mix(c.r(), solid_c[0]), mix(c.g(), solid_c[1]), mix(c.b(), solid_c[2]))
        };
        let res = self.cfg.res.max(8);
        let vis = self.cfg.vis;
        let lag_sc = self.cfg.lag_part_scalar;
        let lag_vmax: Option<(f32, f32)> = if self.cfg.lag_particles && self.cfg.lag_part_by_speed {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for (di, fi) in &shown {
                let d = &ds[*di];
                for pf in &d.frames[*fi].particles {
                    let is_liq_set =
                        d.part_sets.iter().find(|s| s.id == pf.set_id).is_some_and(|s| s.is_liquid) || d.is_sph;
                    if is_liq_set {
                        continue;
                    }
                    match lag_sc {
                        LagScalar::Speed => {
                            lo = 0.0;
                            for v in &pf.vel {
                                hi = hi.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                            }
                        }
                        LagScalar::Pressure | LagScalar::Temperature => {
                            let q = if lag_sc == LagScalar::Pressure { &pf.pressure } else { &pf.temp };
                            for &x in q.iter().filter(|x| x.is_finite()) {
                                lo = lo.min(x);
                                hi = hi.max(x);
                            }
                        }
                    }
                }
            }
            if lag_sc != LagScalar::Speed && lo.is_finite() && hi.is_finite() && hi <= lo {
                hi = lo + 1.0;
            }
            (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
        } else {
            None
        };
        // Cached per-particle SPH range fallback when coloring SPH particles by Speed / Pressure / Temperature
        let sph_part_range: Option<(VField, f32, f32)> = if self.cfg.liquid_show
            && self.cfg.sph_mode != SphVizMode::SurfaceOnly
            && let Some(cf) = self.cfg.liquid_color_by
            && matches!(cf, VField::Speed | VField::Pressure | VField::Temperature)
        {
            let (mut plo, mut phi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &(di, fi) in &shown {
                let d = &ds[di];
                let rg_opt = *self.cache.sph_part_ranges.entry((di, fi, cf)).or_insert_with(|| {
                    let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
                    for pf in &d.frames[fi].particles {
                        let is_liq_set =
                            d.part_sets.iter().find(|s| s.id == pf.set_id).is_some_and(|s| s.is_liquid) || d.is_sph;
                        if !is_liq_set {
                            continue;
                        }
                        match cf {
                            VField::Speed => {
                                for v in &pf.vel {
                                    let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                                    if sp.is_finite() {
                                        a = a.min(sp);
                                        b = b.max(sp);
                                    }
                                }
                            }
                            VField::Pressure => {
                                for &p in &pf.pressure {
                                    if p.is_finite() {
                                        a = a.min(p);
                                        b = b.max(p);
                                    }
                                }
                            }
                            VField::Temperature => {
                                for &tv in &pf.temp {
                                    if tv.is_finite() {
                                        a = a.min(tv);
                                        b = b.max(tv);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    (a.is_finite() && b > a).then_some((a, b))
                });
                if let Some((a, b)) = rg_opt {
                    plo = plo.min(a);
                    phi = phi.max(b);
                }
            }
            (plo.is_finite() && phi > plo).then_some((cf, if cf == VField::Speed { 0.0 } else { plo }, phi))
        } else {
            None
        };
        let mut any_lag_drawn = false;
        let mut any_sph_part_colored = false;
        for (di, fi) in shown.clone() {
            let d = &ds[di];
            let fr = &d.frames[fi];
            if self.cfg.subdomains {
                for (si, sd) in d.subdomains.iter().enumerate() {
                    let sz = [sd.hi[0] - sd.lo[0], sd.hi[1] - sd.lo[1], sd.hi[2] - sd.lo[2]];
                    if sz[0] <= 0.0 || sz[1] <= 0.0 || sz[2] <= 0.0 {
                        continue;
                    }
                    let c = super::viewkit::pal_for(si, dark);
                    let col = Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 210);
                    for (a, b) in box_edges(sd.lo, sz) {
                        out.lines.push((a, b, col));
                    }
                }
            }
            let grid = self.grid(d, di, fi);
            // ---- free-surface smooth translucent liquid surface (3D VOF/SPH + 2D extruded glass-tank slab)
            let mut has_liq_mesh = false;
            let liq_style = self.cfg.liquid_preset.unwrap_or(d.liquid_style);
            let want_liq_surface = self.cfg.liquid_show
                && is_liquid_domain(d)
                && (!is_sph_domain(d) || self.cfg.sph_mode != SphVizMode::GlossyParticles);
            if want_liq_surface {
                let sph_res = if is_sph_domain(d) { self.cfg.sph_surface_res } else { 0 };
                let lkey: LiquidMeshKey = (di, fi, self.cfg.liquid_smooth, liq_style, sph_res);
                if live_on {
                    // Live PT path already populated `self.cache.liquids` via `volume_media`; skip raster `out.liquids`.
                    has_liq_mesh = self.cache.liquids.get(&lkey).is_some_and(|m| !m.tris.is_empty());
                } else {
                    let mesh = self.get_liquid_mesh(d, di, fi, liq_style, 400_000);
                    if !mesh.tris.is_empty() {
                        has_liq_mesh = true;
                        let (field_colors, field_blend) = if let Some(cf) =
                            self.cfg.liquid_color_by.filter(|f| f.available(d, &extras))
                            && let Some(rg) = ranges
                                .get(&cf)
                                .copied()
                                .or_else(|| sph_part_range.filter(|r| r.0 == cf).map(|r| (r.1, r.2)))
                            && (!d.dim3
                                || grid.is_some()
                                || (cf == VField::Speed && mesh.speed.len() == mesh.verts.len()))
                        {
                            let probe: CmProbe = [cm(0.0), cm(0.5), cm(1.0)].map(|c| c.to_array());
                            let ckey: LiquidColKey = (lkey, cf, (rg.0.to_bits(), rg.1.to_bits()), probe);
                            let cols = self
                                .cache
                                .liquid_cols
                                .entry(ckey)
                                .or_insert_with(|| {
                                    if d.dim3
                                        && let Some(g) = grid.as_ref()
                                    {
                                        let vals = g.fluid(cf, &extras);
                                        let fallback_c = theme::info(dark);
                                        Arc::new(
                                            mesh.verts
                                                .iter()
                                                .map(|p| {
                                                    g.locate(*p)
                                                        .map(|l| cm(norm_in(g.at(&vals, l), rg)))
                                                        .unwrap_or(fallback_c)
                                                })
                                                .collect(),
                                        )
                                    } else if d.dim3 && cf == VField::Speed && mesh.speed.len() == mesh.verts.len() {
                                        Arc::new(mesh.speed.iter().map(|&s| cm(norm_in(s, rg))).collect())
                                    } else if !d.dim3 && fr.w >= 2 && fr.h >= 2 {
                                        let vals = plane_values(cf, fr, d, &extras);
                                        let solid: Vec<f32> = fr.solid.iter().map(|x| *x as f32 / 255.0).collect();
                                        let fluid = if solid.len() == vals.len() {
                                            fill_solids(&vals, &solid, fr.w, fr.h)
                                        } else {
                                            vals
                                        };
                                        let lo_p = fr.lo(d.axes);
                                        let [a0, a1, _] = d.axes;
                                        let (e0, e1) = (d.extent[0].max(1e-12), d.extent[1].max(1e-12));
                                        Arc::new(
                                            mesh.verts
                                                .iter()
                                                .map(|p| {
                                                    let x = ((p[a0] - lo_p[a0]) / e0 * fr.w as f64 - 0.5) as f32;
                                                    let y = ((p[a1] - lo_p[a1]) / e1 * fr.h as f64 - 0.5) as f32;
                                                    cm(norm_in(bilinear(&fluid, fr.w, fr.h, x, y), rg))
                                                })
                                                .collect(),
                                        )
                                    } else {
                                        Arc::new(Vec::new())
                                    }
                                })
                                .clone();
                            if self.cache.liquid_cols.len() > 12 {
                                self.cache.liquid_cols.retain(|k, _| k.0.1 == fi);
                            }
                            if cols.len() == mesh.verts.len() {
                                (cols, 0.78)
                            } else {
                                (Arc::clone(&self.cache.empty_cols), 0.0)
                            }
                        } else {
                            (Arc::clone(&self.cache.empty_cols), 0.0)
                        };
                        out.liquids.push(LiquidSurfaceSet {
                            verts: Arc::clone(&mesh.verts),
                            tris: Arc::clone(&mesh.tris),
                            normals: Arc::clone(&mesh.normals),
                            foam: Arc::clone(&mesh.foam),
                            field_colors,
                            style: liq_style,
                            opacity: self.cfg.liquid_opacity,
                            foam_strength: self.cfg.liquid_foam,
                            field_blend,
                            rev: mesh.rev,
                        });
                    }
                }
            }
            // ---- Lagrangian particles & SPH glossy liquid / splash droplets
            if !fr.particles.is_empty() {
                let (lag_lo, lag_hi) = lag_vmax.unwrap_or((0.0, 1.0));
                let lag_span = (lag_hi - lag_lo).max(1e-6);
                let box_max =
                    d.size.iter().cloned().fold(0.0_f64, f64::max).max(d.extent[0].max(d.extent[1])).max(1e-6);
                // Cached SPH liquid droplet batch: zero particle re-scan & zero clone on frozen frames
                let has_liq_pf = self.cfg.liquid_show
                    && self.cfg.sph_mode != SphVizMode::SurfaceOnly
                    && fr.particles.iter().any(|pf| {
                        d.is_sph || d.part_sets.iter().find(|s| s.id == pf.set_id).is_some_and(|s| s.is_liquid)
                    });
                if has_liq_pf {
                    let draw_mode = matches!(self.cfg.sph_mode, SphVizMode::SurfaceAndSplash if has_liq_mesh);
                    let cf = self.cfg.liquid_color_by;
                    let sph_rg = match cf {
                        Some(VField::Speed) => ranges
                            .get(&VField::Speed)
                            .copied()
                            .or_else(|| sph_part_range.filter(|r| r.0 == VField::Speed).map(|r| (r.1, r.2)))
                            .unwrap_or((0.0, 1.0)),
                        Some(VField::Pressure) => sph_part_range
                            .filter(|r| r.0 == VField::Pressure)
                            .map(|r| (r.1, r.2))
                            .or_else(|| ranges.get(&VField::Pressure).copied())
                            .unwrap_or((-1.0, 1.0)),
                        Some(VField::Temperature) => sph_part_range
                            .filter(|r| r.0 == VField::Temperature)
                            .map(|r| (r.1, r.2))
                            .or_else(|| ranges.get(&VField::Temperature).copied())
                            .unwrap_or((290.0, 310.0)),
                        Some(other) => ranges.get(&other).copied().unwrap_or((0.0, 1.0)),
                        None => (0.0, 1.0),
                    };
                    let probe: CmProbe =
                        if cf.is_some() { [cm(0.0), cm(0.5), cm(1.0)].map(|c| c.to_array()) } else { [[0; 4]; 3] };
                    let skey: SphSphereKey = (
                        di,
                        fi,
                        self.cfg.sph_mode,
                        has_liq_mesh,
                        liq_style,
                        cf,
                        (sph_rg.0.to_bits(), sph_rg.1.to_bits()),
                        if draw_mode { self.cfg.sph_splash_thresh.to_bits() } else { 0 },
                        self.cfg.lag_size_scale.to_bits(),
                        self.cfg.liquid_foam.to_bits(),
                        probe,
                    );
                    let batch = self
                        .cache
                        .sph_spheres
                        .entry(skey)
                        .or_insert_with(|| {
                            let sh = liq_style.shallow_rgb();
                            let fm = liq_style.foam_rgb();
                            let mut sphs: Vec<([f64; 3], f32, Color32)> = Vec::new();
                            for pf in &fr.particles {
                                let set_meta = d.part_sets.iter().find(|s| s.id == pf.set_id);
                                let is_liq_set = set_meta.is_some_and(|s| s.is_liquid) || d.is_sph;
                                if !is_liq_set {
                                    continue;
                                }
                                let base_d = if pf.eff_dx > 0.0 && pf.eff_dx.is_finite() {
                                    pf.eff_dx as f64
                                } else {
                                    set_meta
                                        .map(|s| s.diameter)
                                        .filter(|&v| v > 0.0)
                                        .or_else(|| (d.dx > 0.0).then_some(d.dx))
                                        .unwrap_or(0.014 * box_max)
                                };
                                let rad_scale = if draw_mode { 0.42 } else { 0.50 };
                                let rad =
                                    ((rad_scale * base_d * self.cfg.lag_size_scale as f64).max(0.002 * box_max)) as f32;
                                if !draw_mode {
                                    sphs.reserve(pf.pos.len());
                                }
                                for (k, pos) in pf.pos.iter().enumerate() {
                                    if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                                        continue;
                                    }
                                    let splash = pf.splash.get(k).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                                    if draw_mode && splash <= self.cfg.sph_splash_thresh {
                                        continue;
                                    }
                                    let p = [pos[0] as f64, pos[1] as f64, pos[2] as f64];
                                    let col = match cf {
                                        Some(VField::Speed) => {
                                            let sp = pf
                                                .vel
                                                .get(k)
                                                .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                                                .unwrap_or(0.0);
                                            cm(norm_in(sp, sph_rg))
                                        }
                                        Some(VField::Pressure) if !pf.pressure.is_empty() => {
                                            let pr = pf.pressure.get(k).copied().unwrap_or(0.0);
                                            cm(norm_in(pr, sph_rg))
                                        }
                                        Some(VField::Temperature) if !pf.temp.is_empty() => {
                                            let tv = pf.temp.get(k).copied().unwrap_or(300.0);
                                            cm(norm_in(tv, sph_rg))
                                        }
                                        Some(other) => {
                                            if let (Some(g), Some(&rg)) = (grid.as_ref(), ranges.get(&other))
                                                && let Some(l) = g.locate(p)
                                            {
                                                cm(norm_in(g.at(g.values(other, &extras), l), rg))
                                            } else {
                                                let t = (splash * self.cfg.liquid_foam).clamp(0.0, 1.0);
                                                let rgb = [0, 1, 2].map(|c| {
                                                    ((sh[c] * (1.0 - t) + fm[c] * t).clamp(0.0, 1.0) * 255.0).round()
                                                        as u8
                                                });
                                                Color32::from_rgb(rgb[0], rgb[1], rgb[2])
                                            }
                                        }
                                        None => {
                                            // Glossy optical liquid droplet tint: bulk shallow tint shifting to frothy whitewater foam on spray crests
                                            let t = if draw_mode {
                                                (0.35 + 0.65 * splash) * self.cfg.liquid_foam
                                            } else {
                                                splash * self.cfg.liquid_foam
                                            }
                                            .clamp(0.0, 1.0);
                                            let rgb = [0, 1, 2].map(|c| {
                                                ((sh[c] * (1.0 - t) + fm[c] * t).clamp(0.0, 1.0) * 255.0).round() as u8
                                            });
                                            Color32::from_rgb(rgb[0], rgb[1], rgb[2])
                                        }
                                    };
                                    sphs.push((p, rad, col));
                                }
                            }
                            Arc::new(sphs)
                        })
                        .clone();
                    if self.cache.sph_spheres.len() > 12 {
                        self.cache.sph_spheres.retain(|k, _| k.1 == fi);
                    }
                    if !batch.is_empty() {
                        if matches!(cf, Some(VField::Speed | VField::Pressure | VField::Temperature)) {
                            any_sph_part_colored = true;
                        }
                        out.sphere_batches.push(batch);
                    }
                }
                for (idx, pf) in fr.particles.iter().enumerate() {
                    let set_meta = d.part_sets.iter().find(|s| s.id == pf.set_id);
                    let is_liq_set = set_meta.is_some_and(|s| s.is_liquid) || d.is_sph;
                    if is_liq_set || !self.cfg.lag_particles {
                        continue;
                    }
                    let set_col = match set_meta {
                        Some(s) if d.part_sets.len() <= 2 => {
                            if s.coupled {
                                theme::warn(dark)
                            } else {
                                theme::success(dark)
                            }
                        }
                        _ => super::viewkit::pal_for(idx, dark),
                    };
                    // radius in world units: the physical radius (scaled), at least ~0.15 % of the box so that
                    // particles far smaller than the box stay visible
                    let world_r = set_meta
                        .filter(|s| self.cfg.lag_true_size && s.diameter > 0.0)
                        .map(|s| ((0.5 * s.diameter * self.cfg.lag_size_scale as f64).max(0.0015 * box_max)) as f32);
                    for (k, pos) in pf.pos.iter().enumerate() {
                        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                            continue;
                        }
                        let scalar = if !self.cfg.lag_part_by_speed {
                            None
                        } else {
                            match lag_sc {
                                LagScalar::Speed => {
                                    pf.vel.get(k).map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                                }
                                LagScalar::Pressure => pf.pressure.get(k).copied(),
                                LagScalar::Temperature => pf.temp.get(k).copied(),
                            }
                            .filter(|x| x.is_finite())
                        };
                        let col = match scalar {
                            Some(x) => cm(((x - lag_lo) / lag_span).clamp(0.0, 1.0)),
                            None => set_col,
                        };
                        let p = [pos[0] as f64, pos[1] as f64, pos[2] as f64];
                        if let Some(rad) = world_r {
                            out.spheres.push((p, rad, col));
                        } else {
                            out.dots.push((p, col, self.cfg.lag_part_size));
                        }
                        any_lag_drawn = true;
                    }
                }
            }
            // ---- slices
            let mean_on = self.cfg.mean && d.frames.len() > 2 && self.cfg.slices.iter().any(|s| s.on);
            let mean_fr = if mean_on { self.mean_plane(d, di) } else { None };
            let mean_grid = if mean_on { self.grid(d, di, MEAN) } else { None };
            for s in self.cfg.slices.clone().iter().filter(|s| s.on && s.field.available(d, &extras)) {
                let rg = ranges[&s.field];
                let plane = s.axis == SliceAxis::Plane || (!d.dim3 && s.axis == SliceAxis::Z);
                if plane {
                    let fr: &FieldFrame = mean_fr.as_deref().unwrap_or(fr);
                    let vals = plane_values(s.field, fr, d, &extras);
                    let (w, h) = (fr.w, fr.h);
                    if w < 2 || h < 2 || vals.len() != w * h {
                        continue;
                    }
                    let solid: Vec<f32> = fr.solid.iter().map(|x| *x as f32 / 255.0).collect();
                    // values of the fluid only (solids would smear into the colors at the walls)
                    let fluid: Vec<f32> = fill_solids(&vals, &solid, w, h);
                    let (nx, ny) = if w >= h { (res, (res * h / w).max(2)) } else { ((res * w / h).max(2), res) };
                    let world = plane_map(d, fr);
                    let mut verts = Vec::with_capacity(nx * ny);
                    let mut cols = Vec::with_capacity(nx * ny);
                    for j in 0..ny {
                        for i in 0..nx {
                            let (x, y) = (
                                i as f32 / (nx - 1) as f32 * w as f32 - 0.5,
                                j as f32 / (ny - 1) as f32 * h as f32 - 0.5,
                            );
                            let v = bilinear(&fluid, w, h, x, y);
                            let sf = bilinear(&solid, w, h, x, y);
                            verts.push(world(x, y));
                            cols.push(vis.slice_color(shade(cm(norm_in(v, rg)), sf)));
                        }
                    }
                    out.surfaces.push((verts, grid_tris(nx, ny), cols, false));
                    out.drawn.push(DrawnSlice { di, fi: if mean_fr.is_some() { MEAN } else { fi }, at: None, field: s.field });
                    self.plane_overlay(d, di, fi, line_c, &mut out);
                } else if let (Some(a), Some(g)) = (s.axis.axis(), mean_grid.as_ref().or(grid.as_ref())) {
                    if !d.dim3 {
                        continue;
                    }
                    let (b0, b1) = match a {
                        0 => (1, 2),
                        1 => (0, 2),
                        _ => (0, 1),
                    };
                    let ghi = g.hi();
                    let c = g.lo[a] + s.pos.clamp(0.0, 1.0) * (ghi[a] - g.lo[a]);
                    let (e0, e1) = (ghi[b0] - g.lo[b0], ghi[b1] - g.lo[b1]);
                    let (nx, ny) = if e0 >= e1 {
                        (res, ((res as f64 * e1 / e0) as usize).max(2))
                    } else {
                        (((res as f64 * e0 / e1) as usize).max(2), res)
                    };
                    let fluid = g.fluid(s.field, &extras);
                    let mut verts = Vec::with_capacity(nx * ny);
                    let mut cols = Vec::with_capacity(nx * ny);
                    for j in 0..ny {
                        for i in 0..nx {
                            let mut p = [0.0; 3];
                            p[a] = c;
                            p[b0] = g.lo[b0] + i as f64 / (nx - 1) as f64 * e0;
                            p[b1] = g.lo[b1] + j as f64 / (ny - 1) as f64 * e1;
                            let col = match g.locate(p) {
                                // inside a body: left open, the body's own surface shows instead of a gray cut
                                Some(l) if g.at(&g.solid, l) > 0.5 => Color32::TRANSPARENT,
                                Some(l) => vis.slice_color(shade(cm(norm_in(g.at(&fluid, l), rg)), g.at(&g.solid, l))),
                                None => Color32::TRANSPARENT,
                            };
                            verts.push(p);
                            cols.push(col);
                        }
                    }
                    out.surfaces.push((verts, grid_tris(nx, ny), cols, false));
                    out.drawn.push(DrawnSlice {
                        di,
                        fi: if mean_grid.is_some() { MEAN } else { fi },
                        at: Some((a, c)),
                        field: s.field,
                    });
                }
            }
            let Some(g) = grid else { continue };
            // ---- the volume
            let vf = self.cfg.vol_field;
            if vf.available(d, &extras) && vis.primary {
                match self.cfg.vol_mode {
                    VolMode::Iso => {
                        let is_phi = matches!(vf, VField::Extra(i) if extras.get(i as usize).is_some_and(|m| m.name == "fill fraction φ"));
                        let signed = vf.signed(&extras) && !is_phi;
                        let rg = ranges[&vf];
                        let fracs = iso_level_fractions(self.cfg.iso_levels, signed);
                        let icf = self.cfg.iso_color.filter(|f| f.available(d, &extras));
                        let probe: CmProbe = [cm(0.0), cm(0.5), cm(1.0)].map(|c| c.to_array());
                        let iso_fallback = super::viewkit::theme(dark).2;
                        let base_opacity = self.cfg.iso_opacity.clamp(0.15, 1.0);
                        let cache_limit = (self.cfg.iso_levels * 3).max(24);
                        for frac in fracs {
                            let level = if is_phi {
                                frac
                            } else {
                                rg.0 + frac * (rg.1 - rg.0)
                            };
                            let key = (di, fi, vf, level.to_bits());
                            let mesh = self
                                .cache
                                .iso
                                .entry(key)
                                .or_insert_with(|| {
                                    // no surface in the layers next to the bodies and the box faces: there the boundary layers
                                    // (the highest vorticity) would hide the wake as shells and sheets; keep full volume for VOF φ
                                    let vals = g.values(vf, &extras);
                                    if is_phi {
                                        Rc::new(isosurface(&g, vals, level))
                                    } else {
                                        let v = away_from_walls(&g, vals, if vf.signed(&extras) { 0.0 } else { rg.0 });
                                        Rc::new(isosurface(&g, &v, level))
                                    }
                                })
                                .clone();
                            if self.cache.iso.len() > cache_limit {
                                self.cache.iso.retain(|k, _| k.1 == fi);
                            }
                            let (verts, tris, nrm) = &*mesh;
                            let strength = if signed { (2.0 * frac - 1.0).abs() } else { frac };
                            let alpha_u8 = ((base_opacity * (0.50 + 0.50 * strength)).clamp(0.12, 1.0) * 255.0).round() as u8;
                            let ckey: IsoColKey = (
                                key,
                                icf,
                                icf.map_or((frac.to_bits(), 0), |f| (ranges[&f].0.to_bits(), ranges[&f].1.to_bits())),
                                alpha_u8,
                                probe,
                            );
                            let cols = self
                                .cache
                                .iso_cols
                                .entry(ckey)
                                .or_insert_with(|| {
                                    Rc::new(match icf {
                                        Some(cf) => {
                                            let crg = ranges[&cf];
                                            let v = g.values(cf, &extras);
                                            verts
                                                .iter()
                                                .map(|p| {
                                                    let c = g
                                                        .locate(*p)
                                                        .map(|l| cm(norm_in(g.at(v, l), crg)))
                                                        .unwrap_or(iso_fallback);
                                                    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha_u8)
                                                })
                                                .collect()
                                        }
                                        None => {
                                            let c = cm(frac);
                                            let ca = Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha_u8);
                                            vec![ca; verts.len()]
                                        }
                                    })
                                })
                                .clone();
                            if self.cache.iso_cols.len() > cache_limit {
                                self.cache.iso_cols.retain(|k, _| k.0.1 == fi);
                            }
                            out.meshes.push((verts.clone(), tris.clone(), (*cols).clone(), nrm.clone()));
                        }
                    }
                    VolMode::Cloud => {
                        let rg = ranges[&vf];
                        let v = g.values(vf, &extras);
                        let n = g.len();
                        let stride = ((n as f64 / 40_000.0).cbrt().ceil() as usize).max(1);
                        let m = rg.0.abs().max(rg.1.abs()).max(1e-30);
                        for k in (0..g.n[2]).step_by(stride) {
                            for j in (0..g.n[1]).step_by(stride) {
                                for i in (0..g.n[0]).step_by(stride) {
                                    let id = g.id(i, j, k);
                                    if g.solid[id] > 0.5 {
                                        continue;
                                    }
                                    let x = if vf.signed(&extras) { v[id].abs() / m } else { norm_in(v[id], rg) };
                                    if x < self.cfg.cloud_min {
                                        continue;
                                    }
                                    let a = self.cfg.cloud_alpha
                                        * (0.25
                                            + 0.75 * (x - self.cfg.cloud_min) / (1.0 - self.cfg.cloud_min).max(1e-3));
                                    let c = cm(norm_in(v[id], rg));
                                    out.dots.push((
                                        g.node(i, j, k),
                                        Color32::from_rgba_unmultiplied(
                                            c.r(),
                                            c.g(),
                                            c.b(),
                                            (a.clamp(0.0, 1.0) * 255.0) as u8,
                                        ),
                                        self.cfg.cloud_size,
                                    ));
                                }
                            }
                        }
                    }
                    VolMode::None => {}
                }
            }
            // ---- flow lines and particles
            let fcol = self.cfg.flow_color.filter(|f| f.available(d, &extras));
            let color_at = |p: [f64; 3], alpha: u8| -> Color32 {
                match (fcol, g.locate(p)) {
                    (Some(f), Some(l)) => {
                        let c = cm(norm_in(g.at(g.values(f, &extras), l), ranges[&f]));
                        Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
                    }
                    _ => line_c,
                }
            };
            let umax = if self.cfg.streams || self.cfg.arrows { g.umax() } else { 1.0 };
            if self.cfg.streams {
                let key = (di, fi, self.cfg.stream_n, self.cfg.stream_seed);
                let ls = self
                    .cache
                    .streams
                    .get_or_insert_with(
                        key,
                        || {
                            let face = upstream_face(&g);
                            let mut rng = Rng(0x2545_F491_4F6C_DD1D);
                            // seeds in a fixed order (one random stream), the lines traced in parallel
                            let seeds: Vec<[f64; 3]> = (0..self.cfg.stream_n)
                                .map(|_| seed_point(&g, self.cfg.stream_seed, face, &mut rng))
                                .collect();
                            let gr: &Grid = &g;
                            let lines: Vec<(Vec<[f64; 3]>, Vec<f32>)> = seeds
                                .into_par_iter()
                                .map(|s| streamline(gr, s, umax))
                                .filter(|(p, _)| p.len() > 4)
                                .collect();
                            Rc::new(lines)
                        },
                        |lines| {
                            lines
                                .iter()
                                .map(|(p, s)| {
                                    p.len() * std::mem::size_of::<[f64; 3]>()
                                        + s.len() * std::mem::size_of::<f32>()
                                        + 48
                                })
                                .sum::<usize>()
                                + 64
                        },
                    )
                    .clone();
                // colored segments between every third point, cached with the lines and the coloring they depend on
                let probe: CmProbe = [cm(0.0), cm(0.5), cm(1.0)].map(|c| c.to_array());
                let skey: StreamSegKey = (
                    key,
                    fcol,
                    fcol.map_or((0, 0), |f| (ranges[&f].0.to_bits(), ranges[&f].1.to_bits())),
                    line_c.to_array(),
                    probe,
                );
                let segs = self
                    .cache
                    .stream_segs
                    .get_or_insert_with(
                        skey,
                        || {
                            let mut v: Vec<([f64; 3], [f64; 3], Color32)> = Vec::new();
                            for (pts, _) in ls.iter() {
                                let mut prev: Option<[f64; 3]> = None;
                                for q in pts.iter().step_by(3) {
                                    if let Some(a) = prev {
                                        v.push((a, *q, color_at(a, 220)));
                                    }
                                    prev = Some(*q);
                                }
                            }
                            Rc::new(v)
                        },
                        |v| v.len() * std::mem::size_of::<([f64; 3], [f64; 3], Color32)>() + 64,
                    )
                    .clone();
                out.lines.extend(segs.iter().copied());
            }
            if self.cfg.arrows {
                let longest = (0..3).filter(|k| g.n[*k] > 1).map(|k| g.n[k] as f64 * g.h[k]).fold(0.0, f64::max);
                let sp = longest / self.cfg.arrows_n.max(2) as f64;
                let counts = [0, 1, 2]
                    .map(|k| if g.n[k] > 1 { ((g.n[k] as f64 * g.h[k] / sp).round() as usize).max(1) } else { 1 });
                for k in 0..counts[2] {
                    for j in 0..counts[1] {
                        for i in 0..counts[0] {
                            let idx = [i, j, k];
                            let p = [0, 1, 2].map(|a| {
                                if g.n[a] > 1 {
                                    g.lo[a] + (idx[a] as f64 + 0.5) * g.n[a] as f64 * g.h[a] / counts[a] as f64
                                } else {
                                    g.center()[a]
                                }
                            });
                            let Some(l) = g.locate(p) else { continue };
                            if g.at(&g.solid, l) > 0.5 {
                                continue;
                            }
                            let u = g.vel(l);
                            let s = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                            let len = 0.9 * sp * (s / umax) as f64 * self.cfg.arrows_scale as f64;
                            if len < 0.03 * sp {
                                continue;
                            }
                            let e = unit([u[0] as f64, u[1] as f64, u[2] as f64]);
                            let a0 = [0, 1, 2].map(|q| p[q] - 0.5 * len * e[q]);
                            let a1 = [0, 1, 2].map(|q| p[q] + 0.5 * len * e[q]);
                            let col = color_at(p, 230);
                            out.lines.push((a0, a1, col));
                            // head: four strokes back from the tip in two planes through the shaft
                            let ref_ax = if e[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                            let n1 = unit(cross(e, ref_ax));
                            let n2 = cross(e, n1);
                            let hl = 0.3 * len;
                            for nn in [n1, n2] {
                                for sg in [-1.0, 1.0] {
                                    out.lines.push((
                                        a1,
                                        [0, 1, 2].map(|q| a1[q] - hl * e[q] + sg * 0.4 * hl * nn[q]),
                                        col,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            if self.cfg.particles {
                let key = (di, self.cfg.part_n, self.cfg.part_seed);
                if self.cache.tracers.get(&di).is_none_or(|t| t.key != key) {
                    self.cache.tracers.insert(di, Tracers::new(key, d));
                }
                let tr = self.cache.tracers.get_mut(&di).unwrap();
                // a few milliseconds of tracing per frame of the view, the frame shown first
                let budget = if tr.out.len() <= fi { 40 } else { 12 };
                tr.advance(d, std::time::Instant::now() + std::time::Duration::from_millis(budget));
                if !tr.done {
                    let t = out.tracing.get_or_insert((tr.out.len(), d.frames.len()));
                    t.0 = t.0.min(tr.out.len());
                }
                if self.cfg.part_trail > 0 && fi < tr.out.len() {
                    // thin the trails of large particle counts so that the segment count stays bounded
                    let stride = (self.cfg.part_n * self.cfg.part_trail).div_ceil(MAX_TRAIL_SEGMENTS).max(1);
                    let cell = g.h.iter().copied().fold(0.0, f64::max);
                    let umax = g.umax_flow() as f64;
                    let plain = super::viewkit::theme(dark).1;
                    let len = self.cfg.part_trail;
                    let max_step = |j: usize| 2.0 * umax * (d.frames[j].t - d.frames[j - 1].t) + cell;
                    trail_segments(&tr.out, fi, len, stride, max_step, |a, b, age| {
                        let alpha = (200 * (len - age) / len) as u8;
                        let col = match fcol {
                            Some(_) => color_at(b, alpha),
                            None => Color32::from_rgba_unmultiplied(plain.r(), plain.g(), plain.b(), alpha),
                        };
                        out.lines.push((a, b, col));
                    });
                }
                if let Some(pos) = tr.out.get(fi) {
                    for q in pos.chunks_exact(3) {
                        if !q[0].is_finite() {
                            continue;
                        }
                        let p = [q[0] as f64, q[1] as f64, q[2] as f64];
                        let c = match fcol {
                            Some(_) => color_at(p, 255),
                            None => super::viewkit::theme(dark).1,
                        };
                        out.dots.push((p, c, self.cfg.part_size));
                    }
                }
            }
        }
        // legends
        let mut legends: Vec<(String, f32, f32)> = used
            .iter()
            .filter(|f| ranges.contains_key(f))
            .map(|f| self.legend_entry(&f.name(&self.extras), &f.unit(&self.extras), ranges[f].0, ranges[f].1))
            .collect();
        if any_sph_part_colored
            && let Some((cf, plo, phi)) = sph_part_range
            && !used.contains(&cf)
        {
            legends.push(self.legend_entry(&cf.name(&self.extras), &cf.unit(&self.extras), plo, phi));
        }
        if any_lag_drawn && let Some((lo, hi)) = lag_vmax {
            let name = format!("particle {}", lag_sc.label().to_lowercase());
            legends.push(self.legend_entry(&name, lag_sc.unit(), lo, hi));
        }
        if let Some(f) = self.cfg.surf_field.filter(|_| vis.primary) {
            self.surface_colors(r, f, &shown, snap, cm, &mut legends, &mut out);
        }
        if !legends.is_empty() {
            out.legend = Some(legends.remove(0));
            out.legends = legends;
        }
        out
    }

    /// The scalar volume and the liquid surfaces of the shown frames for the traced presets (rebuilt when the frames, the
    /// quantity or the transfer function change). Shares `self.cache.liquids` with the raster path.
    fn volume_media(&mut self, ds: &[DomainViz], shown: &[(usize, usize)]) -> Option<MediaInput> {
        use std::hash::{Hash, Hasher};
        let cands: Vec<(usize, usize)> = shown
            .iter()
            .copied()
            .filter(|&(di, fi)| ds[di].dim3 && ds[di].frames.get(fi).is_some_and(|f| f.vol.is_some()))
            .collect();
        let liq_cands: Vec<(usize, usize)> = if self.cfg.liquid_show {
            shown
                .iter()
                .copied()
                .filter(|&(di, _)| {
                    is_liquid_domain(&ds[di])
                        && (!is_sph_domain(&ds[di]) || self.cfg.sph_mode != SphVizMode::GlossyParticles)
                })
                .collect()
        } else {
            Vec::new()
        };
        if cands.is_empty() && liq_cands.is_empty() {
            return None;
        }
        let q_opt = self.cfg.volume.on.then(|| cfd_quantity(self.cfg.live_field, &self.extras)).flatten();
        let (shape, setting) = if let (Some(q), Some(&(d0, _))) = (&q_opt, cands.first()) {
            let sh = tf_shape(q, &ds[d0]);
            self.cfg.volume.follow(sh);
            (sh, self.cfg.volume.setting(VolumeChoice::Cfd(q.clone()), sh))
        } else {
            (TfShape::Magnitude, self.cfg.volume.setting(VolumeChoice::None, TfShape::Magnitude))
        };
        let key = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (
                ds.as_ptr() as usize,
                &cands,
                &liq_cands,
                self.cfg.volume.on,
                format!("{q_opt:?}"),
                self.cfg.volume.key(shape),
                self.cfg.liquid_show,
                self.cfg.liquid_preset,
                self.cfg.liquid_smooth,
                self.cfg.sph_mode,
                self.cfg.sph_surface_res,
            )
                .hash(&mut h);
            h.finish()
        };
        if let Some((k, m)) = &self.cache.media
            && *k == key
        {
            return m.clone();
        }
        let mut media = None;
        if let Some(q) = &q_opt {
            for &(di, fi) in &cands {
                if let Ok(g) = volume::cfd_volume(&ds[di], fi, q) {
                    media = render_panel::media_from_grid(g, tf_shape(q, &ds[di]), &setting).ok();
                    break;
                }
            }
        }
        // the liquid of free-surface domains (3D VOF/SPH + 2D extruded slab), reusing shared `self.cache.liquids`
        let abs_scale = if setting.liquid_absorption.is_finite() { setting.liquid_absorption.max(0.0) } else { 1.0 };
        for &(di, fi) in &liq_cands {
            let d = &ds[di];
            let style = self.cfg.liquid_preset.unwrap_or(d.liquid_style);
            let cached = self.get_liquid_mesh(d, di, fi, style, 2_000_000);
            if !cached.tris.is_empty() {
                let med = media.get_or_insert_with(|| render_panel::empty_media(abs_scale));
                med.liquid_absorption_scale = abs_scale;
                if med.liquids.is_empty() {
                    med.liquid_ior = style.ior();
                    med.liquid_absorption = style.absorption().map(|a| a * abs_scale);
                }
                med.liquids.push(cached.to_liquid_mesh());
            }
        }
        let out = media.map(|m| MediaInput { media: Arc::new(m), setting, key });
        self.cache.media = Some((key, out.clone()));
        out
    }

    /// Outlines of the boxes, actuator disks, and the poses of the objects and probes as extra bodies.
    fn objects(&self, ds: &[DomainViz], shown: &[(usize, usize)], snap: &Snapshot, dark: bool, out: &mut Frame) {
        if let Some((_, slots)) = &self.cache.scene {
            let mut s = snap.clone();
            let at = |di: usize| shown.iter().find(|x| x.0 == di).map(|x| &ds[di].frames[x.1]);
            for slot in slots {
                let p = match *slot {
                    Slot::Shape(di, si) => at(di).and_then(|fr| fr.poses.get(si)).map(|p| {
                        let (c, q) = pose(p);
                        [c[0], c[1], c[2], q[0], q[1], q[2], q[3]]
                    }),
                    Slot::Probe(di, pi) => at(di).map(|fr| {
                        let c = add(fr.lo(ds[di].axes), ds[di].probes3[pi].rel);
                        [c[0], c[1], c[2], 1.0, 0.0, 0.0, 0.0]
                    }),
                };
                // missing pose: far below the scene keeps the body indices aligned
                s.bodies.push(p.unwrap_or([0.0, 0.0, -1e9, 1.0, 0.0, 0.0, 0.0]));
            }
            out.snap = Some(s);
        }
        let c4 = |c: [u8; 4]| Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]);
        let box_c = c4(box_rgba(dark));
        for (di, fi) in shown {
            let d = &ds[*di];
            let fr = &d.frames[*fi];
            let mut box_lo = fr.lo(d.axes);
            let mut box_sz = d.size;
            if !d.dim3 && is_liquid_domain(d) && self.cfg.liquid_show {
                let thick = volume::liquid_slab_thickness(d);
                let ax = d.axes[2];
                box_lo[ax] = box_lo[ax] + d.plane_at - 0.5 * thick;
                box_sz[ax] = thick;
            }
            for (a, b) in box_edges(box_lo, box_sz) {
                out.lines.push((a, b, box_c));
            }
            // actuator disks: subtle swept-disk rim around the 3D blades (legacy results without a blade mesh keep the stick lines)
            let rim_c = c4(disk_rim_rgba(dark));
            for (si, sh) in d.shapes.iter().enumerate().filter(|(_, s)| s.kind == ObjKind::Disk) {
                let Some(p) = fr.poses.get(si) else { continue };
                let (c0, q) = pose(p);
                if sh.surf.is_some() {
                    for (a, b) in disk_rim(c0, q, sh.radius) {
                        out.lines.push((a, b, rim_c));
                    }
                } else {
                    for (a, b, blade) in disk_lines(c0, q, sh.radius, sh.hub, sh.blades) {
                        out.lines.push((a, b, c4(disk_rgba(blade))));
                    }
                }
            }
        }
    }

    /// In-plane arrows or streamlines on the output plane.
    fn plane_overlay(&mut self, d: &DomainViz, di: usize, fi: usize, line_c: Color32, out: &mut Frame) {
        let fr = &d.frames[fi];
        let (w, h) = (fr.w, fr.h);
        let world = plane_map(d, fr);
        match self.cfg.overlay {
            Overlay::Arrows => {
                let step = (w.max(h) / 28).max(2);
                let umax = fr.ua.iter().zip(&fr.ub).map(|(a, b)| a.hypot(*b)).fold(1e-12f32, f32::max);
                let len = step as f32 * 0.9;
                for j in (step / 2..h).step_by(step) {
                    for i in (step / 2..w).step_by(step) {
                        let n = j * w + i;
                        if fr.solid[n] > 100 {
                            continue;
                        }
                        let (a, b) = (fr.ua[n] / umax * len, fr.ub[n] / umax * len);
                        if a.hypot(b) < 0.15 {
                            continue;
                        }
                        let (x0, y0, x1, y1) =
                            (i as f32 - 0.5 * a, j as f32 - 0.5 * b, i as f32 + 0.5 * a, j as f32 + 0.5 * b);
                        out.lines.push((world(x0, y0), world(x1, y1), line_c));
                        let (ux, uy) = (a / a.hypot(b), b / a.hypot(b));
                        let hl = (0.3 * a.hypot(b)).min(0.35 * step as f32);
                        for sgn in [-1.0f32, 1.0] {
                            let (bx, by) = (x1 - hl * (ux - sgn * 0.5 * uy), y1 - hl * (uy + sgn * 0.5 * ux));
                            out.lines.push((world(x1, y1), world(bx, by), line_c));
                        }
                    }
                }
            }
            Overlay::Streamlines => {
                let ls = self.cache.plane_lines.get_or_insert_with(
                    (di, fi),
                    || cfd_view::streamlines(fr),
                    |lines| lines.iter().map(|l| l.len() * std::mem::size_of::<[f32; 2]>() + 24).sum::<usize>() + 64,
                );
                for l in ls.iter() {
                    let pts: Vec<[f64; 3]> = l.iter().step_by(2).chain(l.last()).map(|p| world(p[0], p[1])).collect();
                    for s in pts.windows(2) {
                        out.lines.push((s[0], s[1], line_c));
                    }
                }
            }
            Overlay::None => {}
        }
    }

    /// Read-out of the slice under the pointer (`p`: the world point under it).
    pub fn readout(&mut self, r: &CaseResult, fr3: &Frame, p: [f64; 3]) -> Option<String> {
        let ds = domains(r);
        let extras = &fr3.extras;
        let ax = ["x", "y", "z"];
        let u_m = self.unit_sel("m");
        let u_vel = self.unit_sel("m/s");
        let u_p = self.unit_sel("Pa");
        let u_t = self.unit_sel("K");
        for s in &fr3.drawn {
            let d = &ds[s.di];
            let mean_rc;
            let fr: &FieldFrame = if s.fi == MEAN {
                let Some(m) = self.mean_plane(d, s.di) else { continue };
                mean_rc = m;
                &mean_rc
            } else {
                &d.frames[s.fi]
            };
            let lo = fr.lo(d.axes);
            let tol = 1e-4 * d.size.iter().cloned().fold(0.0, f64::max).max(1e-9);
            let pos = format!(
                "{} · x = {} {}, y = {} {}, z = {} {}",
                d.comp,
                fmt2(u_m.v(p[0])),
                u_m.shown,
                fmt2(u_m.v(p[1])),
                u_m.shown,
                fmt2(u_m.v(p[2])),
                u_m.shown
            );
            match s.at {
                None => {
                    if (p[d.axes[2]] - lo[d.axes[2]] - d.plane_at).abs() > tol && d.dim3 {
                        continue;
                    }
                    let (xa, xb) = (p[d.axes[0]] - fr.origin[0], p[d.axes[1]] - fr.origin[1]);
                    if xa < -tol || xb < -tol || xa > d.extent[0] + tol || xb > d.extent[1] + tol {
                        continue;
                    }
                    let (x, y) =
                        ((xa / d.extent[0] * fr.w as f64 - 0.5) as f32, (xb / d.extent[1] * fr.h as f64 - 0.5) as f32);
                    let v = plane_values(s.field, fr, d, extras);
                    let b = |v: &[f32]| bilinear(v, fr.w, fr.h, x, y) as f64;
                    let native_u = s.field.unit(extras);
                    let field_line = if native_u.is_empty() || native_u == "-" {
                        format!("{} = {}", s.field.name(extras), fmt2(b(&v)))
                    } else {
                        let uf = self.unit_sel(&native_u);
                        format!("{} = {} {}", s.field.name(extras), fmt2(uf.v(b(&v))), uf.shown)
                    };
                    let un_str = if d.dim3 && fr.un.len() == fr.w * fr.h {
                        format!(", u_{} = {}", ax[d.axes[2]], fmt2(u_vel.v(b(&fr.un))))
                    } else {
                        String::new()
                    };
                    let mut text = format!(
                        "{pos}\n{field_line}\nu_{} = {}, u_{} = {}{} {}, p = {} {}",
                        ax[d.axes[0]],
                        fmt2(u_vel.v(b(&fr.ua))),
                        ax[d.axes[1]],
                        fmt2(u_vel.v(b(&fr.ub))),
                        un_str,
                        u_vel.shown,
                        fmt2(u_p.v(b(&fr.p))),
                        u_p.shown
                    );
                    if !fr.temp.is_empty() {
                        text += &format!(", T = {} {}", fmt2(u_t.v(b(&fr.temp))), u_t.shown);
                    }
                    let (i, j) =
                        ((x.round().max(0.0) as usize).min(fr.w - 1), (y.round().max(0.0) as usize).min(fr.h - 1));
                    if fr.solid[j * fr.w + i] > 127 {
                        text += "\n(solid)";
                    }
                    return Some(text);
                }
                Some((a, c)) => {
                    if (p[a] - c).abs() > tol {
                        continue;
                    }
                    let g = self.grid(d, s.di, s.fi)?;
                    let l = g.locate(p)?;
                    let u = g.vel(l);
                    let val = g.at(g.values(s.field, extras), l) as f64;
                    let native_u = s.field.unit(extras);
                    let field_line = if native_u.is_empty() || native_u == "-" {
                        format!("{} = {}", s.field.name(extras), fmt2(val))
                    } else {
                        let uf = self.unit_sel(&native_u);
                        format!("{} = {} {}", s.field.name(extras), fmt2(uf.v(val)), uf.shown)
                    };
                    let mut text = format!(
                        "{pos}\n{field_line}\nu = ({}, {}, {}) {}, p = {} {}",
                        fmt2(u_vel.v(u[0] as f64)),
                        fmt2(u_vel.v(u[1] as f64)),
                        fmt2(u_vel.v(u[2] as f64)),
                        u_vel.shown,
                        fmt2(u_p.v(g.at(&g.p, l) as f64)),
                        u_p.shown
                    );
                    if g.t.len() == g.len() {
                        text += &format!(", T = {} {}", fmt2(u_t.v(g.at(&g.t, l) as f64)), u_t.shown);
                    }
                    if g.at(&g.solid, l) > 0.5 {
                        text += "\n(solid)";
                    }
                    return Some(text);
                }
            }
        }
        // a point on the surface of a colored body: the quantity of the fluid there
        let (f, ws) = fr3.walls.as_ref()?;
        let w = ws.iter().find(|w| w.solid_at(p).is_some_and(|s| s > 0.05))?;
        let v = w.at(p, [0.0; 3])?;
        let native = f.unit(extras);
        let surf_line = if native.is_empty() || native == "-" {
            format!("{} on the surface = {}", f.name(extras), fmt2(v as f64))
        } else {
            let uf = self.unit_sel(&native);
            format!("{} on the surface = {} {}", f.name(extras), fmt2(uf.v(v as f64)), uf.shown)
        };
        Some(format!(
            "x = {} {}, y = {} {}, z = {} {}\n{surf_line}",
            fmt2(u_m.v(p[0])),
            u_m.shown,
            fmt2(u_m.v(p[1])),
            u_m.shown,
            fmt2(u_m.v(p[2])),
            u_m.shown
        ))
    }
}

/// Triangles of an nx × ny node grid (row-major).
fn grid_tris(nx: usize, ny: usize) -> Vec<[u32; 3]> {
    let mut tris = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let k = (j * nx + i) as u32;
            let (a, b, c, e) = (k, k + 1, k + nx as u32 + 1, k + nx as u32);
            tris.push([a, b, c]);
            tris.push([a, c, e]);
        }
    }
    tris
}

/// Plane values with the solid pixels replaced by the mean of their fluid neighbors (a few sweeps), so that
/// interpolation next to walls keeps the fluid's colors.
fn fill_solids(v: &[f32], solid: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = v.to_vec();
    let mut known: Vec<bool> = solid.iter().map(|s| *s < 0.5).collect();
    for _ in 0..3 {
        let mut next = known.clone();
        for j in 0..h {
            for i in 0..w {
                let n = j * w + i;
                if known[n] {
                    continue;
                }
                let (mut s, mut c) = (0.0f32, 0);
                for (di, dj) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    let (x, y) = (i as i64 + di, j as i64 + dj);
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && known[y as usize * w + x as usize] {
                        s += out[y as usize * w + x as usize];
                        c += 1;
                    }
                }
                if c > 0 {
                    out[n] = s / c as f32;
                    next[n] = true;
                }
            }
        }
        known = next;
    }
    out
}

/// Grid values with the solid blocks replaced by the mean of their fluid neighbors (two sweeps).
fn fill_solids_3d(g: &Grid, v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    let mut known: Vec<bool> = g.solid.iter().map(|s| *s < 0.5).collect();
    if known.iter().all(|k| *k) {
        return out;
    }
    let n = g.n;
    for _ in 0..2 {
        let mut next = known.clone();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let id = g.id(i, j, k);
                    if known[id] {
                        continue;
                    }
                    let (mut s, mut c) = (0.0f32, 0);
                    let q = [i as i64, j as i64, k as i64];
                    for a in 0..3 {
                        for sg in [-1i64, 1] {
                            let mut r = q;
                            r[a] += sg;
                            if r.iter().zip(&n).all(|(x, m)| *x >= 0 && (*x as usize) < *m) {
                                let o = g.id(r[0] as usize, r[1] as usize, r[2] as usize);
                                if known[o] {
                                    s += out[o];
                                    c += 1;
                                }
                            }
                        }
                    }
                    if c > 0 {
                        out[id] = s / c as f32;
                        next[id] = true;
                    }
                }
            }
        }
        known = next;
    }
    out
}

/// World point of plane pixel coordinates (i, j at pixel centers, fractional) of a frame.
fn plane_map(d: &DomainViz, fr: &FieldFrame) -> impl Fn(f32, f32) -> [f64; 3] {
    let lo = fr.lo(d.axes);
    let (axes, ext, at) = (d.axes, d.extent, d.plane_at);
    let (w, h) = (fr.w as f64, fr.h as f64);
    move |i: f32, j: f32| {
        let mut p = lo;
        p[axes[0]] += ((i as f64 + 0.5) / w).clamp(0.0, 1.0) * ext[0];
        p[axes[1]] += ((j as f64 + 0.5) / h).clamp(0.0, 1.0) * ext[1];
        p[axes[2]] += at;
        p
    }
}

fn is_liquid_domain(d: &DomainViz) -> bool {
    d.free_surface || d.is_sph || d.part_sets.iter().any(|p| p.is_liquid)
}

fn is_sph_domain(d: &DomainViz) -> bool {
    d.is_sph || d.part_sets.iter().any(|p| p.is_liquid)
}

/// Evaluates vorticity magnitude or Q-criterion at grid cell `(i, j, m)` directly from quantized velocity fields
/// without allocating full decoded volumes.
#[inline]
fn vol_vel_invariant_at(v: &VolFrame, h: [f64; 3], i: usize, j: usize, m: usize, want_q: bool) -> f32 {
    let n = v.n;
    let id_of = |a: usize, b: usize, c: usize| (c * n[1] + b) * n[0] + a;
    let u = [&v.ux, &v.uy, &v.uz];
    let diff = |comp: usize, axis: usize| -> f64 {
        if n[axis] < 2 {
            return 0.0;
        }
        let mut lo = [i, j, m];
        let mut hi = [i, j, m];
        lo[axis] = lo[axis].saturating_sub(1);
        hi[axis] = (hi[axis] + 1).min(n[axis] - 1);
        let dist = ((hi[axis] - lo[axis]) as f64 * h[axis]).max(1e-12);
        (u[comp].get(id_of(hi[0], hi[1], hi[2])) - u[comp].get(id_of(lo[0], lo[1], lo[2]))) as f64 / dist
    };
    if want_q {
        let jm = [
            [diff(0, 0), diff(0, 1), diff(0, 2)],
            [diff(1, 0), diff(1, 1), diff(1, 2)],
            [diff(2, 0), diff(2, 1), diff(2, 2)],
        ];
        let (mut s2, mut w2) = (0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                let s = 0.5 * (jm[a][b] + jm[b][a]);
                let w = 0.5 * (jm[a][b] - jm[b][a]);
                s2 += s * s;
                w2 += w * w;
            }
        }
        (0.5 * (w2 - s2)) as f32
    } else {
        let wx = diff(2, 1) - diff(1, 2);
        let wy = diff(0, 2) - diff(2, 0);
        let wz = diff(1, 0) - diff(0, 1);
        (wx * wx + wy * wy + wz * wz).sqrt() as f32
    }
}

/// Finite `(min, max)` of quantity `f` over non-solid cells of a quantized 3D `VolFrame`, decoding only the field(s)
/// required by `f` with zero temporary volume allocations.
fn vol_field_minmax(
    v: &VolFrame,
    size: [f64; 3],
    f: VField,
    d: &DomainViz,
    extras: &[ExtraMeta],
) -> Option<(f32, f32)> {
    let n = v.n;
    let nn = n[0] * n[1] * n[2];
    if nn == 0 {
        return None;
    }
    let is_fluid = |i: usize| v.solid.get(i).is_none_or(|&s| s < 128);
    let qf_minmax = |qf: &QField| -> Option<(f32, f32)> {
        if qf.len() != nn {
            return None;
        }
        let s = (qf.hi - qf.lo) / 65535.0;
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for (i, &q) in qf.q.iter().enumerate() {
            if is_fluid(i) {
                let val = qf.lo + q as f32 * s;
                if val.is_finite() {
                    lo = lo.min(val);
                    hi = hi.max(val);
                }
            }
        }
        lo.is_finite().then_some((lo, hi))
    };
    match f {
        VField::Ux => qf_minmax(&v.ux),
        VField::Uy => qf_minmax(&v.uy),
        VField::Uz => qf_minmax(&v.uz),
        VField::Pressure => qf_minmax(&v.p),
        VField::Temperature => qf_minmax(&v.temp),
        VField::Extra(_) => extra_index(f, d, extras).and_then(|k| v.extra.get(k)).and_then(qf_minmax),
        VField::Speed => {
            if v.ux.len() != nn || v.uy.len() != nn || v.uz.len() != nn {
                return None;
            }
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for i in 0..nn {
                if is_fluid(i) {
                    let (ux, uy, uz) = (v.ux.get(i), v.uy.get(i), v.uz.get(i));
                    let sp = (ux * ux + uy * uy + uz * uz).sqrt();
                    if sp.is_finite() {
                        lo = lo.min(sp);
                        hi = hi.max(sp);
                    }
                }
            }
            lo.is_finite().then_some((lo, hi))
        }
        VField::Vorticity | VField::QCriterion => {
            if v.ux.len() != nn || v.uy.len() != nn || v.uz.len() != nn {
                return None;
            }
            let want_q = matches!(f, VField::QCriterion);
            let h = [0, 1, 2].map(|k| size[k] / n[k].max(1) as f64);
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for m in 0..n[2] {
                for j in 0..n[1] {
                    let row = (m * n[1] + j) * n[0];
                    for i in 0..n[0] {
                        if !is_fluid(row + i) {
                            continue;
                        }
                        let val = vol_vel_invariant_at(v, h, i, j, m, want_q);
                        if val.is_finite() {
                            lo = lo.min(val);
                            hi = hi.max(val);
                        }
                    }
                }
            }
            lo.is_finite().then_some((lo, hi))
        }
    }
}

/// Finite `(min, max)` of quantity `f` at fluid cells adjacent to solid walls in a quantized 3D `VolFrame`.
fn vol_wall_minmax(v: &VolFrame, size: [f64; 3], f: VField, d: &DomainViz, extras: &[ExtraMeta]) -> Option<(f32, f32)> {
    let n = v.n;
    let nn = n[0] * n[1] * n[2];
    if nn == 0 || v.solid.len() != nn || !v.solid.iter().any(|&s| s >= 128) {
        return None;
    }
    let id_of = |i: usize, j: usize, k: usize| (k * n[1] + j) * n[0] + i;
    let is_solid = |i: usize, j: usize, k: usize| v.solid[id_of(i, j, k)] >= 128;
    let h = [0, 1, 2].map(|k| size[k] / n[k].max(1) as f64);
    let extra_qf = extra_index(f, d, extras).and_then(|k| v.extra.get(k));
    // Verify required quantized buffers exist before scanning.
    match f {
        VField::Ux if v.ux.len() != nn => return None,
        VField::Uy if v.uy.len() != nn => return None,
        VField::Uz if v.uz.len() != nn => return None,
        VField::Pressure if v.p.len() != nn => return None,
        VField::Temperature if v.temp.len() != nn => return None,
        VField::Extra(_) if extra_qf.is_none_or(|q| q.len() != nn) => return None,
        VField::Speed | VField::Vorticity | VField::QCriterion
            if v.ux.len() != nn || v.uy.len() != nn || v.uz.len() != nn =>
        {
            return None;
        }
        _ => {}
    }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let id = id_of(i, j, k);
                if v.solid[id] >= 128 {
                    continue;
                }
                let touches = (i > 0 && is_solid(i - 1, j, k))
                    || (i + 1 < n[0] && is_solid(i + 1, j, k))
                    || (j > 0 && is_solid(i, j - 1, k))
                    || (j + 1 < n[1] && is_solid(i, j + 1, k))
                    || (k > 0 && is_solid(i, j, k - 1))
                    || (k + 1 < n[2] && is_solid(i, j, k + 1));
                if !touches {
                    continue;
                }
                let val = match f {
                    VField::Ux => v.ux.get(id),
                    VField::Uy => v.uy.get(id),
                    VField::Uz => v.uz.get(id),
                    VField::Pressure => v.p.get(id),
                    VField::Temperature => v.temp.get(id),
                    VField::Extra(_) => extra_qf.map_or(0.0, |q| q.get(id)),
                    VField::Speed => {
                        let (ux, uy, uz) = (v.ux.get(id), v.uy.get(id), v.uz.get(id));
                        (ux * ux + uy * uy + uz * uz).sqrt()
                    }
                    VField::Vorticity => vol_vel_invariant_at(v, h, i, j, k, false),
                    VField::QCriterion => vol_vel_invariant_at(v, h, i, j, k, true),
                };
                if val.is_finite() {
                    lo = lo.min(val);
                    hi = hi.max(val);
                }
            }
        }
    }
    lo.is_finite().then_some((lo, hi))
}

/// Extracts a smooth closed [`volume::LiquidMesh`] for a 3D or 2D free-surface (VOF or SPH) domain frame.
fn extract_liquid_mesh(
    d: &DomainViz,
    fi: usize,
    smooth: usize,
    style: LiquidAppearance,
    max_tris: usize,
    sph_surface_res: u32,
) -> Option<volume::LiquidMesh> {
    if d.dim3 {
        if is_sph_domain(d)
            && sph_surface_res > 0
            && let Some((phi, speed)) = volume::sph_color_field(d, fi, sph_surface_res)
        {
            let m = volume::liquid_surface_with(&phi, 0.5, max_tris, smooth, Some(&speed), style);
            return (!m.tris.is_empty()).then_some(m);
        }
        if let Ok(phi) = volume::cfd_volume(d, fi, &CfdQuantity::Extra("phi".into())) {
            let speed = volume::cfd_volume(d, fi, &CfdQuantity::Speed).ok();
            let m = volume::liquid_surface_with(&phi, 0.5, max_tris, smooth, speed.as_ref(), style);
            return (!m.tris.is_empty()).then_some(m);
        }
        if is_sph_domain(d) {
            let res = if sph_surface_res > 0 { sph_surface_res } else { 72 };
            if let Some((phi, speed)) = volume::sph_color_field(d, fi, res) {
                let m = volume::liquid_surface_with(&phi, 0.5, max_tris, smooth, Some(&speed), style);
                return (!m.tris.is_empty()).then_some(m);
            }
        }
        None
    } else {
        let (phi, speed) = volume::build_2d_liquid_grids(d, fi, sph_surface_res)?;
        let m = volume::liquid_surface_with(&phi, 0.5, max_tris, smooth, Some(&speed), style);
        (!m.tris.is_empty()).then_some(m)
    }
}

/// Thread-safe snapshot of the 3D CFD slice configuration used by offline Render Export.
#[derive(Clone, Debug)]
pub struct SliceExportCfg {
    pub slices: Vec<SliceCfg>,
    pub slice_alpha: f32,
    pub fixed: bool,
    pub res: usize,
}

impl SliceExportCfg {
    pub fn active_count(&self) -> usize {
        self.slices.iter().filter(|s| s.on).count()
    }
}

/// Computes the scalar range of `f` across CFD domains `ds` either run-wide (`fixed == true`) or for
/// the active `(domain, frame)` pairs `now`.
fn slice_field_range(
    ds: &[DomainViz],
    extras: &[ExtraMeta],
    f: VField,
    fixed: bool,
    now: &[(usize, usize)],
) -> (f32, f32) {
    let signed = f.signed(extras);
    let mut acc = (f32::INFINITY, f32::NEG_INFINITY);
    let mut merge = |x: (f32, f32)| acc = (acc.0.min(x.0), acc.1.max(x.1));
    if fixed {
        for d in ds.iter().filter(|d| f.available(d, extras) && d.size[0] > 0.0) {
            let skip = if d.frames.len() > 4 { 1 } else { 0 };
            let dom_mm = d.frames[skip..]
                .par_iter()
                .filter_map(|fr| match (&fr.vol, d.dim3) {
                    (Some(v), true) => vol_field_minmax(v, d.size, f, d, extras),
                    _ => {
                        let vals = plane_values(f, fr, d, extras);
                        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                        for (&x, &s) in vals.iter().zip(&fr.solid) {
                            if s < 128 && x.is_finite() {
                                lo = lo.min(x);
                                hi = hi.max(x);
                            }
                        }
                        lo.is_finite().then_some((lo, hi))
                    }
                })
                .reduce_with(|a, b| (a.0.min(b.0), a.1.max(b.1)));
            if let Some(mm) = dom_mm {
                merge(mm);
            }
        }
    } else {
        for &(di, fi) in now {
            let d = &ds[di];
            if !f.available(d, extras) {
                continue;
            }
            let fr = &d.frames[fi];
            match (&fr.vol, d.dim3) {
                (Some(v), true) => {
                    if let Some(mm) = vol_field_minmax(v, d.size, f, d, extras) {
                        merge(mm);
                    }
                }
                _ => {
                    let vals = plane_values(f, fr, d, extras);
                    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                    for (&x, &s) in vals.iter().zip(&fr.solid) {
                        if s < 128 && x.is_finite() {
                            lo = lo.min(x);
                            hi = hi.max(x);
                        }
                    }
                    if lo.is_finite() {
                        merge((lo, hi));
                    }
                }
            }
        }
    }
    if !acc.0.is_finite() {
        (0.0, 1.0)
    } else if signed {
        let m = acc.0.abs().max(acc.1.abs()).max(1e-12);
        (-m, m)
    } else if acc.1 - acc.0 < 1e-12 {
        (acc.0, acc.0 + 1.0)
    } else {
        acc
    }
}

/// Builds a thread-safe per-frame CFD flow slice provider for offline Render Export.
///
/// Mirrors the Animation viewer's `Cfd3d::frame` slice extraction (2D plane slices and 3D X/Y/Z
/// volume cuts, solid-wall masking, opacity, colormap, and optional run-wide fixed color scale)
/// without blocking the UI thread or holding non-`Send` caches.
pub fn build_export_slice_provider(
    cfd: Arc<omp::cfd::viz::CfdViz>,
    cfg: SliceExportCfg,
    cmap: omp::colormap::Colormap,
    dark: bool,
) -> Arc<dyn Fn(usize, &Snapshot) -> Vec<omp::render::scene::SurfaceSet> + Send + Sync> {
    let active_slices: Vec<SliceCfg> = cfg.slices.into_iter().filter(|s| s.on).collect();
    let fixed_ranges: Arc<std::sync::OnceLock<HashMap<VField, (f32, f32)>>> = Arc::new(std::sync::OnceLock::new());
    let vis = super::viewkit::FieldVis { primary: true, slice_alpha: cfg.slice_alpha };
    let res = cfg.res.max(8);
    let fixed = cfg.fixed;
    Arc::new(move |_frame: usize, snap: &Snapshot| -> Vec<omp::render::scene::SurfaceSet> {
        if active_slices.is_empty() || cfd.domains.is_empty() {
            return Vec::new();
        }
        let ds = cfd.domains.as_slice();
        let extras = collect_extras(ds);
        let shown: Vec<(usize, usize)> = ds
            .iter()
            .enumerate()
            .filter(|(_, d)| d.size[0] > 0.0 && !d.frames.is_empty())
            .map(|(i, d)| (i, cfd_view::frame_at(d, snap.t)))
            .collect();
        if shown.is_empty() {
            return Vec::new();
        }
        let mut used: Vec<VField> = Vec::new();
        for s in &active_slices {
            if !used.contains(&s.field) {
                used.push(s.field);
            }
        }
        let ranges_ref: &HashMap<VField, (f32, f32)>;
        let frame_ranges: HashMap<VField, (f32, f32)>;
        if fixed {
            ranges_ref = fixed_ranges
                .get_or_init(|| used.iter().map(|&f| (f, slice_field_range(ds, &extras, f, true, &[]))).collect());
        } else {
            frame_ranges = used.iter().map(|&f| (f, slice_field_range(ds, &extras, f, false, &shown))).collect();
            ranges_ref = &frame_ranges;
        }
        let solid_c = if dark { [70.0f32, 72.0, 78.0] } else { [150.0, 152.0, 158.0] };
        let shade = |c: Color32, sf: f32| -> Color32 {
            let mix = |a: u8, b: f32| (a as f32 * (1.0 - sf) + b * sf).round() as u8;
            Color32::from_rgb(mix(c.r(), solid_c[0]), mix(c.g(), solid_c[1]), mix(c.b(), solid_c[2]))
        };
        let cm = |t: f32| super::view3d::View3D::eval_colormap(cmap, t);
        let mut out: Vec<omp::render::scene::SurfaceSet> = Vec::new();
        for &(di, fi) in &shown {
            let d = &ds[di];
            let fr = &d.frames[fi];
            let mut grid_3d: Option<Grid> = None;
            let mut grid_loaded = false;
            for s in active_slices.iter().filter(|s| s.field.available(d, &extras)) {
                let Some(&rg) = ranges_ref.get(&s.field) else { continue };
                let plane = s.axis == SliceAxis::Plane || (!d.dim3 && s.axis == SliceAxis::Z);
                if plane {
                    let vals = plane_values(s.field, fr, d, &extras);
                    let (w, h) = (fr.w, fr.h);
                    if w < 2 || h < 2 || vals.len() != w * h {
                        continue;
                    }
                    let solid: Vec<f32> = fr.solid.iter().map(|x| *x as f32 / 255.0).collect();
                    let fluid: Vec<f32> = fill_solids(&vals, &solid, w, h);
                    let (nx, ny) = if w >= h { (res, (res * h / w).max(2)) } else { ((res * w / h).max(2), res) };
                    let world = plane_map(d, fr);
                    let mut verts = Vec::with_capacity(nx * ny);
                    let mut cols = Vec::with_capacity(nx * ny);
                    for j in 0..ny {
                        for i in 0..nx {
                            let (x, y) = (
                                i as f32 / (nx - 1) as f32 * w as f32 - 0.5,
                                j as f32 / (ny - 1) as f32 * h as f32 - 0.5,
                            );
                            let v = bilinear(&fluid, w, h, x, y);
                            let sf = bilinear(&solid, w, h, x, y);
                            verts.push(world(x, y));
                            cols.push(vis.slice_color(shade(cm(norm_in(v, rg)), sf)));
                        }
                    }
                    out.push((verts, grid_tris(nx, ny), cols, false));
                } else if let Some(a) = s.axis.axis() {
                    if !d.dim3 {
                        continue;
                    }
                    if !grid_loaded {
                        grid_loaded = true;
                        grid_3d = fr.vol.as_ref().map(|v| Grid::from_vol(v, fr.lo(d.axes), d.size, &extras));
                    }
                    let Some(g) = grid_3d.as_ref() else { continue };
                    let (b0, b1) = match a {
                        0 => (1, 2),
                        1 => (0, 2),
                        _ => (0, 1),
                    };
                    let ghi = g.hi();
                    let c = g.lo[a] + s.pos.clamp(0.0, 1.0) * (ghi[a] - g.lo[a]);
                    let (e0, e1) = (ghi[b0] - g.lo[b0], ghi[b1] - g.lo[b1]);
                    let (nx, ny) = if e0 >= e1 {
                        (res, ((res as f64 * e1 / e0) as usize).max(2))
                    } else {
                        (((res as f64 * e0 / e1) as usize).max(2), res)
                    };
                    let fluid = g.fluid(s.field, &extras);
                    let mut verts = Vec::with_capacity(nx * ny);
                    let mut cols = Vec::with_capacity(nx * ny);
                    for j in 0..ny {
                        for i in 0..nx {
                            let mut p = [0.0; 3];
                            p[a] = c;
                            p[b0] = g.lo[b0] + i as f64 / (nx - 1) as f64 * e0;
                            p[b1] = g.lo[b1] + j as f64 / (ny - 1) as f64 * e1;
                            let col = match g.locate(p) {
                                Some(l) if g.at(&g.solid, l) > 0.5 => Color32::TRANSPARENT,
                                Some(l) => vis.slice_color(shade(cm(norm_in(g.at(&fluid, l), rg)), g.at(&g.solid, l))),
                                None => Color32::TRANSPARENT,
                            };
                            verts.push(p);
                            cols.push(col);
                        }
                    }
                    out.push((verts, grid_tris(nx, ny), cols, false));
                }
            }
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of `n` unit blocks from the origin (block centers at i + ½, ...) with the velocity `f(x, y, z)`
    /// at the block centers.
    fn flow_grid(n: [usize; 3], f: impl Fn([f64; 3]) -> [f32; 3]) -> Grid {
        let len = n[0] * n[1] * n[2];
        let mut u = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let v = f([i as f64 + 0.5, j as f64 + 0.5, k as f64 + 0.5]);
                    let id = (k * n[1] + j) * n[0] + i;
                    for c in 0..3 {
                        u[c][id] = v[c];
                    }
                }
            }
        }
        Grid::new(n, [0.0; 3], [n[0] as f64, n[1] as f64, n[2] as f64], u, vec![], vec![], vec![0.0; len])
    }

    /// The same grid with the scalar `f(x, y, z)` at the block centers, returned beside the grid.
    fn scalar_grid(n: [usize; 3], f: impl Fn([f64; 3]) -> f64) -> (Grid, Vec<f32>) {
        let g = flow_grid(n, |_| [0.0; 3]);
        let mut v = vec![0.0f32; g.len()];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    v[g.id(i, j, k)] = f(g.node(i, j, k)) as f32;
                }
            }
        }
        (g, v)
    }

    fn area(m: &Mesh) -> f64 {
        m.1.iter()
            .map(|t| {
                let (a, b, c) = (m.0[t[0] as usize], m.0[t[1] as usize], m.0[t[2] as usize]);
                let (ab, ac) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
                let cr = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
                0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()
            })
            .sum()
    }

    /// The vertex positions of every triangle, in triangle order (vertex numbering and sharing differ between a
    /// serial and a slab-wise mesh; the surface does not).
    fn tri_positions(m: &Mesh) -> Vec<[[f64; 3]; 3]> {
        m.1.iter().map(|t| [m.0[t[0] as usize], m.0[t[1] as usize], m.0[t[2] as usize]]).collect()
    }

    fn tri_normals(m: &Mesh) -> Vec<[[f64; 3]; 3]> {
        m.1.iter().map(|t| [m.2[t[0] as usize], m.2[t[1] as usize], m.2[t[2] as usize]]).collect()
    }

    fn serial_isosurface(g: &Grid, v: &[f32], level: f32) -> Mesh {
        isosurface_slab(g, v, level, 0..g.n[2].saturating_sub(1))
    }

    // ---- isosurface ----

    /// v = z (a linear field) cut at z = 3.2: marching tetrahedra reproduce a plane exactly. The block centers span
    /// 0.5 … n − 0.5 along x and y, so the area is (16 − 1)² = 225 and the normal is +z.
    #[test]
    fn isosurface_of_a_linear_field_is_the_exact_plane() {
        let (g, v) = scalar_grid([16, 16, 8], |p| p[2]);
        let m = isosurface(&g, &v, 3.2);
        assert!(!m.1.is_empty());
        assert_eq!(m.0.len(), m.2.len(), "a normal per vertex");
        assert!(
            m.1.iter().all(|t| t.iter().all(|i| (*i as usize) < m.0.len())),
            "triangle indices inside the vertex list"
        );
        for p in &m.0 {
            assert!((p[2] - 3.2).abs() < 1e-6, "vertex off the plane: {p:?}");
            assert!(p[0] >= 0.5 - 1e-9 && p[0] <= 15.5 + 1e-9 && p[1] >= 0.5 - 1e-9 && p[1] <= 15.5 + 1e-9);
        }
        for n in &m.2 {
            assert!(n[0].abs() < 1e-6 && n[1].abs() < 1e-6 && (n[2] - 1.0).abs() < 1e-6, "normal {n:?} vs +z");
        }
        let a = area(&m);
        assert!((a - 225.0).abs() / 225.0 < 1e-6, "plane area {a} vs 225");
    }

    /// v = distance from the center of a 24³ grid (h = 1), level R = 8. A vertex lies on an edge of length L ≤ √3 h where
    /// the chord of the convex distance function reaches the level, so its distance to the sphere is at most
    /// L² / (8 (R − L)) = 3 / (8 · 6.3) ≈ 0.06 h. The normals are the gradient of the field (the radial direction). The
    /// area of the piecewise-linear surface, with facets about one block wide on a radius of 8, is 4πR² within a few
    /// percent (facet normals within 0.1 rad of the radial: area excess below 1 %, radial position error ±0.06/8 → ±1.5 %).
    #[test]
    fn isosurface_of_the_distance_field_lies_on_the_sphere() {
        let r0 = 8.0;
        let c = [12.0, 12.0, 12.0];
        let (g, v) = scalar_grid([24, 24, 24], |p| {
            ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()
        });
        let m = isosurface(&g, &v, r0 as f32);
        assert!(m.1.len() > 500, "{} triangles", m.1.len());
        assert!(m.1.iter().all(|t| t.iter().all(|i| (*i as usize) < m.0.len())));
        for (p, n) in m.0.iter().zip(&m.2) {
            let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!((r - r0).abs() <= 0.07, "vertex {p:?} at radius {r} vs {r0}");
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((nl - 1.0).abs() < 0.05, "gradient length {nl}");
            let cos = (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / (nl * r);
            assert!(cos > 0.98, "normal {n:?} is {cos} along the radial direction");
        }
        let a = area(&m);
        let exact = 4.0 * std::f64::consts::PI * r0 * r0;
        assert!((a - exact).abs() / exact < 0.05, "area {a} vs 4πR² = {exact}");
    }

    /// The slab-wise parallel mesh is the serial one cut at the slab borders: the same triangles in the same order at
    /// the same positions with the same normals, the same total area, and the same set of vertex positions (only the
    /// vertices on the borders appear twice). A border edge may be interpolated from either end, so positions agree to
    /// rounding (1e-9), not bit for bit.
    #[test]
    fn parallel_isosurface_equals_the_serial_surface() {
        fn max_diff(a: &[[[f64; 3]; 3]], b: &[[[f64; 3]; 3]]) -> f64 {
            a.iter()
                .zip(b)
                .flat_map(|(x, y)| (0..3).flat_map(move |i| (0..3).map(move |k| (x[i][k] - y[i][k]).abs())))
                .fold(0.0, f64::max)
        }
        for n in [[20, 22, 19], [18, 18, 2], [14, 15, 3], [12, 12, 7]] {
            // an ellipsoid inside or crossing the grid
            let c = [0.52 * n[0] as f64, 0.5 * n[1] as f64, 0.47 * n[2] as f64];
            let (g, v) = scalar_grid(n, |p| {
                ((p[0] - c[0]).powi(2) + 1.5 * (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()
            });
            for level in [3.0f32, 5.5] {
                let par = isosurface(&g, &v, level);
                let ser = serial_isosurface(&g, &v, level);
                assert!(!ser.1.is_empty(), "{n:?} level {level}: the test surface is empty");
                assert_eq!(par.1.len(), ser.1.len(), "{n:?} level {level}: triangle count");
                let d = max_diff(&tri_positions(&par), &tri_positions(&ser));
                assert!(d < 1e-9, "{n:?} level {level}: triangle positions differ by {d}");
                let dn = max_diff(&tri_normals(&par), &tri_normals(&ser));
                assert!(dn < 1e-9, "{n:?} level {level}: normals differ by {dn}");
                let (ap, a_s) = (area(&par), area(&ser));
                assert!((ap - a_s).abs() <= 1e-9 * a_s, "{n:?} level {level}: area {ap} vs {a_s}");
                assert!(par.0.len() >= ser.0.len(), "slabs only add duplicate vertices");
                let key = |p: &[f64; 3]| [0, 1, 2].map(|k| (p[k] * 1e6).round() as i64);
                let a: std::collections::BTreeSet<[i64; 3]> = par.0.iter().map(key).collect();
                let b: std::collections::BTreeSet<[i64; 3]> = ser.0.iter().map(key).collect();
                assert_eq!(a, b, "{n:?} level {level}: vertex positions");
            }
        }
    }

    #[test]
    fn isosurface_is_empty_without_a_crossing_or_a_volume() {
        let (g, v) = scalar_grid([8, 8, 8], |p| p[2]);
        assert!(isosurface(&g, &v, 100.0).1.is_empty(), "level above the field");
        assert!(isosurface(&g, &v, -100.0).1.is_empty(), "level below the field");
        // one layer (a 2D domain) has no volume to cut
        let (g1, v1) = scalar_grid([8, 8, 1], |p| p[0]);
        let m = isosurface(&g1, &v1, 3.0);
        assert!(m.0.is_empty() && m.1.is_empty() && m.2.is_empty());
        let (g2, v2) = scalar_grid([1, 8, 8], |p| p[1]);
        assert!(isosurface(&g2, &v2, 3.0).1.is_empty());
    }

    /// Cells that touch a solid block are not meshed: with the first four columns solid, no vertex lies left of the
    /// fifth column's block center (x = 4.5).
    #[test]
    fn isosurface_skips_cells_touching_solids() {
        let c = [12.0, 12.0, 12.0];
        let (mut g, v) = scalar_grid([24, 24, 24], |p| {
            ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()
        });
        let free = isosurface(&g, &v, 8.0);
        for k in 0..24 {
            for j in 0..24 {
                for i in 0..4 {
                    let id = g.id(i, j, k);
                    g.solid[id] = 1.0;
                }
            }
        }
        let cut = isosurface(&g, &v, 8.0);
        assert!(!cut.1.is_empty() && cut.1.len() < free.1.len());
        assert!(cut.0.iter().all(|p| p[0] >= 4.5 - 1e-9), "a vertex inside the solid columns");
    }

    // ---- away_from_walls ----

    /// The values within two blocks of a box face (on every axis with more than four blocks) or of a solid block (a
    /// cube neighbourhood) are replaced by the fill value, the others kept.
    #[test]
    fn away_from_walls_marks_faces_and_a_cube_around_solids() {
        let n = [16usize, 16, 16];
        let mut g = flow_grid(n, |_| [0.0; 3]);
        let id = g.id(8, 8, 8);
        g.solid[id] = 1.0;
        let v: Vec<f32> = (0..g.len()).map(|i| i as f32).collect();
        let w = away_from_walls(&g, &v, -1.0);
        for k in 0..16usize {
            for j in 0..16usize {
                for i in 0..16usize {
                    let near_face = [i, j, k].iter().any(|c| *c < 2 || *c >= 14);
                    let near_solid =
                        (i as i64 - 8).abs() <= 2 && (j as i64 - 8).abs() <= 2 && (k as i64 - 8).abs() <= 2;
                    let at = g.id(i, j, k);
                    let want = if near_face || near_solid { -1.0 } else { v[at] };
                    assert_eq!(w[at], want, "block ({i}, {j}, {k})");
                }
            }
        }
    }

    #[test]
    fn away_from_walls_ignores_one_layer_axes() {
        let mut g = flow_grid([10, 10, 1], |_| [0.0; 3]);
        let id = g.id(5, 5, 0);
        g.solid[id] = 1.0;
        let v = vec![7.0f32; g.len()];
        let w = away_from_walls(&g, &v, 0.0);
        for j in 0..10usize {
            for i in 0..10usize {
                let near_face = i < 2 || i >= 8 || j < 2 || j >= 8;
                let near_solid = (i as i64 - 5).abs() <= 2 && (j as i64 - 5).abs() <= 2;
                let want = if near_face || near_solid { 0.0 } else { 7.0 };
                assert_eq!(w[g.id(i, j, 0)], want, "block ({i}, {j})");
            }
        }
    }

    // ---- streamlines ----

    /// u = (1, 0, 0): a straight line along x through the seed, steps of half a block, to both walls.
    #[test]
    fn streamline_in_a_uniform_flow_is_straight() {
        let g = flow_grid([16, 16, 16], |_| [1.0, 0.0, 0.0]);
        let seed = [8.0, 7.5, 6.25];
        let (pts, sp) = streamline(&g, seed, g.umax());
        assert_eq!(pts.len(), sp.len());
        assert!(pts.contains(&seed), "the seed is a point of its line");
        assert!(pts.iter().all(|p| p[1] == seed[1] && p[2] == seed[2]), "no cross-stream drift");
        for w in pts.windows(2) {
            assert!((w[1][0] - w[0][0] - 0.5).abs() < 1e-9, "half-block steps along +x: {:?} -> {:?}", w[0], w[1]);
        }
        assert!(
            pts.first().unwrap()[0] <= 0.5 + 1e-9 && pts.last().unwrap()[0] >= 15.5 - 1e-9,
            "the line reaches both walls"
        );
        assert!(sp.iter().all(|s| (s - 1.0).abs() < 1e-6));
    }

    /// Solid body motion u = ω × r (ω = 1 about the axis through (8, 8)): the streamlines are circles. The midpoint
    /// rule's radius growth per step is r (s/r)⁴ / 8 with s = 0.5, r = 5, i.e. 1e-5 relative per step, and trilinear
    /// interpolation is exact for a linear field, so the radius stays within 0.5 % over the ~190 steps; the speed is ω r.
    #[test]
    fn streamline_in_a_rigid_rotation_follows_the_circle() {
        let g = flow_grid([16, 16, 16], |p| [-(p[1] - 8.0) as f32, (p[0] - 8.0) as f32, 0.0]);
        let seed = [13.0, 8.0, 8.0];
        let (pts, sp) = streamline(&g, seed, g.umax());
        assert!(pts.len() > 100, "{} points", pts.len());
        for (p, s) in pts.iter().zip(&sp) {
            let r = ((p[0] - 8.0).powi(2) + (p[1] - 8.0).powi(2)).sqrt();
            assert!((r - 5.0).abs() < 0.025, "radius {r} at {p:?}");
            assert_eq!(p[2], 8.0);
            assert!((*s as f64 - 5.0).abs() < 0.1, "speed {s} vs ω r = 5");
        }
        // forward is counter-clockwise (ω > 0); the points are ordered from the upstream end to the downstream end
        let mid = (pts.len() - 1) / 2;
        assert_eq!(pts[mid], seed);
        assert!(pts[mid + 1][1] > 8.0 && pts[mid - 1][1] < 8.0, "ordered along the flow");
    }

    #[test]
    fn streamline_stops_at_stagnation_and_in_solids() {
        let g = flow_grid([16, 16, 16], |_| [0.0; 3]);
        let (pts, sp) = streamline(&g, [8.0, 8.0, 8.0], 1.0);
        assert_eq!((pts.len(), sp.len()), (1, 1), "no flow: the seed alone");
        assert_eq!(sp[0], 0.0);

        let mut g = flow_grid([16, 16, 16], |_| [1.0, 0.0, 0.0]);
        for k in 0..16 {
            for j in 0..16 {
                for i in 12..16 {
                    let id = g.id(i, j, k);
                    g.solid[id] = 1.0;
                }
            }
        }
        let (pts, _) = streamline(&g, [4.0, 8.0, 8.0], 1.0);
        let xmax = pts.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
        assert!(xmax < 12.5, "the line enters the solid: x = {xmax}");
        assert!(xmax > 11.0, "the line runs up to the solid: x = {xmax}");
    }

    /// The seeds come from one random stream in a fixed order and the lines are traced in parallel: the result is the
    /// serial trace of the same seeds, line by line.
    #[test]
    fn parallel_streamlines_are_deterministic_and_in_seed_order() {
        let g =
            flow_grid([16, 16, 16], |p| [-(p[1] - 8.0) as f32 + 0.3, (p[0] - 8.0) as f32, 0.1 * (p[2] - 8.0) as f32]);
        let umax = g.umax();
        let draw = || {
            let mut rng = Rng(0x2545_F491_4F6C_DD1D);
            (0..40).map(|_| seed_point(&g, Seed::Volume, None, &mut rng)).collect::<Vec<[f64; 3]>>()
        };
        let seeds = draw();
        assert_eq!(seeds, draw(), "the same seeds every time");
        let serial: Vec<(Vec<[f64; 3]>, Vec<f32>)> = seeds.iter().map(|s| streamline(&g, *s, umax)).collect();
        let gr: &Grid = &g;
        for _ in 0..3 {
            let par: Vec<(Vec<[f64; 3]>, Vec<f32>)> =
                seeds.clone().into_par_iter().map(|s| streamline(gr, s, umax)).collect();
            assert_eq!(par, serial);
        }
    }

    // ---- seeding ----

    #[test]
    fn upstream_face_follows_the_mean_flow() {
        let along_x = flow_grid([8, 8, 8], |_| [2.0, 0.0, 0.0]);
        assert_eq!(upstream_face(&along_x), Some((0, true)), "flow towards +x comes from the low x face");
        let down_y = flow_grid([8, 8, 8], |_| [0.0, -1.0, 0.0]);
        assert_eq!(upstream_face(&down_y), Some((1, false)));
        let still = flow_grid([8, 8, 8], |_| [0.0; 3]);
        assert_eq!(upstream_face(&still), None);
        // a symmetric swirl has no mean direction
        let swirl = flow_grid([8, 8, 8], |p| [-(p[1] - 4.0) as f32, (p[0] - 4.0) as f32, 0.0]);
        assert_eq!(upstream_face(&swirl), None);
    }

    #[test]
    fn upstream_seeds_sit_a_block_or_so_inside_the_face() {
        let g = flow_grid([16, 16, 16], |_| [1.0, 0.0, 0.0]);
        let face = upstream_face(&g);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..50 {
            let p = seed_point(&g, Seed::Upstream, face, &mut rng);
            assert!(p[0] >= 0.5 - 1e-9 && p[0] <= 1.5 + 1e-9, "x = {}", p[0]);
            assert!(p[1] > 0.0 && p[1] < 16.0 && p[2] > 0.0 && p[2] < 16.0);
        }
        // volume seeds stay in the box
        for _ in 0..50 {
            let p = seed_point(&g, Seed::Volume, None, &mut rng);
            assert!(g.locate(p).is_some(), "{p:?}");
        }
    }

    #[test]
    fn seeds_avoid_solid_blocks() {
        let mut g = flow_grid([16, 16, 16], |_| [1.0, 0.0, 0.0]);
        for k in 0..16 {
            for j in 0..16 {
                for i in 0..8 {
                    let id = g.id(i, j, k);
                    g.solid[id] = 1.0;
                }
            }
        }
        let mut rng = Rng(12345);
        for _ in 0..100 {
            let p = seed_point(&g, Seed::Volume, None, &mut rng);
            assert!(p[0] >= 8.0 - 1e-9, "seed {p:?} in the solid half");
        }
    }

    // ---- random streams ----

    #[test]
    fn rng_is_deterministic_and_uniform_in_unit_interval() {
        let mut a = Rng(42);
        let mut b = Rng(42);
        let xs: Vec<f64> = (0..1000).map(|_| a.f()).collect();
        assert_eq!(xs, (0..1000).map(|_| b.f()).collect::<Vec<f64>>());
        assert!(xs.iter().all(|x| (0.0..1.0).contains(x)));
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        assert!((mean - 0.5).abs() < 0.05, "mean {mean}");
    }

    #[test]
    fn particle_streams_are_independent_per_particle() {
        let first: Vec<f64> = (0..64).map(|i| particle_rng(i).f()).collect();
        let distinct: std::collections::BTreeSet<u64> = first.iter().map(|x| x.to_bits()).collect();
        assert_eq!(distinct.len(), 64, "every particle starts its own sequence");
        let again: Vec<f64> = (0..64).map(|i| particle_rng(i).f()).collect();
        assert_eq!(first, again);
        assert_ne!(particle_rng(0).0, 0, "xorshift needs a non-zero state");
    }

    // ---- view settings and cache keys ----

    #[test]
    fn particles_default_to_their_physical_size() {
        let c = Cfg::default();
        assert!(c.lag_particles && c.lag_true_size);
        assert_eq!(c.lag_size_scale, 1.0);
        assert_eq!(c.lag_part_size, 5.0);
        assert_eq!(c, c.clone());
    }

    /// The cached colorings are keyed by what the colors depend on: a changed color range or colormap is a new key,
    /// the same inputs are the same key.
    #[test]
    fn coloring_cache_keys_distinguish_range_and_colormap() {
        let base: StreamSegKey = (
            (0, 3, 100, Seed::Upstream),
            Some(VField::Speed),
            (0.0f32.to_bits(), 2.0f32.to_bits()),
            [1, 2, 3, 255],
            [[0, 0, 0, 255], [128, 128, 128, 255], [255, 255, 255, 255]],
        );
        let mut m: HashMap<StreamSegKey, u32> = HashMap::new();
        m.insert(base, 1);
        assert_eq!(m.get(&base), Some(&1));
        let mut other_range = base;
        other_range.2 = (0.0f32.to_bits(), 2.5f32.to_bits());
        let mut other_map = base;
        other_map.4[1] = [10, 20, 30, 255];
        let mut other_field = base;
        other_field.1 = Some(VField::Pressure);
        let mut other_seed = base;
        other_seed.0.3 = Seed::Volume;
        for k in [other_range, other_map, other_field, other_seed] {
            assert!(!m.contains_key(&k), "a changed input reuses the cached segments");
        }
        let iso: IsoColKey = ((0, 3, VField::Speed, 0.3f32.to_bits()), None, (0, 0), 128, base.4);
        let mut mi: HashMap<IsoColKey, u32> = HashMap::new();
        mi.insert(iso, 7);
        assert_eq!(mi.get(&iso), Some(&7));
    }

    #[test]
    fn cfd_byte_lru_evicts_oldest_streamline_entries_within_budget() {
        let mut cache: CfdByteLru<usize, Vec<u8>> = CfdByteLru::new(256);
        let _ = cache.get_or_insert_with(0, || vec![1u8; 100], |v| v.len());
        let _ = cache.get_or_insert_with(1, || vec![2u8; 100], |v| v.len());
        assert_eq!(cache.used_bytes(), 200);
        // Touch key 0 so key 1 is evicted when key 2 arrives.
        let _ = cache.get_or_insert_with(0, || unreachable!(), |v| v.len());
        let _ = cache.get_or_insert_with(2, || vec![3u8; 100], |v| v.len());
        assert!(cache.used_bytes() <= 256);
        assert_eq!(cache.len(), 2);
        let v0 = cache.get_or_insert_with(0, || unreachable!(), |v| v.len());
        assert_eq!(v0[0], 1);
    }

    #[test]
    fn trails_stop_at_release_and_jumps() {
        let frames: Vec<Vec<f32>> = [[f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 0.0, 0.0]]
            .iter()
            .chain([[10.0, 0.0, 0.0]].iter())
            .map(|p| p.to_vec())
            .collect();
        let count = |fi: usize, len: usize| {
            let mut n = 0;
            trail_segments(&frames, fi, len, 1, |_| 2.0, |_, _, _| n += 1);
            n
        };
        assert_eq!(count(2, 10), 1);
        assert_eq!(count(3, 10), 0);
        assert_eq!(count(4, 10), 1);
        assert_eq!(count(9, 10), 0);
    }
}
