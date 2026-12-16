//! CFD view: the flow field of a CFD domain (the 2D lattice or the output plane of a 3D one) at the
//! shown frame, or averaged over the second half of the run, as a colored map (speed, velocity
//! components, pressure, vorticity, temperature) with the solids in grey, velocity arrows or
//! streamlines, the probes with their values, a color bar and a read-out under the pointer. Below: the
//! quantities checked in the tree (bodies, rotors, probes of the domain) over time, one plot per unit,
//! with a cursor at the shown frame. The tree picks the domain, the field, the plane (the stored output plane at full
//! resolution, or any plane across the box cut from the volume output), the display and the plotted quantities. Extra
//! scalar fields of a domain (`DomainViz::extras`: chemistry species, heat release, ...) are listed after the flow
//! fields.

use super::icons::{self, ui as ui_icons};
use super::theme;
use super::viewkit::{self, Cam, ColorScaleCfg, FieldVis, QSel, Qty, Trace, UnitSel, fmt2};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use omp::cfd::viz::{DomainViz, FieldFrame, LiquidAppearance};
use omp::run::CaseResult;
use std::borrow::Cow;
use wbm::render::Colormap;

#[inline]
fn has_unit(u: &str) -> bool {
    !u.is_empty() && u != "-"
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CField {
    Speed,
    Ua,
    Ub,
    Un,
    Pressure,
    Vorticity,
    QCriterion,
    Temperature,
    /// extra scalar field `i` of the domain (`DomainViz::extras`)
    Extra(usize),
}

impl CField {
    pub const ALL: [CField; 8] = [
        CField::Speed,
        CField::Ua,
        CField::Ub,
        CField::Un,
        CField::Pressure,
        CField::Vorticity,
        CField::QCriterion,
        CField::Temperature,
    ];
    pub fn name(self, d: &DomainViz) -> String {
        let ax = ["x", "y", "z"];
        match self {
            CField::Speed => "speed |u|".into(),
            CField::Ua => format!("velocity u_{}", ax[d.axes[0]]),
            CField::Ub => format!("velocity u_{}", ax[d.axes[1]]),
            CField::Un => format!("velocity u_{} (normal)", ax[d.axes[2]]),
            CField::Pressure => "gauge pressure".into(),
            CField::Vorticity => format!("vorticity ω_{}", ax[d.axes[2]]),
            CField::QCriterion => "Q-criterion".into(),
            CField::Temperature => "temperature".into(),
            CField::Extra(i) => d.extras.get(i).map(|m| m.name.clone()).unwrap_or_default(),
        }
    }
    pub fn unit(self, d: &DomainViz) -> String {
        match self {
            CField::Speed | CField::Ua | CField::Ub | CField::Un => "m/s".into(),
            CField::Pressure => "Pa".into(),
            CField::Vorticity => "1/s".into(),
            CField::QCriterion => "1/s²".into(),
            CField::Temperature => "K".into(),
            CField::Extra(i) => d.extras.get(i).map(|m| m.unit.clone()).unwrap_or_default(),
        }
    }
    pub fn signed(self, d: &DomainViz) -> bool {
        match self {
            CField::Extra(i) => d.extras.get(i).is_some_and(|m| m.signed),
            _ => !matches!(self, CField::Speed | CField::Temperature),
        }
    }
    pub fn available(self, d: &DomainViz) -> bool {
        match self {
            CField::Un => d.dim3,
            CField::Temperature => d.thermal,
            CField::Extra(i) => i < d.extras.len(),
            _ => true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Overlay {
    None,
    Arrows,
    Streamlines,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LiquidMode {
    Realistic,
    FieldInLiquid,
    FullField,
}

impl LiquidMode {
    pub fn label(self) -> &'static str {
        match self {
            LiquidMode::Realistic => "Realistic liquid",
            LiquidMode::FieldInLiquid => "Field in liquid",
            LiquidMode::FullField => "Full field (all cells)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartColorMode {
    Speed,
    Pressure,
    Temperature,
    LiquidTint,
    BySet,
}

impl PartColorMode {
    pub fn label(self) -> &'static str {
        match self {
            PartColorMode::Speed => "Speed",
            PartColorMode::Pressure => "Pressure",
            PartColorMode::Temperature => "Temperature",
            PartColorMode::LiquidTint => "Liquid",
            PartColorMode::BySet => "Set",
        }
    }
}

/// Streamlines of one frame (or of the mean field) in pixel coordinates of the frame.
pub type Lines = Vec<Vec<[f32; 2]>>;

/// The plane shown: 0 for the stored output plane, else 1 + the cut axis, and the bits of the cut position.
type PlaneKey = (usize, u64);
type TexKey = (
    (usize, usize, usize, usize, usize, CField, u8, bool, bool, bool, PlaneKey),
    (LiquidMode, Option<LiquidAppearance>, bool, bool, u32, u32),
);
type RangeKey = (usize, usize, usize, usize, CField, bool, PlaneKey, LiquidMode);
type LinesKey = (usize, usize, usize, usize, usize, PlaneKey, bool);
type CutKey = (usize, usize, usize, usize, usize, PlaneKey);
type ValsKey = (usize, usize, usize, usize, usize, CField, PlaneKey);
type PartStatsKey = (usize, usize, usize, usize, usize, PlaneKey, bool);
type PartTexKey = (
    (usize, usize, usize, usize, usize, PlaneKey),
    (PartColorMode, bool, bool, u8, Option<LiquidAppearance>, bool, usize, usize),
);

/// Cached per-frame particle scalar bounds & visible count (after 3D slab + splash filtering).
#[derive(Clone, Copy, Debug)]
struct PartStats {
    vis_count: usize,
    v_max: f32,
    v_max_2d: f32,
    p_range: Option<(f32, f32)>,
    t_range: Option<(f32, f32)>,
}

pub struct CfdView {
    pub domain: usize,
    pub field: CField,
    pub cmap: Option<Colormap>,
    /// color scale over the whole run (else per frame)
    pub fixed: bool,
    /// field averaged over the second half of the run (else the frame at the shown time)
    pub mean: bool,
    pub overlay: Overlay,
    pub probes: bool,
    pub plot: bool,
    /// plane normal to this world axis cut from the volume output at `plane_pos` (None: the stored output plane)
    pub plane: Option<usize>,
    /// position of the cut plane across the box (0: lower face, 1: upper face)
    pub plane_pos: f64,
    /// draw φ = 0.5 VOF free-surface contour over the field map when available
    pub free_surface: bool,
    /// display mode for free-surface liquid domains (VOF LBM and SPH)
    pub liquid_mode: LiquidMode,
    /// optional manual override for the liquid optical appearance preset (None: auto from `DomainViz::liquid_style`)
    pub liquid_preset: Option<LiquidAppearance>,
    /// draw projected Lagrangian / SPH particles (`FieldFrame::particles`)
    pub particles: bool,
    /// coloring mode for Lagrangian / SPH particles
    pub part_color: PartColorMode,
    /// draw subtle velocity-direction tail streaks behind moving particles
    pub part_trails: bool,
    /// for SPH domains with splash data, show only free-surface crest / spray droplets (`splash > 0.35`)
    pub part_splash_only: bool,
    /// draw Cartesian sub-domain partition boxes and labels
    pub subdomains: bool,
    /// the field map can be hidden (streamlines, arrows, probes and solids stay)
    pub vis: FieldVis,
    scale: ColorScaleCfg,
    field_search: String,
    /// user click-to-pin probes in domain-relative plane coordinates `[a, b]`
    pinned_probes: Vec<[f64; 2]>,
    cam: Cam,
    qs: QSel,
    sel: Option<usize>,
    /// (case, domain, domains ptr, frames len) the defaults were chosen for
    init: Option<(usize, usize, usize, usize)>,
    tex: Option<(TexKey, egui::TextureHandle)>,
    /// (case, domain, frames ptr, frames len, field, mean, plane, liquid_mode) → run-wide range
    range: Option<(RangeKey, (f32, f32))>,
    /// (case, domain, frames ptr, frames len, plane) → mean frame over the second half of the run
    avg: Option<((usize, usize, usize, usize, PlaneKey), FieldFrame)>,
    /// cached 3D cut-plane slice so pan/zoom/hover never re-run `VolFrame::cut_plane`
    cut_frame: Option<(CutKey, FieldFrame)>,
    /// cached evaluated field slice so pan/zoom/hover never recompute `values()`
    cached_vals: Option<(ValsKey, Vec<f32>)>,
    /// cached per-frame particle velocity/pressure/temperature bounds & visible count
    part_stats: Option<(PartStatsKey, PartStats)>,
    /// cached offscreen particle overlay texture when visible particle count exceeds 2,000
    part_tex: Option<(PartTexKey, egui::TextureHandle)>,
    /// (case, domain, frames ptr, frames len, frame or usize::MAX for the mean, plane, mask_air) → streamlines
    lines: Option<(LinesKey, Lines)>,
    /// (case, domain, frames ptr, frames len, frame or usize::MAX for the mean, plane) → φ = 0.5 contour segments
    contour: Option<((usize, usize, usize, usize, usize, PlaneKey), Vec<([f32; 2], [f32; 2])>)>,
}

impl Default for CfdView {
    fn default() -> Self {
        CfdView {
            domain: 0,
            field: CField::Speed,
            cmap: None,
            fixed: true,
            mean: false,
            overlay: Overlay::Arrows,
            probes: true,
            plot: true,
            plane: None,
            plane_pos: 0.5,
            free_surface: true,
            liquid_mode: LiquidMode::Realistic,
            liquid_preset: None,
            particles: true,
            part_color: PartColorMode::Speed,
            part_trails: false,
            part_splash_only: false,
            subdomains: false,
            vis: FieldVis::default(),
            scale: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            field_search: String::new(),
            pinned_probes: vec![],
            cam: Cam::default(),
            qs: QSel::default(),
            sel: None,
            init: None,
            tex: None,
            range: None,
            avg: None,
            cut_frame: None,
            cached_vals: None,
            part_stats: None,
            part_tex: None,
            lines: None,
            contour: None,
        }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    omp::cfd::viz::has_frames(&r.cfd)
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    if let Some(d) = r.cfd.as_ref().and_then(|c| c.domains.iter().max_by_key(|d| d.frames.len()))
        && !d.frames.is_empty()
    {
        return d.frames.iter().map(|f| f.t).collect();
    }
    r.time.clone()
}

pub fn q_criterion_2d(fr: &FieldFrame, extent: [f64; 2]) -> Vec<f32> {
    let (w, h) = (fr.w, fr.h);
    if w < 2 || h < 2 || fr.ua.len() != w * h || fr.ub.len() != w * h {
        return vec![0.0; w * h];
    }
    let (dxp, dyp) = (extent[0] / w as f64, extent[1] / h as f64);
    let at = |v: &[f32], i: usize, j: usize| v[j * w + i] as f64;
    let mut out = vec![0.0f32; w * h];
    for j in 0..h {
        for i in 0..w {
            let n = j * w + i;
            if fr.solid.get(n).is_some_and(|s| *s > 127) {
                continue;
            }
            let (i0, i1) = (i.saturating_sub(1), (i + 1).min(w - 1));
            let (j0, j1) = (j.saturating_sub(1), (j + 1).min(h - 1));
            let dx = ((i1 - i0) as f64 * dxp).max(1e-12);
            let dy = ((j1 - j0) as f64 * dyp).max(1e-12);
            let dudx = (at(&fr.ua, i1, j) - at(&fr.ua, i0, j)) / dx;
            let dvdx = (at(&fr.ub, i1, j) - at(&fr.ub, i0, j)) / dx;
            let dudy = (at(&fr.ua, i, j1) - at(&fr.ua, i, j0)) / dy;
            let dvdy = (at(&fr.ub, i, j1) - at(&fr.ub, i, j0)) / dy;
            let sxy = 0.5 * (dudy + dvdx);
            let o12 = 0.5 * (dvdx - dudy);
            let norm_s2 = dudx * dudx + dvdy * dvdy + 2.0 * sxy * sxy;
            let norm_w2 = 2.0 * o12 * o12;
            out[n] = (0.5 * (norm_w2 - norm_s2)) as f32;
        }
    }
    out
}

pub fn values(f: CField, fr: &FieldFrame, d: &DomainViz) -> Vec<f32> {
    match f {
        CField::Speed => fr.speed(),
        CField::Ua => fr.ua.clone(),
        CField::Ub => fr.ub.clone(),
        CField::Un => fr.normal(),
        CField::Pressure => fr.p.clone(),
        CField::Vorticity => fr.vorticity(d.extent),
        CField::QCriterion => q_criterion_2d(fr, d.extent),
        CField::Temperature => {
            if fr.temp.is_empty() {
                vec![0.0; fr.w * fr.h]
            } else {
                fr.temp.clone()
            }
        }
        CField::Extra(i) => match fr.extra.get(i) {
            Some(e) if e.v.len() == fr.w * fr.h => e.v.clone(),
            _ => vec![0.0; fr.w * fr.h],
        },
    }
}

/// Range of the fluid values (solid pixels left out); symmetric for signed fields.
pub fn range_of(v: &[f32], solid: &[u8], signed: bool) -> (f32, f32) {
    finalize_range(minmax_masked(v, solid, None), signed)
}

fn minmax_masked(v: &[f32], solid: &[u8], phi: Option<&[f32]>) -> Option<(f32, f32)> {
    let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
    if let Some(phi) = phi.filter(|p| p.len() == v.len()) {
        for ((x, s), p) in v.iter().zip(solid).zip(phi) {
            if *s < 128 && p.is_finite() && *p >= 0.45 && x.is_finite() {
                a = a.min(*x);
                b = b.max(*x);
            }
        }
    } else {
        for (x, s) in v.iter().zip(solid) {
            if *s < 128 && x.is_finite() {
                a = a.min(*x);
                b = b.max(*x);
            }
        }
    }
    if a.is_finite() { Some((a, b)) } else { None }
}

fn finalize_range(mm: Option<(f32, f32)>, signed: bool) -> (f32, f32) {
    let Some((a, b)) = mm else {
        return (0.0, 1.0);
    };
    if signed {
        let m = a.abs().max(b.abs()).max(1e-12);
        (-m, m)
    } else if b - a < 1e-12 {
        (a, a + 1.0)
    } else {
        (a, b)
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 * (1.0 - t) + b as f32 * t).round().clamp(0.0, 255.0) as u8
}

/// Builds a 2D realistic free-surface liquid texture with Beer-Lambert depth tinting, surface slope shading,
/// flow-driven sheen, whitewater crest foam highlights, anti-aliased φ = 0.5 boundary, and crisp neutral air/solids.
fn build_realistic_liquid_image(
    fr: &FieldFrame,
    d: &DomainViz,
    phi: &[f32],
    style: LiquidAppearance,
    dark: bool,
) -> egui::ColorImage {
    let (w, h) = (fr.w, fr.h);
    let np = w * h;
    let air_bg = if dark { [24u8, 27, 34] } else { [236u8, 240, 246] };
    let solid_c = if dark { [76u8, 80, 88] } else { [138u8, 142, 150] };
    let mut img = egui::ColorImage {
        size: [w, h],
        pixels: vec![Color32::from_rgb(air_bg[0], air_bg[1], air_bg[2]); np],
        source_size: Vec2::new(w as f32, h as f32),
    };
    if np == 0 || fr.solid.len() != np || phi.len() != np {
        return img;
    }
    let has_vel = fr.ua.len() == np && fr.ub.len() == np;
    let has_un = fr.un.len() == np;
    let air_f = [air_bg[0] as f32 / 255.0, air_bg[1] as f32 / 255.0, air_bg[2] as f32 / 255.0];
    let shallow = style.shallow_rgb();
    let deep = style.deep_rgb();
    let foam = style.foam_rgb();
    let is_metal = matches!(style, LiquidAppearance::LiquidMetal);

    // 2-pass Chamfer distance to nearest air cell (phi < 0.5) so thin jets, droplets and bulk depth all shade smoothly
    let big = (w + h) as f32 + 1.0;
    let mut dist = vec![big; np];
    let mut has_air = false;
    for n in 0..np {
        let p = phi[n];
        if fr.solid[n] < 128 && (!p.is_finite() || p < 0.5) {
            dist[n] = 0.0;
            has_air = true;
        }
    }
    if has_air {
        // Guard both Chamfer passes so air distance never leaks through solid walls/baffles.
        for j in 0..h {
            for i in 0..w {
                let n = j * w + i;
                if fr.solid[n] >= 128 {
                    continue;
                }
                let mut dv = dist[n];
                if i > 0 && fr.solid[n - 1] < 128 {
                    dv = dv.min(dist[n - 1] + 1.0);
                }
                if j > 0 {
                    if fr.solid[n - w] < 128 {
                        dv = dv.min(dist[n - w] + 1.0);
                    }
                    if i > 0 && fr.solid[n - w - 1] < 128 {
                        dv = dv.min(dist[n - w - 1] + 1.414);
                    }
                    if i + 1 < w && fr.solid[n - w + 1] < 128 {
                        dv = dv.min(dist[n - w + 1] + 1.414);
                    }
                }
                dist[n] = dv;
            }
        }
        for j in (0..h).rev() {
            for i in (0..w).rev() {
                let n = j * w + i;
                if fr.solid[n] >= 128 {
                    continue;
                }
                let mut dv = dist[n];
                if i + 1 < w && fr.solid[n + 1] < 128 {
                    dv = dv.min(dist[n + 1] + 1.0);
                }
                if j + 1 < h {
                    if fr.solid[n + w] < 128 {
                        dv = dv.min(dist[n + w] + 1.0);
                    }
                    if i + 1 < w && fr.solid[n + w + 1] < 128 {
                        dv = dv.min(dist[n + w + 1] + 1.414);
                    }
                    if i > 0 && fr.solid[n + w - 1] < 128 {
                        dv = dv.min(dist[n + w - 1] + 1.414);
                    }
                }
                dist[n] = dv;
            }
        }
    }

    // Vertical distance below the local free surface (only when the slice plane contains the vertical axis;
    // horizontal 3D x-y slices do not assume -Y gravity).
    let has_vertical_j = !d.dim3 || d.axes[1] == 2;
    let has_vertical_i = d.dim3 && d.axes[0] == 2;
    let has_vertical = has_vertical_j || has_vertical_i;
    let mut vdepth = vec![0.0f32; np];
    if has_air && has_vertical_j {
        for i in 0..w {
            let mut d_down = 0.0f32;
            let mut seen_air = false;
            for j in (0..h).rev() {
                let n = j * w + i;
                if fr.solid[n] >= 128 {
                    seen_air = false;
                    d_down = 0.0;
                    continue;
                }
                let p = phi[n];
                if !p.is_finite() || p < 0.5 {
                    seen_air = true;
                    d_down = 0.0;
                } else {
                    d_down = if seen_air { d_down + 1.0 } else { dist[n] };
                    vdepth[n] = d_down;
                }
            }
        }
    } else if has_air && has_vertical_i {
        for j in 0..h {
            let mut d_down = 0.0f32;
            let mut seen_air = false;
            for i in (0..w).rev() {
                let n = j * w + i;
                if fr.solid[n] >= 128 {
                    seen_air = false;
                    d_down = 0.0;
                    continue;
                }
                let p = phi[n];
                if !p.is_finite() || p < 0.5 {
                    seen_air = true;
                    d_down = 0.0;
                } else {
                    d_down = if seen_air { d_down + 1.0 } else { dist[n] };
                    vdepth[n] = d_down;
                }
            }
        }
    }

    let max_d = dist.iter().copied().filter(|&x| x < big * 0.5).fold(0.0f32, f32::max);
    let char_depth =
        if has_air && max_d > 0.5 { max_d.max(0.16 * h as f32).min(0.85 * h as f32) } else { (h.max(1) as f32) * 0.65 };

    let vort = if has_vel { fr.vorticity(d.extent) } else { vec![] };
    let mut u_max_liq = 0.0f32;
    let mut vort_max_liq = 0.0f32;
    if has_vel {
        for n in 0..np {
            let p = phi[n];
            if fr.solid[n] < 128 && p.is_finite() && p >= 0.45 {
                let sp = if has_un {
                    (fr.ua[n] * fr.ua[n] + fr.ub[n] * fr.ub[n] + fr.un[n] * fr.un[n]).sqrt()
                } else {
                    fr.ua[n].hypot(fr.ub[n])
                };
                if sp.is_finite() {
                    u_max_liq = u_max_liq.max(sp);
                }
                let va = vort[n].abs();
                if va.is_finite() {
                    vort_max_liq = vort_max_liq.max(va);
                }
            }
        }
    }
    let u_scale = u_max_liq.max((d.u_ref as f32).abs() * 0.5).max(1e-4);
    let min_ext = (d.extent[0].min(d.extent[1]) as f32).max(1e-4);
    let vort_scale = vort_max_liq.max(u_scale / (0.12 * min_ext)).max(1e-3);

    for j in 0..h {
        let j0 = j.saturating_sub(1);
        let j1 = (j + 1).min(h - 1);
        for i in 0..w {
            let n = j * w + i;
            let p = if phi[n].is_finite() { phi[n] } else { 0.0 };
            let alpha = smoothstep(0.38, 0.62, p);
            let c = if alpha > 0.0 {
                let depth_t = if has_air {
                    let d_eff = if has_vertical {
                        0.60 * dist[n].min(big * 0.5) + 0.40 * vdepth[n].min(big * 0.5)
                    } else {
                        dist[n].min(big * 0.5)
                    };
                    (1.0 - (-2.3 * d_eff / char_depth).exp()).clamp(0.0, 1.0)
                } else if has_vertical_j {
                    ((h - 1 - j) as f32 / (h.max(1) as f32)).clamp(0.0, 1.0)
                } else if has_vertical_i {
                    ((w - 1 - i) as f32 / (w.max(1) as f32)).clamp(0.0, 1.0)
                } else {
                    0.55
                };
                let mut rgb = [
                    shallow[0] + (deep[0] - shallow[0]) * depth_t,
                    shallow[1] + (deep[1] - shallow[1]) * depth_t,
                    shallow[2] + (deep[2] - shallow[2]) * depth_t,
                ];
                // Surface slope specular / shading cue from ∇φ
                let i0 = i.saturating_sub(1);
                let i1 = (i + 1).min(w - 1);
                let p_x0 = if phi[j * w + i0].is_finite() { phi[j * w + i0] } else { 0.0 };
                let p_x1 = if phi[j * w + i1].is_finite() { phi[j * w + i1] } else { 0.0 };
                let p_y0 = if phi[j0 * w + i].is_finite() { phi[j0 * w + i] } else { 0.0 };
                let p_y1 = if phi[j1 * w + i].is_finite() { phi[j1 * w + i] } else { 0.0 };
                let gx = p_x1 - p_x0;
                let gy = p_y1 - p_y0;
                let gmag = gx.hypot(gy);
                if gmag > 0.02 {
                    let nx = -gx / gmag;
                    let ny = -gy / gmag;
                    let ndotl = (nx * -0.42 + ny * 0.91).clamp(-1.0, 1.0);
                    let spec = ndotl.max(0.0).powi(3) * (if is_metal { 0.34 } else { 0.22 }) * gmag.min(1.0);
                    let shade = if ndotl < 0.0 { ndotl * 0.10 * gmag.min(1.0) } else { 0.0 };
                    for ch in 0..3 {
                        rgb[ch] = (rgb[ch] * (1.0 + shade) + spec * (foam[ch] - rgb[ch])).clamp(0.0, 1.0);
                    }
                }
                // Velocity-driven internal sheen & whitewater foam highlights near fast free-surface crests
                if has_vel {
                    let sp = if has_un {
                        (fr.ua[n] * fr.ua[n] + fr.ub[n] * fr.ub[n] + fr.un[n] * fr.un[n]).sqrt()
                    } else {
                        fr.ua[n].hypot(fr.ub[n])
                    };
                    let u_norm = if sp.is_finite() { (sp / u_scale).clamp(0.0, 1.5) } else { 0.0 };
                    let v_norm = if vort[n].is_finite() { (vort[n].abs() / vort_scale).clamp(0.0, 1.5) } else { 0.0 };
                    let sheen_gain = if is_metal { 0.16 } else { 0.10 };
                    let flow_sheen = (sheen_gain * u_norm.min(1.0) + 0.07 * v_norm.min(1.0)) * (1.0 - 0.50 * depth_t);
                    for ch in 0..3 {
                        rgb[ch] = (rgb[ch] + flow_sheen * (foam[ch] - rgb[ch]) * 0.60).clamp(0.0, 1.0);
                    }
                    let crest_phi =
                        if (0.42..=0.92).contains(&p) { 1.0 - ((p - 0.62).abs() / 0.30).clamp(0.0, 1.0) } else { 0.0 };
                    let crest_dist = if has_air { (1.0 - dist[n] / 2.6).clamp(0.0, 1.0) } else { 0.0 };
                    let near_crest = crest_phi.max(crest_dist * 0.72);
                    if near_crest > 0.01 {
                        let speed_ag = ((u_norm - 0.28) / 0.58).clamp(0.0, 1.0);
                        let vort_ag = ((v_norm - 0.35) / 0.65).clamp(0.0, 1.0);
                        let agitation = (speed_ag * 0.80 + vort_ag * 0.35).clamp(0.0, 1.0);
                        let foam_w = (near_crest * agitation * 0.86).clamp(0.0, 0.88);
                        for ch in 0..3 {
                            rgb[ch] = rgb[ch] * (1.0 - foam_w) + foam[ch] * foam_w;
                        }
                    }
                }
                [
                    ((air_f[0] * (1.0 - alpha) + rgb[0] * alpha) * 255.0).round().clamp(0.0, 255.0) as u8,
                    ((air_f[1] * (1.0 - alpha) + rgb[1] * alpha) * 255.0).round().clamp(0.0, 255.0) as u8,
                    ((air_f[2] * (1.0 - alpha) + rgb[2] * alpha) * 255.0).round().clamp(0.0, 255.0) as u8,
                ]
            } else {
                air_bg
            };
            let s = fr.solid[n] as f32 / 255.0;
            img.pixels[(h - 1 - j) * w + i] = Color32::from_rgb(
                lerp_u8(c[0], solid_c[0], s),
                lerp_u8(c[1], solid_c[1], s),
                lerp_u8(c[2], solid_c[2], s),
            );
        }
    }
    img
}

/// Frame of the domain nearest to time `t`.
pub fn frame_at(d: &DomainViz, t: f64) -> usize {
    let i = d.frames.partition_point(|f| f.t < t);
    if i == 0 {
        0
    } else if i >= d.frames.len() {
        d.frames.len() - 1
    } else if (d.frames[i].t - t).abs() < (t - d.frames[i - 1].t).abs() {
        i
    } else {
        i - 1
    }
}

/// Frame `fi` of the domain: the stored plane, or the plane `cut` = (axis, position across the box) cut from its volume
/// (None: the frame has no volume).
fn frame_view(d: &DomainViz, fi: usize, cut: Option<(usize, f64)>) -> Option<Cow<'_, FieldFrame>> {
    match cut {
        None => d.frames.get(fi).map(Cow::Borrowed),
        Some((a, pos)) => d.frames.get(fi)?.cut_plane(d.size, d.axes, a, pos).map(Cow::Owned),
    }
}

/// Mean of the frames of the second half of the run (frames of one size only; a followed box keeps the
/// origin of the last frame). `cut`: the mean of the cut plane (see [`frame_view`]).
fn mean_frame(d: &DomainViz, cut: Option<(usize, f64)>) -> Option<FieldFrame> {
    let last_i = d.frames.len().checked_sub(1)?;
    let t_half = 0.5 * (d.frames[0].t + d.frames[last_i].t);
    let last = frame_view(d, last_i, cut)?;
    let np = last.w * last.h;
    // running sums of the fields (left empty where the frames have none, e.g. the normal velocity of a 2D lattice)
    let acc = |s: &mut Vec<f32>, v: &[f32]| {
        if v.len() != np {
            return;
        }
        if s.is_empty() {
            s.resize(np, 0.0);
        }
        for (a, b) in s.iter_mut().zip(v) {
            *a += *b;
        }
    };
    let (mut ua, mut ub, mut un, mut p, mut temp) = (vec![], vec![], vec![], vec![], vec![]);
    let mut solid = vec![0.0f32; np];
    let mut extra: Vec<Vec<f32>> = last.extra.iter().map(|_| vec![]).collect();
    let mut count = 0usize;
    for fi in 0..=last_i {
        if d.frames[fi].t < t_half {
            continue;
        }
        let Some(f) = frame_view(d, fi, cut) else { continue };
        if f.w != last.w || f.h != last.h || f.solid.len() != np {
            continue;
        }
        count += 1;
        acc(&mut ua, &f.ua);
        acc(&mut ub, &f.ub);
        acc(&mut un, &f.un);
        acc(&mut p, &f.p);
        acc(&mut temp, &f.temp);
        for (a, b) in solid.iter_mut().zip(&f.solid) {
            *a += *b as f32;
        }
        for (s, e) in extra.iter_mut().zip(&f.extra) {
            acc(s, &e.v);
        }
    }
    let n = count.max(1) as f32;
    let mean = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| x / n).collect() };
    Some(FieldFrame {
        t: last.t,
        w: last.w,
        h: last.h,
        origin: last.origin,
        ua: mean(ua),
        ub: mean(ub),
        un: mean(un),
        p: mean(p),
        temp: mean(temp),
        solid: solid.iter().map(|x| (x / n).round().clamp(0.0, 255.0) as u8).collect(),
        lo_n: last.lo_n,
        poses: last.poses.clone(),
        surf_p: last.surf_p.clone(),
        vol: None,
        extra: extra.into_iter().map(|v| omp::cfd::viz::ExtraPlane { v: mean(v) }).collect(),
        particles: last.particles.clone(),
    })
}

/// Marching-squares contour segments of `phi = 0.5` in pixel coordinates (skipping solid cells).
fn phi_contour(fr: &FieldFrame, phi: &[f32]) -> Vec<([f32; 2], [f32; 2])> {
    let (w, h) = (fr.w, fr.h);
    if w < 2 || h < 2 || phi.len() != w * h || fr.solid.len() != w * h {
        return vec![];
    }
    let lerp = |pa: [f32; 2], pb: [f32; 2], va: f32, vb: f32| -> [f32; 2] {
        let t = if (vb - va).abs() > 1e-12 { ((0.5 - va) / (vb - va)).clamp(0.0, 1.0) } else { 0.5 };
        [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])]
    };
    let mut segs = Vec::new();
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            let n00 = j * w + i;
            let n10 = n00 + 1;
            let n11 = n00 + w + 1;
            let n01 = n00 + w;
            if fr.solid[n00] > 127 || fr.solid[n10] > 127 || fr.solid[n11] > 127 || fr.solid[n01] > 127 {
                continue;
            }
            let (v0, v1, v2, v3) = (phi[n00], phi[n10], phi[n11], phi[n01]);
            if !(v0.is_finite() && v1.is_finite() && v2.is_finite() && v3.is_finite()) {
                continue;
            }
            let case = (v0 >= 0.5) as u8
                | (((v1 >= 0.5) as u8) << 1)
                | (((v2 >= 0.5) as u8) << 2)
                | (((v3 >= 0.5) as u8) << 3);
            if case == 0 || case == 15 {
                continue;
            }
            let (x0, y0) = (i as f32, j as f32);
            let p0 = [x0, y0];
            let p1 = [x0 + 1.0, y0];
            let p2 = [x0 + 1.0, y0 + 1.0];
            let p3 = [x0, y0 + 1.0];
            let edge = |e: u8| -> [f32; 2] {
                match e {
                    0 => lerp(p0, p1, v0, v1),
                    1 => lerp(p1, p2, v1, v2),
                    2 => lerp(p3, p2, v3, v2),
                    _ => lerp(p0, p3, v0, v3),
                }
            };
            let pairs: &[(u8, u8)] = match case {
                1 | 14 => &[(3, 0)],
                2 | 13 => &[(0, 1)],
                3 | 12 => &[(3, 1)],
                4 | 11 => &[(1, 2)],
                6 | 9 => &[(0, 2)],
                7 | 8 => &[(3, 2)],
                5 => {
                    if 0.25 * (v0 + v1 + v2 + v3) >= 0.5 {
                        &[(3, 2), (0, 1)]
                    } else {
                        &[(3, 0), (1, 2)]
                    }
                }
                10 => {
                    if 0.25 * (v0 + v1 + v2 + v3) >= 0.5 {
                        &[(3, 0), (1, 2)]
                    } else {
                        &[(3, 2), (0, 1)]
                    }
                }
                _ => &[],
            };
            for &(a, b) in pairs {
                segs.push((edge(a), edge(b)));
            }
        }
    }
    segs
}

/// Evenly spread streamlines of the in-plane velocity (pixel coordinates, RK2 both ways from seeds on a
/// grid; a line stops in solids, at stagnation, at the border or when it runs into a cell another line
/// already passed).
pub fn streamlines(fr: &FieldFrame) -> Lines {
    streamlines_masked(fr, None)
}

fn streamlines_masked(fr: &FieldFrame, phi: Option<&[f32]>) -> Lines {
    let (w, h) = (fr.w, fr.h);
    if w < 4 || h < 4 || fr.ua.len() != w * h {
        return vec![];
    }
    let phi = phi.filter(|p| p.len() == w * h);
    let umax = fr
        .ua
        .iter()
        .zip(&fr.ub)
        .enumerate()
        .filter(|&(n, _)| {
            fr.solid.get(n).is_none_or(|s| *s < 128) && phi.is_none_or(|p| p[n].is_finite() && p[n] >= 0.5)
        })
        .map(|(_, (a, b))| a.hypot(*b))
        .fold(0.0f32, f32::max);
    if umax <= 0.0 {
        return vec![];
    }
    let sample = |x: f32, y: f32| -> Option<[f32; 2]> {
        if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
            return None;
        }
        let (i, j) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
        let (fx, fy) = (x - i as f32, y - j as f32);
        let n = j * w + i;
        if fr.solid[n] > 127 && fr.solid[n + 1] > 127 && fr.solid[n + w] > 127 && fr.solid[n + w + 1] > 127 {
            return None;
        }
        let bil = |v: &[f32]| {
            v[n] * (1.0 - fx) * (1.0 - fy)
                + v[n + 1] * fx * (1.0 - fy)
                + v[n + w] * (1.0 - fx) * fy
                + v[n + w + 1] * fx * fy
        };
        if let Some(pv) = phi {
            let p = bil(pv);
            if !p.is_finite() || p < 0.5 {
                return None;
            }
        }
        Some([bil(&fr.ua), bil(&fr.ub)])
    };
    // occupancy at half the seed spacing
    let sep = ((w.max(h) as f32) / 30.0).max(2.0);
    let cell = 0.5 * sep;
    let (gw, gh) = ((w as f32 / cell).ceil() as usize + 1, (h as f32 / cell).ceil() as usize + 1);
    let mut occ = vec![usize::MAX; gw * gh];
    let gidx = |p: [f32; 2]| ((p[1] / cell) as usize).min(gh - 1) * gw + ((p[0] / cell) as usize).min(gw - 1);
    let mut out: Lines = vec![];
    let step = 0.5f32;
    let max_n = 4 * (w + h);
    let mut j = 0.5 * sep;
    while j < h as f32 {
        let mut i = 0.5 * sep;
        while i < w as f32 {
            let seed = [i, j];
            i += sep;
            if occ[gidx(seed)] != usize::MAX || sample(seed[0], seed[1]).is_none() {
                continue;
            }
            let id = out.len();
            let mut halves: [Vec<[f32; 2]>; 2] = [vec![], vec![]];
            for (k, dir) in [1.0f32, -1.0].iter().enumerate() {
                let mut p = seed;
                for _ in 0..max_n {
                    let Some(u0) = sample(p[0], p[1]) else { break };
                    let s0 = u0[0].hypot(u0[1]);
                    if s0 < 1e-3 * umax {
                        break;
                    }
                    let k1 = [dir * step * u0[0] / s0, dir * step * u0[1] / s0];
                    let Some(u1) = sample(p[0] + 0.5 * k1[0], p[1] + 0.5 * k1[1]) else { break };
                    let s1 = u1[0].hypot(u1[1]).max(1e-12);
                    let q = [p[0] + dir * step * u1[0] / s1, p[1] + dir * step * u1[1] / s1];
                    let g = gidx(q);
                    if occ[g] != usize::MAX && occ[g] != id {
                        break;
                    }
                    occ[g] = id;
                    halves[k].push(q);
                    p = q;
                }
            }
            if halves[0].len() + halves[1].len() < 8 {
                continue;
            }
            let mut line: Vec<[f32; 2]> = halves[1].iter().rev().copied().collect();
            line.push(seed);
            line.extend(halves[0].iter().copied());
            occ[gidx(seed)] = id;
            out.push(line);
        }
        j += sep;
    }
    out
}

/// Quantities of a component or CFD domain: its result channels, the main loads/totals first.
fn qtys(r: &CaseResult, comp: &str) -> Vec<Qty> {
    const PRIMARY: &[&str] = &[
        "drag",
        "lift",
        "thrust",
        "torque",
        "heat flow",
        "wall temperature",
        "speed",
        "temperature",
        "max. flow speed",
        "heat release rate",
        "tonal OASPL",
        "tonal OASPL (all rotors)",
    ];
    let mut v: Vec<Qty> = r
        .channels
        .iter()
        .enumerate()
        .filter(|(_, c)| c.comp == comp)
        .map(|(idx, c)| {
            let nz = r.data.get(idx).is_some_and(|d| viewkit::is_near_zero_slice(d));
            let q = Qty::new(c.name.clone(), c.name.clone(), c.unit.clone()).near_zero(nz);
            if PRIMARY.contains(&c.name.as_str()) || c.name.ends_with(" conversion") { q.primary() } else { q }
        })
        .collect();
    v.sort_by_key(|q| !q.primary);
    v
}

fn series(r: &CaseResult, comp: &str, key: &str) -> Vec<[f64; 2]> {
    r.channels
        .iter()
        .position(|c| c.comp == comp && c.name == key)
        .map(|i| r.time.iter().zip(&r.data[i]).map(|(t, v)| [*t, *v]).collect())
        .unwrap_or_default()
}

impl CfdView {
    pub fn reset(&mut self) {
        self.init = None;
        self.tex = None;
        self.range = None;
        self.avg = None;
        self.cut_frame = None;
        self.cached_vals = None;
        self.part_stats = None;
        self.part_tex = None;
        self.lines = None;
        self.contour = None;
        self.qs.reset();
        self.sel = None;
        self.pinned_probes.clear();
        self.scale.manual = false;
        self.cam.fitted = false;
    }

    fn apply_domain_liquid_defaults(&mut self, d: &DomainViz) {
        let has_phi = d.free_surface || d.extras.iter().any(|m| m.name == "fill fraction φ");
        let has_liq_parts = d.is_sph || d.part_sets.iter().any(|s| s.is_liquid);
        if has_phi {
            self.liquid_mode = LiquidMode::Realistic;
            self.liquid_preset = None;
        }
        if has_liq_parts {
            self.part_color = PartColorMode::LiquidTint;
            self.part_splash_only = false;
        } else if self.part_color == PartColorMode::LiquidTint {
            self.part_color = PartColorMode::Speed;
        }
    }

    /// Defaults for a domain shown for the first time: temperature for heat transfer, realistic liquid for free-surface, the main loads plotted.
    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let Some(c) = &r.cfd else { return };
        let Some(d) = c.domains.get(self.domain.min(c.domains.len().saturating_sub(1))) else { return };
        let key = (case, self.domain, c.domains.as_ptr() as usize, d.frames.len());
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.qs.reset();
        self.sel = None;
        self.cam.fitted = false;
        self.subdomains = d.subdomains.len() > 1;
        if d.thermal {
            self.field = CField::Temperature;
        }
        self.apply_domain_liquid_defaults(d);
        // the stored plane misses the bodies (e.g. a horizontal plane above a body standing on the floor): open on a
        // plane cut from the volume output through them
        if let Some((axis, pos)) = super::cfd3d::body_slice(std::slice::from_ref(d)) {
            let a = match axis {
                super::cfd3d::SliceAxis::X => Some(0),
                super::cfd3d::SliceAxis::Y => Some(1),
                super::cfd3d::SliceAxis::Z => Some(2),
                super::cfd3d::SliceAxis::Plane => None,
            };
            if a.is_some() {
                self.plane = a;
                self.plane_pos = pos;
            }
        }
        for (i, o) in d.objects.iter().enumerate() {
            let q = qtys(r, o);
            // bodies and rotors: their main loads; probes only on request
            if q.iter().any(|x| x.key == "drag" || x.key == "thrust") {
                self.qs.ensure_defaults(i, &q);
            }
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(c) = &r.cfd else { return };
        let u_len = UnitSel::get(ui.ctx(), "m");
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("CFD domain").strong());
            icons::tool_button(
                ui,
                ui_icons::HELP,
                14.0,
                "Solids are shaded grey. Drag to pan, scroll to zoom, double-click to fit.\nHover the field for cell readouts; click the field to pin a probe (right-click a pin or click 'Clear pins' to remove).\nClick the colorbar to configure colormap, Auto/Global/Manual range or log scale.",
            );
        });
        for (i, d) in c.domains.iter().enumerate() {
            let dt_str = if d.is_sph {
                if d.dt > 0.0 { format!("SPH Δt = {}", viewkit::fmt_time(d.dt)) } else { "SPH".into() }
            } else {
                format!("LBM Δt = {}", viewkit::fmt_time(d.dt))
            };
            if ui
                .radio(self.domain == i, &d.comp)
                .on_hover_text(format!(
                    "{}×{}×{} cells, Δx = {} {}, {}, reference speed {} {}, {} frames",
                    d.cells[0],
                    d.cells[1],
                    d.cells[2],
                    fmt2(u_len.v(d.dx)),
                    u_len.shown,
                    dt_str,
                    fmt2(u_vel.v(d.u_ref)),
                    u_vel.shown,
                    d.frames.len()
                ))
                .clicked()
            {
                self.domain = i;
                self.tex = None;
                self.range = None;
                self.avg = None;
                self.cut_frame = None;
                self.cached_vals = None;
                self.part_stats = None;
                self.part_tex = None;
                self.lines = None;
                self.contour = None;
                self.pinned_probes.clear();
                self.scale.manual = false;
                self.cam.fitted = false;
                self.qs.reset();
                self.sel = None;
                self.apply_domain_liquid_defaults(d);
            }
        }
        self.domain = self.domain.min(c.domains.len().saturating_sub(1));
        let Some(d) = c.domains.get(self.domain) else { return };
        let has_phi = d.free_surface || d.extras.iter().any(|m| m.name == "fill fraction φ");
        ui.label(
            RichText::new(format!(
                "{} · {}×{}×{} cells, Δx = {} {}",
                d.plane,
                d.cells[0],
                d.cells[1],
                d.cells[2],
                fmt2(u_len.v(d.dx)),
                u_len.shown
            ))
            .small()
            .weak(),
        );
        ui.separator();
        ui.label(RichText::new("Field").strong());
        for f in CField::ALL {
            let u = f.unit(d);
            let us = UnitSel::get(ui.ctx(), &u);
            let lbl = if has_unit(&us.shown) { format!("{} [{}]", f.name(d), us.shown) } else { f.name(d) };
            if f.available(d) && ui.radio(self.field == f, lbl).clicked() {
                self.field = f;
                self.scale.manual = false;
                if has_phi && self.liquid_mode == LiquidMode::Realistic {
                    self.liquid_mode = LiquidMode::FieldInLiquid;
                }
            }
        }
        // further scalar fields of the domain (chemistry: species fractions, heat release rate, ...), searchable & grouped
        if !d.extras.is_empty() {
            let need_search = d.extras.len() > 6;
            if need_search {
                ui.add_space(2.0);
                let q_low = self.field_search.trim().to_lowercase();
                let n_match = if q_low.is_empty() {
                    d.extras.len()
                } else {
                    d.extras
                        .iter()
                        .filter(|m| m.name.to_lowercase().contains(&q_low) || m.group.to_lowercase().contains(&q_low))
                        .count()
                };
                let match_lbl = (!q_low.is_empty()).then(|| format!("{n_match}/{}", d.extras.len()));
                viewkit::search_box(
                    ui,
                    ui.scope_id().with(("cfd_field_search", self.domain)),
                    &mut self.field_search,
                    "Filter species / fields…",
                    match_lbl.as_deref(),
                );
            } else {
                self.field_search.clear();
            }
            let q_low = self.field_search.trim().to_lowercase();
            // Preserve group order while collecting indices per group
            let mut groups: Vec<(String, Vec<usize>)> = vec![];
            for (i, m) in d.extras.iter().enumerate() {
                if !q_low.is_empty()
                    && !m.name.to_lowercase().contains(&q_low)
                    && !m.group.to_lowercase().contains(&q_low)
                {
                    continue;
                }
                let gname = if m.group.is_empty() { "Scalars".to_string() } else { m.group.clone() };
                if let Some((_, list)) = groups.iter_mut().find(|(g, _)| *g == gname) {
                    list.push(i);
                } else {
                    groups.push((gname, vec![i]));
                }
            }
            for (gname, idxs) in groups {
                let has_sel = idxs.iter().any(|&i| self.field == CField::Extra(i));
                if need_search || idxs.len() > 4 {
                    let hdr = format!("{gname} ({})", idxs.len());
                    egui::CollapsingHeader::new(RichText::new(hdr).small().strong())
                        .id_salt(("cfd_extra_grp", self.domain, &gname))
                        .default_open(has_sel || !q_low.is_empty() || idxs.len() <= 4)
                        .show(ui, |ui| {
                            for i in idxs {
                                let m = &d.extras[i];
                                let f = CField::Extra(i);
                                let us = UnitSel::get(ui.ctx(), &m.unit);
                                let lbl = if has_unit(&us.shown) {
                                    format!("{} [{}]", m.name, us.shown)
                                } else {
                                    m.name.clone()
                                };
                                if ui.radio(self.field == f, lbl).clicked() {
                                    self.field = f;
                                    self.scale.manual = false;
                                    if has_phi && self.liquid_mode == LiquidMode::Realistic {
                                        self.liquid_mode = if m.name == "fill fraction φ" {
                                            LiquidMode::FullField
                                        } else {
                                            LiquidMode::FieldInLiquid
                                        };
                                    }
                                }
                            }
                        });
                } else {
                    if !gname.is_empty() && gname != "Scalars" {
                        ui.label(RichText::new(&gname).small().strong());
                    }
                    for i in idxs {
                        let m = &d.extras[i];
                        let f = CField::Extra(i);
                        let us = UnitSel::get(ui.ctx(), &m.unit);
                        let lbl =
                            if has_unit(&us.shown) { format!("{} [{}]", m.name, us.shown) } else { m.name.clone() };
                        if ui.radio(self.field == f, lbl).clicked() {
                            self.field = f;
                            self.scale.manual = false;
                            if has_phi && self.liquid_mode == LiquidMode::Realistic {
                                self.liquid_mode = if m.name == "fill fraction φ" {
                                    LiquidMode::FullField
                                } else {
                                    LiquidMode::FieldInLiquid
                                };
                            }
                        }
                    }
                }
            }
        }
        if !self.field.available(d) {
            self.field = CField::Speed;
        }
        ui.checkbox(&mut self.mean, "Mean over the second half of the run")
            .on_hover_text("Time average of the stored frames (the developed flow: mean wake, mean temperature field)");
        // the plane of a 3D domain: the stored one at full resolution, or any plane cut from the volume output
        if d.dim3 && d.frames.iter().any(|f| f.vol.is_some()) {
            ui.separator();
            ui.label(RichText::new("Plane").strong());
            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_value(&mut self.plane, None, "stored")
                    .on_hover_text(format!("The output plane stored at full resolution: {}", d.plane))
                    .changed()
                {
                    self.cam.fitted = false;
                }
                for (a, name) in ["x", "y", "z"].iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.plane, Some(a), *name)
                        .on_hover_text(format!(
                            "Plane normal to {name} cut from the volume output (block resolution, interpolated)"
                        ))
                        .changed()
                    {
                        self.cam.fitted = false;
                    }
                }
            });
            if let Some(a) = self.plane {
                let size = d.size[a];
                ui.add(egui::Slider::new(&mut self.plane_pos, 0.0..=1.0).text("position").max_decimals(2))
                    .on_hover_text("Position across the box (0: lower face, 1: upper face)");
                ui.label(
                    RichText::new(format!(
                        "{} = {} {} from lower face (box {} {})",
                        ["x", "y", "z"][a],
                        fmt2(u_len.v(self.plane_pos.clamp(0.0, 1.0) * size)),
                        u_len.shown,
                        fmt2(u_len.v(size)),
                        u_len.shown,
                    ))
                    .small()
                    .weak(),
                );
            }
        }
        ui.separator();
        ui.label(RichText::new("Display").strong());
        self.vis.controls(ui, "Field map", false);
        ui.horizontal_wrapped(|ui| {
            ui.label("Colormap");
            egui::ComboBox::from_id_salt("cfd_cmap")
                .selected_text(self.cmap.map(|c| c.name()).unwrap_or("Automatic"))
                .width(120.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_value(&mut self.cmap, None, "Automatic").clicked() {
                        self.scale.auto_cmap = true;
                    }
                    for c in Colormap::ALL {
                        if ui.selectable_value(&mut self.cmap, Some(c), c.name()).clicked() {
                            self.scale.auto_cmap = false;
                            self.scale.cmap = c;
                        }
                    }
                });
        });
        if ui.checkbox(&mut self.fixed, "One color scale for the whole run").changed() {
            self.scale.global_range = self.fixed;
            self.scale.manual = false;
        }
        ui.checkbox(&mut self.scale.log_scale, "Logarithmic color scale").on_hover_text(
            "Logarithmic mapping for positive field magnitudes (also accessible by clicking the colorbar)",
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Flow lines");
            ui.selectable_value(&mut self.overlay, Overlay::None, "none");
            ui.selectable_value(&mut self.overlay, Overlay::Arrows, "arrows");
            ui.selectable_value(&mut self.overlay, Overlay::Streamlines, "streamlines");
        });
        ui.checkbox(&mut self.probes, "Probes (with their values)");
        let has_parts = !d.part_sets.is_empty() || d.frames.iter().any(|f| !f.particles.is_empty());
        let has_liq_parts = d.is_sph || d.part_sets.iter().any(|s| s.is_liquid);
        if has_phi {
            ui.horizontal_wrapped(|ui| {
                ui.label("Liquid display");
                egui::ComboBox::from_id_salt("cfd_liquid_mode")
                    .selected_text(self.liquid_mode.label())
                    .width(134.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.liquid_mode,
                            LiquidMode::Realistic,
                            LiquidMode::Realistic.label(),
                        );
                        ui.selectable_value(
                            &mut self.liquid_mode,
                            LiquidMode::FieldInLiquid,
                            LiquidMode::FieldInLiquid.label(),
                        );
                        ui.selectable_value(
                            &mut self.liquid_mode,
                            LiquidMode::FullField,
                            LiquidMode::FullField.label(),
                        );
                    });
            });
            if self.liquid_mode == LiquidMode::Realistic
                || (has_liq_parts && self.particles && self.part_color == PartColorMode::LiquidTint)
            {
                let auto_lbl = format!("Auto ({})", d.liquid_style.label());
                let cur_lbl = self.liquid_preset.map(|p| p.label().to_string()).unwrap_or_else(|| auto_lbl.clone());
                ui.horizontal_wrapped(|ui| {
                    ui.label("Liquid style");
                    egui::ComboBox::from_id_salt("cfd_liquid_style").selected_text(cur_lbl).width(138.0).show_ui(
                        ui,
                        |ui| {
                            ui.selectable_value(&mut self.liquid_preset, None, auto_lbl);
                            for preset in LiquidAppearance::ALL {
                                ui.selectable_value(&mut self.liquid_preset, Some(preset), preset.label());
                            }
                        },
                    );
                });
            }
            ui.checkbox(&mut self.free_surface, "Free surface (φ = 0.5)");
        }
        if has_parts {
            let has_part_p = d.frames.iter().any(|f| f.particles.iter().any(|pf| !pf.pressure.is_empty()));
            let has_part_t = d.frames.iter().any(|f| f.particles.iter().any(|pf| !pf.temp.is_empty()));
            let has_part_splash = d.frames.iter().any(|f| f.particles.iter().any(|pf| !pf.splash.is_empty()));
            if (self.part_color == PartColorMode::Pressure && !has_part_p)
                || (self.part_color == PartColorMode::Temperature && !has_part_t)
                || (self.part_color == PartColorMode::LiquidTint && !has_liq_parts && !has_phi)
            {
                self.part_color = PartColorMode::Speed;
            }
            let part_lbl = if d.is_sph { "SPH fluid particles" } else { "Lagrangian particles" };
            ui.checkbox(&mut self.particles, part_lbl);
            if self.particles {
                ui.horizontal_wrapped(|ui| {
                    ui.add_space(12.0);
                    ui.label("Color");
                    egui::ComboBox::from_id_salt("cfd_part_color")
                        .selected_text(self.part_color.label())
                        .width(115.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.part_color,
                                PartColorMode::Speed,
                                PartColorMode::Speed.label(),
                            );
                            if has_part_p {
                                ui.selectable_value(
                                    &mut self.part_color,
                                    PartColorMode::Pressure,
                                    PartColorMode::Pressure.label(),
                                );
                            }
                            if has_part_t {
                                ui.selectable_value(
                                    &mut self.part_color,
                                    PartColorMode::Temperature,
                                    PartColorMode::Temperature.label(),
                                );
                            }
                            if has_liq_parts || has_phi {
                                ui.selectable_value(
                                    &mut self.part_color,
                                    PartColorMode::LiquidTint,
                                    PartColorMode::LiquidTint.label(),
                                );
                            }
                            ui.selectable_value(
                                &mut self.part_color,
                                PartColorMode::BySet,
                                PartColorMode::BySet.label(),
                            );
                        });
                });
                if !has_phi && has_liq_parts && self.part_color == PartColorMode::LiquidTint {
                    let auto_lbl = format!("Auto ({})", d.liquid_style.label());
                    let cur_lbl = self.liquid_preset.map(|p| p.label().to_string()).unwrap_or_else(|| auto_lbl.clone());
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(12.0);
                        ui.label("Style");
                        egui::ComboBox::from_id_salt("cfd_part_liquid_style")
                            .selected_text(cur_lbl)
                            .width(126.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.liquid_preset, None, auto_lbl);
                                for preset in LiquidAppearance::ALL {
                                    ui.selectable_value(&mut self.liquid_preset, Some(preset), preset.label());
                                }
                            });
                    });
                }
                ui.horizontal_wrapped(|ui| {
                    ui.add_space(12.0);
                    ui.checkbox(&mut self.part_trails, "Velocity tails")
                        .on_hover_text("Draw subtle velocity-direction streaks behind moving particles");
                });
                if has_part_splash {
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(12.0);
                        ui.checkbox(&mut self.part_splash_only, "Splash droplets only")
                            .on_hover_text("Show only free-surface crest and spray particles (splash > 0.35)");
                    });
                }
            }
        }
        if !d.subdomains.is_empty() {
            ui.checkbox(&mut self.subdomains, "Sub-domains");
        }
        ui.checkbox(&mut self.plot, "Graphs of the checked quantities");
        ui.separator();
        ui.label(RichText::new("Objects & Domain").strong());
        let dom_ci = d.objects.len();
        if let Some(ci) = self.sel.filter(|i| *i <= dom_ci) {
            let comp = if ci == dom_ci { &d.comp } else { &d.objects[ci] };
            self.qs.ensure_defaults(ci, &qtys(r, comp));
        }
        self.qs.begin_tree(r.time.len());
        self.qs.track(self.sel);
        if !qtys(r, &d.comp).is_empty()
            && self.qs.node(ui, dom_ci, &format!("{} (domain)", d.comp), self.sel == Some(dom_ci), &|| qtys(r, &d.comp))
        {
            self.sel = if self.sel == Some(dom_ci) { None } else { Some(dom_ci) };
        }
        for (i, o) in d.objects.iter().enumerate() {
            if self.qs.node(ui, i, o, self.sel == Some(i), &|| qtys(r, o)) {
                self.sel = if self.sel == Some(i) { None } else { Some(i) };
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = if self.sel == Some(ci) { None } else { Some(ci) };
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        self.ensure_init(case, r);
        let t = times(r).get(k).copied().or_else(|| r.time.get(k).copied()).unwrap_or(0.0);
        let Some(c) = &r.cfd else { return };
        let Some(d0) = c.domains.get(self.domain.min(c.domains.len().saturating_sub(1))) else { return };
        if d0.frames.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_CFD,
                "No CFD field frames",
                "This domain has no recorded flow-field frames to display.",
            );
            return;
        }
        let fptr = d0.frames.as_ptr() as usize;
        let flen = d0.frames.len();
        // the plane: the stored output plane, or a plane across the box cut from the volume output
        let cut: Option<(usize, f64)> = self
            .plane
            .filter(|_| d0.dim3 && d0.frames.iter().any(|f| f.vol.is_some()))
            .map(|a| (a, self.plane_pos.clamp(0.0, 1.0)));
        let pkey: PlaneKey = match cut {
            None => (0, 0),
            Some((a, pos)) => (1 + a, pos.to_bits()),
        };
        let view_dom: Option<DomainViz> = cut.map(|(a, pos)| d0.plane_view(a, pos));
        // geometry of the shown plane (its frames stay in `d0`)
        let d: &DomainViz = view_dom.as_ref().unwrap_or(d0);
        if self.mean && self.avg.as_ref().is_none_or(|(k2, _)| *k2 != (case, self.domain, fptr, flen, pkey)) {
            self.avg = mean_frame(d0, cut).map(|f| ((case, self.domain, fptr, flen, pkey), f));
        }
        let mean = self.mean && self.avg.is_some();
        let fi = if mean { usize::MAX } else { frame_at(d0, t) };
        if !mean && let Some((a, pos)) = cut {
            let ckey: CutKey = (case, self.domain, fptr, flen, fi, pkey);
            if self.cut_frame.as_ref().is_none_or(|(k2, _)| *k2 != ckey) {
                self.cut_frame =
                    d0.frames.get(fi).and_then(|f| f.cut_plane(d0.size, d0.axes, a, pos)).map(|f| (ckey, f));
            }
        }
        let fr: &FieldFrame = if mean {
            &self.avg.as_ref().unwrap().1
        } else if cut.is_some() {
            match &self.cut_frame {
                Some((_, f)) => f,
                None => {
                    viewkit::empty_state(
                        ui,
                        ui_icons::PHYS_CFD,
                        "No 3D volume output",
                        "The frames of this domain have no volume output to cut arbitrary planes from. Select 'stored' plane in the sidebar.",
                    );
                    return;
                }
            }
        } else {
            match d0.frames.get(fi) {
                Some(f) => f,
                None => return,
            }
        };
        let field = if self.field.available(d) { self.field } else { CField::Speed };
        let signed = field.signed(d);
        let unit = field.unit(d);
        let u_field = UnitSel::get(ui.ctx(), &unit);
        let u_len = UnitSel::get(ui.ctx(), "m");
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
        let u_p = UnitSel::get(ui.ctx(), "Pa");
        let u_t = UnitSel::get(ui.ctx(), "K");
        self.scale.global_range = self.fixed;
        self.scale.auto_cmap = self.cmap.is_none();
        if let Some(cm) = self.cmap {
            self.scale.cmap = cm;
        }
        let cmap = if self.scale.auto_cmap {
            if signed { Colormap::Diverging } else { Colormap::Turbo }
        } else {
            self.scale.cmap
        };
        let phi_idx = d.extras.iter().position(|m| m.name == "fill fraction φ");
        let phi_slice: Option<&[f32]> = phi_idx
            .and_then(|idx| fr.extra.get(idx))
            .map(|e| e.v.as_slice())
            .filter(|v| v.len() == fr.w * fr.h && v.iter().any(|x| x.is_finite()));
        let has_free_surface = d0.free_surface || phi_idx.is_some();
        let eff_liquid_mode = if has_free_surface && phi_slice.is_some() { Some(self.liquid_mode) } else { None };
        let cache_liquid_mode = eff_liquid_mode.unwrap_or(LiquidMode::FullField);
        let style = self.liquid_preset.unwrap_or(d0.liquid_style);
        let vkey: ValsKey = (case, self.domain, fptr, flen, fi, field, pkey);
        if self.cached_vals.as_ref().is_none_or(|(k2, _)| *k2 != vkey) {
            self.cached_vals = Some((vkey, values(field, fr, d)));
        }
        let vals: &[f32] = &self.cached_vals.as_ref().unwrap().1;
        let mask_range_phi = if eff_liquid_mode == Some(LiquidMode::FieldInLiquid) { phi_slice } else { None };
        let (auto_lo, auto_hi) = if mean {
            finalize_range(
                minmax_masked(vals, &fr.solid, mask_range_phi).or_else(|| minmax_masked(vals, &fr.solid, None)),
                signed,
            )
        } else if self.scale.global_range {
            let key: RangeKey = (case, self.domain, fptr, flen, field, false, pkey, cache_liquid_mode);
            match &self.range {
                Some((k2, rg)) if *k2 == key => *rg,
                _ => {
                    let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
                    // skip the start-up frame (impulsive start) when there are enough frames
                    let nf = d0.frames.len();
                    let skip = if nf > 4 { 1 } else { 0 };
                    // a cut plane takes at most a dozen frames of the run (a cut of every frame at each move of the
                    // position slider would be slow)
                    let step = if cut.is_some() { ((nf - skip) / 12).max(1) } else { 1 };
                    let use_liq_mask = eff_liquid_mode == Some(LiquidMode::FieldInLiquid);
                    for f2 in (skip..nf).step_by(step) {
                        let Some(f) = frame_view(d0, f2, cut) else { continue };
                        let f_phi = if use_liq_mask {
                            phi_idx
                                .and_then(|pi| f.extra.get(pi))
                                .map(|e| e.v.as_slice())
                                .filter(|v| v.len() == f.w * f.h)
                        } else {
                            None
                        };
                        if let Some((x, y)) = minmax_masked(&values(field, &f, d), &f.solid, f_phi) {
                            a = a.min(x);
                            b = b.max(y);
                        }
                    }
                    let rg = if a.is_finite() {
                        finalize_range(Some((a, b)), signed)
                    } else {
                        range_of(vals, &fr.solid, signed)
                    };
                    self.range = Some((key, rg));
                    rg
                }
            }
        } else {
            finalize_range(
                minmax_masked(vals, &fr.solid, mask_range_phi).or_else(|| minmax_masked(vals, &fr.solid, None)),
                signed,
            )
        };
        let (disp_auto_lo, disp_auto_hi) = {
            let a = u_field.v(auto_lo as f64) as f32;
            let b = u_field.v(auto_hi as f64) as f32;
            if a <= b { (a, b) } else { (b, a) }
        };
        let (lo_d, hi_d) = if self.scale.manual
            && self.scale.min.is_finite()
            && self.scale.max.is_finite()
            && self.scale.min < self.scale.max
        {
            (self.scale.min as f32, self.scale.max as f32)
        } else {
            (disp_auto_lo, disp_auto_hi)
        };
        let log_scale = self.scale.log_scale && !signed && hi_d > 0.0;
        let (c_lo, c_hi) = if log_scale {
            let lhi = hi_d.max(1e-30).log10();
            let llo = lo_d.max(hi_d * 1e-6).max(1e-30).log10().min(lhi - 0.1);
            (llo, lhi)
        } else {
            (lo_d, hi_d)
        };
        let dark = ui.visuals().dark_mode;
        let primary = self.vis.primary;
        // texture
        let key: TexKey = (
            (case, self.domain, fptr, flen, fi, field, cmap as u8, self.scale.global_range, mean, primary, pkey),
            (cache_liquid_mode, self.liquid_preset, dark, log_scale, c_lo.to_bits(), c_hi.to_bits()),
        );
        if self.tex.as_ref().is_none_or(|(k2, _)| *k2 != key) {
            let img = if primary
                && eff_liquid_mode == Some(LiquidMode::Realistic)
                && let Some(phi) = phi_slice
            {
                build_realistic_liquid_image(fr, d, phi, style, dark)
            } else {
                let field_mask_phi =
                    if primary && eff_liquid_mode == Some(LiquidMode::FieldInLiquid) { phi_slice } else { None };
                let air_bg = if dark { [24u8, 27, 34] } else { [236u8, 240, 246] };
                let solid_c = if field_mask_phi.is_some() {
                    if dark { [76u8, 80, 88] } else { [138, 142, 150] }
                } else if dark {
                    [70u8, 72, 78]
                } else {
                    [150, 152, 158]
                };
                // the field map hidden: a plain ground, the solids stay
                let ground = if dark { [28u8, 30, 36] } else { [238, 239, 242] };
                let mut img = egui::ColorImage {
                    size: [fr.w, fr.h],
                    pixels: vec![Color32::BLACK; fr.w * fr.h],
                    source_size: Vec2::new(fr.w as f32, fr.h as f32),
                };
                for j in 0..fr.h {
                    for i in 0..fr.w {
                        let n = j * fr.w + i;
                        let vd = u_field.v(vals[n] as f64) as f32;
                        let mv = if log_scale { vd.max(1e-30).log10() } else { vd };
                        let tv = ((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0);
                        let raw = if primary { cmap.eval(tv as f64) } else { ground };
                        let c = if let Some(phi) = field_mask_phi {
                            let p = if phi[n].is_finite() { phi[n] } else { 0.0 };
                            let a = smoothstep(0.38, 0.62, p);
                            [
                                lerp_u8(air_bg[0], raw[0], a),
                                lerp_u8(air_bg[1], raw[1], a),
                                lerp_u8(air_bg[2], raw[2], a),
                            ]
                        } else {
                            raw
                        };
                        let s = fr.solid[n] as f32 / 255.0;
                        // image rows run top-down, the plane's vertical axis bottom-up
                        img.pixels[(fr.h - 1 - j) * fr.w + i] = Color32::from_rgb(
                            lerp_u8(c[0], solid_c[0], s),
                            lerp_u8(c[1], solid_c[1], s),
                            lerp_u8(c[2], solid_c[2], s),
                        );
                    }
                }
                img
            };
            let tex = ui.ctx().load_texture("cfd_field", img, egui::TextureOptions::LINEAR);
            self.tex = Some((key, tex));
        }
        let when = if mean {
            format!("mean over t = {} … {}", viewkit::fmt_time(0.5 * (d0.frames[0].t + fr.t)), viewkit::fmt_time(fr.t))
        } else {
            format!("t = {}", viewkit::fmt_time(fr.t))
        };
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Fit").on_hover_text("Reset zoom and center").clicked() {
                self.cam.fitted = false;
            }
            if !self.pinned_probes.is_empty()
                && ui
                    .small_button(format!("Clear pins ({})", self.pinned_probes.len()))
                    .on_hover_text("Remove all click-pinned field probes (or right-click a pin)")
                    .clicked()
            {
                self.pinned_probes.clear();
            }
            let title = if primary && eff_liquid_mode == Some(LiquidMode::Realistic) {
                format!(
                    "{} — {} ({}), {} ({})",
                    d.comp,
                    style.label(),
                    if d0.is_sph { "SPH liquid" } else { "free surface" },
                    when,
                    d.plane
                )
            } else {
                let u_str = if has_unit(&u_field.shown) { format!(" [{}]", u_field.shown) } else { String::new() };
                format!(
                    "{} — {}{}{}, {} ({})",
                    d.comp,
                    field.name(d),
                    u_str,
                    if primary { "" } else { " (field map hidden)" },
                    when,
                    d.plane
                )
            };
            ui.label(RichText::new(title).strong());
        });
        let bpf_rows = collect_bpf_bars(r, d, t);
        let bpf_h = if !bpf_rows.is_empty() && self.plot {
            let per_row = ((ui.available_width() - 24.0) / 96.0).floor().max(1.0) as usize;
            let n_rows = bpf_rows.len().div_ceil(per_row);
            (32.0 + n_rows as f32 * 48.0).min(170.0)
        } else {
            0.0
        };
        let plot_h = if self.plot { (ui.available_height() * 0.32).clamp(140.0, 280.0) } else { 0.0 };
        let avail = Vec2::new(ui.available_width(), (ui.available_height() - plot_h - bpf_h - 8.0).max(120.0));
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        let (bg, tc, _) = viewkit::theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        let aspect = (d.extent[0] / d.extent[1].max(1e-12)) as f32;
        let cw = 560.0_f32;
        let ch = (cw / aspect.max(1e-4)).clamp(80.0, 900.0);
        self.cam.handle(ui, &resp, [0.0, 0.0], [cw, ch], 115.0);
        let img_r = Rect::from_min_size(rect.min + self.cam.pan, Vec2::new(cw, ch) * self.cam.zoom);
        let cp = painter.with_clip_rect(rect);
        if let Some((_, tex)) = &self.tex {
            cp.image(tex.id(), img_r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        cp.rect_stroke(img_r, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.5)), StrokeKind::Outside);
        let ax = ["x", "y", "z"];
        let to_screen = |p: [f64; 2]| {
            Pos2::new(
                img_r.left() + (p[0] / d.extent[0]) as f32 * img_r.width(),
                img_r.bottom() - (p[1] / d.extent[1]) as f32 * img_r.height(),
            )
        };
        let px = |p: [f32; 2]| {
            Pos2::new(
                img_r.left() + (p[0] + 0.5) / fr.w as f32 * img_r.width(),
                img_r.bottom() - (p[1] + 0.5) / fr.h as f32 * img_r.height(),
            )
        };
        cp.text(
            img_r.left_bottom() + Vec2::new(0.0, 4.0),
            Align2::LEFT_TOP,
            format!("{} = {} {}", ax[d.axes[0]], fmt2(u_len.v(fr.origin[0])), u_len.shown),
            FontId::proportional(theme::FONT_MIN),
            tc,
        );
        cp.text(
            img_r.right_bottom() + Vec2::new(0.0, 4.0),
            Align2::RIGHT_TOP,
            format!("{} {}", fmt2(u_len.v(fr.origin[0] + d.extent[0])), u_len.shown),
            FontId::proportional(theme::FONT_MIN),
            tc,
        );
        cp.text(
            img_r.left_bottom() + Vec2::new(-4.0, 0.0),
            Align2::RIGHT_BOTTOM,
            format!("{} = {} {}", ax[d.axes[1]], fmt2(u_len.v(fr.origin[1])), u_len.shown),
            FontId::proportional(theme::FONT_MIN),
            tc,
        );
        cp.text(
            img_r.left_top() + Vec2::new(-4.0, 0.0),
            Align2::RIGHT_TOP,
            format!("{} {}", fmt2(u_len.v(fr.origin[1] + d.extent[1])), u_len.shown),
            FontId::proportional(theme::FONT_MIN),
            tc,
        );
        let mask_air =
            matches!(eff_liquid_mode, Some(LiquidMode::Realistic | LiquidMode::FieldInLiquid)) && phi_slice.is_some();
        let line_c = if eff_liquid_mode == Some(LiquidMode::Realistic) {
            Color32::from_white_alpha(205)
        } else if dark {
            Color32::from_white_alpha(190)
        } else if !primary {
            Color32::from_black_alpha(185)
        } else {
            Color32::from_black_alpha(175)
        };
        let line_halo = if dark { Color32::from_black_alpha(95) } else { Color32::from_white_alpha(115) };
        match self.overlay {
            Overlay::Arrows
                if fr.w > 4
                    && fr.h > 4
                    && fr.ua.len() == fr.w * fr.h
                    && fr.ub.len() == fr.w * fr.h
                    && fr.solid.len() == fr.w * fr.h =>
            {
                let step = ((fr.w.max(fr.h)) / 28).max(2);
                let umax = fr
                    .ua
                    .iter()
                    .zip(&fr.ub)
                    .enumerate()
                    .filter(|&(n, _)| {
                        fr.solid.get(n).is_none_or(|s| *s <= 100)
                            && (!mask_air || phi_slice.is_none_or(|p| p[n].is_finite() && p[n] >= 0.5))
                    })
                    .map(|(_, (a, b))| a.hypot(*b))
                    .fold(1e-12f32, f32::max);
                let cell = img_r.width() / fr.w as f32;
                let len = cell * step as f32 * 0.9;
                let stroke = Stroke::new(1.0, line_c);
                for j in (step / 2..fr.h).step_by(step) {
                    for i in (step / 2..fr.w).step_by(step) {
                        let n = j * fr.w + i;
                        if fr.solid[n] > 100 {
                            continue;
                        }
                        if mask_air && phi_slice.is_some_and(|p| !p[n].is_finite() || p[n] < 0.5) {
                            continue;
                        }
                        let (a, b) = (fr.ua[n] / umax, fr.ub[n] / umax);
                        let p0 = px([i as f32, j as f32]);
                        let v = Vec2::new(a, -b) * len;
                        if v.length() < 1.0 {
                            continue;
                        }
                        cp.arrow(p0 - v * 0.5, v, stroke);
                    }
                }
            }
            Overlay::Streamlines => {
                let lk: LinesKey = (case, self.domain, fptr, flen, fi, pkey, mask_air);
                if self.lines.as_ref().is_none_or(|(k2, _)| *k2 != lk) {
                    self.lines = Some((lk, streamlines_masked(fr, if mask_air { phi_slice } else { None })));
                }
                if let Some((_, ls)) = &self.lines {
                    let halo = Stroke::new(2.2, line_halo);
                    let stroke = Stroke::new(1.1, line_c);
                    for l in ls {
                        let pts: Vec<Pos2> = l.iter().map(|p| px(*p)).collect();
                        cp.add(egui::Shape::line(pts.clone(), halo));
                        cp.add(egui::Shape::line(pts.clone(), stroke));
                        // direction mark in the middle of the line
                        if pts.len() > 12 {
                            let m = pts.len() / 2;
                            let dv = pts[m + 2] - pts[m - 2];
                            if dv.length() > 0.5 {
                                let u = dv.normalized() * 5.0;
                                cp.arrow(pts[m] - u * 0.5, u, stroke);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        if self.free_surface
            && let Some(phi) = phi_slice
        {
            let ck = (case, self.domain, fptr, flen, fi, pkey);
            if self.contour.as_ref().is_none_or(|(k2, _)| *k2 != ck) {
                self.contour = Some((ck, phi_contour(fr, phi)));
            }
            if let Some((_, segs)) = &self.contour {
                let foam = style.foam_rgb();
                let deep = style.deep_rgb();
                let under_c = Color32::from_rgba_unmultiplied(
                    (deep[0] * if dark { 105.0 } else { 72.0 }).round() as u8,
                    (deep[1] * if dark { 105.0 } else { 72.0 }).round() as u8,
                    (deep[2] * if dark { 105.0 } else { 72.0 }).round() as u8,
                    if dark { 165 } else { 205 },
                );
                let rim_c = if dark {
                    Color32::from_rgba_unmultiplied(
                        (foam[0] * 255.0).round() as u8,
                        (foam[1] * 255.0).round() as u8,
                        (foam[2] * 255.0).round() as u8,
                        235,
                    )
                } else {
                    Color32::from_rgba_unmultiplied(
                        (foam[0] * 230.0).round() as u8,
                        (foam[1] * 238.0).round() as u8,
                        (foam[2] * 245.0).round() as u8,
                        235,
                    )
                };
                let under_stroke = Stroke::new(3.4, under_c);
                let rim_stroke = Stroke::new(1.7, rim_c);
                let spec_stroke = Stroke::new(
                    0.8,
                    if dark { Color32::from_white_alpha(190) } else { Color32::from_white_alpha(140) },
                );
                for &(a, b) in segs {
                    cp.line_segment([px(a), px(b)], under_stroke);
                }
                for &(a, b) in segs {
                    cp.line_segment([px(a), px(b)], rim_stroke);
                }
                for &(a, b) in segs {
                    cp.line_segment([px(a), px(b)], spec_stroke);
                }
            }
        }
        if self.subdomains && !d.subdomains.is_empty() {
            let na = d.axes[2];
            let plane_w = fr.lo(d.axes)[na] + d.plane_at;
            let pill_bg = theme::scrim_fill(dark);
            for (si, sd) in d.subdomains.iter().enumerate() {
                if d0.dim3 && (plane_w < sd.lo[na] - 1e-6 || plane_w > sd.hi[na] + 1e-6) {
                    continue;
                }
                let a0 = sd.lo[d.axes[0]] - fr.origin[0];
                let a1 = sd.hi[d.axes[0]] - fr.origin[0];
                let b0 = sd.lo[d.axes[1]] - fr.origin[1];
                let b1 = sd.hi[d.axes[1]] - fr.origin[1];
                if a1 <= a0 || b1 <= b0 {
                    continue;
                }
                let sr = Rect::from_two_pos(to_screen([a0, b0]), to_screen([a1, b1]));
                let stroke_col = viewkit::pal_for(si, dark);
                let text_col = viewkit::pal_text(si, dark);
                cp.rect_stroke(sr, 0.0, Stroke::new(1.4, stroke_col.gamma_multiply(0.85)), StrokeKind::Inside);
                let lbl = if sd.device_id >= 0 {
                    format!("S{} · GPU {}", sd.sid, sd.device_id)
                } else {
                    format!("S{}", sd.sid)
                };
                let gl = cp.layout_no_wrap(lbl, FontId::proportional(theme::FONT_MIN), text_col);
                let rr = Align2::LEFT_TOP.anchor_size(sr.left_top() + Vec2::new(5.0, 4.0), gl.size());
                if img_r.expand(4.0).intersects(rr) {
                    cp.rect_filled(rr.expand2(Vec2::new(3.0, 1.5)), CornerRadius::same(theme::R_SM), pill_bg);
                    cp.rect_stroke(
                        rr.expand2(Vec2::new(3.0, 1.5)),
                        CornerRadius::same(theme::R_SM),
                        Stroke::new(1.0, theme::popover_stroke(dark)),
                        StrokeKind::Inside,
                    );
                    cp.galley(rr.min, gl, text_col);
                }
            }
        }
        if self.particles && !fr.particles.is_empty() {
            let slab_filter = d0.dim3.then(|| {
                let na = d.axes[2];
                let plane_w = fr.lo(d.axes)[na] + d.plane_at;
                let slab_half = (1.5 * d0.dx.max(d0.size[na] / 32.0)).max(1e-6);
                (na, plane_w, slab_half)
            });
            let ps_key: PartStatsKey = (case, self.domain, fptr, flen, fi, pkey, self.part_splash_only);
            let stats = match &self.part_stats {
                Some((k2, st)) if *k2 == ps_key => *st,
                _ => {
                    let st = compute_part_stats(fr, d, slab_filter, self.part_splash_only);
                    self.part_stats = Some((ps_key, st));
                    st
                }
            };
            let part_cmap = self.cmap.unwrap_or(Colormap::Turbo);
            let v_max = stats.v_max;
            let v_max_2d = stats.v_max_2d;
            let (p_lo, p_hi, p_cmap) = match stats.p_range {
                Some((a, b)) if a < 0.0 && b > 0.0 => {
                    let m = a.abs().max(b.abs()).max(1e-6);
                    (-m, m, self.cmap.unwrap_or(Colormap::Diverging))
                }
                Some((a, b)) => (a, if b - a < 1e-6 { a + 1.0 } else { b }, part_cmap),
                None => (0.0, 1.0, part_cmap),
            };
            let (t_lo, t_hi) = match stats.t_range {
                Some((a, b)) => (a, if b - a < 1e-6 { a + 1.0 } else { b }),
                None => (0.0, 1.0),
            };
            if stats.vis_count > 2_000 {
                // High-N particle path: rasterize once into a cached offscreen texture instead of issuing
                // hundreds of thousands of egui::Painter vector shapes per frame.
                let mut tex_w =
                    (((img_r.width().clamp(256.0, 2048.0) / 128.0).round() as usize) * 128).clamp(256, 2048);
                let tex_h = ((tex_w as f32 / aspect.max(1e-4)).round() as usize).clamp(128, 2048);
                if tex_h == 2048 {
                    tex_w = ((tex_h as f32 * aspect).round() as usize).clamp(128, 2048);
                }
                let pt_key: PartTexKey = (
                    (case, self.domain, fptr, flen, fi, pkey),
                    (
                        self.part_color,
                        self.part_trails,
                        self.part_splash_only,
                        self.cmap.map_or(255u8, |c| c as u8),
                        self.liquid_preset,
                        dark,
                        tex_w,
                        tex_h,
                    ),
                );
                if self.part_tex.as_ref().is_none_or(|(k2, _)| *k2 != pt_key) {
                    let img = build_particles_image(
                        fr,
                        d,
                        d0.is_sph,
                        slab_filter,
                        self.part_color,
                        self.part_trails,
                        self.part_splash_only,
                        part_cmap,
                        p_cmap,
                        style,
                        v_max,
                        v_max_2d,
                        (p_lo, p_hi),
                        (t_lo, t_hi),
                        dark,
                        tex_w,
                        tex_h,
                    );
                    if let Some((k2, tex)) = &mut self.part_tex {
                        *k2 = pt_key;
                        tex.set(img, egui::TextureOptions::LINEAR);
                    } else {
                        let tex = ui.ctx().load_texture("cfd_particles", img, egui::TextureOptions::LINEAR);
                        self.part_tex = Some((pt_key, tex));
                    }
                }
                if let Some((_, tex)) = &self.part_tex {
                    cp.image(tex.id(), img_r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                }
            } else {
                let shallow = style.shallow_rgb();
                let deep = style.deep_rgb();
                let foam = style.foam_rgb();
                let solid_outline = Stroke::new(0.8, Color32::from_black_alpha(180));
                let liq_tint_outline = Stroke::new(
                    0.7,
                    Color32::from_rgba_unmultiplied(
                        (deep[0] * 140.0).round() as u8,
                        (deep[1] * 140.0).round() as u8,
                        (deep[2] * 140.0).round() as u8,
                        145,
                    ),
                );
                let liq_scalar_outline = Stroke::new(0.7, Color32::from_black_alpha(120));
                let px_per_m = (to_screen([1.0, 0.0]).x - to_screen([0.0, 0.0]).x).abs();
                for (idx, pf) in fr.particles.iter().enumerate() {
                    let set_meta = d.part_sets.iter().find(|s| s.id == pf.set_id);
                    let is_liq_set = d0.is_sph || set_meta.is_some_and(|s| s.is_liquid);
                    let set_col = match set_meta {
                        Some(s) if d.part_sets.len() <= 2 => {
                            if s.coupled {
                                theme::iface_active(dark)
                            } else {
                                viewkit::pal_for(2, dark)
                            }
                        }
                        _ => viewkit::pal_for(idx, dark),
                    };
                    let eff_diam = if pf.eff_dx > 0.0 && pf.eff_dx.is_finite() {
                        Some(pf.eff_dx as f64)
                    } else {
                        set_meta.filter(|s| s.diameter > 0.0).map(|s| s.diameter)
                    };
                    // physical radius on screen (at least 2 px so that tiny particles stay visible)
                    let rad_px = eff_diam.map_or(3.0, |diam| (0.5 * diam as f32 * px_per_m).clamp(2.0, 60.0));
                    let outline = if !is_liq_set {
                        solid_outline
                    } else if self.part_color == PartColorMode::LiquidTint {
                        liq_tint_outline
                    } else {
                        liq_scalar_outline
                    };
                    for (k, pos) in pf.pos.iter().enumerate() {
                        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                            continue;
                        }
                        if let Some((na, plane_w, slab_half)) = slab_filter
                            && (pos[na] as f64 - plane_w).abs() > slab_half
                        {
                            continue;
                        }
                        let splash_v =
                            pf.splash.get(k).copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(0.0, 1.0);
                        if self.part_splash_only && !pf.splash.is_empty() && splash_v <= 0.35 {
                            continue;
                        }
                        let pa = pos[d.axes[0]] as f64 - fr.origin[0];
                        let pb = pos[d.axes[1]] as f64 - fr.origin[1];
                        let s = to_screen([pa, pb]);
                        if !img_r.expand(4.0).contains(s) {
                            continue;
                        }
                        let col = particle_color(
                            self.part_color,
                            pf,
                            k,
                            is_liq_set,
                            set_col,
                            part_cmap,
                            p_cmap,
                            v_max,
                            (p_lo, p_hi),
                            (t_lo, t_hi),
                            splash_v,
                            shallow,
                            deep,
                            foam,
                            style.base_alpha(),
                        );
                        if self.part_trails
                            && let Some(v) = pf.vel.get(k)
                        {
                            let va = v[d.axes[0]];
                            let vb = v[d.axes[1]];
                            let sp2 = va.hypot(vb);
                            if sp2.is_finite() && sp2 > 0.05 * v_max_2d {
                                let dir = Vec2::new(va / sp2, -vb / sp2);
                                let tail_len = (rad_px * (1.2 + 2.8 * (sp2 / v_max_2d).min(1.0)))
                                    .max(rad_px * 1.15)
                                    .clamp(3.0, (rad_px * 4.5).max(24.0));
                                let tail_w = (rad_px * 0.65).clamp(1.0, (rad_px * 0.72).max(3.0));
                                cp.line_segment([s - dir * tail_len, s], Stroke::new(tail_w, col.gamma_multiply(0.45)));
                            }
                        }
                        cp.circle_filled(s, rad_px, col);
                        cp.circle_stroke(s, rad_px, outline);
                        if is_liq_set && self.part_color == PartColorMode::LiquidTint && rad_px >= 2.6 {
                            let spec_pos = s + Vec2::new(-0.30 * rad_px, -0.32 * rad_px);
                            let spec_r = (rad_px * 0.28).clamp(0.75, 3.5);
                            cp.circle_filled(spec_pos, spec_r, Color32::from_white_alpha(185));
                        }
                    }
                }
            }
        }
        // Click-to-pin probes on the field image; right-click near a pin removes it
        if resp.clicked()
            && let Some(p) = resp.interact_pointer_pos()
            && img_r.contains(p)
        {
            let pa = ((p.x - img_r.left()) / img_r.width()) as f64 * d.extent[0];
            let pb = ((img_r.bottom() - p.y) / img_r.height()) as f64 * d.extent[1];
            if pa.is_finite() && pb.is_finite() {
                // Toggle off if clicking right on top of an existing pin
                if let Some(rm) = self.pinned_probes.iter().position(|pp| to_screen(*pp).distance(p) < 10.0) {
                    self.pinned_probes.remove(rm);
                } else {
                    if self.pinned_probes.len() >= 16 {
                        self.pinned_probes.remove(0);
                    }
                    self.pinned_probes.push([pa, pb]);
                }
            }
        }
        if resp.secondary_clicked()
            && let Some(p) = resp.interact_pointer_pos()
            && let Some(rm) = self.pinned_probes.iter().position(|pp| to_screen(*pp).distance(p) < 16.0)
        {
            self.pinned_probes.remove(rm);
        }

        // Render model probes & user-pinned probes with bounding-box de-overlap
        let mut placed_pills: Vec<Rect> = vec![];
        let pill_bg = theme::scrim_fill(dark);
        let pill_stroke = theme::popover_stroke(dark);
        let mut draw_probe = |label_base: &str, p: [f64; 2], pinned: bool| {
            let s = to_screen(p);
            if !img_r.expand(2.0).contains(s) {
                return;
            }
            if pinned {
                let pc = theme::iface_active(dark);
                cp.circle(s, 4.5, pc, Stroke::new(1.5, theme::contrast_ink(pc)));
            } else {
                cp.circle(s, 4.0, Color32::WHITE, Stroke::new(1.5, Color32::BLACK));
            }
            let mut label = label_base.to_string();
            let i = ((p[0] / d.extent[0]) * fr.w as f64).floor().clamp(0.0, fr.w as f64 - 1.0) as usize;
            let j = ((p[1] / d.extent[1]) * fr.h as f64).floor().clamp(0.0, fr.h as f64 - 1.0) as usize;
            if let Some(v) = vals.get(j * fr.w + i) {
                let vd = u_field.v(*v as f64);
                if has_unit(&u_field.shown) {
                    label += &format!(": {} {}", fmt2(vd), u_field.shown);
                } else {
                    label += &format!(": {}", fmt2(vd));
                }
            }
            let gl = cp.layout_no_wrap(label, FontId::proportional(theme::FONT_MIN), tc);
            let mut rr = Align2::LEFT_BOTTOM.anchor_size(s + Vec2::new(6.0, -6.0), gl.size());
            // Keep inside viewport rect and nudge away from already placed probe pills
            if rr.right() > rect.right() - 8.0 {
                rr = Align2::RIGHT_BOTTOM.anchor_size(s + Vec2::new(-6.0, -6.0), gl.size());
            }
            let mut pill = rr.expand2(Vec2::new(4.0, 2.0));
            let mut shifted = false;
            for _ in 0..8 {
                if let Some(hit) = placed_pills.iter().find(|r| r.intersects(pill)) {
                    let dy = (hit.bottom() - pill.top() + 3.0).max(pill.height() + 3.0);
                    let up_dy = pill.bottom() - hit.top() + 3.0;
                    if pill.top() - up_dy > rect.top() + 4.0 {
                        pill = pill.translate(Vec2::new(0.0, -up_dy));
                        rr = rr.translate(Vec2::new(0.0, -up_dy));
                    } else {
                        pill = pill.translate(Vec2::new(0.0, dy));
                        rr = rr.translate(Vec2::new(0.0, dy));
                    }
                    shifted = true;
                } else {
                    break;
                }
            }
            if shifted {
                cp.line_segment([s, pill.center()], Stroke::new(1.0, pill_stroke));
            }
            cp.rect_filled(pill, CornerRadius::same(theme::R_SM), pill_bg);
            cp.rect_stroke(
                pill,
                CornerRadius::same(theme::R_SM),
                Stroke::new(1.0, if pinned { theme::iface_active(dark) } else { pill_stroke }),
                StrokeKind::Inside,
            );
            cp.galley(rr.min, gl, tc);
            placed_pills.push(pill);
        };
        if self.probes {
            let visible_probes: Vec<(String, [f64; 2])> = if d0.dim3 && !d0.probes3.is_empty() {
                let (normal, plane_at) = match cut {
                    Some((a, pos)) => (a, pos * d0.size[a]),
                    None => (d0.axes[2], d0.plane_at),
                };
                let tol = (0.05 * d0.size[normal]).max(2.0 * d0.dx);
                let [ha, va] = [d.axes[0], d.axes[1]];
                d0.probes3
                    .iter()
                    .filter(|p| (p.rel[normal] - plane_at).abs() <= tol)
                    .map(|p| (p.comp.clone(), [p.rel[ha], p.rel[va]]))
                    .collect()
            } else {
                d.probes.clone()
            };
            for (name, p) in &visible_probes {
                draw_probe(name, *p, false);
            }
        }
        for (pi, p) in self.pinned_probes.iter().enumerate() {
            draw_probe(&format!("P{}", pi + 1), *p, true);
        }
        // Interactive plated color bar with click-to-configure popover
        if primary && eff_liquid_mode != Some(LiquidMode::Realistic) {
            let legend_title = if has_unit(&u_field.shown) {
                if log_scale { format!("{} (log)", u_field.shown) } else { u_field.shown.clone() }
            } else if log_scale {
                format!("{} (log)", field.name(d))
            } else {
                field.name(d)
            };
            let (leg_lo, leg_hi) = if log_scale { (10f32.powf(c_lo), 10f32.powf(c_hi)) } else { (lo_d, hi_d) };
            let col_disp = |vd: f32| {
                let mv = if log_scale { vd.max(1e-30).log10() } else { vd };
                let tv = ((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0);
                let c = cmap.eval(tv as f64);
                Color32::from_rgb(c[0], c[1], c[2])
            };
            if viewkit::legend_interactive(
                ui,
                &painter,
                rect,
                ui.scope_id().with(("cfd_legend", self.domain)),
                &legend_title,
                leg_lo,
                leg_hi,
                &mut self.scale,
                &col_disp,
            ) {
                self.fixed = self.scale.global_range;
                self.cmap = if self.scale.auto_cmap { None } else { Some(self.scale.cmap) };
            }
        }
        // read-out (honoring UnitSel)
        if let Some(p) = resp.hover_pos().filter(|p| rect.contains(*p) && img_r.contains(*p)) {
            let i =
                (((p.x - img_r.left()) / img_r.width()) * fr.w as f32).floor().clamp(0.0, fr.w as f32 - 1.0) as usize;
            let j = (((img_r.bottom() - p.y) / img_r.height()) * fr.h as f32).floor().clamp(0.0, fr.h as f32 - 1.0)
                as usize;
            let n = j * fr.w + i;
            let xa = fr.origin[0] + (i as f64 + 0.5) / fr.w as f64 * d.extent[0];
            let xb = fr.origin[1] + (j as f64 + 0.5) / fr.h as f64 * d.extent[1];
            let val_str = if has_unit(&u_field.shown) {
                format!("{} = {} {}", field.name(d), fmt2(u_field.v(vals[n] as f64)), u_field.shown)
            } else {
                format!("{} = {}", field.name(d), fmt2(u_field.v(vals[n] as f64)))
            };
            let vel_str = if d.dim3 && fr.un.len() == fr.w * fr.h {
                format!(
                    "u_{} = {}, u_{} = {}, u_{} = {} {}",
                    ax[d.axes[0]],
                    fmt2(u_vel.v(fr.ua[n] as f64)),
                    ax[d.axes[1]],
                    fmt2(u_vel.v(fr.ub[n] as f64)),
                    ax[d.axes[2]],
                    fmt2(u_vel.v(fr.un[n] as f64)),
                    u_vel.shown,
                )
            } else {
                format!("u = ({}, {}) {}", fmt2(u_vel.v(fr.ua[n] as f64)), fmt2(u_vel.v(fr.ub[n] as f64)), u_vel.shown)
            };
            let mut text = format!(
                "{} = {} {}, {} = {} {}\n{}\n{}, p = {} {}",
                ax[d.axes[0]],
                fmt2(u_len.v(xa)),
                u_len.shown,
                ax[d.axes[1]],
                fmt2(u_len.v(xb)),
                u_len.shown,
                val_str,
                vel_str,
                fmt2(u_p.v(fr.p[n] as f64)),
                u_p.shown,
            );
            if !fr.temp.is_empty() {
                text += &format!(", T = {} {}", fmt2(u_t.v(fr.temp[n] as f64)), u_t.shown);
            }
            if fr.solid[n] > 127 {
                text += "\n(solid)";
            } else if let Some(phi) = phi_slice {
                let pv = phi[n];
                if pv.is_finite() {
                    if pv >= 0.5 {
                        text += &format!("\n(liquid, φ = {:.2})", pv.clamp(0.0, 1.0));
                    } else if pv > 0.01 {
                        text += &format!("\n(air, φ = {:.2})", pv.clamp(0.0, 1.0));
                    } else {
                        text += "\n(air)";
                    }
                } else {
                    text += "\n(air)";
                }
            }
            viewkit::tip(&painter, rect, p, &text, dark);
        }
        if !bpf_rows.is_empty() && self.plot {
            ui.add_space(4.0);
            egui::ScrollArea::vertical().id_salt("cfd_bpf_scroll").max_height(bpf_h).auto_shrink([false, true]).show(
                ui,
                |ui| {
                    draw_bpf_bars(ui, &bpf_rows, dark);
                },
            );
        }
        // graphs of the checked quantities
        if self.plot {
            let dom_ci = d.objects.len();
            let items: Vec<(usize, String)> = self.qs.items().iter().filter(|(ci, _)| *ci <= dom_ci).cloned().collect();
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .map(|(n, (ci, key))| {
                    let comp = if *ci == dom_ci { &d.comp } else { &d.objects[*ci] };
                    let unit = r
                        .channels
                        .iter()
                        .find(|c| c.comp == *comp && c.name == *key)
                        .map(|c| c.unit.clone())
                        .unwrap_or_default();
                    Trace {
                        label: format!("{comp}: {key}"),
                        unit,
                        pts: series(r, comp, key),
                        color: viewkit::pal_for(n, dark),
                    }
                })
                .collect();
            viewkit::trace_plots(
                ui,
                &format!("cfd_trace_{case}_{}", self.domain),
                &traces,
                ("time", "s"),
                Some(if mean { t } else { fr.t }),
                plot_h - 6.0,
            );
        }
    }
}

/// Computes cached visible particle count and scalar ranges (3D speed, in-plane 2D speed, pressure, temperature)
/// over particles passing the 3D slice slab and splash filters.
fn compute_part_stats(
    fr: &FieldFrame,
    d: &DomainViz,
    slab_filter: Option<(usize, f64, f64)>,
    splash_only: bool,
) -> PartStats {
    let mut vis_count = 0usize;
    let mut v_max = 0.0_f32;
    let mut v_max_2d = 0.0_f32;
    let (mut p_lo, mut p_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut t_lo, mut t_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let (a0, a1) = (d.axes[0], d.axes[1]);
    for pf in &fr.particles {
        for (k, pos) in pf.pos.iter().enumerate() {
            if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                continue;
            }
            if let Some((na, plane_w, slab_half)) = slab_filter
                && (pos[na] as f64 - plane_w).abs() > slab_half
            {
                continue;
            }
            if splash_only && !pf.splash.is_empty() {
                let sv = pf.splash.get(k).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
                if sv <= 0.35 {
                    continue;
                }
            }
            let pa = pos[a0] as f64 - fr.origin[0];
            let pb = pos[a1] as f64 - fr.origin[1];
            if pa < -0.02 * d.extent[0]
                || pa > 1.02 * d.extent[0]
                || pb < -0.02 * d.extent[1]
                || pb > 1.02 * d.extent[1]
            {
                continue;
            }
            vis_count += 1;
            if let Some(v) = pf.vel.get(k) {
                let sp3 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if sp3.is_finite() {
                    v_max = v_max.max(sp3);
                }
                let sp2 = v[a0].hypot(v[a1]);
                if sp2.is_finite() {
                    v_max_2d = v_max_2d.max(sp2);
                }
            }
            if let Some(&pv) = pf.pressure.get(k)
                && pv.is_finite()
            {
                p_lo = p_lo.min(pv);
                p_hi = p_hi.max(pv);
            }
            if let Some(&tv) = pf.temp.get(k)
                && tv.is_finite()
            {
                t_lo = t_lo.min(tv);
                t_hi = t_hi.max(tv);
            }
        }
    }
    PartStats {
        vis_count,
        v_max: v_max.max(1e-6),
        v_max_2d: v_max_2d.max(1e-6),
        p_range: p_lo.is_finite().then_some((p_lo, p_hi)),
        t_range: t_lo.is_finite().then_some((t_lo, t_hi)),
    }
}

#[inline]
fn particle_color(
    mode: PartColorMode,
    pf: &omp::cfd::viz::PartFrame,
    k: usize,
    is_liq_set: bool,
    set_col: Color32,
    part_cmap: Colormap,
    p_cmap: Colormap,
    v_max: f32,
    p_rg: (f32, f32),
    t_rg: (f32, f32),
    splash_v: f32,
    shallow: [f32; 3],
    deep: [f32; 3],
    foam: [f32; 3],
    base_alpha: f32,
) -> Color32 {
    match mode {
        PartColorMode::Speed => {
            if let Some(v) = pf.vel.get(k) {
                let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let tv = if sp.is_finite() { (sp / v_max).clamp(0.0, 1.0) } else { 0.0 };
                let c = part_cmap.eval(tv as f64);
                if is_liq_set {
                    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 215)
                } else {
                    Color32::from_rgb(c[0], c[1], c[2])
                }
            } else {
                set_col
            }
        }
        PartColorMode::Pressure => {
            if let Some(&pv) = pf.pressure.get(k).filter(|x| x.is_finite()) {
                let tv = ((pv - p_rg.0) / (p_rg.1 - p_rg.0).max(1e-12)).clamp(0.0, 1.0);
                let c = p_cmap.eval(tv as f64);
                if is_liq_set {
                    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 215)
                } else {
                    Color32::from_rgb(c[0], c[1], c[2])
                }
            } else {
                set_col
            }
        }
        PartColorMode::Temperature => {
            if let Some(&tv_k) = pf.temp.get(k).filter(|x| x.is_finite()) {
                let tv = ((tv_k - t_rg.0) / (t_rg.1 - t_rg.0).max(1e-12)).clamp(0.0, 1.0);
                let c = part_cmap.eval(tv as f64);
                if is_liq_set {
                    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 215)
                } else {
                    Color32::from_rgb(c[0], c[1], c[2])
                }
            } else {
                set_col
            }
        }
        PartColorMode::LiquidTint => {
            let sp_frac = pf.vel.get(k).map_or(0.0, |v| {
                let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if sp.is_finite() { (sp / v_max).clamp(0.0, 1.0) } else { 0.0 }
            });
            let shallow_w = (0.45 + 0.55 * splash_v).clamp(0.0, 1.0);
            let foam_t = (splash_v * 0.65 + sp_frac * 0.25 * splash_v).clamp(0.0, 0.90);
            let base = [
                deep[0] * (1.0 - shallow_w) + shallow[0] * shallow_w,
                deep[1] * (1.0 - shallow_w) + shallow[1] * shallow_w,
                deep[2] * (1.0 - shallow_w) + shallow[2] * shallow_w,
            ];
            let r = ((base[0] * (1.0 - foam_t) + foam[0] * foam_t) * 255.0).round().clamp(0.0, 255.0) as u8;
            let g = ((base[1] * (1.0 - foam_t) + foam[1] * foam_t) * 255.0).round().clamp(0.0, 255.0) as u8;
            let b = ((base[2] * (1.0 - foam_t) + foam[2] * foam_t) * 255.0).round().clamp(0.0, 255.0) as u8;
            let a = ((0.64 + 0.30 * base_alpha.max(foam_t)) * 255.0).round().clamp(145.0, 240.0) as u8;
            Color32::from_rgba_unmultiplied(r, g, b, a)
        }
        PartColorMode::BySet => set_col,
    }
}

#[inline]
fn scale_premul_alpha(c: Color32, cov: f32) -> Color32 {
    let k = (cov.clamp(0.0, 1.0) * 255.0).round() as u32;
    if k == 0 {
        return Color32::TRANSPARENT;
    }
    if k >= 255 {
        return c;
    }
    let a = c.to_array();
    Color32::from_rgba_premultiplied(
        ((a[0] as u32 * k + 127) / 255) as u8,
        ((a[1] as u32 * k + 127) / 255) as u8,
        ((a[2] as u32 * k + 127) / 255) as u8,
        ((a[3] as u32 * k + 127) / 255) as u8,
    )
}

#[inline]
fn blend_premul(dst: &mut Color32, src: Color32) {
    let sa = src.a() as u32;
    if sa == 0 {
        return;
    }
    if sa == 255 {
        *dst = src;
        return;
    }
    let s = src.to_array();
    let d = dst.to_array();
    let inv = 255 - sa;
    *dst = Color32::from_rgba_premultiplied(
        (s[0] as u32 + ((d[0] as u32 * inv + 127) / 255)).min(255) as u8,
        (s[1] as u32 + ((d[1] as u32 * inv + 127) / 255)).min(255) as u8,
        (s[2] as u32 + ((d[2] as u32 * inv + 127) / 255)).min(255) as u8,
        (s[3] as u32 + ((d[3] as u32 * inv + 127) / 255)).min(255) as u8,
    );
}

#[inline]
fn splat_disk(
    pixels: &mut [Color32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    rad: f32,
    col: Color32,
    outline: Option<Color32>,
) {
    let r_out = rad + 0.6;
    let x0 = ((cx - r_out).floor() as isize).max(0) as usize;
    let x1 = ((cx + r_out).ceil() as isize).min(w as isize - 1);
    let y0 = ((cy - r_out).floor() as isize).max(0) as usize;
    let y1 = ((cy + r_out).ceil() as isize).min(h as isize - 1);
    if x1 < x0 as isize || y1 < y0 as isize {
        return;
    }
    let (x1, y1) = (x1 as usize, y1 as usize);
    let rim_inner = (rad - 0.75).max(0.0);
    for py in y0..=y1 {
        let dy = py as f32 + 0.5 - cy;
        let row = py * w;
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let dist = dx.hypot(dy);
            let cov = (rad + 0.5 - dist).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let c = if let Some(oc) = outline
                && rad >= 1.6
                && dist > rim_inner
            {
                let rim_t = ((dist - rim_inner) / (rad - rim_inner).max(0.25)).clamp(0.0, 1.0);
                let fill_c = scale_premul_alpha(col, cov);
                let mut tmp = fill_c;
                blend_premul(&mut tmp, scale_premul_alpha(oc, cov * rim_t));
                tmp
            } else {
                scale_premul_alpha(col, cov)
            };
            blend_premul(&mut pixels[row + px], c);
        }
    }
}

/// Composites a high-count (> 2,000) visible particle set into a cached offscreen RGBA `ColorImage` overlay.
fn build_particles_image(
    fr: &FieldFrame,
    d: &DomainViz,
    is_sph_dom: bool,
    slab_filter: Option<(usize, f64, f64)>,
    part_color: PartColorMode,
    part_trails: bool,
    part_splash_only: bool,
    part_cmap: Colormap,
    p_cmap: Colormap,
    style: LiquidAppearance,
    v_max: f32,
    v_max_2d: f32,
    p_rg: (f32, f32),
    t_rg: (f32, f32),
    dark: bool,
    tex_w: usize,
    tex_h: usize,
) -> egui::ColorImage {
    let mut pixels = vec![Color32::TRANSPARENT; tex_w * tex_h];
    let ext0 = d.extent[0].max(1e-12);
    let ext1 = d.extent[1].max(1e-12);
    let px_per_m = tex_w as f32 / ext0 as f32;
    let shallow = style.shallow_rgb();
    let deep = style.deep_rgb();
    let foam = style.foam_rgb();
    let solid_outline = Color32::from_black_alpha(170);
    let liq_tint_outline = Color32::from_rgba_unmultiplied(
        (deep[0] * 140.0).round() as u8,
        (deep[1] * 140.0).round() as u8,
        (deep[2] * 140.0).round() as u8,
        135,
    );
    let liq_scalar_outline = Color32::from_black_alpha(110);
    let spec_col = Color32::from_white_alpha(185);
    for (idx, pf) in fr.particles.iter().enumerate() {
        let set_meta = d.part_sets.iter().find(|s| s.id == pf.set_id);
        let is_liq_set = is_sph_dom || set_meta.is_some_and(|s| s.is_liquid);
        let set_col = match set_meta {
            Some(s) if d.part_sets.len() <= 2 => {
                if s.coupled {
                    theme::warn(dark)
                } else {
                    theme::success(dark)
                }
            }
            _ => viewkit::pal_for(idx, dark),
        };
        let eff_diam = if pf.eff_dx > 0.0 && pf.eff_dx.is_finite() {
            Some(pf.eff_dx as f64)
        } else {
            set_meta.filter(|s| s.diameter > 0.0).map(|s| s.diameter)
        };
        let rad_px = eff_diam.map_or(2.2, |diam| (0.5 * diam as f32 * px_per_m).clamp(1.2, 48.0));
        let outline = if !is_liq_set {
            Some(solid_outline)
        } else if part_color == PartColorMode::LiquidTint {
            Some(liq_tint_outline)
        } else {
            Some(liq_scalar_outline)
        };
        let draw_spec = is_liq_set && part_color == PartColorMode::LiquidTint && rad_px >= 2.6;
        for (k, pos) in pf.pos.iter().enumerate() {
            if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                continue;
            }
            if let Some((na, plane_w, slab_half)) = slab_filter
                && (pos[na] as f64 - plane_w).abs() > slab_half
            {
                continue;
            }
            let splash_v = pf.splash.get(k).copied().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(0.0, 1.0);
            if part_splash_only && !pf.splash.is_empty() && splash_v <= 0.35 {
                continue;
            }
            let pa = pos[d.axes[0]] as f64 - fr.origin[0];
            let pb = pos[d.axes[1]] as f64 - fr.origin[1];
            let cx = (pa / ext0) as f32 * tex_w as f32;
            let cy = (1.0 - (pb / ext1) as f32) * tex_h as f32;
            if cx < -rad_px - 2.0
                || cx > tex_w as f32 + rad_px + 2.0
                || cy < -rad_px - 2.0
                || cy > tex_h as f32 + rad_px + 2.0
            {
                continue;
            }
            let col = particle_color(
                part_color,
                pf,
                k,
                is_liq_set,
                set_col,
                part_cmap,
                p_cmap,
                v_max,
                p_rg,
                t_rg,
                splash_v,
                shallow,
                deep,
                foam,
                style.base_alpha(),
            );
            if part_trails && let Some(v) = pf.vel.get(k) {
                let va = v[d.axes[0]];
                let vb = v[d.axes[1]];
                let sp2 = va.hypot(vb);
                if sp2.is_finite() && sp2 > 0.05 * v_max_2d {
                    let dx = va / sp2;
                    let dy = -vb / sp2;
                    let tail_len = (rad_px * (1.2 + 2.8 * (sp2 / v_max_2d).min(1.0)))
                        .max(rad_px * 1.15)
                        .clamp(2.5, (rad_px * 4.5).max(24.0));
                    let tail_r = (rad_px * 0.34).clamp(0.6, (rad_px * 0.40).max(1.8));
                    let tail_c = col.gamma_multiply(0.42);
                    let steps = (tail_len / (tail_r.max(0.75))).ceil().clamp(2.0, 32.0) as usize;
                    for s_i in 1..=steps {
                        let f = s_i as f32 / steps as f32;
                        splat_disk(
                            &mut pixels,
                            tex_w,
                            tex_h,
                            cx - dx * tail_len * f,
                            cy - dy * tail_len * f,
                            tail_r,
                            scale_premul_alpha(tail_c, 1.0 - 0.65 * f),
                            None,
                        );
                    }
                }
            }
            splat_disk(&mut pixels, tex_w, tex_h, cx, cy, rad_px, col, outline);
            if draw_spec {
                let spec_r = (rad_px * 0.28).clamp(0.75, 3.5);
                splat_disk(&mut pixels, tex_w, tex_h, cx - 0.30 * rad_px, cy - 0.32 * rad_px, spec_r, spec_col, None);
            }
        }
    }
    egui::ColorImage { size: [tex_w, tex_h], pixels, source_size: Vec2::new(tex_w as f32, tex_h as f32) }
}

/// Collects latest/time-t rotor BPF harmonic SPL and OASPL values for the summary bar strip.
fn collect_bpf_bars(r: &CaseResult, d: &DomainViz, t: f64) -> Vec<(String, f64)> {
    let k = r.time.partition_point(|x| *x < t);
    let mut rows = Vec::new();
    let comps: Vec<&str> = std::iter::once(d.comp.as_str()).chain(d.objects.iter().map(|s| s.as_str())).collect();
    for (idx, c) in r.channels.iter().enumerate() {
        if !comps.contains(&c.comp.as_str()) {
            continue;
        }
        if !(c.name.starts_with("SPL BPF") || c.name.starts_with("tonal OASPL")) {
            continue;
        }
        let Some(vals) = r.data.get(idx) else { continue };
        let v = vals
            .get(k.min(vals.len().saturating_sub(1)))
            .copied()
            .filter(|x| x.is_finite())
            .or_else(|| vals.iter().rev().copied().find(|x| x.is_finite()));
        if let Some(v) = v {
            let short_name = if c.comp == d.comp { c.name.clone() } else { format!("{}: {}", c.comp, c.name) };
            rows.push((short_name, v));
        }
    }
    rows
}

fn draw_bpf_bars(ui: &mut egui::Ui, rows: &[(String, f64)], dark: bool) {
    ui.group(|ui| {
        ui.label(RichText::new("Rotor tonal SPL summary [dB]").small().strong());
        let vmin = rows.iter().map(|r| r.1).fold(f64::INFINITY, f64::min).min(0.0);
        let vmax = rows.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max).max(vmin + 10.0);
        ui.horizontal_wrapped(|ui| {
            for (i, (label, v)) in rows.iter().enumerate() {
                let frac = ((*v - vmin) / (vmax - vmin).max(1e-6)).clamp(0.05, 1.0) as f32;
                let col = if label.contains("OASPL") { viewkit::pal_for(1, dark) } else { viewkit::pal_for(i, dark) };
                ui.vertical(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(84.0, 26.0), Sense::hover());
                    let p = ui.painter_at(rect);
                    let bg = if dark { Color32::from_gray(42) } else { Color32::from_gray(225) };
                    p.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
                    let bar_col = col.gamma_multiply(0.85);
                    let bar = Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
                    p.rect_filled(bar, CornerRadius::same(theme::R_SM), bar_col);
                    let tc = theme::contrast_ink(if frac > 0.55 { bar_col } else { bg });
                    p.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        format!("{} dB", fmt2(*v)),
                        FontId::proportional(theme::FONT_MIN),
                        tc,
                    );
                    ui.label(RichText::new(label).small());
                });
            }
        });
    });
}
