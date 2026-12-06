//! Magnetics view (`RTab::Magnetics`): 2D planar & axisymmetric FE field visualization and 0D
//! reluctance / B-H trajectory post-processing (`CaseResult::mag: Option<MagViz>`).
//!
//! Features:
//! * Triangle colormap of |B|, B_x/B_r, B_y/B_z, |H|, A_z/(r·A_φ), |J|, loss density, energy density
//! * Exact marching-triangles iso-A_z / iso-(r·A_φ) flux lines
//! * Subsampled B / H vector arrows
//! * Sliding-band rotor rotation / linear mover translation pairing `(stator)` + `(rotor)` domains
//! * Region boundaries, optional triangle mesh overlay, probe markers, and hover field readout
//! * Per-core B-H curve & animated operating-point trajectory (`CoreBhViz`)
//! * Air-gap B_r(θ), B_θ(θ) spatial waveform & harmonic FFT spectrum
//! * Force / torque / loss readout, probe table, and linked time-history traces

use super::viewkit::{self, fmt2, legend, theme, tip, Hover, QSel, Qty, StatRow, Trace, UnitSel};
use eframe::egui::{
    self, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, RichText, Sense, Stroke, Vec2,
};
use egui_plot::{Bar, BarChart, Line, LineStyle, PlotPoints, Points};
use omp::mag::viz::{CoreBhViz, MagDomainViz, MagFrame, MagRegionKind, MagViz};
use omp::run::CaseResult;
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};
use wbm::render::Colormap;

const MU0: f64 = 4.0 * PI * 1e-7;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum MagField {
    BMag,
    Bx,
    By,
    HMag,
    Hx,
    Hy,
    Az,
    JMag,
    Loss,
    Energy,
}

impl MagField {
    pub const ALL: [MagField; 10] = [
        MagField::BMag,
        MagField::Bx,
        MagField::By,
        MagField::HMag,
        MagField::Hx,
        MagField::Hy,
        MagField::Az,
        MagField::JMag,
        MagField::Loss,
        MagField::Energy,
    ];

    pub fn name(self, axi: bool) -> &'static str {
        match self {
            MagField::BMag => "flux density |B|",
            MagField::Bx => if axi { "radial B_r" } else { "flux density B_x" },
            MagField::By => if axi { "axial B_z" } else { "flux density B_y" },
            MagField::HMag => "magnetic field |H|",
            MagField::Hx => if axi { "radial H_r" } else { "magnetic field H_x" },
            MagField::Hy => if axi { "axial H_z" } else { "magnetic field H_y" },
            MagField::Az => if axi { "flux function r·A_φ" } else { "vector potential A_z" },
            MagField::JMag => if axi { "current density |J_φ|" } else { "current density |J_z|" },
            MagField::Loss => "eddy / core loss density",
            MagField::Energy => "magnetic energy density",
        }
    }

    pub fn unit(self, axi: bool) -> &'static str {
        match self {
            MagField::BMag | MagField::Bx | MagField::By => "T",
            MagField::HMag | MagField::Hx | MagField::Hy => "A/m",
            MagField::Az => if axi { "Wb/(2π)" } else { "Wb/m" },
            MagField::JMag => "A/m²",
            MagField::Loss => "W/m³",
            MagField::Energy => "J/m³",
        }
    }

    pub fn signed(self) -> bool {
        matches!(
            self,
            MagField::Bx | MagField::By | MagField::Hx | MagField::Hy | MagField::Az
        )
    }

    pub fn available(self, fr: &MagFrame) -> bool {
        match self {
            MagField::BMag => !fr.b_mag.is_empty() || (!fr.bx.is_empty() && !fr.by.is_empty()),
            MagField::Bx => !fr.bx.is_empty(),
            MagField::By => !fr.by.is_empty(),
            MagField::HMag => !fr.hx.is_empty() && !fr.hy.is_empty(),
            MagField::Hx => !fr.hx.is_empty(),
            MagField::Hy => !fr.hy.is_empty(),
            MagField::Az => !fr.potential.is_empty(),
            MagField::JMag => !fr.j_mag.is_empty(),
            MagField::Loss => !fr.loss_density.is_empty(),
            MagField::Energy => !fr.energy_density.is_empty(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubPanel {
    Traces,
    BhCurve,
    AirGap,
    ProbesAndForces,
}

/// Logical domain entry: either a single `MagDomainViz` or a paired `(stator, rotor)` sliding-band pair.
struct DomainGroup<'a> {
    label: String,
    members: Vec<&'a MagDomainViz>,
    axisymmetric: bool,
}

fn build_groups(mag: &MagViz) -> Vec<DomainGroup<'_>> {
    let mut used = vec![false; mag.domains.len()];
    let mut out = Vec::new();
    for (i, d) in mag.domains.iter().enumerate() {
        if used[i] {
            continue;
        }
        used[i] = true;
        if let Some(prefix) = d.comp.strip_suffix(" (stator)") {
            let r_name = format!("{prefix} (rotor)");
            if let Some(j) = mag.domains.iter().position(|x| x.comp == r_name) {
                used[j] = true;
                out.push(DomainGroup {
                    label: prefix.to_string(),
                    members: vec![d, &mag.domains[j]],
                    axisymmetric: d.axisymmetric,
                });
                continue;
            }
        }
        out.push(DomainGroup {
            label: d.comp.clone(),
            members: vec![d],
            axisymmetric: d.axisymmetric,
        });
    }
    out
}

/// Cached world-space contour segments `[[x0, y0], [x1, y1]]` per domain member at one frame.
struct ContourCache {
    key: (usize, usize, usize, usize),
    per_member: Vec<Vec<[[f32; 2]; 2]>>,
}

/// Cached triangle bounding boxes & centroids for fast hover & air-gap sampling.
struct GeomCache {
    key: (usize, usize),
    lo: [f32; 2],
    hi: [f32; 2],
    /// Per member: element centroids `[x, y]` in local coordinates.
    centroids: Vec<Vec<[f32; 2]>>,
    default_gap_r: f64,
}

pub struct MagView {
    pub domain: usize,
    pub field: MagField,
    pub cmap: Option<Colormap>,
    pub fixed_range: bool,
    pub contours: bool,
    pub n_contours: usize,
    pub vectors: bool,
    pub vector_h: bool,
    pub vector_density: usize,
    pub animate_harmonic: bool,
    pub wireframe: bool,
    pub boundaries: bool,
    pub probes: bool,
    sub_panel: SubPanel,
    pub core_idx: usize,
    pub gap_radius: f64,
    pub gap_radius_init: Option<(usize, usize)>,
    pub gap_n_pts: usize,
    pan: Vec2,
    zoom: f32,
    fitted: bool,
    qs: QSel,
    init: Option<(usize, usize)>,
    range_cache: Option<((usize, usize, MagField), (f32, f32))>,
    contour_cache: Option<ContourCache>,
    geom_cache: Option<GeomCache>,
}

impl Default for MagView {
    fn default() -> Self {
        Self {
            domain: 0,
            field: MagField::BMag,
            cmap: None,
            fixed_range: true,
            contours: true,
            n_contours: 16,
            vectors: true,
            vector_h: false,
            vector_density: 18,
            animate_harmonic: true,
            wireframe: false,
            boundaries: true,
            probes: true,
            sub_panel: SubPanel::Traces,
            core_idx: 0,
            gap_radius: 0.03,
            gap_radius_init: None,
            gap_n_pts: 180,
            pan: Vec2::ZERO,
            zoom: 1.0,
            fitted: false,
            qs: QSel::default(),
            init: None,
            range_cache: None,
            contour_cache: None,
            geom_cache: None,
        }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    omp::mag::viz::has_mag_frames(&r.mag) || omp::mag::viz::has_mag3d_frames(&r.mag_3d)
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    if let Some(m) = &r.mag {
        if let Some(d) = m.domains.iter().find(|d| !d.frames.is_empty()) {
            let n = d.frames.len();
            if n > 1 && (d.frames[0].freq.is_some() || d.frames[n - 1].t <= d.frames[0].t) {
                return (0..n).map(|i| i as f64).collect();
            }
            return d.frames.iter().map(|f| f.t).collect();
        }
        if let Some(c) = m.cores.iter().find(|c| !c.history.is_empty()) {
            let n = c.history.len();
            if n > 1 && c.history[n - 1].t <= c.history[0].t {
                return (0..n).map(|i| i as f64).collect();
            }
            return c.history.iter().map(|s| s.t).collect();
        }
        if let Some(isl) = m.islands.iter().find(|isl| !isl.frames.is_empty()) {
            let n = isl.frames.len();
            if n > 1 && (isl.frames[0].freq.is_some() || isl.frames[n - 1].t <= isl.frames[0].t) {
                return (0..n).map(|i| i as f64).collect();
            }
            return isl.frames.iter().map(|f| f.t).collect();
        }
    }
    if let Some(m3) = &r.mag_3d
        && let Some(d) = m3.domains.iter().find(|d| !d.frames.is_empty())
    {
        let n = d.frames.len();
        if n > 1 && (d.frames[0].freq.is_some() || d.frames[n - 1].t <= d.frames[0].t) {
            return (0..n).map(|i| i as f64).collect();
        }
        return d.frames.iter().map(|f| f.t).collect();
    }
    r.time.clone()
}

fn known_mag_comps(r: &CaseResult) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    if let Some(m) = &r.mag {
        for d in &m.domains {
            let base = d.comp.strip_suffix(" (stator)").or_else(|| d.comp.strip_suffix(" (rotor)")).unwrap_or(&d.comp);
            set.insert(base.to_string());
            set.insert(d.comp.clone());
        }
        for c in &m.cores {
            set.insert(c.comp.clone());
        }
        for isl in &m.islands {
            set.insert(isl.name.clone());
            for fr in &isl.frames {
                for br in &fr.branches {
                    set.insert(br.comp.clone());
                }
            }
        }
    }
    if let Some(m3) = &r.mag_3d {
        for d in &m3.domains {
            set.insert(d.comp.clone());
        }
    }
    set
}

fn is_mag_channel(comp: &str, name: &str) -> bool {
    let lc = comp.to_ascii_lowercase();
    let ln = name.to_ascii_lowercase();
    lc.starts_with("mag")
        || lc.contains("magnet")
        || lc.contains("coil")
        || lc.contains("winding")
        || lc.contains("core")
        || lc.contains("reluctance")
        || ln.contains("flux")
        || ln.contains("torque")
        || ln.contains("force")
        || ln.contains("energy")
        || ln.contains("co-energy")
        || ln.contains("loss")
        || ln.contains("inductance")
        || ln.contains("demag")
        || ln.contains("mmf")
        || ln.contains("reluctance")
        || ln.contains("|b|")
        || ln.contains("|h|")
        || ln.contains("bx")
        || ln.contains("by")
        || ln.contains("bz")
        || ln.contains("br")
        || ln.contains("airgap")
        || ln.contains("air-gap")
}

fn mag_qtys(r: &CaseResult) -> Vec<Qty> {
    let comps = known_mag_comps(r);
    let mut out = Vec::new();
    if r.kind == omp::model::StudyKind::Frequency && !r.spectra.is_empty() {
        for (i, sp) in r.spectra.iter().enumerate() {
            if comps.contains(&sp.comp) || is_mag_channel(&sp.comp, &sp.name) {
                let mut q = Qty::new(format!("sp:{i}"), format!("{}: {}", sp.comp, sp.name), sp.unit.clone());
                if out.len() < 2 {
                    q = q.primary();
                }
                out.push(q);
            }
        }
        if out.is_empty() {
            for (i, sp) in r.spectra.iter().enumerate() {
                let mut q = Qty::new(format!("sp:{i}"), format!("{}: {}", sp.comp, sp.name), sp.unit.clone());
                if out.len() < 2 {
                    q = q.primary();
                }
                out.push(q);
            }
        }
        return out;
    }
    for (i, ch) in r.channels.iter().enumerate() {
        if comps.contains(&ch.comp) || is_mag_channel(&ch.comp, &ch.name) {
            let mut q = Qty::new(format!("ch:{i}"), format!("{}: {}", ch.comp, ch.name), ch.unit.clone());
            if out.len() < 2 {
                q = q.primary();
            }
            out.push(q);
        }
    }
    if out.is_empty() {
        for (i, ch) in r.channels.iter().enumerate() {
            let mut q = Qty::new(format!("ch:{i}"), format!("{}: {}", ch.comp, ch.name), ch.unit.clone());
            if out.len() < 2 {
                q = q.primary();
            }
            out.push(q);
        }
    }
    out
}

fn is_moving_elem(d: &MagDomainViz, ei: usize, is_sliding_rotor: bool) -> bool {
    if is_sliding_rotor {
        return true;
    }
    let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
    d.region_names.get(rid).is_some_and(|n| {
        let ln = n.to_ascii_lowercase();
        ln.contains("rotor") || ln.contains("mover") || ln.contains("plunger") || ln.contains("armature")
    })
}

fn transform_pt(p: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
    if !moving {
        return p;
    }
    let ang = fr.rotor_angle as f32;
    let dx = fr.translation as f32;
    if ang == 0.0 && dx == 0.0 {
        return p;
    }
    if ang.abs() > 1e-12 {
        let (s, c) = ang.sin_cos();
        [p[0] * c - p[1] * s + dx, p[0] * s + p[1] * c]
    } else {
        [p[0] + dx, p[1]]
    }
}

fn transform_vec(v: [f32; 2], fr: &MagFrame, moving: bool) -> [f32; 2] {
    if !moving {
        return v;
    }
    let ang = fr.rotor_angle as f32;
    if ang.abs() > 1e-12 {
        let (s, c) = ang.sin_cos();
        [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
    } else {
        v
    }
}

fn phasor_eval(re: &[f32], im: &[f32], idx: usize, phase: Option<(f32, f32)>) -> f32 {
    let r = re.get(idx).copied().unwrap_or(0.0);
    if let Some((sin_t, cos_t)) = phase
        && let Some(&imv) = im.get(idx)
    {
        r * cos_t - imv * sin_t
    } else {
        r
    }
}

fn elem_val(f: MagField, fr: &MagFrame, ei: usize, phase: Option<(f32, f32)>) -> f32 {
    match f {
        MagField::BMag => {
            if phase.is_none() && !fr.b_mag.is_empty() {
                fr.b_mag.get(ei).copied().unwrap_or(0.0)
            } else {
                let bx = phasor_eval(&fr.bx, &fr.bx_im, ei, phase);
                let by = phasor_eval(&fr.by, &fr.by_im, ei, phase);
                bx.hypot(by)
            }
        }
        MagField::Bx => phasor_eval(&fr.bx, &fr.bx_im, ei, phase),
        MagField::By => phasor_eval(&fr.by, &fr.by_im, ei, phase),
        MagField::HMag => {
            let hx = phasor_eval(&fr.hx, &fr.hx_im, ei, phase);
            let hy = phasor_eval(&fr.hy, &fr.hy_im, ei, phase);
            hx.hypot(hy)
        }
        MagField::Hx => phasor_eval(&fr.hx, &fr.hx_im, ei, phase),
        MagField::Hy => phasor_eval(&fr.hy, &fr.hy_im, ei, phase),
        MagField::JMag => fr.j_mag.get(ei).copied().unwrap_or(0.0),
        MagField::Loss => fr.loss_density.get(ei).copied().unwrap_or(0.0),
        MagField::Energy => fr.energy_density.get(ei).copied().unwrap_or(0.0),
        MagField::Az => 0.0,
    }
}

fn frame_range(d: &MagDomainViz, fr: &MagFrame, f: MagField) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    if f == MagField::Az {
        for (ni, &v) in fr.potential.iter().enumerate() {
            let im = fr.potential_im.get(ni).copied().unwrap_or(0.0);
            let amp = if im != 0.0 { v.hypot(im) } else { v };
            if amp.is_finite() {
                lo = lo.min(if im != 0.0 { -amp } else { amp });
                hi = hi.max(amp);
            }
        }
    } else if f == MagField::BMag && !fr.b_mag.is_empty() {
        for &v in &fr.b_mag {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    } else if matches!(f, MagField::Bx | MagField::By | MagField::Hx | MagField::Hy)
        && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.hx_im.is_empty() || !fr.hy_im.is_empty())
    {
        let (re, im) = match f {
            MagField::Bx => (&fr.bx, &fr.bx_im),
            MagField::By => (&fr.by, &fr.by_im),
            MagField::Hx => (&fr.hx, &fr.hx_im),
            _ => (&fr.hy, &fr.hy_im),
        };
        for ei in 0..d.tris.len() {
            let amp = re.get(ei).copied().unwrap_or(0.0).hypot(im.get(ei).copied().unwrap_or(0.0));
            if amp.is_finite() {
                lo = lo.min(-amp);
                hi = hi.max(amp);
            }
        }
    } else {
        for ei in 0..d.tris.len() {
            let v = elem_val(f, fr, ei, None);
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if !lo.is_finite() {
        return (0.0, 1.0);
    }
    if f.signed() {
        let m = lo.abs().max(hi.abs()).max(1e-12);
        (-m, m)
    } else if hi - lo < 1e-12 {
        (lo, lo + 1.0)
    } else {
        (lo, hi)
    }
}

/// Exact marching-triangles iso-contour segments on nodal `potential`.
fn iso_contours(
    d: &MagDomainViz,
    fr: &MagFrame,
    is_sliding_rotor: bool,
    levels: &[f32],
    phase: Option<(f32, f32)>,
) -> Vec<[[f32; 2]; 2]> {
    let mut segs = Vec::new();
    if fr.potential.len() < d.nodes.len() || levels.is_empty() {
        return segs;
    }
    for (ei, tri) in d.tris.iter().enumerate() {
        let moving = is_moving_elem(d, ei, is_sliding_rotor);
        let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let p = [
            transform_pt(d.nodes[n[0]], fr, moving),
            transform_pt(d.nodes[n[1]], fr, moving),
            transform_pt(d.nodes[n[2]], fr, moving),
        ];
        let v = [
            phasor_eval(&fr.potential, &fr.potential_im, n[0], phase),
            phasor_eval(&fr.potential, &fr.potential_im, n[1], phase),
            phasor_eval(&fr.potential, &fr.potential_im, n[2], phase),
        ];
        let vmin = v[0].min(v[1]).min(v[2]);
        let vmax = v[0].max(v[1]).max(v[2]);
        if vmax - vmin < 1e-20 {
            continue;
        }
        let i0 = levels.partition_point(|&lv| lv < vmin);
        let i1 = levels.partition_point(|&lv| lv <= vmax);
        for &lv in &levels[i0..i1] {
            let mut hits = [[0.0f32; 2]; 2];
            let mut nh = 0usize;
            for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
                let va = v[a] - lv;
                let vb = v[b] - lv;
                if (va <= 0.0 && vb > 0.0) || (va > 0.0 && vb <= 0.0) {
                    let denom = v[b] - v[a];
                    if denom.abs() > 1e-30 {
                        let t = ((lv - v[a]) / denom).clamp(0.0, 1.0);
                        if nh < 2 {
                            hits[nh] = [
                                p[a][0] + t * (p[b][0] - p[a][0]),
                                p[a][1] + t * (p[b][1] - p[a][1]),
                            ];
                            nh += 1;
                        }
                    }
                }
            }
            if nh == 2 {
                segs.push([hits[0], hits[1]]);
            }
        }
    }
    segs
}

/// Point-in-triangle check with barycentric coordinates `(w0, w1, w2)`.
fn barycentric(pt: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> Option<[f32; 3]> {
    let v0x = b[0] - a[0];
    let v0y = b[1] - a[1];
    let v1x = c[0] - a[0];
    let v1y = c[1] - a[1];
    let v2x = pt[0] - a[0];
    let v2y = pt[1] - a[1];
    let den = v0x * v1y - v1x * v0y;
    if den.abs() < 1e-24 {
        return None;
    }
    let inv = 1.0 / den;
    let w1 = (v2x * v1y - v1x * v2y) * inv;
    let w2 = (v0x * v2y - v2x * v0y) * inv;
    let w0 = 1.0 - w1 - w2;
    let eps = -1e-4;
    if w0 >= eps && w1 >= eps && w2 >= eps {
        Some([w0, w1, w2])
    } else {
        None
    }
}

struct HitSample<'a> {
    region: &'a str,
    kind: MagRegionKind,
    bx: f32,
    by: f32,
    b_mag_override: Option<f32>,
    hx: f32,
    hy: f32,
    jz: f32,
    az: f32,
    loss: Option<f32>,
    energy: Option<f32>,
}

fn sample_at_point<'a>(
    members: &[&'a MagDomainViz],
    frames: &[&MagFrame],
    world_pt: [f32; 2],
    phase: Option<(f32, f32)>,
) -> Option<HitSample<'a>> {
    for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
        let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
        let ang = fr.rotor_angle as f32;
        let dx = fr.translation as f32;
        let has_xform = ang != 0.0 || dx != 0.0;
        let q_moved = if has_xform {
            let px = world_pt[0] - dx;
            let py = world_pt[1];
            let (s, c) = (-ang).sin_cos();
            [px * c - py * s, px * s + py * c]
        } else {
            world_pt
        };
        for (ei, tri) in d.tris.iter().enumerate() {
            let moving = has_xform && is_moving_elem(d, ei, is_sliding_rotor);
            let q = if moving { q_moved } else { world_pt };
            let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (a, b, c) = (d.nodes[n[0]], d.nodes[n[1]], d.nodes[n[2]]);
            let min_x = a[0].min(b[0]).min(c[0]);
            let max_x = a[0].max(b[0]).max(c[0]);
            let min_y = a[1].min(b[1]).min(c[1]);
            let max_y = a[1].max(b[1]).max(c[1]);
            if q[0] < min_x || q[0] > max_x || q[1] < min_y || q[1] > max_y {
                continue;
            }
            if let Some(w) = barycentric(q, a, b, c) {
                let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
                let region = d.region_names.get(rid).map(|s| s.as_str()).unwrap_or("region");
                let kind = d.region_kinds.get(rid).copied().unwrap_or(MagRegionKind::Air);
                let bv = transform_vec(
                    [
                        phasor_eval(&fr.bx, &fr.bx_im, ei, phase),
                        phasor_eval(&fr.by, &fr.by_im, ei, phase),
                    ],
                    fr,
                    moving,
                );
                let hv = transform_vec(
                    [
                        phasor_eval(&fr.hx, &fr.hx_im, ei, phase),
                        phasor_eval(&fr.hy, &fr.hy_im, ei, phase),
                    ],
                    fr,
                    moving,
                );
                let b_mag_override = if phase.is_none() && !fr.b_mag.is_empty() {
                    fr.b_mag.get(ei).copied()
                } else {
                    None
                };
                let jz = fr.j_mag.get(ei).copied().unwrap_or(0.0);
                let az = if fr.potential.len() == d.nodes.len() {
                    w[0] * phasor_eval(&fr.potential, &fr.potential_im, n[0], phase)
                        + w[1] * phasor_eval(&fr.potential, &fr.potential_im, n[1], phase)
                        + w[2] * phasor_eval(&fr.potential, &fr.potential_im, n[2], phase)
                } else {
                    0.0
                };
                let loss = if fr.loss_density.is_empty() { None } else { fr.loss_density.get(ei).copied() };
                let energy = if fr.energy_density.is_empty() { None } else { fr.energy_density.get(ei).copied() };
                return Some(HitSample {
                    region,
                    kind,
                    bx: bv[0],
                    by: bv[1],
                    b_mag_override,
                    hx: hv[0],
                    hy: hv[1],
                    jz,
                    az,
                    loss,
                    energy,
                });
            }
        }
    }
    None
}

impl MagView {
    pub fn refit(&mut self) {
        self.fitted = false;
        self.init = None;
        self.range_cache = None;
        self.contour_cache = None;
        self.geom_cache = None;
        self.gap_radius_init = None;
        self.qs.reset();
    }

    #[allow(dead_code)]
    pub fn refit_view(&mut self) {
        self.fitted = false;
    }

    fn validate_sub_panel(&mut self, r: &CaseResult) {
        let has_cores = r.mag.as_ref().is_some_and(|m| !m.cores.is_empty());
        let has_planar = r.mag.as_ref().is_some_and(|m| {
            let groups = build_groups(m);
            groups.get(self.domain).is_some_and(|g| !g.axisymmetric)
        });
        match self.sub_panel {
            SubPanel::BhCurve if !has_cores => self.sub_panel = SubPanel::Traces,
            SubPanel::AirGap if !has_planar => self.sub_panel = SubPanel::Traces,
            _ => {}
        }
    }

    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let n_dom = r.mag.as_ref().map(|m| m.domains.len()).unwrap_or(0);
        let n_core = r.mag.as_ref().map(|m| m.cores.len()).unwrap_or(0);
        let n_isl = r.mag.as_ref().map(|m| m.islands.len()).unwrap_or(0);
        let n_3d = r.mag_3d.as_ref().map(|m| m.domains.len()).unwrap_or(0);
        let key = (case, n_dom * 10000 + n_core * 100 + n_isl * 10 + n_3d);
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.domain = 0;
        self.core_idx = 0;
        self.fitted = false;
        self.range_cache = None;
        self.contour_cache = None;
        self.geom_cache = None;
        self.qs.reset();
        let qtys = mag_qtys(r);
        self.qs.ensure_defaults(0, &qtys);
        if let Some(m) = &r.mag {
            if m.domains.is_empty() && !m.cores.is_empty() {
                self.sub_panel = SubPanel::BhCurve;
            } else {
                self.sub_panel = SubPanel::Traces;
            }
        } else {
            self.sub_panel = SubPanel::Traces;
        }
        self.validate_sub_panel(r);
    }

    fn ensure_geom_cache(&mut self, case: usize, group_idx: usize, members: &[&MagDomainViz]) {
        let key = (case, group_idx);
        if self.geom_cache.as_ref().is_some_and(|g| g.key == key) {
            return;
        }
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        let mut centroids = Vec::with_capacity(members.len());
        let mut air_r_sum = 0.0f64;
        let mut air_r_cnt = 0usize;
        let mut r_all_max = 0.0f64;

        for &d in members {
            for &p in &d.nodes {
                lo[0] = lo[0].min(p[0]);
                lo[1] = lo[1].min(p[1]);
                hi[0] = hi[0].max(p[0]);
                hi[1] = hi[1].max(p[1]);
                r_all_max = r_all_max.max((p[0] as f64).hypot(p[1] as f64));
            }
            let mut cs = Vec::with_capacity(d.tris.len());
            for (ei, tri) in d.tris.iter().enumerate() {
                let p0 = d.nodes[tri[0] as usize];
                let p1 = d.nodes[tri[1] as usize];
                let p2 = d.nodes[tri[2] as usize];
                let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
                cs.push([cx, cy]);
                let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
                let is_gap = d
                    .region_names
                    .get(rid)
                    .is_some_and(|n| {
                        let ln = n.to_ascii_lowercase();
                        ln.contains("gap") || ln.contains("air")
                    })
                    || d.region_kinds.get(rid).copied() == Some(MagRegionKind::Air);
                if is_gap && !d.axisymmetric {
                    let r = (cx as f64).hypot(cy as f64);
                    if r > 1e-5 && r < 0.85 * r_all_max.max(1e-4) {
                        air_r_sum += r;
                        air_r_cnt += 1;
                    }
                }
            }
            centroids.push(cs);
        }
        if !lo[0].is_finite() {
            lo = [-0.05, -0.05];
            hi = [0.05, 0.05];
        }
        let default_gap_r = if air_r_cnt > 0 {
            air_r_sum / air_r_cnt as f64
        } else {
            (0.25 * r_all_max).max(1e-3)
        };
        if self.gap_radius_init != Some(key) {
            self.gap_radius = default_gap_r;
            self.gap_radius_init = Some(key);
        }
        self.geom_cache = Some(GeomCache {
            key,
            lo,
            hi,
            centroids,
            default_gap_r,
        });
    }

    fn group_range(&mut self, case: usize, group_idx: usize, members: &[&MagDomainViz], fi: usize) -> (f32, f32) {
        if self.fixed_range {
            let key = (case, group_idx, self.field);
            if let Some((k, r)) = self.range_cache && k == key {
                return r;
            }
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &d in members {
                for fr in &d.frames {
                    let (a, b) = frame_range(d, fr, self.field);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            let r = if !lo.is_finite() {
                (0.0, 1.0)
            } else if self.field.signed() {
                let m = lo.abs().max(hi.abs()).max(1e-12);
                (-m, m)
            } else if hi - lo < 1e-12 {
                (lo, lo + 1.0)
            } else {
                (lo, hi)
            };
            self.range_cache = Some((key, r));
            r
        } else {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &d in members {
                if let Some(fr) = d.frames.get(fi).or_else(|| d.frames.last()) {
                    let (a, b) = frame_range(d, fr, self.field);
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            if !lo.is_finite() {
                (0.0, 1.0)
            } else if self.field.signed() {
                let m = lo.abs().max(hi.abs()).max(1e-12);
                (-m, m)
            } else if hi - lo < 1e-12 {
                (lo, lo + 1.0)
            } else {
                (lo, hi)
            }
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.ensure_init(r.case, r);
        if !has_data(r) {
            ui.label(RichText::new("No magnetics data in this case.").weak());
            return;
        }
        if let Some(mag) = &r.mag {
            let groups = build_groups(mag);
            if groups.len() > 1 {
                ui.label(RichText::new("Magnetic Domain").strong());
                for (i, g) in groups.iter().enumerate() {
                    if ui.radio(self.domain == i, &g.label).clicked() {
                        self.domain = i;
                        self.fitted = false;
                        self.range_cache = None;
                        self.contour_cache = None;
                        self.geom_cache = None;
                        self.validate_sub_panel(r);
                    }
                }
                ui.separator();
            } else {
                self.domain = 0;
            }

            if let Some(g) = groups.get(self.domain)
                && let Some(fr0) = g.members.first().and_then(|d| d.frames.first())
            {
                ui.label(RichText::new("Field").strong());
                for f in MagField::ALL {
                    if f.available(fr0) {
                        ui.radio_value(&mut self.field, f, f.name(g.axisymmetric));
                    }
                }
                ui.separator();

                ui.label(RichText::new("Display").strong());
                ui.horizontal(|ui| {
                    ui.label("Colormap");
                    let cur = self.cmap.map(|c| c.name()).unwrap_or("Default");
                    egui::ComboBox::from_id_salt("mag_cmap")
                        .selected_text(cur)
                        .width(110.0)
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(self.cmap.is_none(), "Default").clicked() {
                                self.cmap = None;
                            }
                            for c in Colormap::ALL {
                                if ui.selectable_label(self.cmap == Some(c), c.name()).clicked() {
                                    self.cmap = Some(c);
                                }
                            }
                        });
                });
                ui.checkbox(&mut self.fixed_range, "one color scale for the whole run");
                if fr0.freq.is_some()
                    && (!fr0.potential_im.is_empty() || !fr0.bx_im.is_empty() || !fr0.by_im.is_empty())
                {
                    ui.checkbox(&mut self.animate_harmonic, "animate harmonic phase (AC)");
                }
                ui.checkbox(&mut self.contours, "iso-potential flux lines");
                if self.contours {
                    ui.horizontal(|ui| {
                        ui.label("Levels");
                        ui.add(egui::DragValue::new(&mut self.n_contours).range(4..=48));
                    });
                }
                ui.checkbox(&mut self.vectors, "field vector arrows");
                if self.vectors {
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut self.vector_h, false, "B");
                        ui.radio_value(&mut self.vector_h, true, "H");
                        ui.label("Grid");
                        ui.add(egui::DragValue::new(&mut self.vector_density).range(6..=40));
                    });
                }
                ui.checkbox(&mut self.boundaries, "region outlines");
                ui.checkbox(&mut self.wireframe, "triangle mesh");
                ui.checkbox(&mut self.probes, "field probes");
            }

            if !mag.cores.is_empty() {
                ui.separator();
                ui.label(RichText::new("Cores (B-H)").strong());
                for (i, c) in mag.cores.iter().enumerate() {
                    ui.radio_value(&mut self.core_idx, i, &c.comp);
                }
            }
        }
        if let Some(m3d) = &r.mag_3d && !m3d.domains.is_empty() {
            ui.separator();
            ui.label(RichText::new("3D Magnetic Domains").strong());
            for d in &m3d.domains {
                ui.label(RichText::new(format!("{} ({} tets)", d.comp, d.tets.len())).small().weak());
            }
        }

        let qtys = mag_qtys(r);
        if !qtys.is_empty() {
            ui.separator();
            ui.label(RichText::new("Time Traces").strong());
            self.qs.node(ui, 0, "Magnetic channels", true, &|| qtys.clone());
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        if !has_data(r) {
            ui.label(RichText::new("No magnetics visualization data stored for this case.").weak());
            return;
        }
        self.ensure_init(r.case, r);
        self.validate_sub_panel(r);
        let _ = case;

        let empty_mag = MagViz::default();
        let mag = r.mag.as_ref().unwrap_or(&empty_mag);
        let groups = build_groups(mag);
        let dark = ui.visuals().dark_mode;
        let (bg, tc, _wall) = theme(dark);
        let pill_bg = if dark {
            Color32::from_rgba_unmultiplied(20, 22, 26, 210)
        } else {
            Color32::from_rgba_unmultiplied(250, 251, 253, 220)
        };

        // Top toolbar
        ui.horizontal_wrapped(|ui| {
            if !groups.is_empty() && ui.button("Fit").on_hover_text("Fit 2D domain (or double-click canvas)").clicked() {
                self.fitted = false;
            }
            ui.separator();
            ui.selectable_value(&mut self.sub_panel, SubPanel::Traces, "Traces");
            if !mag.cores.is_empty() {
                ui.selectable_value(&mut self.sub_panel, SubPanel::BhCurve, "B-H Loop");
            }
            if groups.get(self.domain).is_some_and(|g| !g.axisymmetric) {
                ui.selectable_value(&mut self.sub_panel, SubPanel::AirGap, "Air-Gap Br/Bθ & FFT");
            }
            ui.selectable_value(&mut self.sub_panel, SubPanel::ProbesAndForces, "Probes & Forces");
        });

        let has_2d = !groups.is_empty();
        let has_islands = !mag.islands.is_empty();
        let has_3d = omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let bottom_h = if has_2d || has_islands || has_3d {
            (ui.available_height() * 0.36).clamp(160.0, 300.0)
        } else {
            ui.available_height().max(240.0)
        };

        let mut cur_t = mag
            .cores
            .get(self.core_idx)
            .or_else(|| mag.cores.first())
            .and_then(|c| c.history.get(k))
            .map(|s| s.t)
            .or_else(|| {
                mag.islands
                    .first()
                    .and_then(|isl| isl.frames.get(k).or_else(|| isl.frames.last()))
                    .map(|f| f.t)
            })
            .or_else(|| r.time.get(k).copied())
            .unwrap_or(0.0);
        let mut cur_freq: Option<f64> = mag
            .islands
            .first()
            .and_then(|isl| isl.frames.get(k).or_else(|| isl.frames.last()))
            .and_then(|f| f.freq);

        if has_2d {
            self.domain = self.domain.min(groups.len() - 1);
            let group_label = groups[self.domain].label.clone();
            let axi = groups[self.domain].axisymmetric;
            let members: Vec<&MagDomainViz> = groups[self.domain].members.clone();
            let frames: Vec<&MagFrame> = members
                .iter()
                .filter_map(|d| d.frames.get(k).or_else(|| d.frames.last()))
                .collect();
            let mut harm_phase: Option<(f32, f32)> = None;
            if let Some(fr0) = frames.first() {
                cur_t = fr0.t;
                cur_freq = fr0.freq;
                if !self.field.available(fr0) {
                    self.field = MagField::BMag;
                }
                if self.animate_harmonic
                    && fr0.freq.is_some()
                    && (!fr0.potential_im.is_empty() || !fr0.bx_im.is_empty() || !fr0.by_im.is_empty())
                {
                    ui.ctx().request_repaint();
                    let theta = ui.input(|i| i.time) as f32 * std::f32::consts::TAU * 0.35;
                    harm_phase = Some(theta.sin_cos());
                }
            }
            self.ensure_geom_cache(r.case, self.domain, &members);
            let (lo_v, hi_v) = self.group_range(r.case, self.domain, &members, k);
            let cmap = self.cmap.unwrap_or_else(|| {
                if self.field.signed() { Colormap::Diverging } else { Colormap::Turbo }
            });
            let cm = |val: f32| -> Color32 {
                let t = ((val - lo_v) / (hi_v - lo_v).max(1e-12)).clamp(0.0, 1.0);
                let rgb = cmap.eval(t as f64);
                Color32::from_rgb(rgb[0], rgb[1], rgb[2])
            };

            let canvas_sz = Vec2::new(ui.available_width(), (ui.available_height() - bottom_h - 8.0).max(200.0));
            let (resp, painter) = ui.allocate_painter(canvas_sz, Sense::click_and_drag());
            let rect = resp.rect;
            painter.rect_filled(rect, 0.0, bg);
            let painter = painter.with_clip_rect(rect);

            let (wlo, whi) = self.geom_cache
                .as_ref()
                .map(|g| (g.lo, g.hi))
                .unwrap_or(([-0.05, -0.05], [0.05, 0.05]));
            self.handle_cam(ui, &resp, wlo, whi, 115.0);

            // World (y up) -> screen (y down)
            let to_screen = |w: [f32; 2]| -> Pos2 {
                Pos2::new(rect.left() + self.pan.x + w[0] * self.zoom, rect.top() + self.pan.y - w[1] * self.zoom)
            };
            let to_world = |s: Pos2| -> [f32; 2] {
                [(s.x - rect.left() - self.pan.x) / self.zoom, -(s.y - rect.top() - self.pan.y) / self.zoom]
            };

            // 1. Colored triangle mesh
            if frames.len() == members.len() {
                for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                    let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                    let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                    let mut mesh = Mesh::default();
                    if self.field == MagField::Az && fr.potential.len() == d.nodes.len() {
                        if !has_motion && harm_phase.is_none() {
                            for (ni, &nd) in d.nodes.iter().enumerate() {
                                mesh.colored_vertex(to_screen(nd), cm(fr.potential[ni]));
                            }
                            for tri in &d.tris {
                                mesh.add_triangle(tri[0], tri[1], tri[2]);
                            }
                        } else {
                            for (ei, tri) in d.tris.iter().enumerate() {
                                let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                                let base = mesh.vertices.len() as u32;
                                for &ni in tri {
                                    let idx = ni as usize;
                                    let wp = transform_pt(d.nodes[idx], fr, moving);
                                    let val = phasor_eval(&fr.potential, &fr.potential_im, idx, harm_phase);
                                    mesh.colored_vertex(to_screen(wp), cm(val));
                                }
                                mesh.add_triangle(base, base + 1, base + 2);
                            }
                        }
                    } else {
                        for (ei, tri) in d.tris.iter().enumerate() {
                            let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                            let col = cm(elem_val(self.field, fr, ei, harm_phase));
                            let base = mesh.vertices.len() as u32;
                            for &ni in tri {
                                let wp = transform_pt(d.nodes[ni as usize], fr, moving);
                                mesh.colored_vertex(to_screen(wp), col);
                            }
                            mesh.add_triangle(base, base + 1, base + 2);
                        }
                    }
                    painter.add(egui::Shape::mesh(mesh));
                }

                // 2. Wireframe overlay
                if self.wireframe {
                    let wstroke = Stroke::new(0.6, tc.gamma_multiply(0.22));
                    for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                        let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                        let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                        for (ei, tri) in d.tris.iter().enumerate() {
                            let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                            let p0 = to_screen(transform_pt(d.nodes[tri[0] as usize], fr, moving));
                            let p1 = to_screen(transform_pt(d.nodes[tri[1] as usize], fr, moving));
                            let p2 = to_screen(transform_pt(d.nodes[tri[2] as usize], fr, moving));
                            painter.line_segment([p0, p1], wstroke);
                            painter.line_segment([p1, p2], wstroke);
                            painter.line_segment([p2, p0], wstroke);
                        }
                    }
                }

                // 3. Iso-potential flux lines (cached when phase is static)
                if self.contours {
                    let phase_q = harm_phase.map(|(s, c)| ((s.atan2(c) * 180.0 / std::f32::consts::PI).round() as i32) as usize).unwrap_or(usize::MAX);
                    let ckey = (r.case, self.domain, k, self.n_contours ^ (phase_q << 10));
                    if harm_phase.is_some() || self.contour_cache.as_ref().is_none_or(|c| c.key != ckey) {
                        let (mut alo, mut ahi) = (f32::INFINITY, f32::NEG_INFINITY);
                        for &fr in &frames {
                            for (ni, &v) in fr.potential.iter().enumerate() {
                                let val = if harm_phase.is_some() {
                                    v.hypot(fr.potential_im.get(ni).copied().unwrap_or(0.0))
                                } else {
                                    v
                                };
                                if val.is_finite() {
                                    if harm_phase.is_some() {
                                        alo = alo.min(-val);
                                        ahi = ahi.max(val);
                                    } else {
                                        alo = alo.min(val);
                                        ahi = ahi.max(val);
                                    }
                                }
                            }
                        }
                        let levels: Vec<f32> = if alo.is_finite() && ahi - alo > 1e-20 {
                            (1..=self.n_contours)
                                .map(|i| alo + (i as f32) * (ahi - alo) / ((self.n_contours + 1) as f32))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let per_member = members
                            .iter()
                            .zip(frames.iter())
                            .enumerate()
                            .map(|(mi, (&d, &fr))| {
                                let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                                iso_contours(d, fr, is_sliding_rotor, &levels, harm_phase)
                            })
                            .collect();
                        if harm_phase.is_none() {
                            self.contour_cache = Some(ContourCache { key: ckey, per_member });
                        } else {
                            let lcol = if dark { Color32::from_white_alpha(190) } else { Color32::from_black_alpha(180) };
                            let lstroke = Stroke::new(1.0, lcol);
                            for segs in &per_member {
                                for &[a, b] in segs {
                                    painter.line_segment([to_screen(a), to_screen(b)], lstroke);
                                }
                            }
                        }
                    }
                    if harm_phase.is_none() && let Some(cc) = &self.contour_cache {
                        let lcol = if dark { Color32::from_white_alpha(190) } else { Color32::from_black_alpha(180) };
                        let lstroke = Stroke::new(1.0, lcol);
                        for segs in &cc.per_member {
                            for &[a, b] in segs {
                                painter.line_segment([to_screen(a), to_screen(b)], lstroke);
                            }
                        }
                    }
                }

                // 4. Region boundaries
                if self.boundaries {
                    let bcol = if dark { Color32::from_rgb(245, 245, 250) } else { Color32::from_rgb(25, 28, 36) };
                    let bstroke = Stroke::new(1.3, bcol.gamma_multiply(0.85));
                    for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                        let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                        for &[a, b] in &d.boundary_edges {
                            let pa = to_screen(transform_pt(a, fr, is_sliding_rotor));
                            let pb = to_screen(transform_pt(b, fr, is_sliding_rotor));
                            painter.line_segment([pa, pb], bstroke);
                        }
                    }
                }

                // 5. B or H vector arrows (uniform spatial grid subsampling)
                if self.vectors {
                    let nx = self.vector_density.max(6);
                    let span_x = (whi[0] - wlo[0]).max(1e-6);
                    let span_y = (whi[1] - wlo[1]).max(1e-6);
                    let cell = (span_x / nx as f32).max(span_y / nx as f32);
                    let mut occ: BTreeSet<(i32, i32)> = BTreeSet::new();
                    let mut vmax = 1e-12f32;
                    for (&d, &fr) in members.iter().zip(frames.iter()) {
                        let (vx_re, vx_im, vy_re, vy_im) = if self.vector_h {
                            (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im)
                        } else {
                            (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im)
                        };
                        for ei in 0..d.tris.len() {
                            let vm = phasor_eval(vx_re, vx_im, ei, harm_phase).hypot(phasor_eval(vy_re, vy_im, ei, harm_phase));
                            vmax = vmax.max(vm);
                        }
                    }
                    let arrow_len_px = (rect.width().min(rect.height()) / nx as f32 * 0.72).clamp(8.0, 26.0);
                    let acol = if self.vector_h {
                        if dark { Color32::from_rgb(150, 230, 255) } else { Color32::from_rgb(15, 95, 165) }
                    } else if dark {
                        Color32::from_rgb(255, 245, 200)
                    } else {
                        Color32::from_rgb(20, 20, 30)
                    };
                    if let Some(gc) = &self.geom_cache {
                        for (mi, (&d, &fr)) in members.iter().zip(frames.iter()).enumerate() {
                            let is_sliding_rotor = mi > 0 || d.comp.ends_with(" (rotor)");
                            let has_motion = fr.rotor_angle.abs() > 1e-12 || fr.translation.abs() > 1e-12;
                            let (vx_re, vx_im, vy_re, vy_im) = if self.vector_h {
                                (&fr.hx, &fr.hx_im, &fr.hy, &fr.hy_im)
                            } else {
                                (&fr.bx, &fr.bx_im, &fr.by, &fr.by_im)
                            };
                            let Some(cents) = gc.centroids.get(mi) else { continue };
                            for (ei, &lc) in cents.iter().enumerate() {
                                let moving = has_motion && is_moving_elem(d, ei, is_sliding_rotor);
                                let wc = transform_pt(lc, fr, moving);
                                let gx = ((wc[0] - wlo[0]) / cell).floor() as i32;
                                let gy = ((wc[1] - wlo[1]) / cell).floor() as i32;
                                if !occ.insert((gx, gy)) {
                                    continue;
                                }
                                let fv = transform_vec(
                                    [phasor_eval(vx_re, vx_im, ei, harm_phase), phasor_eval(vy_re, vy_im, ei, harm_phase)],
                                    fr,
                                    moving,
                                );
                                let fm = fv[0].hypot(fv[1]);
                                if fm < 1e-4 * vmax {
                                    continue;
                                }
                                let dir = Vec2::new(fv[0] / fm, -fv[1] / fm);
                                let sc = (0.35 + 0.65 * (fm / vmax).sqrt()) * arrow_len_px;
                                let p0 = to_screen(wc);
                                let p1 = p0 + dir * sc;
                                viewkit::arrow(&painter, p0, p1, acol.gamma_multiply(0.9), 1.2, 4.5);
                            }
                        }
                    }
                }

                // 6. Probes (with pill background)
                if self.probes
                    && let Some(d0) = members.first()
                {
                    for pr in &d0.probes {
                        let sp = to_screen([pr.pos[0] as f32, pr.pos[1] as f32]);
                        painter.circle_stroke(sp, 5.5, Stroke::new(1.5, if dark { Color32::WHITE } else { Color32::BLACK }));
                        painter.circle_filled(sp, 3.0, Color32::from_rgb(255, 195, 50));
                        let g = painter.layout_no_wrap(pr.name.clone(), FontId::proportional(11.0), tc);
                        let pr_rect = Rect::from_min_size(Pos2::new(sp.x + 7.0, sp.y - 7.0 - g.size().y), g.size());
                        painter.rect_filled(pr_rect.expand2(Vec2::new(4.0, 2.0)), CornerRadius::same(3), pill_bg);
                        painter.galley(pr_rect.min, g, tc);
                    }
                }

                // 7. Axisymmetric axis line (r = 0)
                if axi {
                    let a0 = to_screen([0.0, wlo[1]]);
                    let a1 = to_screen([0.0, whi[1]]);
                    painter.line_segment([a0, a1], Stroke::new(1.2, Color32::from_rgb(110, 190, 255).gamma_multiply(0.7)));
                }

                // 8. Hover readout
                if let Some(pos) = resp.hover_pos() && rect.contains(pos) {
                    let wp = to_world(pos);
                    if let Some(hit) = sample_at_point(&members, &frames, wp, harm_phase) {
                        let bmag = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by));
                        let hmag = hit.hx.hypot(hit.hy);
                        let mur = if hmag > 1e-6 { (bmag as f64) / (MU0 * hmag as f64) } else { 1.0 };
                        let (ax_a, ax_b) = if axi { ("r", "z") } else { ("x", "y") };
                        let pot_lbl = if axi { "r·A_φ" } else { "A_z" };
                        let mut txt = format!(
                            "{} ({:?})\n({ax_a}, {ax_b}) = ({}, {}) m\n|B| = {} T  (B_{ax_a}={}, B_{ax_b}={})\n|H| = {} A/m  (H_{ax_a}={}, H_{ax_b}={}, μ_r ≈ {})\n{pot_lbl} = {} {}  |J| = {} A/m²",
                            hit.region,
                            hit.kind,
                            fmt2(wp[0] as f64),
                            fmt2(wp[1] as f64),
                            fmt2(bmag as f64),
                            fmt2(hit.bx as f64),
                            fmt2(hit.by as f64),
                            fmt2(hmag as f64),
                            fmt2(hit.hx as f64),
                            fmt2(hit.hy as f64),
                            fmt2(mur),
                            fmt2(hit.az as f64),
                            if axi { "Wb/(2π)" } else { "Wb/m" },
                            fmt2(hit.jz as f64),
                        );
                        if let Some(p_loss) = hit.loss {
                            txt.push_str(&format!("\nloss density = {} W/m³", fmt2(p_loss as f64)));
                        }
                        if let Some(w_m) = hit.energy {
                            txt.push_str(&format!("\nenergy density = {} J/m³", fmt2(w_m as f64)));
                        }
                        tip(&painter, rect, pos, &txt, dark);
                    }
                }
            }

            // Legend & title overlay (with pill background)
            let unit = self.field.unit(axi);
            let lbl = format!("{} [{unit}]", self.field.name(axi));
            legend(&painter, rect, &lbl, lo_v, hi_v, tc, &cm);

            let mut title = format!("{} · {}", r.case_name, group_label);
            if let Some(fr0) = frames.first() {
                if let Some(fhz) = fr0.freq {
                    title.push_str(&format!(" · {} Hz", fmt2(fhz)));
                } else if r.kind == omp::model::StudyKind::Static {
                    title.push_str(&format!(" · DC ({})", if k == 0 { "initial" } else { "equilibrium" }));
                } else {
                    title.push_str(&format!(" · t = {}", viewkit::fmt_time(fr0.t)));
                }
            }
            if let Some(fr_r) = frames.get(1).or(frames.first()) {
                if fr_r.rotor_angle.abs() > 1e-6 {
                    title.push_str(&format!(" · θ = {}°", fmt2(fr_r.rotor_angle.to_degrees())));
                }
                if fr_r.translation.abs() > 1e-9 {
                    title.push_str(&format!(" · Δx = {}", viewkit::fmt_length(fr_r.translation)));
                }
            }
            let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
            let trect = Rect::from_min_size(rect.left_top() + Vec2::new(10.0, 8.0), tg.size());
            painter.rect_filled(trect.expand2(Vec2::new(6.0, 3.0)), CornerRadius::same(4), pill_bg);
            painter.galley(trect.min, tg, tc);
            ui.add_space(6.0);
        } else if has_islands {
            self.show_islands_panel(ui, mag, k);
            ui.add_space(6.0);
        } else if let Some(m3d) = &r.mag_3d && !m3d.domains.is_empty() {
            self.show_3d_summary(ui, m3d, k);
            ui.add_space(6.0);
        }

        // Bottom sub-panel
        match self.sub_panel {
            SubPanel::Traces => self.show_traces(ui, r, cur_t, cur_freq, bottom_h),
            SubPanel::BhCurve => self.show_bh(ui, mag, cur_t, bottom_h),
            SubPanel::AirGap => self.show_air_gap(ui, mag, k, bottom_h),
            SubPanel::ProbesAndForces => self.show_probes_forces(ui, r, mag, k, bottom_h),
        }
    }

    fn handle_cam(&mut self, ui: &egui::Ui, resp: &egui::Response, lo: [f32; 2], hi: [f32; 2], margin_r: f32) {
        let rect = resp.rect;
        if !self.fitted {
            let sx = (hi[0] - lo[0]).max(1e-4);
            let sy = (hi[1] - lo[1]).max(1e-4);
            let free_w = (rect.width() - margin_r - 24.0).max(80.0);
            let free_h = (rect.height() - 36.0).max(80.0);
            self.zoom = (free_w / sx).min(free_h / sy).clamp(1.0, 1e6) * 0.92;
            let cx = 0.5 * (lo[0] + hi[0]);
            let cy = 0.5 * (lo[1] + hi[1]);
            self.pan = Vec2::new(free_w * 0.5 + 12.0 - cx * self.zoom, rect.height() * 0.5 + cy * self.zoom);
            self.fitted = true;
        }
        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else { (scroll.y * 0.003).exp() };
            if z != 1.0 && let Some(p) = resp.hover_pos() {
                let wx = (p.x - rect.left() - self.pan.x) / self.zoom;
                let wy = -(p.y - rect.top() - self.pan.y) / self.zoom;
                self.zoom = (self.zoom * z).clamp(0.5, 5e6);
                self.pan = Vec2::new(p.x - rect.left() - wx * self.zoom, p.y - rect.top() + wy * self.zoom);
            }
        }
        if resp.double_clicked() {
            self.fitted = false;
        }
    }

    fn show_traces(&self, ui: &mut egui::Ui, r: &CaseResult, cur_t: f64, cur_freq: Option<f64>, h: f32) {
        let qtys = mag_qtys(r);
        let items = self.qs.items_for(Some(0));
        if r.kind == omp::model::StudyKind::Frequency && !r.spectra.is_empty() {
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .filter_map(|(n, (_, key))| {
                    let q = qtys.iter().find(|q| &q.key == key)?;
                    let idx: usize = key.strip_prefix("sp:")?.parse().ok()?;
                    let sp = r.spectra.get(idx)?;
                    let pts: Vec<[f64; 2]> = sp.freq.iter().zip(&sp.data).map(|(&f, &y)| [f, y]).collect();
                    Some(Trace { label: q.name.clone(), unit: q.unit.clone(), pts, color: viewkit::pal(n) })
                })
                .collect();
            viewkit::trace_plots(ui, "mag_freq_trace", &traces, ("frequency", "Hz"), cur_freq, h);
        } else if r.kind == omp::model::StudyKind::Static {
            let rows: Vec<StatRow> = items
                .iter()
                .enumerate()
                .filter_map(|(n, (_, key))| {
                    let q = qtys.iter().find(|q| &q.key == key)?;
                    let idx: usize = key.strip_prefix("ch:")?.parse().ok()?;
                    let vals = r.data.get(idx)?.clone();
                    Some(StatRow { label: q.name.clone(), unit: q.unit.clone(), vals, color: viewkit::pal(n) })
                })
                .collect();
            let cols: Vec<&str> = if r.time.len() == 2 { vec!["initial", "equilibrium"] } else { vec!["value"] };
            viewkit::static_panel(ui, "mag_static", &cols, &rows, h);
        } else {
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .filter_map(|(n, (_, key))| {
                    let q = qtys.iter().find(|q| &q.key == key)?;
                    let idx: usize = key.strip_prefix("ch:")?.parse().ok()?;
                    let pts: Vec<[f64; 2]> = r.time.iter().zip(r.data.get(idx)?).map(|(&t, &y)| [t, y]).collect();
                    Some(Trace { label: q.name.clone(), unit: q.unit.clone(), pts, color: viewkit::pal(n) })
                })
                .collect();
            viewkit::trace_plots(ui, "mag_trace", &traces, ("time", "s"), Some(cur_t), h);
        }
    }

    fn show_islands_panel(&self, ui: &mut egui::Ui, mag: &MagViz, k: usize) {
        ui.label(RichText::new("0D Magnetic Reluctance Networks").strong());
        egui::ScrollArea::vertical().id_salt("mag_islands_scroll").max_height((ui.available_height() * 0.45).max(160.0)).show(ui, |ui| {
            for (ii, isl) in mag.islands.iter().enumerate() {
                let Some(fr) = isl.frames.get(k).or_else(|| isl.frames.last()) else { continue };
                ui.group(|ui| {
                    let stamp = if let Some(f) = fr.freq {
                        format!("{} Hz", fmt2(f))
                    } else {
                        format!("t = {}", viewkit::fmt_time(fr.t))
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(&isl.name).strong());
                        ui.label(RichText::new(stamp).weak());
                        ui.label(format!("E_mag = {}", viewkit::fmt_unit(fr.stored_energy_j, "J")));
                        ui.label(format!("P_core = {}", viewkit::fmt_unit(fr.core_loss_w, "W")));
                        ui.label(format!("P_cu = {}", viewkit::fmt_unit(fr.copper_loss_w, "W")));
                        ui.label(format!("B_peak = {}", viewkit::fmt_unit(fr.peak_b_t, "T")));
                        if fr.demagnetized {
                            ui.label(RichText::new("DEMAGNETIZED").strong().color(Color32::from_rgb(235, 75, 75)));
                        } else if fr.min_demag_margin_pct.is_finite() && fr.min_demag_margin_pct < 1000.0 {
                            ui.label(format!("demag margin {}%", fmt2(fr.min_demag_margin_pct)));
                        }
                    });
                    if !fr.branches.is_empty() {
                        egui::Grid::new(("mag_isl_branches", ii)).striped(true).num_columns(7).show(ui, |ui| {
                            ui.label(RichText::new("Branch").strong());
                            ui.label(RichText::new("Kind").strong());
                            ui.label(RichText::new("Flux Φ").strong());
                            ui.label(RichText::new("|B| [T]").strong());
                            ui.label(RichText::new("|H| [A/m]").strong());
                            ui.label(RichText::new("Force [N]").strong());
                            ui.label(RichText::new("Energy [J]").strong());
                            ui.end_row();
                            for br in &fr.branches {
                                ui.label(&br.comp);
                                ui.label(&br.kind);
                                let flux_txt = if br.flux_im_wb.abs() > 1e-18 {
                                    viewkit::phasor_text([br.flux_wb as f32, br.flux_im_wb as f32], "Wb")
                                } else {
                                    viewkit::fmt_unit(br.flux_wb, "Wb")
                                };
                                ui.label(flux_txt);
                                ui.label(fmt2(br.b_t));
                                ui.label(fmt2(br.h_am));
                                ui.label(fmt2(br.force_n));
                                ui.label(fmt2(br.energy_j));
                                ui.end_row();
                            }
                        });
                    }
                });
            }
        });
    }

    fn show_3d_summary(&self, ui: &mut egui::Ui, m3d: &omp::mag::viz::Mag3dViz, k: usize) {
        ui.group(|ui| {
            ui.label(RichText::new("3D Magnetic Domains (field rendering available in the 3D tab)").strong());
            egui::Grid::new("mag_3d_sum").striped(true).num_columns(5).show(ui, |ui| {
                ui.label(RichText::new("Domain").strong());
                ui.label(RichText::new("Vertices").strong());
                ui.label(RichText::new("Tetrahedra").strong());
                ui.label(RichText::new("Peak |B| [T]").strong());
                ui.label(RichText::new("Regions").strong());
                ui.end_row();
                for d in &m3d.domains {
                    let b_hi = d.frames.get(k).or_else(|| d.frames.last()).map(|f| f.b_mag.hi).unwrap_or(0.0);
                    ui.label(&d.comp);
                    ui.label(format!("{}", d.verts.len()));
                    ui.label(format!("{}", d.tets.len()));
                    ui.label(fmt2(b_hi as f64));
                    ui.label(d.region_names.join(", "));
                    ui.end_row();
                }
            });
        });
    }

    fn show_bh(&mut self, ui: &mut egui::Ui, mag: &MagViz, cur_t: f64, h: f32) {
        if mag.cores.is_empty() {
            ui.label(RichText::new("No core B-H trajectory data in this case.").weak());
            return;
        }
        self.core_idx = self.core_idx.min(mag.cores.len() - 1);
        let core: &CoreBhViz = &mag.cores[self.core_idx];
        let mut cur_pt: Option<[f64; 2]> = None;
        let mut traj: Vec<[f64; 2]> = Vec::new();
        for s in &core.history {
            if s.t <= cur_t + 1e-12 || traj.is_empty() {
                traj.push([s.h, s.b]);
                cur_pt = Some([s.h, s.b]);
            }
        }
        let ctx = ui.ctx().clone();
        let xs = UnitSel::get(&ctx, "A/m");
        let ys = UnitSel::get(&ctx, "T");
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Core: {}", core.comp)).strong());
            if let Some([hv, bv]) = cur_pt {
                ui.label(format!(
                    "Operating point: H = {}, B = {}",
                    viewkit::fmt_unit(xs.v(hv), &xs.shown),
                    viewkit::fmt_unit(ys.v(bv), &ys.shown),
                ));
            }
        });
        let plot = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_bh_plot", &xs.shown, &ys.shown)).height((h - 28.0).max(120.0)),
        );
        let resp = plot.show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            if !core.curve.is_empty() {
                let ref_pts = ys.xy(&xs, core.curve.iter().map(|p| (p[0] as f64, p[1] as f64)));
                hv.line(pu, "Material B-H", Color32::from_rgb(130, 150, 190), 1.6, LineStyle::dashed_dense(), &ys.shown, ref_pts);
            }
            if !traj.is_empty() {
                let tr_pts = ys.xy(&xs, traj.iter().map(|p| (p[0], p[1])));
                pu.line(Line::new("Trajectory", PlotPoints::from(tr_pts)).color(Color32::from_rgb(86, 176, 240)).width(2.0));
            }
            if let Some(pt) = cur_pt {
                pu.points(Points::new("Current (H, B)", PlotPoints::from(vec![[xs.v(pt[0]), ys.v(pt[1])]])).color(Color32::from_rgb(245, 130, 60)).radius(5.5));
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, "H", &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("H", "A/m")), Some(("B", "T")));
    }

    fn show_air_gap(&mut self, ui: &mut egui::Ui, mag: &MagViz, k: usize, h: f32) {
        let groups = build_groups(mag);
        let Some(g) = groups.get(self.domain) else { return };
        if g.axisymmetric {
            ui.label(RichText::new("Air-gap B_r(θ) / B_θ(θ) applies to 2D planar domains.").weak());
            return;
        }
        let members = &g.members;
        let frames: Vec<&MagFrame> = members
            .iter()
            .filter_map(|d| d.frames.get(k).or_else(|| d.frames.last()))
            .collect();
        if frames.len() != members.len() {
            return;
        }
        let max_r = self
            .geom_cache
            .as_ref()
            .map(|gc| (gc.hi[0].abs().max(gc.lo[0].abs())).hypot(gc.hi[1].abs().max(gc.lo[1].abs())) as f64)
            .unwrap_or(0.2)
            .max(1e-3);
        ui.horizontal(|ui| {
            ui.label("Air-gap radius r_gap [m]");
            ui.add(egui::DragValue::new(&mut self.gap_radius).speed(max_r * 0.005).range(1e-5..=max_r));
            if let Some(gc) = &self.geom_cache && ui.small_button("auto").clicked() {
                self.gap_radius = gc.default_gap_r;
            }
        });
        let n = self.gap_n_pts.max(36);
        let mut br_pts = Vec::with_capacity(n);
        let mut bt_pts = Vec::with_capacity(n);
        let mut br_vals = Vec::with_capacity(n);
        for i in 0..n {
            let th = (i as f64) * TAU / (n as f64);
            let (s, c) = th.sin_cos();
            let wp = [(self.gap_radius * c) as f32, (self.gap_radius * s) as f32];
            let (bx, by) = sample_at_point(members, &frames, wp, None)
                .map(|hit| (hit.bx as f64, hit.by as f64))
                .unwrap_or((0.0, 0.0));
            let br = bx * c + by * s;
            let bt = -bx * s + by * c;
            let deg = th.to_degrees();
            br_pts.push([deg, br]);
            bt_pts.push([deg, bt]);
            br_vals.push(br);
        }

        // Spatial harmonic spectrum of B_r(θ) up to harmonic 24
        let nh = 24usize.min(n / 2);
        let mut bars = Vec::with_capacity(nh + 1);
        let ctx = ui.ctx().clone();
        let xs_deg = UnitSel::get(&ctx, "deg");
        let ys_b = UnitSel::get(&ctx, "T");
        for m in 0..=nh {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &val) in br_vals.iter().enumerate() {
                let ang = (m as f64) * (i as f64) * TAU / (n as f64);
                re += val * ang.cos();
                im -= val * ang.sin();
            }
            let scale = if m == 0 { 1.0 } else { 2.0 } / (n as f64);
            let amp = ys_b.v((re * re + im * im).sqrt() * scale);
            bars.push(Bar::new(m as f64, amp).width(0.65));
        }

        let ph = (h - 30.0).max(120.0);
        let half_w = (ui.available_width() * 0.5 - 8.0).max(150.0);
        ui.horizontal_top(|ui| {
            let w_resp = viewkit::with_legend(
                ui,
                viewkit::plot(("mag_gap_wave", &xs_deg.shown, &ys_b.shown)).width(half_w).height(ph),
            )
            .show(ui, |pu| {
                let mut hv = Hover::begin(pu, None);
                hv.line(pu, "B_r(θ)", Color32::from_rgb(86, 156, 236), 1.8, LineStyle::Solid, &ys_b.shown, ys_b.xy(&xs_deg, br_pts.iter().map(|p| (p[0], p[1]))));
                hv.line(pu, "B_θ(θ)", Color32::from_rgb(236, 128, 72), 1.5, LineStyle::Solid, &ys_b.shown, ys_b.xy(&xs_deg, bt_pts.iter().map(|p| (p[0], p[1]))));
                hv
            });
            w_resp.inner.paint(ui, &w_resp.transform, "θ", &xs_deg.shown);
            viewkit::axis_chips(ui, &w_resp.response, &w_resp.transform, Some(("θ", "deg")), Some(("B", "T")));

            let f_resp = viewkit::with_legend(
                ui,
                viewkit::plot(("mag_gap_fft", &ys_b.shown)).width(half_w).height(ph),
            )
            .show(ui, |pu| {
                let hv = Hover::begin(pu, None);
                pu.bar_chart(BarChart::new("Spatial FFT |B_r|", bars).color(Color32::from_rgb(90, 195, 175)));
                hv
            });
            f_resp.inner.paint(ui, &f_resp.transform, "order n", "");
            viewkit::axis_chips(ui, &f_resp.response, &f_resp.transform, Some(("harmonic order n", "")), Some(("|B_r,n|", "T")));
        });
    }

    fn show_probes_forces(&self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, h: f32) {
        let groups = build_groups(mag);
        let half_w = (ui.available_width() * 0.5 - 8.0).max(180.0);
        egui::ScrollArea::vertical().id_salt("mag_pf_scroll").max_height(h).show(ui, |ui| {
            ui.horizontal_top(|ui| {
                ui.allocate_ui(Vec2::new(half_w, h), |ui| {
                    ui.label(RichText::new("Spatial Probes").strong());
                    let mut any_probe = false;
                    if let Some(g) = groups.get(self.domain) {
                        let frames: Vec<&MagFrame> = g.members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
                        if frames.len() == g.members.len() && let Some(d0) = g.members.first() && !d0.probes.is_empty() {
                            any_probe = true;
                            egui::Grid::new("mag_probe_grid").striped(true).num_columns(5).show(ui, |ui| {
                                ui.label(RichText::new("Probe").strong());
                                ui.label(RichText::new("Pos [m]").strong());
                                ui.label(RichText::new("|B| [T]").strong());
                                ui.label(RichText::new(if g.axisymmetric { "Br / Bz [T]" } else { "Bx / By [T]" }).strong());
                                ui.label(RichText::new("|H| [A/m]").strong());
                                ui.end_row();
                                for pr in &d0.probes {
                                    ui.label(&pr.name);
                                    ui.label(format!("({}, {})", fmt2(pr.pos[0]), fmt2(pr.pos[1])));
                                    if let Some(hit) = sample_at_point(&g.members, &frames, [pr.pos[0] as f32, pr.pos[1] as f32], None) {
                                        let bmag = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by));
                                        ui.label(fmt2(bmag as f64));
                                        ui.label(format!("{} / {}", fmt2(hit.bx as f64), fmt2(hit.by as f64)));
                                        ui.label(fmt2(hit.hx.hypot(hit.hy) as f64));
                                    } else {
                                        ui.label("–");
                                        ui.label("–");
                                        ui.label("–");
                                    }
                                    ui.end_row();
                                }
                            });
                        }
                    }
                    if !any_probe {
                        ui.label(RichText::new("No spatial field probes in this domain.").weak());
                    }
                });

                ui.allocate_ui(Vec2::new(half_w, h), |ui| {
                    ui.label(RichText::new("Forces, Torques & Summary Metrics").strong());
                    let comps = known_mag_comps(r);
                    let mag_metrics: Vec<_> = r
                        .metrics
                        .iter()
                        .filter(|(c, n, _, _)| comps.contains(c) || is_mag_channel(c, n))
                        .collect();
                    if mag_metrics.is_empty() {
                        ui.label(RichText::new("No magnetic summary metrics recorded.").weak());
                    } else {
                        egui::Grid::new("mag_metrics_grid").striped(true).num_columns(3).show(ui, |ui| {
                            ui.label(RichText::new("Component").strong());
                            ui.label(RichText::new("Metric").strong());
                            ui.label(RichText::new("Value").strong());
                            ui.end_row();
                            for (c, n, v, u) in mag_metrics {
                                ui.label(c);
                                ui.label(n);
                                ui.label(viewkit::fmt_unit(*v, u));
                                ui.end_row();
                            }
                        });
                    }
                });
            });
        });
    }
}
