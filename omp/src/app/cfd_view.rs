//! CFD view: what of a CFD domain has no place on the geometry. The flow field itself (colored planes, streamlines,
//! arrows, tracer particles, probes) is shown in the Results 3D scene (see `cfd3d`); this view keeps
//! the numbers of the run:
//!
//! * a strip of key figures of the frame at the shown time (largest velocity, pressure span, the main load, grid);
//! * the rotor tonal sound summary, when the domain has rotors;
//! * the field of the 2D slice along a straight line across the domain (line profile);
//! * the quantities checked in the component list (the domain, its bodies, rotors and probes) over time, one plot per
//!   unit or one per quantity, with a cursor at the shown frame.

use super::icons::ui as ui_icons;
use super::viewer_layout;
use super::theme;
use super::viewkit::{self, ChartSeries, Hover, KpiItem, QSel, Qty, Trace, UnitSel, fmt2};
use eframe::egui::{self, Align2, Color32, ColorImage, CornerRadius, FontId, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2};
use omp::cfd::viz::{DomainViz, FieldFrame};
use omp::colormap::{self, Colormap};
use omp::run::CaseResult;
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Overlay {
    None,
    Arrows,
    Streamlines,
}

/// Streamlines of one frame (or of the mean field) in pixel coordinates of the frame.
pub type Lines = Vec<Vec<[f32; 2]>>;

/// (case, domain, frames ptr, frames len, frame) the key figures were computed for.
type KpiKey = (usize, usize, usize, usize, usize);

/// Field selected in the embedded 2D CFD slice viewer.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum SliceField {
    Speed,
    Pressure,
    Temperature,
    Extra(usize),
}

/// Texture cache key for the embedded 2D CFD slice image.
type SliceTexKey = (usize, usize, usize, usize, usize, SliceField, bool);

/// Direction of the line the profile card samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CutDir {
    Horizontal,
    Vertical,
    Custom,
}

/// End points of the profile line in plane coordinates (from the lower-left corner) [m].
fn cut_ends(dir: CutDir, frac: f64, custom: [[f64; 2]; 2], extent: [f64; 2]) -> [[f64; 2]; 2] {
    let f = frac.clamp(0.0, 1.0);
    match dir {
        CutDir::Horizontal => [[0.0, f * extent[1]], [extent[0], f * extent[1]]],
        CutDir::Vertical => [[f * extent[0], 0.0], [f * extent[0], extent[1]]],
        CutDir::Custom => custom,
    }
}

/// Samples `value(cell)` at `n` points along the line `ends`, as runs of (position, value) that stop at solid
/// or outside points. The position is the plane coordinate along the line's axis, or the distance from the
/// first end for a slanted line (`along == None`).
fn sample_line(
    ends: [[f64; 2]; 2],
    along: Option<usize>,
    extent: [f64; 2],
    (w, h): (usize, usize),
    n: usize,
    value: impl Fn(usize) -> Option<f32>,
) -> Vec<Vec<(f64, f64)>> {
    let [a, b] = ends;
    let len = (b[0] - a[0]).hypot(b[1] - a[1]);
    let mut runs: Vec<Vec<(f64, f64)>> = vec![vec![]];
    if len <= 0.0 || extent[0] <= 0.0 || extent[1] <= 0.0 || w == 0 || h == 0 || n < 2 {
        return vec![];
    }
    for i in 0..n {
        let f = i as f64 / (n - 1) as f64;
        let p = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])];
        let (u, v) = (p[0] / extent[0], p[1] / extent[1]);
        let inside = (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v);
        let cell = ((v * h as f64) as usize).min(h - 1) * w + ((u * w as f64) as usize).min(w - 1);
        match inside.then(|| value(cell)).flatten().filter(|y| y.is_finite()) {
            Some(y) => {
                let x = along.map_or(f * len, |k| p[k]);
                if let Some(r) = runs.last_mut() {
                    r.push((x, y as f64));
                }
            }
            None if runs.last().is_some_and(|r| !r.is_empty()) => runs.push(vec![]),
            None => {}
        }
    }
    runs.retain(|r| !r.is_empty());
    runs
}

pub struct CfdView {
    pub domain: usize,
    qs: QSel,
    sel: Option<usize>,
    /// (case, domain, domains ptr, frames len) the defaults were chosen for
    init: Option<(usize, usize, usize, usize)>,
    /// cached per-frame `(u_max, p_min, p_max)` over fluid cells for the key figures
    kpi_cache: Option<(KpiKey, (f32, f32, f32))>,
    /// selected scalar field in the embedded 2D slice panel
    slice_field: SliceField,
    /// cached GPU texture + `(min, max)` scalar range for the embedded 2D slice
    slice_tex: Option<(SliceTexKey, TextureHandle, f32, f32)>,
    /// line of the profile card: direction, position across the domain and the ends of a custom line [m]
    cut_dir: CutDir,
    cut_frac: f64,
    cut_custom: [[f64; 2]; 2],
}

impl Default for CfdView {
    fn default() -> Self {
        CfdView {
            domain: 0,
            qs: QSel::default(),
            sel: None,
            init: None,
            kpi_cache: None,
            slice_field: SliceField::Speed,
            slice_tex: None,
            cut_dir: CutDir::Horizontal,
            cut_frac: 0.5,
            cut_custom: [[0.0; 2]; 2],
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
    r.time_cow().into_owned()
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
pub fn mean_frame(d: &DomainViz, cut: Option<(usize, f64)>) -> Option<FieldFrame> {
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
            let nz = {
                let d = r.channel_cow(idx);
                !d.is_empty() && viewkit::is_near_zero_slice(&d)
            };
            let q = Qty::new(c.name.clone(), c.name.clone(), c.unit.clone()).near_zero(nz);
            if PRIMARY.contains(&c.name.as_str()) || c.name.ends_with(" conversion") { q.primary() } else { q }
        })
        .collect();
    viewkit::link_channels(r, comp, &mut v, &[]);
    v.sort_by_key(|q| !q.primary);
    v
}

fn series(r: &CaseResult, comp: &str, key: &str) -> Vec<[f64; 2]> {
    r.channels
        .iter()
        .position(|c| c.comp == comp && c.name == key)
        .map(|i| {
            let time = r.time_cow();
            let vals = r.channel_cow(i);
            time.iter().zip(vals.iter()).map(|(t, v)| [*t, *v]).collect()
        })
        .unwrap_or_default()
}

impl CfdView {
    /// The fields are drawn in the shared 3D scene and the histories reset themselves, so there is no
    /// view of its own to refit; the checked quantities and the selection stay.
    pub fn reset_views(&mut self) {}

    /// Defaults for a domain shown for the first time: the main loads of its bodies and rotors plotted.
    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let Some(c) = &r.cfd else { return };
        let Some(d) = c.domains.get(self.domain.min(c.domains.len().saturating_sub(1))) else { return };
        let key = (case, self.domain, c.domains.as_ptr() as usize, d.frames.len());
        if self.init == Some(key) {
            return;
        }
        // another case of the same domain keeps the checked quantities; new results come through `reset`
        let same_domain = self.init.is_some_and(|k| k.1 == key.1);
        self.init = Some(key);
        if !same_domain {
            self.qs.reset();
            self.sel = None;
        }
        let mut any_default = false;
        for (i, o) in d.objects.iter().enumerate() {
            let q = qtys(r, o);
            // bodies and rotors: their main loads; probes only on request
            if q.iter().any(|x| x.key == "drag" || x.key == "thrust") {
                self.qs.ensure_defaults(i, &q);
                any_default = true;
            }
        }
        if !any_default {
            for (i, o) in d.objects.iter().enumerate() {
                let q = qtys(r, o);
                if q.iter().any(|x| {
                    let k = x.key.to_ascii_lowercase();
                    k.contains("max speed")
                        || k.contains("max_speed")
                        || k.contains("kinetic energy")
                        || k.contains("kinetic_energy")
                        || k.contains("mass flow")
                        || k.contains("mass_flow")
                }) {
                    self.qs.ensure_defaults(i, &q);
                    any_default = true;
                    break;
                }
            }
            if !any_default
                && let Some((i, q)) = d.objects.iter().enumerate().map(|(i, o)| (i, qtys(r, o))).find(|(_, q)| !q.is_empty())
            {
                self.qs.ensure_defaults(i, &q);
            }
        }
    }

    /// Component list: the domain, then its bodies, rotors and probes, each with its result quantities to check.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(c) = &r.cfd else { return };
        let u_len = UnitSel::get(ui.ctx(), "m");
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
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
                self.kpi_cache = None;
                self.slice_tex = None;
                self.qs.reset();
                self.sel = None;
            }
        }
        self.domain = self.domain.min(c.domains.len().saturating_sub(1));
        let Some(d) = c.domains.get(self.domain) else { return };
        ui.label(
            RichText::new(format!(
                "{}×{}×{} cells, Δx = {} {}",
                d.cells[0],
                d.cells[1],
                d.cells[2],
                fmt2(u_len.v(d.dx)),
                u_len.shown
            ))
            .small()
            .weak(),
        );
        ui.add_space(4.0);
        let dom_ci = d.objects.len();
        let has_dom = !qtys(r, &d.comp).is_empty();
        let n_comps = d.objects.len() + usize::from(has_dom);
        ui.scope(|ui| self.qs.header(ui, "Components", n_comps)).response.on_hover_text(
            "The domain, its bodies, rotors and probes. Click a component and tick its quantities to plot them over time. The flow field is in the 3D scene.",
        );
        if let Some(ci) = self.sel.filter(|i| *i <= dom_ci) {
            let comp = if ci == dom_ci { &d.comp } else { &d.objects[ci] };
            self.qs.ensure_defaults(ci, &qtys(r, comp));
        }
        self.qs.begin_tree(r.sample_count());
        self.qs.track(self.sel);
        if has_dom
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
        let t = times(r).get(k).copied().or_else(|| r.time_at(k)).unwrap_or(0.0);
        let Some(c) = &r.cfd else { return };
        let Some(d) = c.domains.get(self.domain.min(c.domains.len().saturating_sub(1))) else { return };
        if d.frames.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_CFD,
                "No CFD field frames",
                "This domain has no recorded flow-field frames to display.",
            );
            return;
        }
        let fptr = d.frames.as_ptr() as usize;
        let flen = d.frames.len();
        let fi = frame_at(d, t);
        let Some(fr) = d.frames.get(fi) else { return };
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
        let u_p = UnitSel::get(ui.ctx(), "Pa");

        // Cached per-frame fluid velocity and pressure figures (no grid scan on every repaint)
        let kpi_key: KpiKey = (case, self.domain, fptr, flen, fi);
        let (kpi_umax, kpi_pmin, kpi_pmax) = match self.kpi_cache {
            Some((k2, st)) if k2 == kpi_key => st,
            _ => {
                let mut umax = 0.0_f32;
                let (mut pmin, mut pmax) = (f32::INFINITY, f32::NEG_INFINITY);
                for n in 0..fr.w * fr.h {
                    if fr.solid.get(n).is_some_and(|&s| s > 127) {
                        continue;
                    }
                    if let (Some(&ua), Some(&ub)) = (fr.ua.get(n), fr.ub.get(n)) {
                        let un = fr.un.get(n).copied().unwrap_or(0.0);
                        let sp = (ua * ua + ub * ub + un * un).sqrt();
                        if sp.is_finite() {
                            umax = umax.max(sp);
                        }
                    }
                    if let Some(&pv) = fr.p.get(n)
                        && pv.is_finite()
                    {
                        pmin = pmin.min(pv);
                        pmax = pmax.max(pv);
                    }
                }
                let st = (umax, pmin, pmax);
                self.kpi_cache = Some((kpi_key, st));
                st
            }
        };

        // The first drag, lift, coefficient, Reynolds number or CFL channel of the domain at the shown time
        let kpi_force = {
            let time = r.time_cow();
            let tk = time.partition_point(|x| *x < fr.t);
            let comps: Vec<&str> = std::iter::once(d.comp.as_str()).chain(d.objects.iter().map(|s| s.as_str())).collect();
            let mut found: Option<(String, f64, String)> = None;
            for needle in ["drag", "lift", "C_D", "C_L", "Reynolds", "CFL"] {
                if let Some((idx, c)) = r.channels.iter().enumerate().find(|(_, c)| {
                    comps.contains(&c.comp.as_str()) && c.name.to_ascii_lowercase().contains(&needle.to_ascii_lowercase())
                }) {
                    let vals_c = r.channel_cow(idx);
                    if !vals_c.is_empty() {
                        let v = vals_c[tk.min(vals_c.len() - 1)];
                        if v.is_finite() {
                            let lbl = if c.comp == d.comp { c.name.clone() } else { format!("{} {}", c.comp, c.name) };
                            found = Some((lbl, v, c.unit.clone()));
                            break;
                        }
                    }
                }
            }
            found
        };
        let bpf_rows = collect_bpf_bars(r, d, t);

        // checked quantities: traces of the domain, its bodies, rotors and probes
        let dark = ui.visuals().dark_mode;
        let dom_ci = d.objects.len();
        let items: Vec<(usize, String)> =
            self.qs.plotted(self.sel).into_iter().filter(|(ci, _)| *ci <= dom_ci).collect();
        let traces: Vec<Trace> = items
            .iter()
            .map(|(ci, key)| {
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
                    color: self.qs.color(*ci, key, dark),
                }
            })
            .collect();
        let each = self.qs.each;
        let sel_name: Option<String> =
            self.sel.filter(|i| *i <= dom_ci).map(|i| if i == dom_ci { d.comp.clone() } else { d.objects[i].clone() });
        let salt = format!("cfd_trace_{case}_{}", self.domain);
        let ctx = ui.ctx().clone();
        let vis_slice = viewer_layout::is_visible(&ctx, "cfd", "slice", true);
        let vis_profile = viewer_layout::is_visible(&ctx, "cfd", "profile", true);
        let vis_bpf = viewer_layout::is_visible(&ctx, "cfd", "bpf", true);
        let vis_plots = viewer_layout::is_visible(&ctx, "cfd", "plots", true);
        let vp_h = ui.available_height();
        let base_slice_h = 300.0_f32;
        let slice_h = viewer_layout::scaled_height(&ctx, "cfd", "slice", base_slice_h, 140.0, 760.0);
        let prof_h = viewer_layout::scaled_height(&ctx, "cfd", "profile", 220.0, 120.0, 620.0);
        let base_chart_h = (vp_h * 0.5).clamp(200.0, 420.0);
        let chart_h = viewer_layout::scaled_height(&ctx, "cfd", "plots", base_chart_h, 140.0, 760.0);

        egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("cfd_dash_scroll").auto_shrink([false, false]).show(ui, |ui| {
                viewkit::in_3d_row(ui, &[("Flow field", "flow")]);
                ui.add_space(6.0);

                // ------------------------------------------------ key figures of the shown frame
                let (dp_val, dp_note) = if kpi_pmin.is_finite() && kpi_pmax.is_finite() {
                    (
                        fmt2(u_p.v((kpi_pmax - kpi_pmin).max(0.0) as f64)),
                        format!("{} … {} {}", fmt2(u_p.v(kpi_pmin as f64)), fmt2(u_p.v(kpi_pmax as f64)), u_p.shown),
                    )
                } else {
                    ("–".into(), String::new())
                };
                let tf_cfd = viewkit::TimeFormat::for_span(
                    d.frames.first().map_or(0.0, |x| x.t),
                    d.frames.last().map_or(0.0, |x| x.t),
                    d.frames.len(),
                );
                let when = format!("t = {}", tf_cfd.fmt_with_unit(fr.t));
                let u_force = kpi_force.as_ref().map(|(_, _, u)| UnitSel::get(ui.ctx(), if u == "-" { "" } else { u.as_str() }));
                let mut kpis = vec![KpiItem::new("Max velocity", viewkit::fmt_live(u_vel.v(kpi_umax as f64), 0.0), &u_vel.shown)];
                let mut k2 = KpiItem::new("Pressure span", dp_val, &u_p.shown);
                if !dp_note.is_empty() {
                    k2 = k2.with_note(&dp_note, None);
                }
                kpis.push(k2);
                if let Some((lbl, v, _)) = &kpi_force {
                    let u_sel = u_force.as_ref().unwrap();
                    kpis.push(KpiItem::new(lbl.as_str(), fmt2(u_sel.v(*v)), &u_sel.shown));
                }
                kpis.push(KpiItem::new("Grid", format!("{} × {}", fr.w, fr.h), "").with_note(&when, None));
                viewkit::kpi_strip(ui, &kpis);
                ui.add_space(4.0);

                // ------------------------------------------------ 2D flow-field slice (incl. void fraction / phase extras)
                if fr.w >= 2 && fr.h >= 2 && (vis_slice || vis_profile) {
                    let avail_w = ui.available_width().max(260.0);
                    let mut cut_dir_loc = self.cut_dir;
                    let mut cut_frac_loc = self.cut_frac;
                    let mut cut_custom_loc = self.cut_custom;
                    let slice_field_snap = self.slice_field;
                    viewer_layout::split_horizontal(
                        ui,
                        "cfd",
                        "slice_prof",
                        avail_w,
                        960.0,
                        0.55,
                        280.0,
                        260.0,
                        vis_slice,
                        vis_profile,
                        |ui, _w| {
                            self.draw_slice_card(ui, case, fptr, flen, fi, d, fr, dark, slice_h);
                            viewer_layout::resize_height_handle(ui, "cfd", "slice", slice_h, base_slice_h, 140.0, 760.0);
                        },
                        |ui, _w| {
                            draw_profile_card_impl(
                                ui,
                                d,
                                fr,
                                slice_field_snap,
                                &mut cut_dir_loc,
                                &mut cut_frac_loc,
                                &mut cut_custom_loc,
                                prof_h,
                            );
                            viewer_layout::resize_height_handle(ui, "cfd", "profile", prof_h, 220.0, 120.0, 620.0);
                        },
                    );
                    self.cut_dir = cut_dir_loc;
                    self.cut_frac = cut_frac_loc;
                    self.cut_custom = cut_custom_loc;
                }

                if vis_bpf && !bpf_rows.is_empty() {
                    ui.add_space(6.0);
                    draw_bpf_bars(ui, &bpf_rows, dark);
                }

                // ------------------------------------------------ checked quantities over time
                if vis_plots {
                    ui.add_space(10.0);
                    viewkit::chart_card(
                        ui,
                        "Checked quantities",
                        None,
                        |ui| self.qs.plot_controls(ui, sel_name.as_deref()),
                        |ui| {
                            viewkit::trace_plots_by(ui, &salt, &traces, ("time", "s"), Some(fr.t), chart_h, each);
                        },
                    );
                    viewer_layout::resize_height_handle(ui, "cfd", "plots", chart_h, base_chart_h, 140.0, 760.0);
                } else if !vis_slice && !vis_profile && (!vis_bpf || bpf_rows.is_empty()) {
                    ui.add_space(6.0);
                    ui.label(RichText::new("All CFD panels are hidden — use Layout ▾ to restore.").small().weak());
                }
            });
        });
    }
    /// Renders a cached 2D slice heatmap from `fr` (speed, pressure, temperature, and any extra
    /// scalar fields such as void fraction or phase fraction).
    #[allow(clippy::too_many_arguments)]
    fn draw_slice_card(
        &mut self,
        ui: &mut egui::Ui,
        case: usize,
        fptr: usize,
        flen: usize,
        fi: usize,
        d: &DomainViz,
        fr: &FieldFrame,
        dark: bool,
        max_h: f32,
    ) {
        let np = fr.w * fr.h;
        let has_speed = fr.ua.len() == np && fr.ub.len() == np;
        let has_p = fr.p.len() == np;
        let has_temp = fr.temp.len() == np;
        let avail_extras: Vec<usize> = (0..d.extras.len())
            .filter(|&i| fr.extra.get(i).is_some_and(|e| e.v.len() == np))
            .collect();
        // Ensure the active field exists on this frame
        let valid = match self.slice_field {
            SliceField::Speed => has_speed,
            SliceField::Pressure => has_p,
            SliceField::Temperature => has_temp,
            SliceField::Extra(ei) => avail_extras.contains(&ei),
        };
        if !valid {
            self.slice_field = if let Some(&ei) = avail_extras.iter().find(|&&i| {
                let n = d.extras[i].name.to_ascii_lowercase();
                n.contains("void") || n.contains("alpha") || n.contains("phase")
            }) {
                SliceField::Extra(ei)
            } else if has_speed {
                SliceField::Speed
            } else if has_p {
                SliceField::Pressure
            } else if has_temp {
                SliceField::Temperature
            } else if let Some(&ei) = avail_extras.first() {
                SliceField::Extra(ei)
            } else {
                return;
            };
        }
        let field = self.slice_field;
        let (f_name, f_unit, f_signed) = match field {
            SliceField::Speed => ("Speed |u|", "m/s", false),
            SliceField::Pressure => ("Pressure", "Pa", false),
            SliceField::Temperature => ("Temperature", "K", false),
            SliceField::Extra(ei) => {
                let em = &d.extras[ei];
                (em.name.as_str(), em.unit.as_str(), em.signed)
            }
        };
        let u_sel = UnitSel::get(ui.ctx(), if f_unit == "-" { "" } else { f_unit });
        let tex_key: SliceTexKey = (case, self.domain, fptr, flen, fi, field, dark);
        let sample_val = |n: usize| -> f32 {
            match field {
                SliceField::Speed => {
                    let ua = fr.ua.get(n).copied().unwrap_or(0.0);
                    let ub = fr.ub.get(n).copied().unwrap_or(0.0);
                    let un = fr.un.get(n).copied().unwrap_or(0.0);
                    (ua * ua + ub * ub + un * un).sqrt()
                }
                SliceField::Pressure => fr.p.get(n).copied().unwrap_or(f32::NAN),
                SliceField::Temperature => fr.temp.get(n).copied().unwrap_or(f32::NAN),
                SliceField::Extra(ei) => fr.extra.get(ei).and_then(|e| e.v.get(n)).copied().unwrap_or(f32::NAN),
            }
        };
        let cmap = if f_signed { Colormap::Coolwarm } else { Colormap::Viridis };
        if self.slice_tex.as_ref().is_none_or(|(k0, _, _, _)| *k0 != tex_key) {
            let (mut vmin, mut vmax) = (f32::INFINITY, f32::NEG_INFINITY);
            for n in 0..np {
                if fr.solid.get(n).is_some_and(|&s| s > 127) {
                    continue;
                }
                let v = sample_val(n);
                if v.is_finite() {
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                }
            }
            if !vmin.is_finite() {
                vmin = 0.0;
                vmax = 1.0;
            } else if f_signed {
                let m = vmin.abs().max(vmax.abs()).max(1e-12);
                vmin = -m;
                vmax = m;
            }
            let span = (vmax - vmin).max(1e-12);
            let solid_col = if dark { Color32::from_rgb(56, 62, 72) } else { Color32::from_rgb(132, 138, 148) };
            let mut pixels = vec![Color32::TRANSPARENT; np];
            // Flip vertically so y increases upward in screen coordinates
            for j in 0..fr.h {
                let src_row = (fr.h - 1 - j) * fr.w;
                let dst_row = j * fr.w;
                for i in 0..fr.w {
                    let sidx = src_row + i;
                    let col = if fr.solid.get(sidx).is_some_and(|&s| s > 127) {
                        solid_col
                    } else {
                        let v = sample_val(sidx);
                        if v.is_finite() {
                            let t = ((v - vmin) / span).clamp(0.0, 1.0) as f64;
                            let rgb = colormap::eval_rgb(cmap, t);
                            Color32::from_rgb(rgb[0], rgb[1], rgb[2])
                        } else {
                            Color32::from_gray(if dark { 32 } else { 220 })
                        }
                    };
                    pixels[dst_row + i] = col;
                }
            }
            let img = ColorImage { size: [fr.w, fr.h], source_size: Vec2::new(fr.w as f32, fr.h as f32), pixels };
            let tex = ui.ctx().load_texture(format!("cfd_slice_{case}_{}", self.domain), img, TextureOptions::LINEAR);
            self.slice_tex = Some((tex_key, tex, vmin, vmax));
        }

        let Some((_, tex, vmin, vmax)) = self.slice_tex.as_ref() else { return };
        let tex_id = tex.id();
        let (vmin, vmax) = (*vmin, *vmax);
        let subtitle = if !d.plane.is_empty() { d.plane.as_str() } else { "2D domain slice" };
        let mut next_field = field;
        let cut = cut_ends(self.cut_dir, self.cut_frac, self.cut_custom, d.extent);
        viewkit::viz_card(
            ui,
            &format!("2D field slice: {f_name}"),
            Some(subtitle),
            |ui| {
                if has_speed {
                    ui.selectable_value(&mut next_field, SliceField::Speed, "Speed");
                }
                if has_p {
                    ui.selectable_value(&mut next_field, SliceField::Pressure, "Pressure");
                }
                if has_temp {
                    ui.selectable_value(&mut next_field, SliceField::Temperature, "Temperature");
                }
                for &ei in &avail_extras {
                    ui.selectable_value(&mut next_field, SliceField::Extra(ei), &d.extras[ei].name);
                }
            },
            |ui| {
                let avail_w = ui.available_width().max(240.0);
                let aspect = if d.extent[0] > 0.0 && d.extent[1] > 0.0 {
                    (d.extent[0] / d.extent[1]) as f32
                } else {
                    fr.w as f32 / fr.h.max(1) as f32
                };
                let w = avail_w.min(max_h * aspect.clamp(0.4, 4.0)).max(180.0);
                let h = (w / aspect.clamp(0.4, 4.0)).clamp(120.0, max_h);
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
                let p = ui.painter_at(rect);
                p.image(tex_id, rect, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                p.rect_stroke(
                    rect,
                    CornerRadius::same(theme::r_sm()),
                    Stroke::new(1.0, theme::border_subtle(dark)),
                    StrokeKind::Inside,
                );
                if d.extent[0] > 0.0 && d.extent[1] > 0.0 {
                    let at = |q: [f64; 2]| {
                        egui::pos2(
                            rect.left() + (q[0] / d.extent[0]) as f32 * rect.width(),
                            rect.bottom() - (q[1] / d.extent[1]) as f32 * rect.height(),
                        )
                    };
                    let [a, b] = cut.map(at);
                    p.line_segment([a, b], Stroke::new(3.0, Color32::from_black_alpha(150)));
                    p.line_segment([a, b], Stroke::new(1.2, Color32::WHITE));
                }
                if let Some(mp) = resp.hover_pos()
                    && rect.contains(mp)
                {
                    let u = ((mp.x - rect.left()) / rect.width()).clamp(0.0, 0.9999);
                    let v = (1.0 - (mp.y - rect.top()) / rect.height()).clamp(0.0, 0.9999);
                    let ci = (u * fr.w as f32) as usize;
                    let cj = (v * fr.h as f32) as usize;
                    let idx = cj.min(fr.h - 1) * fr.w + ci.min(fr.w - 1);
                    let val_txt = if fr.solid.get(idx).is_some_and(|&s| s > 127) {
                        "solid".to_string()
                    } else {
                        let raw = sample_val(idx);
                        if raw.is_finite() {
                            if u_sel.shown.is_empty() {
                                fmt2(u_sel.v(raw as f64))
                            } else {
                                format!("{} {}", fmt2(u_sel.v(raw as f64)), u_sel.shown)
                            }
                        } else {
                            "–".to_string()
                        }
                    };
                    resp.on_hover_text(format!("Cell ({ci}, {cj})\n{f_name}: {val_txt}"));
                }
                ui.add_space(4.0);
                // Compact horizontal colorbar legend
                ui.horizontal(|ui| {
                    let lo_txt = if u_sel.shown.is_empty() {
                        fmt2(u_sel.v(vmin as f64))
                    } else {
                        format!("{} {}", fmt2(u_sel.v(vmin as f64)), u_sel.shown)
                    };
                    let hi_txt = if u_sel.shown.is_empty() {
                        fmt2(u_sel.v(vmax as f64))
                    } else {
                        format!("{} {}", fmt2(u_sel.v(vmax as f64)), u_sel.shown)
                    };
                    ui.label(RichText::new(lo_txt).monospace().small().color(theme::ink_muted(dark)));
                    let (bar, _) = ui.allocate_exact_size(Vec2::new(140.0, 10.0), Sense::hover());
                    let bp = ui.painter_at(bar);
                    let steps = 28usize;
                    let sw = bar.width() / steps as f32;
                    for s in 0..steps {
                        let rgb = colormap::eval_rgb(cmap, s as f64 / (steps - 1) as f64);
                        let sr = Rect::from_min_size(egui::pos2(bar.left() + s as f32 * sw, bar.top()), Vec2::new(sw + 0.5, bar.height()));
                        bp.rect_filled(sr, CornerRadius::ZERO, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                    }
                    bp.rect_stroke(bar, CornerRadius::ZERO, Stroke::new(0.8, theme::border_subtle(dark)), StrokeKind::Inside);
                    ui.label(RichText::new(hi_txt).monospace().small().color(theme::ink_muted(dark)));
                });
            },
        );
        self.slice_field = next_field;
    }

    /// The field of the slice along a straight line across the domain.
    #[allow(dead_code)]
    fn draw_profile_card(&mut self, ui: &mut egui::Ui, d: &DomainViz, fr: &FieldFrame) {
        draw_profile_card_impl(
            ui,
            d,
            fr,
            self.slice_field,
            &mut self.cut_dir,
            &mut self.cut_frac,
            &mut self.cut_custom,
            220.0,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_profile_card_impl(
    ui: &mut egui::Ui,
    d: &DomainViz,
    fr: &FieldFrame,
    field: SliceField,
    cut_dir: &mut CutDir,
    cut_frac: &mut f64,
    cut_custom: &mut [[f64; 2]; 2],
    plot_h: f32,
) {
        if d.extent[0] <= 0.0 || d.extent[1] <= 0.0 {
            return;
        }
        let np = fr.w * fr.h;
        let (f_name, f_unit) = match field {
            SliceField::Speed => ("Speed |u|", "m/s"),
            SliceField::Pressure => ("Pressure", "Pa"),
            SliceField::Temperature => ("Temperature", "K"),
            SliceField::Extra(ei) => match d.extras.get(ei) {
                Some(em) => (em.name.as_str(), em.unit.as_str()),
                None => return,
            },
        };
        let axis_name = ["x", "y", "z"];
        let (hn, vn) = (axis_name[d.axes[0].min(2)], axis_name[d.axes[1].min(2)]);
        let ends = cut_ends(*cut_dir, *cut_frac, *cut_custom, d.extent);
        let (along, x_name) = match *cut_dir {
            CutDir::Horizontal => (Some(0), hn),
            CutDir::Vertical => (Some(1), vn),
            CutDir::Custom => (None, "distance"),
        };
        let value = |i: usize| -> Option<f32> {
            if i >= np || fr.solid.get(i).is_some_and(|&s| s > 127) {
                return None;
            }
            match field {
                SliceField::Speed => {
                    let (ua, ub) = (*fr.ua.get(i)?, *fr.ub.get(i)?);
                    let un = fr.un.get(i).copied().unwrap_or(0.0);
                    Some((ua * ua + ub * ub + un * un).sqrt())
                }
                SliceField::Pressure => fr.p.get(i).copied(),
                SliceField::Temperature => fr.temp.get(i).copied(),
                SliceField::Extra(ei) => fr.extra.get(ei).and_then(|e| e.v.get(i)).copied(),
            }
        };
        let runs = sample_line(ends, along, d.extent, (fr.w, fr.h), fr.w.max(fr.h).clamp(16, 400), value);

        let xs = UnitSel::get(ui.ctx(), "m");
        let ys = UnitSel::get(ui.ctx(), if f_unit == "-" { "" } else { f_unit });
        let shown: Vec<Vec<[f64; 2]>> = runs.iter().map(|r| ys.xy(&xs, r.iter().copied())).collect();
        let title = format!("Line profile: {f_name}");
        let dark = ui.visuals().dark_mode;
        let series = || {
            vec![ChartSeries {
                name: f_name.to_string(),
                unit: ys.shown.clone(),
                pts: std::sync::Arc::new(shown.concat()),
            }]
        };
        let shown_ref = &shown;
        viewkit::chart_card(
            ui,
            &title,
            None,
            |ui| viewkit::chart_menu(ui, &title, (x_name, &xs.shown), series),
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    let was = *cut_dir;
                    viewkit::segmented(
                        ui,
                        cut_dir,
                        &[(CutDir::Horizontal, "Horizontal"), (CutDir::Vertical, "Vertical"), (CutDir::Custom, "Custom")],
                    );
                    if *cut_dir == CutDir::Custom {
                        // a new custom line starts where the last straight one was
                        if was != CutDir::Custom {
                            *cut_custom = cut_ends(was, *cut_frac, *cut_custom, d.extent);
                        }
                        let speed = xs.v(d.extent[0].max(d.extent[1])).abs().max(1e-9) * 0.005;
                        for (name, end) in ["A", "B"].into_iter().zip(cut_custom.iter_mut()) {
                            ui.label(format!("{name} [{}]", xs.shown));
                            for (k, c) in end.iter_mut().enumerate() {
                                let mut v = xs.v(*c);
                                if ui.add(egui::DragValue::new(&mut v).speed(speed)).changed() && xs.v(1.0) != 0.0 {
                                    *c = (v / xs.v(1.0)).clamp(0.0, d.extent[k]);
                                }
                            }
                        }
                    } else {
                        ui.label("Position");
                        ui.add(egui::Slider::new(cut_frac, 0.0..=1.0).show_value(false))
                            .on_hover_text("Position of the line across the domain");
                    }
                });
                if shown_ref.is_empty() {
                    ui.label(RichText::new("The line crosses no fluid cells.").weak());
                    return;
                }
                let resp = viewkit::plot(("cfd_profile", &xs.shown, &ys.shown)).height(plot_h).show(ui, |pu| {
                    let mut hv = Hover::begin(pu, None);
                    for run in shown_ref {
                        let color = viewkit::pal_for(0, dark);
                        hv.line(pu, f_name, color, 2.0, egui_plot::LineStyle::Solid, &ys.shown, run.clone());
                    }
                    hv
                });
                resp.inner.paint(ui, &resp.transform, x_name, &xs.shown);
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((x_name, "m")), Some(("", f_unit)));
            },
        );
        ui.add_space(6.0);
}

/// Collects latest/time-t rotor BPF harmonic SPL and OASPL values for the summary bar strip.
fn collect_bpf_bars(r: &CaseResult, d: &DomainViz, t: f64) -> Vec<(String, f64)> {
    let time = r.time_cow();
    let k = time.partition_point(|x| *x < t);
    let mut rows = Vec::new();
    let comps: Vec<&str> = std::iter::once(d.comp.as_str()).chain(d.objects.iter().map(|s| s.as_str())).collect();
    for (idx, c) in r.channels.iter().enumerate() {
        if !comps.contains(&c.comp.as_str()) {
            continue;
        }
        if !(c.name.starts_with("SPL BPF") || c.name.starts_with("tonal OASPL")) {
            continue;
        }
        let vals = r.channel_cow(idx);
        if vals.is_empty() {
            continue;
        }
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
    viewkit::card(ui, "Rotor tonal SPL summary", Some("dB"), |ui| {
        let vmin = rows.iter().map(|r| r.1).fold(f64::INFINITY, f64::min).min(0.0);
        let vmax = rows.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max).max(vmin + 10.0);
        ui.horizontal_wrapped(|ui| {
            let r_sm = CornerRadius::same(theme::r_sm());
            for (i, (label, v)) in rows.iter().enumerate() {
                let frac = ((*v - vmin) / (vmax - vmin).max(1e-6)).clamp(0.05, 1.0) as f32;
                let col = if label.contains("OASPL") { viewkit::pal_for(1, dark) } else { viewkit::pal_for(i, dark) };
                ui.vertical(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(84.0, 26.0), Sense::hover());
                    let p = ui.painter_at(rect);
                    let bg = theme::well_fill(dark);
                    p.rect_filled(rect, r_sm, bg);
                    let bar_col = col.gamma_multiply(0.85);
                    let bar = Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
                    p.rect_filled(bar, r_sm, bar_col);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_samples_split_at_solid_cells() {
        let ends = cut_ends(CutDir::Horizontal, 0.5, [[0.0; 2]; 2], [3.0, 1.0]);
        assert_eq!(ends, [[0.0, 0.5], [3.0, 0.5]]);
        let runs = sample_line(ends, Some(0), [3.0, 1.0], (3, 1), 3, |i| (i != 1).then_some(i as f32));
        assert_eq!(runs, vec![vec![(0.0, 0.0)], vec![(3.0, 2.0)]]);
    }
}
