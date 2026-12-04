//! Nozzle view: the fields of the 2D axisymmetric and 3D finite-volume rocket nozzles (`CaseResult::nozzle_fields`,
//! `omp::gas::nozzle_fv::FieldViz`). Two displays share one selection (nozzle, field, colors):
//!
//! * the Nozzle tab: the meridional plane colored by the chosen field (pressure, temperature, Mach number, ...) with
//!   the wall contour, the throat, the engine base and the external region, a color bar and a read-out under the pointer;
//! * the 3D Animation: the nozzle as a surface of revolution of its wall (colored by the wall pressure) with the
//!   meridional plane inside, placed on the mount body of the nozzle.
//!
//! Cells are indexed as in `FieldViz`: slab `i`, ring `j`, azimuth cell `k`; slabs beyond the exit (external region)
//! have `nj + nj_ext` rings. The upper half of the meridional plane shows the cells at azimuth 0 (cell 0), the lower half
//! those at azimuth π (the same cell of an axisymmetric result).

use super::viewkit::{self, fmt2};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use omp::gas::nozzle_fv::FieldViz;
use omp::run::{CaseResult, Snapshot};
use wbm::render::Colormap;

type V3 = [f64; 3];
/// Triangle surface for the 3D view: vertices, triangles, per-vertex colors, shaded.
pub type Surf3 = (Vec<V3>, Vec<[u32; 3]>, Vec<Color32>, bool);

/// Domains of a result that have frames to show.
pub fn has_data(r: &CaseResult) -> bool {
    r.nozzle_fields.iter().any(usable)
}

fn usable(f: &FieldViz) -> bool {
    !f.frames.is_empty() && !f.fields.is_empty() && f.x.len() >= 2 && f.r_wall.len() == f.x.len() && f.eta.len() == f.nj + f.nj_ext + 1 && f.ni + f.ni_ext + 1 == f.x.len() && f.nth.len() >= f.nj && f.nj > 0 && f.ni > 0
}

/// Times of the shared slider: the result frames (the nozzle frames are every `field_every`-th of them and the view
/// shows the nearest one), else the nozzle frames themselves.
pub fn times(r: &CaseResult) -> Vec<f64> {
    if !r.frames.is_empty() {
        return r.frames.iter().map(|s| s.t).collect();
    }
    r.nozzle_fields.iter().find(|f| usable(f)).map(|f| f.frames.iter().map(|x| x.t).collect()).unwrap_or_default()
}

/// Robust range of a field: the 0.5 … 99.5 % quantiles of the cell values over all frames (`frame` None) or of one
/// frame (a few floor-limited or near-vacuum cells would otherwise set the scale); symmetric for signed fields.
fn quantile_range(f: &FieldViz, fi: usize, frame: Option<usize>) -> Option<(f32, f32)> {
    let qs: Vec<&omp::cfd::viz::QField> = match frame {
        Some(k) => f.frames.get(k).and_then(|x| x.v.get(fi)).into_iter().collect(),
        None => f.frames.iter().filter_map(|x| x.v.get(fi)).collect(),
    };
    let total: usize = qs.iter().map(|q| q.len()).sum();
    let stride = (total / 200_000).max(1);
    let mut v: Vec<f32> = vec![];
    for q in qs {
        for i in (0..q.len()).step_by(stride) {
            let x = q.get(i);
            if x.is_finite() {
                v.push(x);
            }
        }
    }
    if v.len() < 8 {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let at = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    let (lo, hi) = (at(0.005), at(0.995));
    if hi - lo < 1e-12 * lo.abs().max(hi.abs()).max(1e-30) {
        return None;
    }
    Some(if f.fields[fi].signed {
        let m = lo.abs().max(hi.abs());
        (-m, m)
    } else {
        (lo, hi)
    })
}

/// Cell numbering of a grid.
struct Layout {
    /// cells before the ring `j` of a slab (length rings + 1)
    off: Vec<usize>,
    /// first cell of every slab
    base: Vec<usize>,
    /// all cells
    nc: usize,
}

impl Layout {
    fn new(f: &FieldViz) -> Layout {
        let rings = f.nj + f.nj_ext;
        let nth = |j: usize| f.nth.get(j).or(f.nth.last()).copied().unwrap_or(1).max(1);
        let mut off = vec![0usize];
        for j in 0..rings {
            off.push(off[j] + nth(j));
        }
        let mut base = vec![];
        let mut s = 0;
        for i in 0..f.ni + f.ni_ext {
            base.push(s);
            s += off[Self::rings(f, i)];
        }
        Layout { off, base, nc: s }
    }
    fn rings(f: &FieldViz, i: usize) -> usize {
        if i < f.ni { f.nj } else { f.nj + f.nj_ext }
    }
    fn nth(&self, j: usize) -> usize {
        self.off[j + 1] - self.off[j]
    }
    /// Cell of the upper (azimuth 0) or lower (azimuth π) half of the meridional plane.
    fn cell(&self, f: &FieldViz, i: usize, j: usize, upper: bool) -> usize {
        let k = if upper || !f.dim3 { 0 } else { self.nth(j) / 2 };
        self.base[i] + self.off[j] + k
    }
}

/// Run-wide range of field `fi` (the frames store their exact extremes); symmetric for signed fields.
fn range(f: &FieldViz, fi: usize) -> (f32, f32) {
    let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
    for fr in &f.frames {
        if let Some(q) = fr.v.get(fi) {
            if q.lo.is_finite() && q.hi.is_finite() {
                a = a.min(q.lo);
                b = b.max(q.hi);
            }
        }
    }
    if !a.is_finite() {
        return (0.0, 1.0);
    }
    if f.fields[fi].signed {
        let m = a.abs().max(b.abs()).max(1e-12);
        (-m, m)
    } else if b - a < 1e-12 {
        (a, a + 1.0)
    } else {
        (a, b)
    }
}

fn frame_at(f: &FieldViz, t: f64) -> usize {
    let i = f.frames.partition_point(|x| x.t < t);
    if i == 0 {
        0
    } else if i >= f.frames.len() {
        f.frames.len() - 1
    } else if (f.frames[i].t - t).abs() < (t - f.frames[i - 1].t).abs() {
        i
    } else {
        i - 1
    }
}

fn field_named(f: &FieldViz, key: &str) -> Option<usize> {
    f.fields.iter().position(|m| m.name.to_lowercase().contains(key))
}

/// Largest relative radius of the grid times the radius scale: half height of the meridional plane.
fn half_height(f: &FieldViz) -> f64 {
    let top = f.eta.last().copied().unwrap_or(1.0).max(1.0) as f64;
    let ext = f.ni_ext > 0 && f.nj_ext > 0;
    let rmax = f.r_wall.iter().copied().fold(0.0f32, f32::max) as f64;
    if ext { top * f.r_wall[f.ni.min(f.r_wall.len() - 1)] as f64 } else { rmax }
}

/// Body whose frame the nozzle frame refers to; None: the model frame.
fn mount_body(f: &FieldViz) -> Option<usize> {
    f.body.and_then(|b| usize::try_from(b).ok())
}

pub struct NozzleView {
    pub domain: usize,
    pub field: usize,
    /// color scale over the whole run (else per frame)
    pub fixed: bool,
    /// equal scale of both axes (else the plane fills the area)
    pub equal: bool,
    pub cmap: Option<Colormap>,
    /// 3D animation: show the nozzle, color its wall by the pressure, show the meridional plane
    pub show3: bool,
    pub wall_p: bool,
    pub plane3: bool,
    /// the plane also in the external region (plume), translucent
    pub plane_ext: bool,
    /// full minimum-maximum range instead of the 0.5 … 99.5 % quantiles
    pub full: bool,
    ranges: std::collections::HashMap<(usize, usize, usize, Option<usize>, bool), (f32, f32)>,
    init: Option<(usize, usize)>,
    cache3: Option<(Key3, Vec<Surf3>)>,
}

type Key3 = (usize, usize, usize, usize, usize, bool, bool, bool, bool, bool);

impl Default for NozzleView {
    fn default() -> Self {
        NozzleView { domain: 0, field: 0, fixed: true, equal: true, cmap: None, show3: true, wall_p: true, plane3: true, plane_ext: false, full: false, ranges: Default::default(), init: None, cache3: None }
    }
}

impl NozzleView {
    fn dom<'a>(&mut self, r: &'a CaseResult) -> Option<&'a FieldViz> {
        let ok: Vec<usize> = (0..r.nozzle_fields.len()).filter(|i| usable(&r.nozzle_fields[*i])).collect();
        let d = if ok.contains(&self.domain) { self.domain } else { *ok.first()? };
        self.domain = d;
        let f = &r.nozzle_fields[d];
        if self.field >= f.fields.len() {
            self.field = 0;
        }
        Some(f)
    }

    /// Defaults for a result shown for the first time: Mach number.
    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let key = (case, r.nozzle_fields.len());
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.cache3 = None;
        self.ranges.clear();
        if let Some(f) = self.dom(r) {
            if let Some(m) = field_named(f, "mach").or_else(|| field_named(f, "pressure")) {
                self.field = m;
            }
        }
    }

    /// Color range of field `fi`: over the whole run (`frame` None) or of one frame; robust unless `full`.
    fn rng(&mut self, case: usize, f: &FieldViz, fi: usize, frame: Option<usize>) -> (f32, f32) {
        let key = (case, self.domain, fi, frame, self.full);
        if let Some(r) = self.ranges.get(&key) {
            return *r;
        }
        let full = || match frame {
            None => range(f, fi),
            Some(k) => match f.frames.get(k).and_then(|x| x.v.get(fi)) {
                Some(q) if f.fields[fi].signed => {
                    let m = q.lo.abs().max(q.hi.abs()).max(1e-12);
                    (-m, m)
                }
                Some(q) => (q.lo, if q.hi - q.lo < 1e-12 { q.lo + 1.0 } else { q.hi }),
                None => (0.0, 1.0),
            },
        };
        let r = if self.full { full() } else { quantile_range(f, fi, frame).unwrap_or_else(full) };
        self.ranges.insert(key, r);
        r
    }

    fn field_list(&mut self, ui: &mut egui::Ui, f: &FieldViz) {
        let mut group = String::new();
        for (i, m) in f.fields.iter().enumerate() {
            if m.group != group {
                group = m.group.clone();
                if !group.is_empty() {
                    ui.label(RichText::new(&group).small().weak());
                }
            }
            let label = if m.unit.is_empty() { m.name.clone() } else { format!("{} [{}]", m.name, m.unit) };
            if ui.radio(self.field == i, label).clicked() {
                self.field = i;
            }
        }
    }

    fn domain_list(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let ids: Vec<usize> = (0..r.nozzle_fields.len()).filter(|i| usable(&r.nozzle_fields[*i])).collect();
        if ids.len() > 1 {
            ui.label(RichText::new("Nozzle").strong());
            for i in ids {
                let f = &r.nozzle_fields[i];
                if ui.radio(self.domain == i, &f.comp).on_hover_text(format!("{} grid {} × {} cells{}, {} frames", if f.dim3 { "3D" } else { "axisymmetric" }, f.ni, f.nj, if f.ni_ext > 0 { " + external region" } else { "" }, f.frames.len())).clicked() {
                    self.domain = i;
                }
            }
            ui.separator();
        }
    }

    /// Selector of the Nozzle tab.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.domain_list(ui, r);
        let Some(f) = self.dom(r) else { return };
        ui.label(RichText::new("Field").strong());
        self.field_list(ui, f);
        ui.separator();
        ui.checkbox(&mut self.fixed, "one color scale for the whole run");
        ui.checkbox(&mut self.full, "full min–max color range").on_hover_text("Off: 0.5 … 99.5 % of the cell values (a few floor-limited cells do not set the scale; values beyond are clamped)");
        ui.checkbox(&mut self.equal, "equal scale of x and y").on_hover_text("Off: the plane fills the area (a long nozzle is stretched across)");
        ui.separator();
        ui.label(RichText::new("The upper half shows the cells at azimuth 0, the lower half those at azimuth 180° (3D). Hover the plane for the cell values.").small().weak());
    }

    /// Controls of the nozzle in the 3D Animation tree.
    pub fn anim_tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        if !has_data(r) {
            return;
        }
        ui.separator();
        ui.label(RichText::new("Rocket nozzle").strong());
        ui.checkbox(&mut self.show3, "nozzle wall and field plane");
        if !self.show3 {
            return;
        }
        self.domain_list(ui, r);
        ui.checkbox(&mut self.wall_p, "color the wall by the pressure");
        ui.checkbox(&mut self.plane3, "meridional plane inside");
        if self.plane3 {
            ui.checkbox(&mut self.plane_ext, "also in the external region (translucent)");
            ui.checkbox(&mut self.full, "full min–max color range");
            if let Some(f) = self.dom(r) {
                let m = &f.fields[self.field];
                egui::ComboBox::from_id_salt("noz3_field").selected_text(m.name.clone()).show_ui(ui, |ui| {
                    for (i, m) in f.fields.iter().enumerate() {
                        ui.selectable_value(&mut self.field, i, &m.name);
                    }
                });
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, t: f64) {
        self.ensure_init(case, r);
        let (field, fixed, equal) = (self.field, self.fixed, self.equal);
        let cmap_sel = self.cmap;
        let Some(f) = self.dom(r) else { return };
        let (field, fixed, equal) = if field < f.fields.len() { (field, fixed, equal) } else { (0, fixed, equal) };
        let lay = Layout::new(f);
        let fi = frame_at(f, t);
        let fr = &f.frames[fi];
        let Some(q) = fr.v.get(field).filter(|q| q.len() == lay.nc) else {
            ui.label(RichText::new("The frames of this nozzle do not match its grid.").weak());
            return;
        };
        let meta = &f.fields[field];
        let (lo, hi) = self.rng(case, f, field, if fixed { None } else { Some(fi) });
        let cmap = cmap_sel.unwrap_or(if meta.signed { Colormap::Diverging } else { Colormap::Turbo });
        let dark = ui.visuals().dark_mode;
        let tc = if dark { Color32::from_gray(215) } else { Color32::from_gray(40) };
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::hover());
        let area = Rect::from_min_max(resp.rect.min + Vec2::new(56.0, 26.0), resp.rect.max - Vec2::new(96.0, 30.0));
        let (x0, x1) = (f.x[0] as f64, *f.x.last().unwrap() as f64);
        let hh = half_height(f);
        let (wx, wy) = ((x1 - x0).max(1e-9), (2.0 * hh).max(1e-9));
        let scale = if equal { (area.width() as f64 / wx).min(area.height() as f64 / wy) } else { f64::NAN };
        let (sx, sy) = if equal { (scale, scale) } else { (area.width() as f64 / wx, area.height() as f64 / wy) };
        let (pw, ph) = ((wx * sx) as f32, (wy * sy) as f32);
        let plane = Rect::from_center_size(area.center(), Vec2::new(pw, ph));
        let to_screen = |x: f64, y: f64| Pos2::new(plane.left() + ((x - x0) * sx) as f32, plane.center().y - (y * sy) as f32);
        // the cells, colored
        let ground = if dark { Color32::from_rgb(28, 30, 36) } else { Color32::from_rgb(238, 239, 242) };
        painter.rect_filled(plane, 0.0, ground);
        let mut mesh = egui::Mesh::default();
        let col = |v: f32| {
            let c = cmap.eval(((v - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0) as f64);
            Color32::from_rgb(c[0], c[1], c[2])
        };
        for i in 0..f.ni + f.ni_ext {
            let (xa, xb, ra, rb) = (f.x[i] as f64, f.x[i + 1] as f64, f.r_wall[i] as f64, f.r_wall[i + 1] as f64);
            for j in 0..Layout::rings(f, i) {
                let (ea, eb) = (f.eta[j] as f64, f.eta[j + 1] as f64);
                for upper in [true, false] {
                    let c = col(q.get(lay.cell(f, i, j, upper)));
                    let sgn = if upper { 1.0 } else { -1.0 };
                    let n = mesh.vertices.len() as u32;
                    for (x, y) in [(xa, ea * ra), (xb, ea * rb), (xb, eb * rb), (xa, eb * ra)] {
                        mesh.colored_vertex(to_screen(x, sgn * y), c);
                    }
                    mesh.add_triangle(n, n + 1, n + 2);
                    mesh.add_triangle(n, n + 2, n + 3);
                }
            }
        }
        painter.add(egui::Shape::mesh(mesh));
        painter.rect_stroke(plane, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.4)), StrokeKind::Outside);
        // wall contour, axis, throat, engine base
        let wall_c = if dark { Color32::from_gray(235) } else { Color32::from_gray(25) };
        for sgn in [1.0, -1.0] {
            let pts: Vec<Pos2> = (0..=f.ni).map(|i| to_screen(f.x[i] as f64, sgn * f.r_wall[i] as f64)).collect();
            painter.add(egui::Shape::line(pts, Stroke::new(2.2, wall_c)));
        }
        painter.line_segment([to_screen(x0, 0.0), to_screen(x1, 0.0)], Stroke::new(1.0, tc.gamma_multiply(0.35)));
        let tp = to_screen(f.x_throat as f64, f.r_throat as f64);
        painter.circle_filled(tp, 3.0, wall_c);
        if f.ni_ext > 0 && f.nj_ext > 0 {
            let xe = f.x[f.ni] as f64;
            let re = f.r_wall[f.ni] as f64;
            let top = f.eta[f.nj + f.nj_ext] as f64 * re;
            let base_c = Color32::from_rgb(190, 120, 60);
            for sgn in [1.0, -1.0] {
                painter.line_segment([to_screen(xe, sgn * re), to_screen(xe, sgn * top)], Stroke::new(2.5, base_c));
            }
            painter.text(to_screen(xe, top) + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, "engine base", FontId::proportional(11.0), base_c);
        }
        painter.text(resp.rect.min + Vec2::new(56.0, 4.0), Align2::LEFT_TOP, format!("{} — {} [{}], t = {}, throat r = {} m{}", f.comp, meta.name, meta.unit, viewkit::fmt_time(fr.t), fmt2(f.r_throat as f64), if f.dim3 { "  (3D: azimuth 0 above, 180° below the axis)" } else { "  (axisymmetric)" }), FontId::proportional(12.5), tc);
        painter.text(plane.left_bottom() + Vec2::new(0.0, 4.0), Align2::LEFT_TOP, format!("x = {} m", fmt2(x0)), FontId::proportional(11.0), tc);
        painter.text(plane.right_bottom() + Vec2::new(0.0, 4.0), Align2::RIGHT_TOP, format!("{} m", fmt2(x1)), FontId::proportional(11.0), tc);
        painter.text(plane.left_top() + Vec2::new(-4.0, 0.0), Align2::RIGHT_TOP, format!("r = {} m", fmt2(hh)), FontId::proportional(11.0), tc);
        // color bar
        let bar = Rect::from_min_max(Pos2::new(resp.rect.right() - 80.0, plane.top()), Pos2::new(resp.rect.right() - 66.0, plane.bottom().max(plane.top() + 60.0)));
        let nseg = 64;
        for s in 0..nseg {
            let t0 = s as f32 / nseg as f32;
            let c = cmap.eval(t0 as f64 + 0.5 / nseg as f64);
            let y1 = bar.bottom() - t0 * bar.height();
            let y0 = bar.bottom() - (t0 + 1.0 / nseg as f32) * bar.height();
            painter.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1 + 0.5)), 0.0, Color32::from_rgb(c[0], c[1], c[2]));
        }
        painter.rect_stroke(bar, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.5)), StrokeKind::Outside);
        for (y, v) in [(bar.top(), hi), (bar.center().y, 0.5 * (lo + hi)), (bar.bottom(), lo)] {
            painter.text(Pos2::new(bar.right() + 4.0, y), Align2::LEFT_CENTER, fmt2(v as f64), FontId::proportional(10.5), tc);
        }
        painter.text(Pos2::new(bar.center().x, bar.bottom() + 4.0), Align2::CENTER_TOP, &meta.unit, FontId::proportional(10.5), tc);
        // read-out
        if let Some(p) = resp.hover_pos().filter(|p| plane.contains(*p)) {
            let xw = x0 + ((p.x - plane.left()) as f64) / sx;
            let yw = ((plane.center().y - p.y) as f64) / sy;
            let i = (f.x.partition_point(|x| (*x as f64) <= xw)).saturating_sub(1).min(f.ni + f.ni_ext - 1);
            let t = ((xw - f.x[i] as f64) / (f.x[i + 1] - f.x[i]).max(1e-12) as f64).clamp(0.0, 1.0);
            let rw = f.r_wall[i] as f64 + t * (f.r_wall[i + 1] - f.r_wall[i]) as f64;
            let eta = yw.abs() / rw.max(1e-12);
            let j = f.eta.partition_point(|e| (*e as f64) <= eta).saturating_sub(1);
            if j < Layout::rings(f, i) && eta <= *f.eta.last().unwrap() as f64 {
                let c = lay.cell(f, i, j, yw >= 0.0);
                let mut text = format!("x = {} m, r = {} m (cell {i}, {j})", fmt2(xw), fmt2(yw.abs()));
                for (m, q) in f.fields.iter().zip(&fr.v) {
                    if q.len() == lay.nc {
                        text += &format!("\n{} = {} {}", m.name, fmt2(q.get(c) as f64), m.unit);
                    }
                }
                viewkit::tip(&painter, resp.rect, p, &text, dark);
            } else if eta < 1.0 + 1e-9 || j >= Layout::rings(f, i) {
                viewkit::tip(&painter, resp.rect, p, "outside the grid (wall or engine base)", dark);
            }
        }
    }

    /// The nozzle for the 3D Animation at the time of `snap`: translucent wall (colored by the wall pressure), the
    /// meridional plane inside, the contour lines and the bounds. `cm` is the colormap of the view.
    pub fn frame3(&mut self, case: usize, r: &CaseResult, snap: &Snapshot, cm: &dyn Fn(f32) -> Color32) -> Nozzle3 {
        let mut out = Nozzle3::default();
        if !self.show3 || !has_data(r) {
            return out;
        }
        self.ensure_init(case, r);
        let (domain, field, wall_p, plane3) = (self.domain, self.field, self.wall_p, self.plane3);
        let Some(f) = self.dom(r) else { return out };
        let lay = Layout::new(f);
        let fi = frame_at(f, snap.t);
        let fr = &f.frames[fi];
        let field = field.min(f.fields.len() - 1);
        let (plane_ext, full) = (self.plane_ext, self.full);
        let key: Key3 = (case, domain, fi, field, f.frames.len(), wall_p, plane3, self.fixed, plane_ext, full);
        if self.cache3.as_ref().is_none_or(|(k, _)| *k != key) {
            let mut surfs: Vec<Surf3> = vec![];
            if plane3 {
                if let Some(q) = fr.v.get(field).filter(|q| q.len() == lay.nc) {
                    let (lo, hi) = self.rng(case, f, field, if self.fixed { None } else { Some(fi) });
                    let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
                    for i in 0..(if plane_ext { f.ni + f.ni_ext } else { f.ni }) {
                        let (xa, xb, ra, rb) = (f.x[i] as f64, f.x[i + 1] as f64, f.r_wall[i] as f64, f.r_wall[i + 1] as f64);
                        for j in 0..Layout::rings(f, i) {
                            let (ea, eb) = (f.eta[j] as f64, f.eta[j + 1] as f64);
                            for upper in [true, false] {
                                let col = cm(((q.get(lay.cell(f, i, j, upper)) - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0));
                                // the external region (plume) is translucent
                                let col = if i >= f.ni { Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 80) } else { col };
                                let sgn = if upper { 1.0 } else { -1.0 };
                                let n = v.len() as u32;
                                for (x, y) in [(xa, ea * ra), (xb, ea * rb), (xb, eb * rb), (xa, eb * ra)] {
                                    v.push([x, sgn * y, 0.0]);
                                    c.push(col);
                                }
                                t.push([n, n + 1, n + 2]);
                                t.push([n, n + 2, n + 3]);
                            }
                        }
                    }
                    surfs.push((v, t, c, false));
                }
            }
            // wall: surface of revolution about the nozzle axis
            let naz = 48usize;
            let pf = field_named(f, "pressure").filter(|_| wall_p);
            let prange = pf.map(|p| self.rng(case, f, p, None));
            let (mut v, mut t, mut c) = (vec![], vec![], vec![]);
            let alpha = if plane3 { 70 } else { 255 };
            let grey = if wall_p && pf.is_some() { None } else { Some(Color32::from_rgba_unmultiplied(170, 175, 185, alpha)) };
            let jw = f.nj - 1;
            for i in 0..=f.ni {
                for a in 0..naz {
                    let th = std::f64::consts::TAU * a as f64 / naz as f64;
                    let rw = f.r_wall[i] as f64;
                    v.push([f.x[i] as f64, rw * th.cos(), rw * th.sin()]);
                    let col = match (grey, pf) {
                        (Some(g), _) => g,
                        (None, Some(p)) => {
                            let ic = i.min(f.ni - 1);
                            let k = if f.dim3 { ((a * lay.nth(jw)) / naz).min(lay.nth(jw) - 1) } else { 0 };
                            let cell = lay.base[ic] + lay.off[jw] + k;
                            let (lo, hi) = prange.unwrap_or((0.0, 1.0));
                            match fr.v.get(p).filter(|q| q.len() == lay.nc) {
                                Some(q) => {
                                    let cc = cm(((q.get(cell) - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0));
                                    Color32::from_rgba_unmultiplied(cc.r(), cc.g(), cc.b(), alpha)
                                }
                                None => Color32::from_gray(150),
                            }
                        }
                        _ => Color32::from_gray(150),
                    };
                    c.push(col);
                }
            }
            for i in 0..f.ni {
                for a in 0..naz {
                    let (a0, a1) = (a as u32, ((a + 1) % naz) as u32);
                    let (r0, r1) = ((i * naz) as u32, ((i + 1) * naz) as u32);
                    t.push([r0 + a0, r1 + a0, r1 + a1]);
                    t.push([r0 + a0, r1 + a1, r0 + a1]);
                }
            }
            surfs.push((v, t, c, true));
            self.cache3 = Some((key, surfs));
        }
        // place the nozzle: nozzle frame → body frame → world
        let ax = f.axis.map(|x| x as f64);
        let ry = f.ref_dir.map(|x| x as f64);
        let nz = [ax[1] * ry[2] - ax[2] * ry[1], ax[2] * ry[0] - ax[0] * ry[2], ax[0] * ry[1] - ax[1] * ry[0]];
        let tp = f.throat_pos.map(|x| x as f64);
        let xt = f.x_throat as f64;
        let (bp, bq) = match mount_body(f).and_then(|b| snap.bodies.get(b)) {
            Some(p) => ([p[0], p[1], p[2]], [p[3], p[4], p[5], p[6]]),
            None => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
        };
        let place = |p: V3| -> V3 {
            let b = [0, 1, 2].map(|k| tp[k] + ax[k] * (p[0] - xt) + ry[k] * p[1] + nz[k] * p[2]);
            let w = omp::assemble::qrot(bq, b);
            [bp[0] + w[0], bp[1] + w[1], bp[2] + w[2]]
        };
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        if let Some((_, surfs)) = &self.cache3 {
            for (v, t, c, sh) in surfs {
                let pv: Vec<V3> = v.iter().map(|p| place(*p)).collect();
                for p in &pv {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                out.surfaces.push((pv, t.clone(), c.clone(), *sh));
            }
        }
        // wall contour in the meridional plane
        let line_c = Color32::from_gray(200);
        for sgn in [1.0, -1.0] {
            for i in 0..f.ni {
                out.lines.push((place([f.x[i] as f64, sgn * f.r_wall[i] as f64, 0.0]), place([f.x[i + 1] as f64, sgn * f.r_wall[i + 1] as f64, 0.0]), line_c));
            }
        }
        if lo[0].is_finite() {
            out.bounds = Some((lo, hi));
        }
        if let Some(p) = field_named(f, "pressure").filter(|_| wall_p) {
            let (a, b) = self.rng(case, f, p, None);
            out.legend = Some((format!("{} [{}]", f.fields[p].name, f.fields[p].unit), a, b));
        }
        if plane3 && !(wall_p && field_named(f, "pressure") == Some(field)) {
            let (a, b) = self.rng(case, f, field, if self.fixed { None } else { Some(fi) });
            out.legend_plane = Some((format!("{} [{}]", f.fields[field].name, f.fields[field].unit), a, b));
        }
        out
    }
}

/// What the nozzle adds to the 3D Animation.
#[derive(Default)]
pub struct Nozzle3 {
    pub surfaces: Vec<Surf3>,
    pub lines: Vec<(V3, V3, Color32)>,
    pub bounds: Option<(V3, V3)>,
    /// wall pressure and the plane's field (when it is another one): label, lo, hi
    pub legend: Option<(String, f32, f32)>,
    pub legend_plane: Option<(String, f32, f32)>,
}
