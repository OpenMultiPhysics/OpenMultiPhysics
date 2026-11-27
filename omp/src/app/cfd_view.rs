//! CFD view: the flow field of a CFD domain (the 2D lattice or the output plane of a 3D one) at the
//! shown frame, or averaged over the second half of the run, as a colored map (speed, velocity
//! components, pressure, vorticity, temperature) with the solids in grey, velocity arrows or
//! streamlines, the probes with their values, a color bar and a read-out under the pointer. Below: the
//! quantities checked in the tree (bodies, rotors, probes of the domain) over time, one plot per unit,
//! with a cursor at the shown frame. The tree picks the domain, the field, the display and the plotted
//! quantities.

use super::viewkit::{self, QSel, Qty, Trace};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use omp::cfd::viz::{DomainViz, FieldFrame};
use omp::model::fmt_num;
use omp::run::CaseResult;
use wbm::render::Colormap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CField {
    Speed,
    Ua,
    Ub,
    Un,
    Pressure,
    Vorticity,
    Temperature,
}

impl CField {
    pub const ALL: [CField; 7] = [CField::Speed, CField::Ua, CField::Ub, CField::Un, CField::Pressure, CField::Vorticity, CField::Temperature];
    pub fn name(self, d: &DomainViz) -> String {
        let ax = ["x", "y", "z"];
        match self {
            CField::Speed => "speed |u|".into(),
            CField::Ua => format!("velocity u_{}", ax[d.axes[0]]),
            CField::Ub => format!("velocity u_{}", ax[d.axes[1]]),
            CField::Un => format!("velocity u_{} (normal)", ax[d.axes[2]]),
            CField::Pressure => "gauge pressure".into(),
            CField::Vorticity => format!("vorticity ω_{}", ax[d.axes[2]]),
            CField::Temperature => "temperature".into(),
        }
    }
    pub fn unit(self) -> &'static str {
        match self {
            CField::Speed | CField::Ua | CField::Ub | CField::Un => "m/s",
            CField::Pressure => "Pa",
            CField::Vorticity => "1/s",
            CField::Temperature => "K",
        }
    }
    pub fn signed(self) -> bool {
        !matches!(self, CField::Speed | CField::Temperature)
    }
    pub fn available(self, d: &DomainViz) -> bool {
        match self {
            CField::Un => d.dim3,
            CField::Temperature => d.thermal,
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

/// Streamlines of one frame (or of the mean field) in pixel coordinates of the frame.
pub type Lines = Vec<Vec<[f32; 2]>>;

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
    qs: QSel,
    sel: Option<usize>,
    /// (case, domain) the defaults were chosen for
    init: Option<(usize, usize)>,
    tex: Option<((usize, usize, usize, CField, u8, bool, bool), egui::TextureHandle)>,
    /// (case, domain, field, mean) → run-wide range
    range: Option<((usize, usize, CField, bool), (f32, f32))>,
    /// (case, domain) → mean frame over the second half of the run
    avg: Option<((usize, usize), FieldFrame)>,
    /// (case, domain, frame or usize::MAX for the mean) → streamlines
    lines: Option<((usize, usize, usize), Lines)>,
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
            qs: QSel::default(),
            sel: None,
            init: None,
            tex: None,
            range: None,
            avg: None,
            lines: None,
        }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    omp::cfd::viz::has_frames(&r.cfd)
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time.clone()
}

pub fn values(f: CField, fr: &FieldFrame, d: &DomainViz) -> Vec<f32> {
    match f {
        CField::Speed => fr.speed(),
        CField::Ua => fr.ua.clone(),
        CField::Ub => fr.ub.clone(),
        CField::Un => fr.normal(),
        CField::Pressure => fr.p.clone(),
        CField::Vorticity => fr.vorticity(d.extent),
        CField::Temperature => if fr.temp.is_empty() { vec![0.0; fr.w * fr.h] } else { fr.temp.clone() },
    }
}

/// Range of the fluid values (solid pixels left out); symmetric for signed fields.
pub fn range_of(v: &[f32], solid: &[u8], signed: bool) -> (f32, f32) {
    let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
    for (x, s) in v.iter().zip(solid) {
        if *s < 128 && x.is_finite() {
            a = a.min(*x);
            b = b.max(*x);
        }
    }
    if !a.is_finite() {
        return (0.0, 1.0);
    }
    if signed {
        let m = a.abs().max(b.abs()).max(1e-12);
        (-m, m)
    } else if b - a < 1e-12 {
        (a, a + 1.0)
    } else {
        (a, b)
    }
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

/// Mean of the frames of the second half of the run (frames of one size only; a followed box keeps the
/// origin of the last frame).
fn mean_frame(d: &DomainViz) -> Option<FieldFrame> {
    let last = d.frames.last()?;
    let t_half = 0.5 * (d.frames[0].t + last.t);
    let fs: Vec<&FieldFrame> = d.frames.iter().filter(|f| f.t >= t_half && f.w == last.w && f.h == last.h).collect();
    let n = fs.len().max(1) as f32;
    let np = last.w * last.h;
    let avg = |get: &dyn Fn(&FieldFrame) -> &Vec<f32>| -> Vec<f32> {
        if get(last).len() != np {
            return vec![];
        }
        let mut s = vec![0.0f32; np];
        for f in &fs {
            for (a, b) in s.iter_mut().zip(get(f)) {
                *a += *b;
            }
        }
        s.iter().map(|x| x / n).collect()
    };
    let mut solid = vec![0.0f32; np];
    for f in &fs {
        for (a, b) in solid.iter_mut().zip(&f.solid) {
            *a += *b as f32;
        }
    }
    Some(FieldFrame {
        t: last.t,
        w: last.w,
        h: last.h,
        origin: last.origin,
        ua: avg(&|f| &f.ua),
        ub: avg(&|f| &f.ub),
        un: avg(&|f| &f.un),
        p: avg(&|f| &f.p),
        temp: avg(&|f| &f.temp),
        solid: solid.iter().map(|x| (x / n).round().clamp(0.0, 255.0) as u8).collect(),
        lo_n: last.lo_n,
        poses: last.poses.clone(),
        surf_p: last.surf_p.clone(),
        vol: None,
    })
}

/// Evenly spread streamlines of the in-plane velocity (pixel coordinates, RK2 both ways from seeds on a
/// grid; a line stops in solids, at stagnation, at the border or when it runs into a cell another line
/// already passed).
pub fn streamlines(fr: &FieldFrame) -> Lines {
    let (w, h) = (fr.w, fr.h);
    if w < 4 || h < 4 || fr.ua.len() != w * h {
        return vec![];
    }
    let umax = fr.ua.iter().zip(&fr.ub).map(|(a, b)| a.hypot(*b)).fold(0.0f32, f32::max);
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
        let bil = |v: &[f32]| v[n] * (1.0 - fx) * (1.0 - fy) + v[n + 1] * fx * (1.0 - fy) + v[n + w] * (1.0 - fx) * fy + v[n + w + 1] * fx * fy;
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

/// Quantities of a component of the domain: its result channels, the main loads first.
fn qtys(r: &CaseResult, comp: &str) -> Vec<Qty> {
    const PRIMARY: &[&str] = &["drag", "lift", "thrust", "torque", "heat flow", "wall temperature", "speed", "temperature"];
    let mut v: Vec<Qty> = r
        .channels
        .iter()
        .filter(|c| c.comp == comp)
        .map(|c| {
            let q = Qty::new(c.name.clone(), c.name.clone(), c.unit.clone());
            if PRIMARY.contains(&c.name.as_str()) { q.primary() } else { q }
        })
        .collect();
    v.sort_by_key(|q| !q.primary);
    v
}

fn series(r: &CaseResult, comp: &str, key: &str) -> Vec<[f64; 2]> {
    r.channels.iter().position(|c| c.comp == comp && c.name == key).map(|i| r.time.iter().zip(&r.data[i]).map(|(t, v)| [*t, *v]).collect()).unwrap_or_default()
}

impl CfdView {
    /// Defaults for a domain shown for the first time: temperature for heat transfer, the main loads plotted.
    fn ensure_init(&mut self, case: usize, r: &CaseResult) {
        let Some(c) = &r.cfd else { return };
        let Some(d) = c.domains.get(self.domain.min(c.domains.len().saturating_sub(1))) else { return };
        let key = (case, self.domain);
        if self.init == Some(key) {
            return;
        }
        self.init = Some(key);
        self.qs.reset();
        self.sel = None;
        if d.thermal {
            self.field = CField::Temperature;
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
        ui.label(RichText::new("CFD domain").strong());
        for (i, d) in c.domains.iter().enumerate() {
            if ui.radio(self.domain == i, &d.comp).on_hover_text(format!("{}×{}×{} cells, Δx = {} m, LBM Δt = {} s, reference speed {} m/s, {} frames", d.cells[0], d.cells[1], d.cells[2], fmt_num(d.dx), fmt_num(d.dt), fmt_num(d.u_ref), d.frames.len())).clicked() {
                self.domain = i;
                self.tex = None;
            }
        }
        self.domain = self.domain.min(c.domains.len().saturating_sub(1));
        let Some(d) = c.domains.get(self.domain) else { return };
        ui.label(RichText::new(format!("{} · {}×{}×{} cells, Δx = {} m", d.plane, d.cells[0], d.cells[1], d.cells[2], fmt_num(d.dx))).small().weak());
        ui.separator();
        ui.label(RichText::new("Field").strong());
        for f in CField::ALL {
            if f.available(d) && ui.radio(self.field == f, format!("{} [{}]", f.name(d), f.unit())).clicked() {
                self.field = f;
            }
        }
        if !self.field.available(d) {
            self.field = CField::Speed;
        }
        ui.checkbox(&mut self.mean, "Mean over the second half of the run").on_hover_text("Time average of the stored frames (the developed flow: mean wake, mean temperature field)");
        ui.separator();
        ui.label(RichText::new("Display").strong());
        egui::ComboBox::from_label("Colormap").selected_text(self.cmap.map(|c| c.name()).unwrap_or("Automatic")).show_ui(ui, |ui| {
            ui.selectable_value(&mut self.cmap, None, "Automatic");
            for c in Colormap::ALL {
                ui.selectable_value(&mut self.cmap, Some(c), c.name());
            }
        });
        ui.checkbox(&mut self.fixed, "One color scale for the whole run");
        ui.horizontal(|ui| {
            ui.label("Flow lines");
            ui.selectable_value(&mut self.overlay, Overlay::None, "none");
            ui.selectable_value(&mut self.overlay, Overlay::Arrows, "arrows");
            ui.selectable_value(&mut self.overlay, Overlay::Streamlines, "streamlines");
        });
        ui.checkbox(&mut self.probes, "Probes (with their values)");
        ui.checkbox(&mut self.plot, "Graphs of the checked quantities");
        ui.separator();
        ui.label(RichText::new("Objects").strong());
        if let Some(ci) = self.sel.filter(|i| *i < d.objects.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, &d.objects[ci]));
        }
        self.qs.track(self.sel);
        for (i, o) in d.objects.iter().enumerate() {
            if self.qs.node(ui, i, o, self.sel == Some(i), &|| qtys(r, o)) {
                self.sel = if self.sel == Some(i) { None } else { Some(i) };
            }
        }
        ui.separator();
        ui.label(
            RichText::new("Solids are grey. Hover the field for values; tick quantities of the bodies, rotors and probes to plot them. Streamlines show the direction of the in-plane flow; with a moving box (domain following a body) the velocities are absolute.")
                .small()
                .weak(),
        );
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        self.ensure_init(case, r);
        let Some(c) = &r.cfd else { return };
        let Some(d) = c.domains.get(self.domain.min(c.domains.len().saturating_sub(1))) else { return };
        if d.frames.is_empty() {
            ui.label(RichText::new("This domain has no field frames.").weak());
            return;
        }
        let t = r.time.get(k).copied().unwrap_or(0.0);
        if self.mean && self.avg.as_ref().is_none_or(|(k2, _)| *k2 != (case, self.domain)) {
            self.avg = mean_frame(d).map(|f| ((case, self.domain), f));
        }
        let mean = self.mean && self.avg.is_some();
        let fi = if mean { usize::MAX } else { frame_at(d, t) };
        let avg_frame = self.avg.as_ref().map(|(_, f)| f);
        let fr: &FieldFrame = if mean { avg_frame.unwrap() } else { &d.frames[fi] };
        let field = if self.field.available(d) { self.field } else { CField::Speed };
        let cmap = self.cmap.unwrap_or(if field.signed() { Colormap::Diverging } else { Colormap::Turbo });
        let vals = values(field, fr, d);
        let (lo, hi) = if mean {
            range_of(&vals, &fr.solid, field.signed())
        } else if self.fixed {
            let key = (case, self.domain, field, false);
            match &self.range {
                Some((k2, rg)) if *k2 == key => *rg,
                _ => {
                    let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
                    // skip the start-up frame (impulsive start) when there are enough frames
                    let skip = if d.frames.len() > 4 { 1 } else { 0 };
                    for f in d.frames.iter().skip(skip) {
                        let (x, y) = range_of(&values(field, f, d), &f.solid, field.signed());
                        a = a.min(x);
                        b = b.max(y);
                    }
                    let rg = if a.is_finite() { (a, b) } else { (0.0, 1.0) };
                    self.range = Some((key, rg));
                    rg
                }
            }
        } else {
            range_of(&vals, &fr.solid, field.signed())
        };
        let dark = ui.visuals().dark_mode;
        // texture
        let key = (case, self.domain, fi, field, cmap as u8, self.fixed, mean);
        if self.tex.as_ref().is_none_or(|(k2, _)| *k2 != key) {
            let solid_c = if dark { [70u8, 72, 78] } else { [150, 152, 158] };
            let mut img = egui::ColorImage { size: [fr.w, fr.h], pixels: vec![Color32::BLACK; fr.w * fr.h], source_size: Vec2::new(fr.w as f32, fr.h as f32) };
            for j in 0..fr.h {
                for i in 0..fr.w {
                    let n = j * fr.w + i;
                    let tv = ((vals[n] - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0);
                    let c = cmap.eval(tv as f64);
                    let s = fr.solid[n] as f32 / 255.0;
                    let mixc = |a: u8, b: u8| (a as f32 * (1.0 - s) + b as f32 * s).round() as u8;
                    // image rows run top-down, the plane's vertical axis bottom-up
                    img.pixels[(fr.h - 1 - j) * fr.w + i] = Color32::from_rgb(mixc(c[0], solid_c[0]), mixc(c[1], solid_c[1]), mixc(c[2], solid_c[2]));
                }
            }
            let tex = ui.ctx().load_texture("cfd_field", img, egui::TextureOptions::LINEAR);
            self.tex = Some((key, tex));
        }
        let plot_h = if self.plot { (ui.available_height() * 0.32).clamp(140.0, 280.0) } else { 0.0 };
        let avail = Vec2::new(ui.available_width(), (ui.available_height() - plot_h - 8.0).max(120.0));
        let (resp, painter) = ui.allocate_painter(avail, Sense::hover());
        let tc = if dark { Color32::from_gray(215) } else { Color32::from_gray(40) };
        let area = Rect::from_min_max(resp.rect.min + Vec2::new(56.0, 22.0), resp.rect.max - Vec2::new(90.0, 30.0));
        let aspect = (d.extent[0] / d.extent[1].max(1e-12)) as f32;
        let (w, h) = if area.width() / area.height().max(1.0) > aspect { (area.height() * aspect, area.height()) } else { (area.width(), area.width() / aspect) };
        let img_r = Rect::from_center_size(area.center(), Vec2::new(w, h));
        if let Some((_, tex)) = &self.tex {
            painter.image(tex.id(), img_r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        painter.rect_stroke(img_r, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.5)), StrokeKind::Outside);
        let ax = ["x", "y", "z"];
        let to_screen = |p: [f64; 2]| Pos2::new(img_r.left() + (p[0] / d.extent[0]) as f32 * img_r.width(), img_r.bottom() - (p[1] / d.extent[1]) as f32 * img_r.height());
        let px = |p: [f32; 2]| Pos2::new(img_r.left() + (p[0] + 0.5) / fr.w as f32 * img_r.width(), img_r.bottom() - (p[1] + 0.5) / fr.h as f32 * img_r.height());
        let when = if mean { format!("mean over t = {} … {} s", fmt_num(0.5 * (d.frames[0].t + fr.t)), fmt_num(fr.t)) } else { format!("t = {} s", fmt_num(fr.t)) };
        painter.text(resp.rect.min + Vec2::new(56.0, 2.0), Align2::LEFT_TOP, format!("{} — {} [{}], {} ({})", d.comp, field.name(d), field.unit(), when, d.plane), FontId::proportional(12.5), tc);
        painter.text(img_r.left_bottom() + Vec2::new(0.0, 4.0), Align2::LEFT_TOP, format!("{} = {} m", ax[d.axes[0]], fmt_num(fr.origin[0])), FontId::proportional(11.0), tc);
        painter.text(img_r.right_bottom() + Vec2::new(0.0, 4.0), Align2::RIGHT_TOP, format!("{} m", fmt_num(fr.origin[0] + d.extent[0])), FontId::proportional(11.0), tc);
        painter.text(img_r.left_bottom() + Vec2::new(-4.0, 0.0), Align2::RIGHT_BOTTOM, format!("{} = {} m", ax[d.axes[1]], fmt_num(fr.origin[1])), FontId::proportional(11.0), tc);
        painter.text(img_r.left_top() + Vec2::new(-4.0, 0.0), Align2::RIGHT_TOP, format!("{} m", fmt_num(fr.origin[1] + d.extent[1])), FontId::proportional(11.0), tc);
        let line_c = if dark { Color32::from_white_alpha(170) } else { Color32::from_black_alpha(150) };
        match self.overlay {
            Overlay::Arrows if fr.w > 4 && fr.h > 4 => {
                let step = ((fr.w.max(fr.h)) / 28).max(2);
                let umax = fr.ua.iter().zip(&fr.ub).map(|(a, b)| a.hypot(*b)).fold(1e-12f32, f32::max);
                let cell = img_r.width() / fr.w as f32;
                let len = cell * step as f32 * 0.9;
                let stroke = Stroke::new(1.0, line_c);
                for j in (step / 2..fr.h).step_by(step) {
                    for i in (step / 2..fr.w).step_by(step) {
                        let n = j * fr.w + i;
                        if fr.solid[n] > 100 {
                            continue;
                        }
                        let (a, b) = (fr.ua[n] / umax, fr.ub[n] / umax);
                        let p0 = px([i as f32, j as f32]);
                        let v = Vec2::new(a, -b) * len;
                        if v.length() < 1.0 {
                            continue;
                        }
                        painter.arrow(p0 - v * 0.5, v, stroke);
                    }
                }
            }
            Overlay::Streamlines => {
                let lk = (case, self.domain, fi);
                if self.lines.as_ref().is_none_or(|(k2, _)| *k2 != lk) {
                    self.lines = Some((lk, streamlines(fr)));
                }
                if let Some((_, ls)) = &self.lines {
                    let stroke = Stroke::new(1.1, line_c);
                    for l in ls {
                        let pts: Vec<Pos2> = l.iter().map(|p| px(*p)).collect();
                        painter.add(egui::Shape::line(pts.clone(), stroke));
                        // direction mark in the middle of the line
                        if pts.len() > 12 {
                            let m = pts.len() / 2;
                            let dv = pts[m + 2] - pts[m - 2];
                            if dv.length() > 0.5 {
                                let u = dv.normalized() * 5.0;
                                painter.arrow(pts[m] - u * 0.5, u, stroke);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        if self.probes {
            for (name, p) in &d.probes {
                let s = to_screen(*p);
                if img_r.expand(2.0).contains(s) {
                    painter.circle(s, 4.0, Color32::WHITE, Stroke::new(1.5, Color32::BLACK));
                    let mut label = name.clone();
                    // probe value of the shown field at its pixel
                    let i = ((p[0] / d.extent[0]) * fr.w as f64).floor().clamp(0.0, fr.w as f64 - 1.0) as usize;
                    let j = ((p[1] / d.extent[1]) * fr.h as f64).floor().clamp(0.0, fr.h as f64 - 1.0) as usize;
                    if let Some(v) = vals.get(j * fr.w + i) {
                        label += &format!(": {} {}", fmt_num(*v as f64), field.unit());
                    }
                    painter.text(s + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, label, FontId::proportional(11.0), tc);
                }
            }
        }
        // color bar
        let bar = Rect::from_min_max(Pos2::new(img_r.right() + 14.0, img_r.top()), Pos2::new(img_r.right() + 28.0, img_r.bottom()));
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
            painter.text(Pos2::new(bar.right() + 4.0, y), Align2::LEFT_CENTER, fmt_num(v as f64), FontId::proportional(10.5), tc);
        }
        painter.text(Pos2::new(bar.center().x, bar.bottom() + 4.0), Align2::CENTER_TOP, field.unit(), FontId::proportional(10.5), tc);
        // read-out
        if let Some(p) = resp.hover_pos().filter(|p| img_r.contains(*p)) {
            let i = (((p.x - img_r.left()) / img_r.width()) * fr.w as f32).floor().clamp(0.0, fr.w as f32 - 1.0) as usize;
            let j = (((img_r.bottom() - p.y) / img_r.height()) * fr.h as f32).floor().clamp(0.0, fr.h as f32 - 1.0) as usize;
            let n = j * fr.w + i;
            let xa = fr.origin[0] + (i as f64 + 0.5) / fr.w as f64 * d.extent[0];
            let xb = fr.origin[1] + (j as f64 + 0.5) / fr.h as f64 * d.extent[1];
            let mut text = format!("{} = {} m, {} = {} m\n{} = {} {}\nu = ({}, {}) m/s, p = {} Pa", ax[d.axes[0]], fmt_num(xa), ax[d.axes[1]], fmt_num(xb), field.name(d), fmt_num(vals[n] as f64), field.unit(), fmt_num(fr.ua[n] as f64), fmt_num(fr.ub[n] as f64), fmt_num(fr.p[n] as f64));
            if !fr.temp.is_empty() {
                text += &format!(", T = {} K", fmt_num(fr.temp[n] as f64));
            }
            if fr.solid[n] > 127 {
                text += "\n(solid)";
            }
            viewkit::tip(&painter, resp.rect, p, &text, dark);
        }
        // graphs of the checked quantities
        if self.plot {
            let items: Vec<(usize, String)> = self.qs.items().iter().filter(|(ci, _)| *ci < d.objects.len()).cloned().collect();
            let traces: Vec<Trace> = items
                .iter()
                .enumerate()
                .map(|(n, (ci, key))| {
                    let comp = &d.objects[*ci];
                    let unit = r.channels.iter().find(|c| c.comp == *comp && c.name == *key).map(|c| c.unit.clone()).unwrap_or_default();
                    Trace { label: format!("{comp}: {key}"), unit, pts: series(r, comp, key), color: viewkit::pal(n) }
                })
                .collect();
            viewkit::trace_plots(ui, &format!("cfd_trace_{case}_{}", self.domain), &traces, ("time", "s"), Some(if mean { t } else { fr.t }), plot_h - 6.0);
        }
    }
}
