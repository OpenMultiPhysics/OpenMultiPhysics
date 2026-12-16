//! 3D field viewer (after the WBM application's 3D field view): complex fields on slices and
//! boundary surfaces, colored by real / imaginary part, magnitude, SPL or phase, with
//! selectable colormap, automatic or manual range and time-harmonic animation of Re(p e^{jωt}).
//! Generic: any `FieldResult` (vertices, triangles, per-vertex complex values per frequency)
//! is shown the same way.
//!
//! Fields computed in this session keep their solutions, so the slices can be edited: any
//! number of square or circular slices normal to x, y or z, at any position. They are
//! evaluated in a background thread (per frequency, cached). Fields opened from a file show the
//! cut planes stored with them.

use super::icons::{self, ui, views};
use super::theme;
use super::view3d::{DrawOpts, View3D};
use super::viewkit::{FieldVis, UnitSel, fmt2};
use eframe::egui::{self, Color32, RichText};
use omp::run::{CaseResult, Snapshot};
use omp::wbm_link::FieldResult;
use std::collections::HashMap;
use std::sync::Arc;
use wbm::render::Colormap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    Real,
    Imag,
    Magnitude,
    Spl,
    Phase,
}

impl Quantity {
    pub const ALL: [Quantity; 5] =
        [Quantity::Real, Quantity::Imag, Quantity::Magnitude, Quantity::Spl, Quantity::Phase];
    pub fn name(self, unit: &str) -> String {
        match self {
            Quantity::Real => format!("Re (instantaneous) [{unit}]"),
            Quantity::Imag => format!("Im [{unit}]"),
            Quantity::Magnitude => format!("amplitude [{unit}]"),
            Quantity::Spl => "SPL [dB re 20 µPa]".into(),
            Quantity::Phase => "phase [rad]".into(),
        }
    }
    /// Legend label; while animating, magnitude and SPL are instantaneous values.
    pub fn label(self, unit: &str, animate: bool) -> String {
        match (self, animate) {
            (Quantity::Magnitude, true) => format!("instantaneous |x(t)| [{unit}]"),
            (Quantity::Spl, true) => "instantaneous level [dB re 20 µPa]".into(),
            _ => self.name(unit),
        }
    }
    pub fn default_cmap(self) -> Colormap {
        match self {
            Quantity::Real | Quantity::Imag => Colormap::Diverging,
            Quantity::Phase => Colormap::Phase,
            Quantity::Spl => Colormap::Turbo,
            Quantity::Magnitude => Colormap::Viridis,
        }
    }
    /// Value of the complex amplitude `v` rotated to phase ωt (p·e^{jωt}). While animating,
    /// magnitude and SPL follow the instantaneous value Re(p·e^{jωt}); otherwise they are
    /// the amplitude and the (RMS) sound pressure level.
    pub fn value(self, v: [f32; 2], phase: f64, animate: bool) -> f64 {
        let (a, b) = (v[0] as f64, v[1] as f64);
        let (c, s) = (phase.cos(), phase.sin());
        let (re, im) = (a * c - b * s, a * s + b * c);
        let spl = |p: f64| 20.0 * (p.max(1e-12) / 2e-5).log10();
        match self {
            Quantity::Real => re,
            Quantity::Imag => im,
            Quantity::Magnitude if animate => re.abs(),
            Quantity::Magnitude => (a * a + b * b).sqrt(),
            Quantity::Spl if animate => spl(re.abs()),
            Quantity::Spl => spl((a * a + b * b).sqrt() / std::f64::consts::SQRT_2),
            Quantity::Phase => im.atan2(re),
        }
    }
    /// Signed quantities get a symmetric color range.
    pub fn signed(self) -> bool {
        matches!(self, Quantity::Real | Quantity::Imag)
    }
}

/// A plane section of a 3D field.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    pub on: bool,
    /// normal axis: 0 x, 1 y, 2 z
    pub axis: usize,
    /// center [m]; the coordinate along `axis` is the slice position
    pub center: [f64; 3],
    pub circle: bool,
    /// side length (square) or diameter (circle) relative to the largest in-plane extent of the
    /// model's view box
    pub size: f64,
}

const AXES: [&str; 3] = ["x", "y", "z"];

/// Triangulated slices.
struct SliceGeo {
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    lines: Vec<([f64; 3], [f64; 3])>,
}

fn slice_geometry(slices: &[Slice], ext: [f64; 3], n: usize) -> SliceGeo {
    let mut g = SliceGeo { verts: vec![], tris: vec![], lines: vec![] };
    let n = n.clamp(4, 300);
    for s in slices.iter().filter(|s| s.on) {
        let ax = s.axis.min(2);
        let (a, b) = ((ax + 1) % 3, (ax + 2) % 3);
        let h = 0.5 * s.size * ext[a].max(ext[b]).max(1e-9);
        let c = s.center;
        let base = g.verts.len() as u32;
        let at = |u: f64, v: f64| {
            let mut p = c;
            p[a] = c[a] + u;
            p[b] = c[b] + v;
            p
        };
        if !s.circle {
            // a tiny irrational offset keeps grid points off wave-function centers (r = 0)
            for j in 0..=n {
                for i in 0..=n {
                    let u = -h + 2.0 * h * (i as f64 + 0.000_731) / (n as f64 + 0.001_462);
                    let v = -h + 2.0 * h * (j as f64 + 0.000_587) / (n as f64 + 0.001_174);
                    g.verts.push(at(u, v));
                }
            }
            let w = n as u32 + 1;
            for j in 0..n as u32 {
                for i in 0..n as u32 {
                    let k = base + j * w + i;
                    g.tris.push([k, k + 1, k + w + 1]);
                    g.tris.push([k, k + w + 1, k + w]);
                }
            }
            let cs = [at(-h, -h), at(h, -h), at(h, h), at(-h, h)];
            for i in 0..4 {
                g.lines.push((cs[i], cs[(i + 1) % 4]));
            }
        } else {
            let nr = (n / 2).max(2);
            let ns = (2 * n).max(12);
            g.verts.push(at(h * 7.31e-5, h * 5.87e-5));
            for j in 1..=nr {
                let r = h * (j as f64 - 0.000_413) / nr as f64;
                for i in 0..ns {
                    let th = std::f64::consts::TAU * (i as f64 + 0.000_731) / ns as f64;
                    g.verts.push(at(r * th.cos(), r * th.sin()));
                }
            }
            let ring = |j: usize, i: usize| base + 1 + ((j - 1) * ns + i % ns) as u32;
            for i in 0..ns {
                g.tris.push([base, ring(1, i), ring(1, i + 1)]);
            }
            for j in 1..nr {
                for i in 0..ns {
                    let (p00, p01, p10, p11) = (ring(j, i), ring(j, i + 1), ring(j + 1, i), ring(j + 1, i + 1));
                    g.tris.push([p00, p10, p11]);
                    g.tris.push([p00, p11, p01]);
                }
            }
            for i in 0..ns {
                let (t0, t1) =
                    (std::f64::consts::TAU * i as f64 / ns as f64, std::f64::consts::TAU * (i + 1) as f64 / ns as f64);
                g.lines.push((at(h * t0.cos(), h * t0.sin()), at(h * t1.cos(), h * t1.sin())));
            }
        }
    }
    g
}

/// A slice evaluation running in the background.
struct Job {
    key: u64,
    freq: usize,
    geo: Arc<SliceGeo>,
    rx: std::sync::mpsc::Receiver<Vec<[f32; 2]>>,
}

pub struct FieldView {
    pub view: View3D,
    pub field: usize,
    pub freq: usize,
    pub quantity: Quantity,
    pub cmap: Colormap,
    pub auto_cmap: bool,
    pub auto_range: bool,
    pub range: (f64, f64),
    pub animate: bool,
    /// hold static amplitude |p| (or RMS SPL) while animating phase
    pub hold_amp: bool,
    /// animation cycles per second
    pub anim_speed: f32,
    pub phase: f64,
    pub planes: bool,
    /// primary field (colored boundary surfaces) and slice opacity
    pub vis: FieldVis,
    pub outlines: bool,
    /// editable slices (fields with an evaluator)
    pub slices: Vec<Slice>,
    /// grid points per side of each slice
    pub slice_res: usize,
    /// field the slices were set up for, and its view box
    slices_for: String,
    bounds: ([f64; 3], [f64; 3]),
    geo: Option<(u64, Arc<SliceGeo>)>,
    /// evaluated slice values per frequency for the current slice geometry
    cache: HashMap<usize, Arc<Vec<[f32; 2]>>>,
    job: Option<Job>,
    /// last evaluated slices (shown while new ones are being evaluated)
    shown: Option<(Arc<SliceGeo>, Arc<Vec<[f32; 2]>>)>,
}

impl Default for FieldView {
    fn default() -> Self {
        FieldView {
            view: View3D { yaw: -0.6, pitch: 0.45, ..Default::default() },
            field: 0,
            freq: 0,
            quantity: Quantity::Spl,
            cmap: Colormap::Turbo,
            auto_cmap: true,
            auto_range: true,
            range: (0.0, 1.0),
            animate: false,
            hold_amp: false,
            anim_speed: 0.5,
            phase: 0.0,
            planes: true,
            vis: FieldVis::default(),
            outlines: true,
            slices: vec![],
            slice_res: 180,
            slices_for: String::new(),
            bounds: ([0.0; 3], [1.0; 3]),
            geo: None,
            cache: HashMap::new(),
            job: None,
            shown: None,
        }
    }
}

fn is_pressure(f: &FieldResult) -> bool {
    f.unit.trim() == "Pa"
}

fn case_fields(results: &[CaseResult], case: usize) -> Vec<(usize, &FieldResult)> {
    results
        .iter()
        .enumerate()
        .filter(|(i, _)| *i == case || results.len() == 1)
        .flat_map(|(i, r)| r.fields.iter().map(move |f| (i, f)))
        .collect()
}

/// View box of a field: bounding box of its stored cut planes (all vertices if none).
fn field_bounds(f: &FieldResult) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let planes: Vec<usize> = f
        .tris
        .iter()
        .zip(&f.kinds)
        .filter(|(_, k)| **k == 0)
        .flat_map(|(t, _)| t.iter().map(|i| *i as usize))
        .collect();
    let mut add = |p: [f32; 3]| {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] as f64);
            hi[k] = hi[k].max(p[k] as f64);
        }
    };
    if planes.is_empty() {
        f.verts.iter().for_each(|p| add(*p));
    } else {
        planes.iter().filter_map(|i| f.verts.get(*i)).for_each(|p| add(*p));
    }
    if !lo[0].is_finite() {
        return ([-1.0; 3], [1.0; 3]);
    }
    (lo, hi)
}

impl FieldView {
    fn default_slices(&self) -> Vec<Slice> {
        let (lo, hi) = self.bounds;
        let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
        (0..3).map(|axis| Slice { on: true, axis, center: c, circle: false, size: 1.0 }).collect()
    }

    /// Sets up the slices for the selected field (once per field).
    fn prepare(&mut self, case: usize, f: &FieldResult) {
        let id = format!("{case}/{}/{}/{}", f.comp, f.name, f.verts.len());
        if self.slices_for != id {
            self.slices_for = id;
            self.bounds = field_bounds(f);
            self.slices = self.default_slices();
            self.geo = None;
            self.cache.clear();
            self.shown = None;
            self.job = None;
        }
        if !is_pressure(f) && self.quantity == Quantity::Spl {
            self.quantity = Quantity::Magnitude;
            if self.auto_cmap {
                self.cmap = self.quantity.default_cmap();
            }
        }
    }

    fn is_3d(&self) -> bool {
        let (lo, hi) = self.bounds;
        (0..3).all(|k| hi[k] - lo[k] > 1e-12)
    }

    fn slice_key(&self, case: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (case, self.field, self.slice_res, &self.slices_for).hash(&mut h);
        for s in &self.slices {
            (s.on, s.axis, s.circle, s.size.to_bits(), s.center.map(f64::to_bits)).hash(&mut h);
        }
        h.finish()
    }

    /// Field, quantity, frequency, display and slice settings (the results tree when the Fields
    /// tab is open).
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let fields = case_fields(results, case);
        if fields.is_empty() {
            ui.label(RichText::new("No field results.").weak());
            return;
        }
        self.field = self.field.min(fields.len() - 1);
        ui.label(RichText::new("Field").strong());
        for (k, (_, ff)) in fields.iter().enumerate() {
            if ui.radio(self.field == k, format!("{}: {}", ff.comp, ff.name)).clicked() && self.field != k {
                self.field = k;
                self.view.fitted = false;
            }
        }
        let (ci, f) = fields[self.field];
        self.prepare(ci, f);
        let us = UnitSel::get(ui.ctx(), &f.unit);
        let hz = UnitSel::get(ui.ctx(), "Hz");
        let is_pa = is_pressure(f);
        ui.separator();
        ui.label(RichText::new("Quantity").strong());
        let before = self.quantity;
        for q in Quantity::ALL.into_iter().filter(|q| *q != Quantity::Spl || is_pa) {
            ui.radio_value(&mut self.quantity, q, q.name(&us.shown));
        }
        if before != self.quantity && self.auto_cmap {
            self.cmap = self.quantity.default_cmap();
        }
        ui.separator();
        ui.label(RichText::new("Display").strong());
        ui.horizontal(|ui| {
            ui.label("Colormap");
            egui::ComboBox::from_id_salt("field_cm").selected_text(self.cmap.name()).show_ui(ui, |ui| {
                for c in Colormap::ALL {
                    if ui.selectable_value(&mut self.cmap, c, c.name()).clicked() {
                        self.auto_cmap = false;
                    }
                }
            });
        });
        ui.checkbox(&mut self.auto_range, "auto range").on_hover_text(
            "Robust range (1st–99th percentile) of the shown values; fixed over the cycle while animating",
        );
        if !self.auto_range {
            let span = (self.range.1 - self.range.0).abs().max(1e-6);
            super::numfield::bounded_range_pair(
                ui,
                &mut self.range.0,
                &mut self.range.1,
                f64::NEG_INFINITY,
                f64::INFINITY,
                span * 0.01,
            );
        }
        ui.checkbox(&mut self.planes, "slices / cut planes");
        self.vis.controls(ui, "primary field (boundary surfaces)", self.planes);
        ui.checkbox(&mut self.outlines, "outlines");
        ui.separator();
        egui::CollapsingHeader::new(
            RichText::new(format!("Slices ({})", self.slices.iter().filter(|s| s.on).count())).strong(),
        )
        .id_salt("field_slices")
        .default_open(true)
        .show(ui, |ui| self.slice_editor(ui, f));
        ui.separator();
        egui::CollapsingHeader::new(RichText::new(format!("Frequencies ({})", f.freqs.len())).strong())
            .id_salt("field_freqs")
            .default_open(false)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().id_salt("field_freq_list").max_height(220.0).show(ui, |ui| {
                    for (k, fr) in f.freqs.iter().enumerate() {
                        ui.selectable_value(&mut self.freq, k, format!("{} {}", fmt2(hz.v(*fr)), hz.shown));
                    }
                });
            });
    }

    fn slice_editor(&mut self, ui: &mut egui::Ui, f: &FieldResult) {
        if !self.is_3d() {
            ui.label(RichText::new("2D model: the field is shown on the model plane.").weak());
            return;
        }
        if !f.eval.available() {
            ui.label(RichText::new("These results were opened from a file: the stored cut planes are shown. Run the study again to place new slices.").weak());
            return;
        }
        let (lo, hi) = self.bounds;
        let mut remove = None;
        for (i, s) in self.slices.iter_mut().enumerate() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut s.on, format!("#{}", i + 1));
                    egui::ComboBox::from_id_salt(("slice_ax", i))
                        .width(54.0)
                        .selected_text(format!("⊥ {}", AXES[s.axis]))
                        .show_ui(ui, |ui| {
                            for (k, n) in AXES.iter().enumerate() {
                                ui.selectable_value(&mut s.axis, k, format!("normal to {n}"));
                            }
                        });
                    ui.selectable_value(&mut s.circle, false, icons::atom(views::SLICE_SQUARE))
                        .on_hover_text("Square slice");
                    ui.selectable_value(&mut s.circle, true, icons::atom(views::SLICE_CIRCLE))
                        .on_hover_text("Circular slice");
                    if ui
                        .add(egui::Button::new(icons::atom_sized(ui::CLOSE, 12.0)).small())
                        .on_hover_text("Remove this slice")
                        .clicked()
                    {
                        remove = Some(i);
                    }
                });
                let ax = s.axis;
                let pad = 0.25 * (hi[ax] - lo[ax]);
                ui.add(
                    egui::Slider::new(&mut s.center[ax], lo[ax] - pad..=hi[ax] + pad)
                        .text(format!("{} [m]", AXES[ax]))
                        .max_decimals(4),
                );
                ui.add(
                    egui::Slider::new(&mut s.size, 0.05..=3.0)
                        .text(if s.circle { "diameter ×" } else { "side ×" })
                        .max_decimals(3),
                )
                .on_hover_text("Relative to the largest in-plane extent of the model's view box");
                egui::CollapsingHeader::new("in-plane center").id_salt(("slice_c", i)).show(ui, |ui| {
                    for k in [(ax + 1) % 3, (ax + 2) % 3] {
                        let pad = 0.5 * (hi[k] - lo[k]);
                        ui.add(
                            egui::Slider::new(&mut s.center[k], lo[k] - pad..=hi[k] + pad)
                                .text(format!("{} [m]", AXES[k]))
                                .max_decimals(4),
                        );
                    }
                });
            });
        }
        if let Some(i) = remove {
            self.slices.remove(i);
        }
        ui.horizontal(|ui| {
            if ui
                .add(icons::button(ui::PLUS, "slice"))
                .on_hover_text("Add a slice normal to z through the model center")
                .clicked()
            {
                let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
                self.slices.push(Slice { on: true, axis: 2, center: c, circle: false, size: 1.0 });
            }
            if ui.button("reset").on_hover_text("Three orthogonal slices through the model center").clicked() {
                self.slices = self.default_slices();
            }
        });
        ui.add(egui::Slider::new(&mut self.slice_res, 10..=400).text("points per side")).on_hover_text(
            "Grid resolution of every slice (circular slices: half as many rings, twice as many sectors)",
        );
    }

    /// Polls the running slice evaluation and starts the one needed for frequency `k`.
    /// Returns true while the slices of the current frequency are not ready.
    fn update_slices(&mut self, ctx: &egui::Context, case: usize, f: &FieldResult) -> bool {
        let key = self.slice_key(case);
        if self.geo.as_ref().map(|g| g.0) != Some(key) {
            let (lo, hi) = self.bounds;
            let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            self.geo = Some((key, Arc::new(slice_geometry(&self.slices, ext, self.slice_res))));
            self.cache.clear();
        }
        let geo = self.geo.as_ref().unwrap().1.clone();
        if let Some(j) = &self.job {
            match j.rx.try_recv() {
                Ok(v) => {
                    let v = Arc::new(v);
                    if j.key == key {
                        self.cache.insert(j.freq, v.clone());
                    }
                    // stale results still give feedback while a slider is dragged
                    if j.freq == self.freq || j.key == key {
                        self.shown = Some((j.geo.clone(), v));
                    }
                    self.job = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.job = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        if let Some(v) = self.cache.get(&self.freq) {
            self.shown = Some((geo, v.clone()));
            return false;
        }
        if self.job.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            let (ev, pts, k, ctx) = (f.eval.clone(), geo.verts.clone(), self.freq, ctx.clone());
            std::thread::spawn(move || {
                let v = ev.eval(k, &pts);
                let _ = tx.send(v);
                ctx.request_repaint();
            });
            self.job = Some(Job { key, freq: self.freq, geo, rx });
        }
        true
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        case: usize,
        export: &mut super::results::anim_export::State,
    ) {
        let fields = case_fields(results, case);
        if fields.is_empty() {
            ui.label(RichText::new("No field results: the Acoustics (WBM) component stores pressure fields when 'Store pressure fields' is on.").weak());
            return;
        }
        self.field = self.field.min(fields.len() - 1);
        let (ci, f) = fields[self.field];
        if f.freqs.is_empty() {
            ui.label(RichText::new("The field has no frequencies.").weak());
            return;
        }
        self.prepare(ci, f);
        self.freq = self.freq.min(f.freqs.len() - 1);
        let us = UnitSel::get(ui.ctx(), &f.unit);
        let hz = UnitSel::get(ui.ctx(), "Hz");
        export.view_3d = true;
        // an export of one cycle steps the phase
        if let Some(fr) = export.cycle_pre(ui.ctx(), Some(self.view.live_export_state())) {
            self.phase = fr * std::f64::consts::TAU;
        }
        // playback, frequency selection and camera only: everything else is in the tree on the left
        ui.horizontal_wrapped(|ui| {
            if ui.button(icons::atom(if self.animate { ui::PAUSE } else { ui::PLAY })).on_hover_text("Time-harmonic animation over one period (Space): the complex amplitude rotates as p·e^{jωt}; magnitude and SPL show the instantaneous pressure unless static |p| is held").clicked()
                || (!export.active() && super::viewkit::playback_space_pressed(ui))
            {
                self.animate = !self.animate;
            }
            ui.add(egui::Slider::new(&mut self.anim_speed, 0.05..=3.0).logarithmic(true).text("cycles/s").max_decimals(2));
            let mut deg = self.phase.to_degrees();
            if super::numfield::bounded_drag(ui, &mut deg, (0.0) as f64, (360.0) as f64, |dv| dv.suffix("°").prefix("ωt ").max_decimals(2)).changed() {
                self.phase = deg.to_radians();
                self.animate = false;
            }
            if matches!(self.quantity, Quantity::Magnitude | Quantity::Spl) {
                ui.checkbox(&mut self.hold_amp, "hold |p|").on_hover_text("Hold static amplitude |p| (or RMS SPL) while animating phase");
            }
            if let Some(fr) = export.cycle_controls(ui, self.phase / std::f64::consts::TAU) {
                self.phase = fr * std::f64::consts::TAU;
            }
            ui.separator();
            ui.label("Frequency");
            if f.freqs.len() > 1 {
                let mut k = self.freq;
                ui.add(egui::Slider::new(&mut k, 0..=f.freqs.len() - 1).show_value(false));
                self.freq = k;
            }
            egui::ComboBox::from_id_salt("field_freq_sel").width(110.0).selected_text(format!("{} {}", fmt2(hz.v(f.freqs[self.freq])), hz.shown)).show_ui(ui, |ui| {
                for (k, fr) in f.freqs.iter().enumerate() {
                    ui.selectable_value(&mut self.freq, k, format!("{} {}", fmt2(hz.v(*fr)), hz.shown));
                }
            });
            if ui.button("Fit").on_hover_text("Fit the camera to the field").clicked() {
                self.view.fitted = false;
            }
        });
        export.set_area(ui);
        // paused animations keep their phase
        if self.animate && !export.active() {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.phase = (self.phase + dt * std::f64::consts::TAU * self.anim_speed as f64) % std::f64::consts::TAU;
            ui.ctx().request_repaint();
        }
        // live slices replace the stored cut planes once evaluated
        let live = f.eval.available() && self.is_3d() && self.planes;
        let pending = live && self.update_slices(ui.ctx(), ci, f);
        let live_shown = if live { self.shown.clone() } else { None };
        let animate = self.animate;
        let anim_val = animate && !self.hold_amp;
        let mut verts: Vec<[f64; 3]> = f.verts.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
        let mut vals: Vec<[f32; 2]> = f.values.get(self.freq).cloned().unwrap_or_default();
        vals.resize(verts.len(), [f32::NAN; 2]);
        let (mut plane_t, mut surf_t) = (vec![], vec![]);
        for (t, k) in f.tris.iter().zip(&f.kinds) {
            if *k == 0 {
                if self.planes && live_shown.is_none() {
                    plane_t.push(*t);
                }
            } else if self.vis.primary {
                surf_t.push(*t);
            }
        }
        let mut slice_lines = vec![];
        if let Some((g, v)) = &live_shown {
            let base = verts.len() as u32;
            verts.extend(g.verts.iter().copied());
            vals.extend(v.iter().copied());
            vals.resize(verts.len(), [f32::NAN; 2]);
            plane_t.extend(g.tris.iter().map(|t| t.map(|x| x + base)));
            slice_lines = g.lines.clone();
        }
        // values and range
        let q = self.quantity;
        let scale = if matches!(q, Quantity::Real | Quantity::Imag | Quantity::Magnitude) { us.a } else { 1.0 };
        let sv: Vec<f64> = vals
            .iter()
            .map(|v| if v[0].is_finite() { q.value(*v, self.phase, anim_val) * scale } else { f64::NAN })
            .collect();
        if self.auto_range {
            let mut used = vec![false; verts.len()];
            for t in plane_t.iter().chain(&surf_t) {
                for i in t {
                    if let Some(u) = used.get_mut(*i as usize) {
                        *u = true;
                    }
                }
            }
            let mut v: Vec<f64> = sv.iter().zip(&used).filter(|(x, u)| **u && x.is_finite()).map(|(x, _)| *x).collect();
            if anim_val {
                // range fixed over the whole cycle, from the amplitudes (robust 1st–99th percentile)
                let mut amp: Vec<f64> = vals
                    .iter()
                    .zip(&used)
                    .filter(|(x, u)| **u && x[0].is_finite())
                    .map(|(x, _)| ((x[0] as f64).powi(2) + (x[1] as f64).powi(2)).sqrt())
                    .collect();
                if !amp.is_empty() {
                    amp.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let a_hi = amp[(amp.len() * 99 / 100).min(amp.len() - 1)].max(1e-30);
                    let a_lo = amp[amp.len() / 100].max(a_hi * 1e-4);
                    let db = |p: f64| 20.0 * (p.max(1e-12) / 2e-5).log10();
                    self.range = match q {
                        Quantity::Real | Quantity::Imag => (-a_hi * scale, a_hi * scale),
                        Quantity::Magnitude => (0.0, a_hi * scale),
                        Quantity::Spl => (db(a_lo), db(a_hi)),
                        Quantity::Phase => (-std::f64::consts::PI, std::f64::consts::PI),
                    };
                }
            } else if !v.is_empty() {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                // robust range (1st–99th percentile), symmetric for signed quantities
                let (lo, hi) = (v[v.len() / 100], v[(v.len() * 99 / 100).min(v.len() - 1)]);
                self.range = match q {
                    Quantity::Real | Quantity::Imag => {
                        let m = lo.abs().max(hi.abs()).max(1e-30);
                        (-m, m)
                    }
                    Quantity::Phase => (-std::f64::consts::PI, std::f64::consts::PI),
                    _ => (lo, if hi > lo { hi } else { lo + 1.0 }),
                };
            }
        }
        let (lo, hi) = self.range;
        let cm = self.cmap;
        let col = |x: f64| -> Color32 {
            if !x.is_finite() {
                return Color32::TRANSPARENT;
            }
            let c = cm.eval((x - lo) / (hi - lo).max(1e-300));
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let colors: Vec<Color32> = sv.iter().map(|x| col(*x)).collect();
        // slices (cut planes) share the vertices of the surfaces; only they take the slice opacity
        let slice_colors: Vec<Color32> = colors.iter().map(|c| self.vis.slice_color(*c)).collect();
        if !self.view.fitted {
            let (a, b) = self.bounds;
            self.view.fit_box(a, b);
        }
        self.view.cmap = Some(self.cmap);
        let dark = ui.visuals().dark_mode;
        let lc = if dark { Color32::from_white_alpha(170) } else { Color32::from_black_alpha(170) };
        let mut lines3d: Vec<([f64; 3], [f64; 3], Color32)> = if self.outlines {
            f.lines.iter().map(|l| (l[0].map(|x| x as f64), l[1].map(|x| x as f64), lc)).collect()
        } else {
            vec![]
        };
        if self.outlines {
            let sc = if dark { Color32::from_white_alpha(60) } else { Color32::from_black_alpha(60) };
            lines3d.extend(slice_lines.iter().map(|(a, b)| (*a, *b, sc)));
        }
        let probe_col = theme::vp_select(dark);
        let points = f.points.iter().map(|p| (p.map(|x| x as f64), probe_col, 4.0)).collect();
        let mut overlay = if animate || self.phase != 0.0 {
            format!(
                "{}: {} · {} {} · ωt = {}",
                f.comp,
                f.name,
                fmt2(hz.v(f.freqs[self.freq])),
                hz.shown,
                super::viewkit::fmt_deg(self.phase.to_degrees())
            )
        } else {
            format!("{}: {} · {} {}", f.comp, f.name, fmt2(hz.v(f.freqs[self.freq])), hz.shown)
        };
        if pending {
            overlay.push_str("\nevaluating slices …");
        }
        let o = DrawOpts {
            overlay,
            legend: Some((q.label(&us.shown, anim_val), lo as f32, hi as f32)),
            surfaces: vec![(verts.clone(), plane_t.clone(), slice_colors, false), (verts.clone(), surf_t.clone(), colors, true)],
            lines3d,
            points,
            full_quality_export: export.full_quality_active(),
            hint: Some("drag: orbit · shift/right-drag: pan · scroll: zoom · highlighted dots: probes and sources · slices: tree on the left".into()),
            ..Default::default()
        };
        let empty = Snapshot::default();
        let ev = self.view.show(ui, &[], &empty, &o);
        if ev.hovered
            && let Some(ptr) = ui.input(|i| i.pointer.hover_pos())
            && let Some(vrect) = self.view.last_rect()
            && vrect.contains(ptr)
        {
            let h_plane = self.view.pick_surface_mesh(ptr, &verts, &plane_t).map(|h| (true, h));
            let h_surf = self.view.pick_surface_mesh(ptr, &verts, &surf_t).map(|h| (false, h));
            let best = match (h_plane, h_surf) {
                (Some(a), Some(b)) => {
                    if a.1.3 <= b.1.3 {
                        Some(a)
                    } else {
                        Some(b)
                    }
                }
                (a, b) => a.or(b),
            };
            if let Some((is_slice, (ti, hit, bary, _))) = best {
                let tri = if is_slice { plane_t[ti] } else { surf_t[ti] };
                let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                if let (Some(&s0), Some(&s1), Some(&s2)) = (sv.get(i0), sv.get(i1), sv.get(i2)) {
                    let val = bary[0] * s0 + bary[1] * s1 + bary[2] * s2;
                    let kind = if is_slice { "cut slice" } else { "boundary surface" };
                    let mut txt = format!(
                        "x = {} m, y = {} m, z = {} m ({kind})\n{} = {}",
                        fmt2(hit[0]),
                        fmt2(hit[1]),
                        fmt2(hit[2]),
                        q.label(&us.shown, anim_val),
                        fmt2(val)
                    );
                    if let (Some(&c0), Some(&c1), Some(&c2)) = (vals.get(i0), vals.get(i1), vals.get(i2)) {
                        let re = bary[0] * c0[0] as f64 + bary[1] * c1[0] as f64 + bary[2] * c2[0] as f64;
                        let im = bary[0] * c0[1] as f64 + bary[1] * c1[1] as f64 + bary[2] * c2[1] as f64;
                        let mag = re.hypot(im);
                        let ph = im.atan2(re).to_degrees();
                        txt.push_str(&format!("\n|value| = {} {} · phase = {:.1}°", fmt2(us.v(mag)), us.shown, ph));
                    }
                    txt.push_str(&format!("\nf = {} {}", fmt2(hz.v(f.freqs[self.freq])), hz.shown));
                    super::viewkit::tip(&ui.painter_at(vrect.expand(200.0)), ui.ctx().content_rect(), ptr, &txt, dark);
                }
            }
        }
    }
}
