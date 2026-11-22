//! 3D field viewer (after the WBM application's 3D field view): complex fields on cut planes
//! and boundary surfaces, colored by real / imaginary part, magnitude, SPL or phase, with
//! selectable colormap, automatic or manual range and time-harmonic animation of Re(p e^{jωt}).
//! Generic: any `FieldResult` (vertices, triangles, per-vertex complex values per frequency)
//! is shown the same way.

use super::view3d::{DrawOpts, View3D};
use eframe::egui::{self, Color32, RichText};
use omp::run::{CaseResult, Snapshot};
use omp::wbm_link::FieldResult;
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
    pub const ALL: [Quantity; 5] = [Quantity::Real, Quantity::Imag, Quantity::Magnitude, Quantity::Spl, Quantity::Phase];
    fn name(self, unit: &str) -> String {
        match self {
            Quantity::Real => format!("Re (instantaneous) [{unit}]"),
            Quantity::Imag => format!("Im [{unit}]"),
            Quantity::Magnitude => format!("magnitude [{unit}]"),
            Quantity::Spl => "SPL [dB re 20 µPa]".into(),
            Quantity::Phase => "phase [rad]".into(),
        }
    }
    /// Legend label; while animating, magnitude and SPL are instantaneous values.
    fn label(self, unit: &str, animate: bool) -> String {
        match (self, animate) {
            (Quantity::Magnitude, true) => format!("instantaneous |p(t)| [{unit}]"),
            (Quantity::Spl, true) => "instantaneous level [dB re 20 µPa]".into(),
            _ => self.name(unit),
        }
    }
    fn default_cmap(self) -> Colormap {
        match self {
            Quantity::Real | Quantity::Imag => Colormap::Diverging,
            Quantity::Phase => Colormap::Phase,
            Quantity::Spl => Colormap::Turbo,
            Quantity::Magnitude => Colormap::Viridis,
        }
    }
    /// Value of the complex amplitude `v` rotated to phase ωt (p·e^{jωt}). While animating,
    /// magnitude and SPL follow the instantaneous pressure Re(p·e^{jωt}); otherwise they are
    /// the amplitude and the (RMS) sound pressure level.
    fn value(self, v: [f32; 2], phase: f64, animate: bool) -> f64 {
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
    /// animation cycles per second
    pub anim_speed: f32,
    pub phase: f64,
    pub planes: bool,
    pub surfaces: bool,
    pub outlines: bool,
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
            anim_speed: 0.5,
            phase: 0.0,
            planes: true,
            surfaces: true,
            outlines: true,
        }
    }
}

impl FieldView {
    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let fields: Vec<(usize, &FieldResult)> = results.iter().enumerate().filter(|(i, _)| *i == case || results.len() == 1).flat_map(|(i, r)| r.fields.iter().map(move |f| (i, f))).collect();
        if fields.is_empty() {
            ui.label(RichText::new("No field results: the Acoustics (WBM) component stores pressure fields when 'Field frequencies' > 0.").weak());
            return;
        }
        self.field = self.field.min(fields.len() - 1);
        let f = fields[self.field].1;
        if f.freqs.is_empty() {
            ui.label(RichText::new("The field has no frequencies.").weak());
            return;
        }
        self.freq = self.freq.min(f.freqs.len() - 1);
        ui.horizontal_wrapped(|ui| {
            if fields.len() > 1 {
                egui::ComboBox::from_id_salt("field_sel").selected_text(format!("{}: {}", fields[self.field].1.comp, fields[self.field].1.name)).show_ui(ui, |ui| {
                    for (k, (_, ff)) in fields.iter().enumerate() {
                        if ui.selectable_label(self.field == k, format!("{}: {}", ff.comp, ff.name)).clicked() {
                            self.field = k;
                            self.view.fitted = false;
                        }
                    }
                });
            }
            ui.label("Quantity");
            let before = self.quantity;
            egui::ComboBox::from_id_salt("field_q").selected_text(self.quantity.name(&f.unit)).show_ui(ui, |ui| {
                for q in Quantity::ALL {
                    ui.selectable_value(&mut self.quantity, q, q.name(&f.unit));
                }
            });
            if before != self.quantity && self.auto_cmap {
                self.cmap = self.quantity.default_cmap();
            }
            ui.label("Colormap");
            egui::ComboBox::from_id_salt("field_cm").selected_text(self.cmap.name()).show_ui(ui, |ui| {
                for c in Colormap::ALL {
                    if ui.selectable_value(&mut self.cmap, c, c.name()).clicked() {
                        self.auto_cmap = false;
                    }
                }
            });
            ui.checkbox(&mut self.auto_range, "auto range");
            if !self.auto_range {
                ui.add(egui::DragValue::new(&mut self.range.0).speed(0.1).prefix("min "));
                ui.add(egui::DragValue::new(&mut self.range.1).speed(0.1).prefix("max "));
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Frequency");
            let mut k = self.freq;
            ui.add(egui::Slider::new(&mut k, 0..=f.freqs.len() - 1).custom_formatter(|v, _| format!("{:.1} Hz", f.freqs[(v as usize).min(f.freqs.len() - 1)])));
            self.freq = k;
            ui.checkbox(&mut self.animate, "▶ animate").on_hover_text("time-harmonic animation over one period: the complex amplitude rotates as p·e^{jωt}; magnitude and SPL show the instantaneous pressure");
            if self.animate {
                ui.add(egui::Slider::new(&mut self.anim_speed, 0.05..=3.0).logarithmic(true).text("cycles/s"));
                ui.label(RichText::new(format!("ωt = {:.0}°", self.phase.to_degrees())).monospace());
            }
            ui.separator();
            ui.checkbox(&mut self.planes, "cut planes");
            ui.checkbox(&mut self.surfaces, "boundary surfaces");
            ui.checkbox(&mut self.outlines, "outlines");
            if ui.button("Fit").clicked() {
                self.view.fitted = false;
            }
        });
        // paused animations keep their phase
        if self.animate {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.phase = (self.phase + dt * std::f64::consts::TAU * self.anim_speed as f64) % std::f64::consts::TAU;
            ui.ctx().request_repaint();
        }
        let animate = self.animate;
        let vals = &f.values[self.freq];
        let shown = |kind: u8| if kind == 0 { self.planes } else { self.surfaces };
        // values and range
        let q = self.quantity;
        let sv: Vec<f64> = vals.iter().map(|v| if v[0].is_finite() { q.value(*v, self.phase, animate) } else { f64::NAN }).collect();
        if self.auto_range {
            let mut used = vec![false; f.verts.len()];
            for (t, k) in f.tris.iter().zip(&f.kinds) {
                if shown(*k) {
                    for i in t {
                        used[*i as usize] = true;
                    }
                }
            }
            let mut v: Vec<f64> = sv.iter().zip(&used).filter(|(x, u)| **u && x.is_finite()).map(|(x, _)| *x).collect();
            if animate {
                // range fixed over the whole cycle, from the amplitudes (robust 1st–99th percentile)
                let mut amp: Vec<f64> = vals.iter().zip(&used).filter(|(x, u)| **u && x[0].is_finite()).map(|(x, _)| ((x[0] as f64).powi(2) + (x[1] as f64).powi(2)).sqrt()).collect();
                if !amp.is_empty() {
                    amp.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let a_hi = amp[(amp.len() * 99 / 100).min(amp.len() - 1)].max(1e-30);
                    let a_lo = amp[amp.len() / 100].max(a_hi * 1e-4);
                    let db = |p: f64| 20.0 * (p.max(1e-12) / 2e-5).log10();
                    self.range = match q {
                        Quantity::Real | Quantity::Imag => (-a_hi, a_hi),
                        Quantity::Magnitude => (0.0, a_hi),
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
        let verts: Vec<[f64; 3]> = f.verts.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
        let (mut plane_t, mut surf_t) = (vec![], vec![]);
        for (t, k) in f.tris.iter().zip(&f.kinds) {
            if *k == 0 && self.planes {
                plane_t.push(*t);
            } else if *k != 0 && self.surfaces {
                surf_t.push(*t);
            }
        }
        if !self.view.fitted {
            let mut a = [f64::INFINITY; 3];
            let mut b = [f64::NEG_INFINITY; 3];
            for p in &verts {
                for k in 0..3 {
                    a[k] = a[k].min(p[k]);
                    b[k] = b[k].max(p[k]);
                }
            }
            if a[0].is_finite() {
                self.view.fit_box(a, b);
            }
        }
        self.view.cmap = Some(self.cmap);
        let dark = ui.visuals().dark_mode;
        let lc = if dark { Color32::from_white_alpha(170) } else { Color32::from_black_alpha(170) };
        let lines3d = if self.outlines { f.lines.iter().map(|l| (l[0].map(|x| x as f64), l[1].map(|x| x as f64), lc)).collect() } else { vec![] };
        let points = f.points.iter().map(|p| (p.map(|x| x as f64), Color32::from_rgb(255, 220, 40), 4.0)).collect();
        let o = DrawOpts {
            overlay: if animate || self.phase != 0.0 {
                format!("{}: {} · {:.1} Hz · ωt = {:.0}°", f.comp, f.name, f.freqs[self.freq], self.phase.to_degrees())
            } else {
                format!("{}: {} · {:.1} Hz", f.comp, f.name, f.freqs[self.freq])
            },
            legend: Some((q.label(&f.unit, animate), lo as f32, hi as f32)),
            surfaces: vec![(verts.clone(), plane_t, colors.clone(), false), (verts, surf_t, colors, true)],
            lines3d,
            points,
            hint: Some("drag: orbit · shift/right-drag: pan · scroll: zoom · yellow dots: probes and sources".into()),
            ..Default::default()
        };
        let empty = Snapshot::default();
        self.view.show(ui, &[], &empty, &o);
    }
}
