//! Charts of the complex fields of a case (acoustic or other `FieldResult`): the profile along an
//! axis, the extrema over frequency, the value distribution and the key figures. The fields on
//! the geometry (cut planes, boundary surfaces, slices, harmonic animation) are drawn in the
//! Results 3D scene, see `fields3d.rs`.

use super::viewer_layout;
use super::theme;
use super::viewkit::{self, Hover, KpiItem, UnitSel, fmt2};
use eframe::egui::{self, RichText};
use egui_plot::{Bar, BarChart, LineStyle};
use omp::colormap::Colormap;
use omp::model::StudyKind;
use omp::run::CaseResult;
use omp::wbm_link::FieldResult;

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
            Quantity::Real | Quantity::Imag => Colormap::Coolwarm,
            Quantity::Phase => Colormap::Phase,
            Quantity::Spl | Quantity::Magnitude => Colormap::Viridis,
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


/// True only when `f` holds acoustic pressure in Pa (never structural stress, fluid/static
/// pressure, temperature, velocity, void fraction, or electromagnetic fields).
pub(super) fn is_pressure(f: &FieldResult) -> bool {
    if f.unit.trim() != "Pa" {
        return false;
    }
    if f.eval.available() {
        return true;
    }
    let name = f.name.to_ascii_lowercase();
    let comp = f.comp.to_ascii_lowercase();
    // Explicitly reject non-acoustic Pa quantities (stress, structural, hydrostatic/fluid, etc.).
    const NON_ACOUSTIC: &[&str] = &[
        "stress",
        "mises",
        "shear",
        "principal",
        "cauchy",
        "yield",
        "tension",
        "compression",
        "hydrostatic",
        "static pressure",
        "dynamic pressure",
        "total pressure",
        "stagnation",
        "fluid pressure",
        "gauge pressure",
        "pressure drop",
        "pressure rise",
        "differential",
        "void",
        "fraction",
        "temperature",
        "velocity",
        "flux",
        "magnetic",
        "electric",
        "strain",
        "displacement",
    ];
    if NON_ACOUSTIC.iter().any(|tok| name.contains(tok)) {
        return false;
    }
    const ACOUSTIC: &[&str] =
        &["acoustic", "sound", "spl", "radiated pressure", "scattered pressure", "incident pressure", "helmholtz"];
    if ACOUSTIC.iter().any(|tok| name.contains(tok)) {
        return true;
    }
    name.trim() == "pressure"
        && (comp.starts_with("ac_")
            || comp.contains("acoustic")
            || comp.contains("wbm")
            || comp.contains("helmholtz")
            || comp.contains("horn")
            || comp.contains("muffler")
            || comp.contains("baffle")
            || comp.contains("speaker"))
}

/// Label metadata `(title, short_x_label, section_plural, unit)` for a field's sweep axis (`freqs`).
fn sweep_axis(kind: Option<StudyKind>, f: &FieldResult) -> (&'static str, &'static str, &'static str, &'static str) {
    if f.eval.available() {
        return ("Frequency", "f", "Frequencies", "Hz");
    }
    match kind {
        Some(StudyKind::Frequency | StudyKind::RandomVibration) => ("Frequency", "f", "Frequencies", "Hz"),
        Some(StudyKind::Transient) => ("Time", "t", "Time steps", "s"),
        Some(StudyKind::Modal | StudyKind::Buckling) => ("Mode", "mode", "Modes", ""),
        Some(StudyKind::Static | StudyKind::DcSweep) => ("Step", "step", "Steps", ""),
        None if is_pressure(f) => ("Frequency", "f", "Frequencies", "Hz"),
        None => ("Index", "idx", "Frames", ""),
    }
}

/// Formats one axis sample for display in lists/KPIs without falsely appending "Hz".
fn fmt_axis_val(val: f64, idx: usize, ax_label: &str, ax_unit: &str, ax_sel: &UnitSel) -> String {
    if !ax_unit.is_empty() {
        format!("{} {}", fmt2(ax_sel.v(val)), ax_sel.shown)
    } else if ax_label == "Mode" {
        if val.is_finite() && val > 0.0 {
            format!("#{} ({})", idx + 1, fmt2(val))
        } else {
            format!("#{}", idx + 1)
        }
    } else if ax_label == "Step" {
        format!("{} ({})", idx + 1, fmt2(val))
    } else {
        fmt2(val)
    }
}

pub(super) fn case_fields(results: &[CaseResult], case: usize) -> Vec<(usize, &FieldResult)> {
    results
        .iter()
        .enumerate()
        .filter(|(i, _)| *i == case || results.len() == 1)
        .flat_map(|(i, r)| r.fields.iter().map(move |f| (i, f)))
        .collect()
}

/// View box of a field: bounding box of its stored cut planes (all vertices if none).
pub(super) fn field_bounds(f: &FieldResult) -> ([f64; 3], [f64; 3]) {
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

const AXES: [&str; 3] = ["x", "y", "z"];

/// Cached peak/mean extrema across all frequencies of the active field.
struct FreqSweepCache {
    key: u64,
    peak: Vec<[f64; 2]>,
    mean: Vec<[f64; 2]>,
}

/// Values of the active field at the vertices of its stored mesh, for the charts.
struct ChartData {
    key: u64,
    verts: Vec<[f64; 3]>,
    sv: Vec<f64>,
    used: Vec<bool>,
    min: f64,
    max: f64,
    mean: f64,
    n: usize,
}

pub struct FieldView {
    pub field: usize,
    pub freq: usize,
    pub quantity: Quantity,
    /// Axis (0=x, 1=y, 2=z) along which the 1D cross-section profile is plotted.
    profile_axis: usize,
    /// field the caches were built for, and its view box
    slices_for: String,
    bounds: ([f64; 3], [f64; 3]),
    data: Option<ChartData>,
    /// profile along an axis and value histogram of `data`, by (data key, axis)
    profile_cache: Option<(u64, Vec<[f64; 2]>)>,
    hist_cache: Option<(u64, Vec<Bar>)>,
    freq_sweep_cache: Option<FreqSweepCache>,
}

impl Default for FieldView {
    fn default() -> Self {
        FieldView {
            field: 0,
            freq: 0,
            quantity: Quantity::Magnitude,
            profile_axis: 0,
            slices_for: String::new(),
            bounds: ([0.0; 3], [1.0; 3]),
            data: None,
            profile_cache: None,
            hist_cache: None,
            freq_sweep_cache: None,
        }
    }
}

impl FieldView {
    /// Resets cached view bounds/plots so the next frame refits to the active field.
    pub fn reset_views(&mut self) {
        self.data = None;
        self.profile_cache = None;
        self.hist_cache = None;
    }

    /// Sets up the caches for the selected field (once per field).
    fn prepare(&mut self, case: usize, f: &FieldResult) {
        let id = format!("{case}/{}/{}/{}", f.comp, f.name, f.verts.len());
        if self.slices_for != id {
            self.slices_for = id;
            self.bounds = field_bounds(f);
            self.data = None;
            self.profile_cache = None;
            self.hist_cache = None;
            self.freq_sweep_cache = None;
            self.quantity = if is_pressure(f) { Quantity::Spl } else { Quantity::Magnitude };
        }
        if !is_pressure(f) && self.quantity == Quantity::Spl {
            self.quantity = Quantity::Magnitude;
        }
    }

    fn is_3d(&self) -> bool {
        let (lo, hi) = self.bounds;
        (0..3).all(|k| hi[k] - lo[k] > 1e-12)
    }

    /// Selected field, frequency and quantity, for the 3D scene to open with the same.
    pub fn selection(&self) -> (usize, usize, Quantity) {
        (self.field, self.freq, self.quantity)
    }

    /// Field, quantity and frequency (the results tree when the Fields tab is open).
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let fields = case_fields(results, case);
        if fields.is_empty() {
            ui.label(RichText::new("No field results.").weak());
            return;
        }
        self.field = self.field.min(fields.len() - 1);
        ui.label(RichText::new("Field").strong());
        for (k, (_, ff)) in fields.iter().enumerate() {
            if ui.radio(self.field == k, format!("{}: {}", ff.comp, ff.name)).clicked() {
                self.field = k;
            }
        }
        let (ci, f) = fields[self.field];
        self.prepare(ci, f);
        let kind = results.get(ci).map(|r| r.kind);
        let (ax_label, _ax_short, ax_plural, ax_unit) = sweep_axis(kind, f);
        let us = UnitSel::get(ui.ctx(), &f.unit);
        let ax_sel = UnitSel::get(ui.ctx(), ax_unit);
        let is_pa = is_pressure(f);
        ui.separator();
        ui.label(RichText::new("Quantity").strong());
        for q in Quantity::ALL.into_iter().filter(|q| *q != Quantity::Spl || is_pa) {
            ui.radio_value(&mut self.quantity, q, q.name(&us.shown));
        }
        ui.separator();
        egui::CollapsingHeader::new(RichText::new(format!("{ax_plural} ({})", f.freqs.len())).strong())
            .id_salt("field_freqs")
            .default_open(false)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().id_salt("field_freq_list").max_height(220.0).show(ui, |ui| {
                    for (k, fr) in f.freqs.iter().enumerate() {
                        let lbl = fmt_axis_val(*fr, k, ax_label, ax_unit, &ax_sel);
                        ui.selectable_value(&mut self.freq, k, lbl);
                    }
                });
            });
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        case: usize,
        export: &mut super::results::anim_export::State,
    ) {
        export.view_3d = false;
        let dark = ui.visuals().dark_mode;
        let fields = case_fields(results, case);
        if fields.is_empty() {
            egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                viewkit::empty_state(
                    ui,
                    super::icons::views::FIELD,
                    "No field results",
                    "Enable 'Store pressure fields' on an acoustic / field component and re-run to inspect the field charts.",
                );
            });
            return;
        }
        self.field = self.field.min(fields.len() - 1);
        let (ci, f) = fields[self.field];
        if f.freqs.is_empty() {
            egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                viewkit::empty_state(
                    ui,
                    super::icons::views::FIELD,
                    "No field samples",
                    "The selected field has no stored frames.",
                );
            });
            return;
        }
        self.prepare(ci, f);
        self.freq = self.freq.min(f.freqs.len() - 1);
        let kind = results.get(ci).map(|r| r.kind);
        let (ax_label, ax_short, _ax_plural, ax_unit) = sweep_axis(kind, f);
        let ax_lower = ax_label.to_ascii_lowercase();
        let is_pa = is_pressure(f);
        let us = UnitSel::get(ui.ctx(), &f.unit);
        let ax_sel = UnitSel::get(ui.ctx(), ax_unit);
        let ax_unit_shown = if ax_unit.is_empty() { "" } else { ax_sel.shown.as_str() };
        let is_3d = self.is_3d();
        let q = self.quantity;
        let scale = if matches!(q, Quantity::Real | Quantity::Imag | Quantity::Magnitude) { us.a } else { 1.0 };

        // values at the vertices of the stored mesh (cut planes and boundary surfaces)
        let data_key = {
            viewkit::hash_value(&(&self.slices_for, self.freq, q as u8, us.shown.as_str()))
        };
        if self.data.as_ref().is_none_or(|d| d.key != data_key) {
            let verts: Vec<[f64; 3]> = f.verts.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
            let mut vals: Vec<[f32; 2]> = f.values.get(self.freq).cloned().unwrap_or_default();
            vals.resize(verts.len(), [f32::NAN; 2]);
            let sv: Vec<f64> =
                vals.iter().map(|v| if v[0].is_finite() { q.value(*v, 0.0, false) * scale } else { f64::NAN }).collect();
            let mut used = vec![false; verts.len()];
            for t in &f.tris {
                for i in t {
                    if let Some(u) = used.get_mut(*i as usize) {
                        *u = true;
                    }
                }
            }
            let (mut min, mut max, mut sum, mut n) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0usize);
            for (&x, &u) in sv.iter().zip(&used) {
                if u && x.is_finite() {
                    min = min.min(x);
                    max = max.max(x);
                    sum += x;
                    n += 1;
                }
            }
            let mean = if n > 0 { sum / n as f64 } else { f64::NAN };
            self.data = Some(ChartData { key: data_key, verts, sv, used, min, max, mean, n });
        }
        if f.freqs.len() > 1 {
            let sweep_key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (&self.slices_for, q as u8, us.shown.as_str(), ax_label, ax_unit_shown, f.freqs.len()).hash(&mut h);
                h.finish()
            };
            if self.freq_sweep_cache.as_ref().is_none_or(|c| c.key != sweep_key) {
                self.freq_sweep_cache = Some(build_freq_sweep_cache(sweep_key, f, q, scale, ax_unit, &ax_sel));
            }
        }
        let unit_short: &str = match q {
            Quantity::Spl => "dB",
            Quantity::Phase => "rad",
            _ => us.shown.as_str(),
        };

        egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            egui::ScrollArea::vertical().id_salt("fields_dash_scroll").auto_shrink([false, false]).show(ui, |ui| {
                if is_pa {
                    viewkit::in_3d_row(ui, &[("Sound pressure", "acoustic")]);
                } else {
                    viewkit::in_3d_row(ui, &[(f.name.as_str(), "field")]);
                }
                ui.add_space(4.0);
                let d = self.data.as_ref().unwrap();
                let fmt = |x: f64| if x.is_finite() { fmt2(x) } else { "–".into() };
                let freq_note = format!("{} of {}", self.freq + 1, f.freqs.len());
                let cur_ax_str = if !ax_unit.is_empty() {
                    fmt2(ax_sel.v(f.freqs[self.freq]))
                } else if ax_label == "Mode" {
                    format!("#{}", self.freq + 1)
                } else {
                    fmt2(f.freqs[self.freq])
                };
                let kpis = [
                    KpiItem::new("Minimum", fmt(d.min), unit_short),
                    KpiItem::new("Maximum", fmt(d.max), unit_short),
                    KpiItem::new("Mean", fmt(d.mean), unit_short),
                    KpiItem::new(ax_label, cur_ax_str, ax_unit_shown).with_note(&freq_note, None),
                ];
                viewkit::kpi_strip(ui, &kpis);
                if f.freqs.len() > 1 {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(ax_label).size(theme::FONT_MIN).color(theme::ink_muted(dark)));
                        let mut k = self.freq;
                        ui.spacing_mut().slider_width = 160.0;
                        let n = f.freqs.len();
                        let prev = super::icons::ui::CHEVRON_LEFT;
                        if viewkit::transport_button(ui, k > 0, prev, "Previous (Left)").clicked() {
                            k -= 1;
                        }
                        viewkit::scrubber(ui, &mut k, n - 1);
                        let next = super::icons::ui::CHEVRON_RIGHT;
                        if viewkit::transport_button(ui, k + 1 < n, next, "Next (Right)").clicked() {
                            k += 1;
                        }
                        viewkit::transport_keys(ui, &mut k, n);
                        self.freq = k;
                    });
                }
                ui.add_space(4.0);

                let ctx = ui.ctx().clone();
                let vis_prof = viewer_layout::is_visible(&ctx, "fields", "profile", true);
                let vis_sum = viewer_layout::is_visible(&ctx, "fields", "summary", true);
                let avail_w = ui.available_width();
                let chart_h = viewer_layout::scaled_height(&ctx, "fields", "main", 260.0, 140.0, 680.0);
                // the charts borrow the values while the cards borrow the view mutably
                let d = self.data.take().unwrap();
                let (verts, sv, used, stat_n, dkey) = (&d.verts, &d.sv, &d.used, d.n, d.key);
                let slices_for_snap = self.slices_for.clone();
                let mut profile_axis_loc = self.profile_axis;
                let mut profile_cache_loc = self.profile_cache.take();
                let freq_sweep_ref = &self.freq_sweep_cache;
                let cur_freq_idx = self.freq;
                let mut hist_cache_loc = self.hist_cache.take();

                let render_profile_card = |profile_axis: &mut usize, profile_cache: &mut Option<(u64, Vec<[f64; 2]>)>, ui: &mut egui::Ui| {
                    let cur_prof_ax = if is_3d { (*profile_axis).min(2) } else { (*profile_axis).min(1) };
                    let mut next_prof_ax = cur_prof_ax;
                    let slices_for = slices_for_snap.as_str();
                    let pkey = dkey ^ (cur_prof_ax as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    if profile_cache.as_ref().is_none_or(|c| c.0 != pkey) {
                        *profile_cache = Some((pkey, build_axis_profile(verts, sv, used, cur_prof_ax, 96)));
                    }
                    let prof_pts = profile_cache.as_ref().map(|c| c.1.clone()).unwrap_or_default();
                    let ax_name = AXES[cur_prof_ax];
                    let title = format!("Cross-section profile along {ax_name}");
                    let unit_badge = (!unit_short.is_empty()).then_some(unit_short);
                    viewkit::chart_card(
                        ui,
                        &title,
                        unit_badge,
                        |ui| {
                            for ax in (0..3).rev() {
                                if ax == 2 && !is_3d {
                                    continue;
                                }
                                ui.selectable_value(&mut next_prof_ax, ax, AXES[ax].to_uppercase());
                            }
                        },
                        |ui| {
                            let plot = viewkit::with_legend(
                                ui,
                                viewkit::plot(("field_prof", slices_for, cur_prof_ax, q as u8)).height(chart_h),
                            );
                            let resp = plot.show(ui, |pu| {
                                let mut hv = Hover::begin(pu, None);
                                hv.line(
                                    pu,
                                    q.label(&us.shown, false),
                                    theme::series_line(0, dark),
                                    1.8,
                                    LineStyle::Solid,
                                    unit_short,
                                    prof_pts,
                                );
                                hv
                            });
                            resp.inner.paint(ui, &resp.transform, ax_name, "m");
                            viewkit::axis_chips(
                                ui,
                                &resp.response,
                                &resp.transform,
                                Some((ax_name, "m")),
                                Some(("", unit_short)),
                            );
                        },
                    );
                    *profile_axis = next_prof_ax;
                };

                let render_sweep_card = |hist_cache: &mut Option<(u64, Vec<egui_plot::Bar>)>, ui: &mut egui::Ui| {
                    let unit_badge = (!unit_short.is_empty()).then_some(unit_short);
                    if f.freqs.len() > 1
                        && let Some(sw) = freq_sweep_ref
                    {
                        let cur_x = if !ax_unit.is_empty() { ax_sel.v(f.freqs[cur_freq_idx]) } else { f.freqs[cur_freq_idx] };
                        let cur_txt = fmt_axis_val(f.freqs[cur_freq_idx], cur_freq_idx, ax_label, ax_unit, &ax_sel);
                        let card_title = format!("Field extrema vs {ax_lower}");
                        viewkit::chart_card(
                            ui,
                            &card_title,
                            unit_badge,
                            |ui| {
                                ui.label(
                                    RichText::new(cur_txt)
                                        .monospace()
                                        .size(theme::FONT_MIN)
                                        .color(theme::ink_muted(dark)),
                                );
                            },
                            |ui| {
                                let plot = viewkit::with_legend(
                                    ui,
                                    viewkit::plot(("field_freq_sweep", &slices_for_snap, q as u8, ax_label, ax_unit_shown))
                                        .height(chart_h),
                                );
                                let resp = plot.show(ui, |pu| {
                                    let mut hv = Hover::begin(pu, None);
                                    hv.line(
                                        pu,
                                        "Peak",
                                        theme::series_line(0, dark),
                                        1.8,
                                        LineStyle::Solid,
                                        unit_short,
                                        sw.peak.clone(),
                                    );
                                    hv.line(
                                        pu,
                                        "Mean",
                                        theme::series_line(1, dark),
                                        1.8,
                                        LineStyle::dashed_dense(),
                                        unit_short,
                                        sw.mean.clone(),
                                    );
                                    hv
                                });
                                viewkit::now_line_themed(ui, &resp.transform, cur_x);
                                resp.inner.paint(ui, &resp.transform, ax_short, ax_unit_shown);
                                viewkit::axis_chips(
                                    ui,
                                    &resp.response,
                                    &resp.transform,
                                    Some((ax_lower.as_str(), ax_unit_shown)),
                                    Some(("", unit_short)),
                                );
                            },
                        );
                    } else {
                        // Single-frequency field value histogram
                        if hist_cache.as_ref().is_none_or(|c| c.0 != dkey) {
                            *hist_cache = Some((dkey, build_value_histogram(sv, used, 24)));
                        }
                        let bars = hist_cache.as_ref().map(|c| c.1.clone()).unwrap_or_default();
                        viewkit::chart_card(
                            ui,
                            "Field value distribution",
                            unit_badge,
                            |ui| {
                                ui.label(
                                    RichText::new(format!("{stat_n} samples"))
                                        .size(theme::FONT_MIN)
                                        .color(theme::ink_muted(dark)),
                                );
                            },
                            |ui| {
                                let plot = viewkit::plot(("field_hist", &slices_for_snap, q as u8)).height(chart_h);
                                let resp = plot.show(ui, |pu| {
                                    if !bars.is_empty() {
                                        let chart =
                                            BarChart::new("Samples", bars).color(theme::series_line(0, dark));
                                        pu.bar_chart(chart);
                                    }
                                });
                                viewkit::axis_chips(
                                    ui,
                                    &resp.response,
                                    &resp.transform,
                                    Some(("", unit_short)),
                                    Some(("count", "")),
                                );
                            },
                        );
                    }
                };

                viewer_layout::split_horizontal(
                    ui,
                    "fields",
                    "main",
                    avail_w,
                    760.0,
                    0.50,
                    260.0,
                    260.0,
                    vis_prof,
                    vis_sum,
                    |ui, w| {
                        ui.set_min_width(w);
                        ui.set_max_width(w);
                        render_profile_card(&mut profile_axis_loc, &mut profile_cache_loc, ui);
                    },
                    |ui, w| {
                        ui.set_min_width(w);
                        ui.set_max_width(w);
                        render_sweep_card(&mut hist_cache_loc, ui);
                    },
                );
                if vis_prof || vis_sum {
                    viewer_layout::resize_height_handle(ui, "fields", "main", chart_h, 260.0, 140.0, 680.0);
                }
                self.profile_axis = profile_axis_loc;
                self.profile_cache = profile_cache_loc;
                self.hist_cache = hist_cache_loc;
                self.data = Some(d);
            });
        });
    }
}

/// Builds a binned 1D profile along `axis` (0/1/2) from active field vertices.
fn build_axis_profile(verts: &[[f64; 3]], sv: &[f64], used: &[bool], axis: usize, bins: usize) -> Vec<[f64; 2]> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (p, (&v, &u)) in verts.iter().zip(sv.iter().zip(used.iter())) {
        if u && v.is_finite() {
            lo = lo.min(p[axis]);
            hi = hi.max(p[axis]);
        }
    }
    let span = hi - lo;
    if !(span.is_finite() && span > 1e-12) {
        return Vec::new();
    }
    let mut sums = vec![0.0f64; bins];
    let mut cnts = vec![0usize; bins];
    for (p, (&v, &u)) in verts.iter().zip(sv.iter().zip(used.iter())) {
        if u && v.is_finite() {
            let b = (((p[axis] - lo) / span * (bins - 1) as f64).round() as isize).clamp(0, (bins - 1) as isize) as usize;
            sums[b] += v;
            cnts[b] += 1;
        }
    }
    let mut out = Vec::with_capacity(bins);
    for b in 0..bins {
        if cnts[b] > 0 {
            let x = lo + (b as f64 / (bins - 1).max(1) as f64) * span;
            out.push([x, sums[b] / cnts[b] as f64]);
        }
    }
    out
}

/// Computes cached peak and mean field values across every sweep point of `f`.
fn build_freq_sweep_cache(
    key: u64,
    f: &FieldResult,
    q: Quantity,
    scale: f64,
    ax_unit: &str,
    ax_sel: &UnitSel,
) -> FreqSweepCache {
    let mut peak = Vec::with_capacity(f.freqs.len());
    let mut mean = Vec::with_capacity(f.freqs.len());
    for (k, &fr) in f.freqs.iter().enumerate() {
        let Some(vals) = f.values.get(k) else { continue };
        let mut p_max = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for &v in vals {
            if v[0].is_finite() && v[1].is_finite() {
                let y = q.value(v, 0.0, false) * scale;
                if y.is_finite() {
                    p_max = p_max.max(y);
                    sum += y;
                    n += 1;
                }
            }
        }
        if n > 0 {
            let fx = if !ax_unit.is_empty() { ax_sel.v(fr) } else { fr };
            peak.push([fx, p_max]);
            mean.push([fx, sum / n as f64]);
        }
    }
    FreqSweepCache { key, peak, mean }
}

/// Builds a histogram of finite field values for single-frequency inspection.
fn build_value_histogram(sv: &[f64], used: &[bool], n_bins: usize) -> Vec<Bar> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (&v, &u) in sv.iter().zip(used.iter()) {
        if u && v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let span = hi - lo;
    if !(span.is_finite() && span > 1e-12) {
        return Vec::new();
    }
    let bins = n_bins.max(4);
    let mut counts = vec![0usize; bins];
    for (&v, &u) in sv.iter().zip(used.iter()) {
        if u && v.is_finite() {
            let idx = (((v - lo) / span * bins as f64).floor() as isize).clamp(0, (bins - 1) as isize) as usize;
            counts[idx] += 1;
        }
    }
    let bw = span / bins as f64;
    counts
        .into_iter()
        .enumerate()
        .map(|(i, c)| Bar::new(lo + (i as f64 + 0.5) * bw, c as f64).width(bw * 0.88))
        .collect()
}

