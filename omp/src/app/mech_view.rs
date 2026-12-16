//! Mechanics view: the mechanical system on the model-map layout as a schematic of its parts.
//! Shafts turn with their angle, springs stretch and compress with their deflection (zigzag
//! length) next to a dashpot, gears spin with the shafts they connect (toothed pitch outlines with the
//! tooth counts, belts wrapped around pulleys, planetary sets, motors with housing and rotor; the
//! "drivetrain detail" option), clutches close with their
//! engagement, sources and loads carry torque / force arrows. The connections carry the POWER
//! flow: line width ∝ √|P|, dots moving in the direction of the energy transfer. The tree lists every
//! part as a collapsible node with its quantities (recorded channels such as reaction forces of joints,
//! speed / acceleration of bodies and shafts, forces of springs, torque of sources, and the absorbed
//! power) nested under it; the checked ones are shown below by study kind:
//! - transient: traces, one plot per unit, with the shown frame marked;
//! - static equilibrium: the schematic at the initial or equilibrium state and a value table with bars;
//! - modal: the schematic of the base (undeformed / pre-loaded) state, its values and the mode table;
//! - frequency response: the frame slider sweeps the frequency; parts with checked quantities get a ring
//!   colored by their response amplitude, and the panel shows Bode and Nyquist plots (amplitude and phase
//!   of the channels, optionally as a transfer function against a reference quantity).

use super::icons;
use super::theme;
use super::viewkit::{
    self, Cam, FreqCurve, QSel, Qty, StatRow, Trace, UnitSel, along, arrow, fmt_unit, fmt2, legend, mix, poly_dist,
    poly_len, rot, tip,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use omp::mechviz::glyph::{self, Glyph, GlyphKind, Side, Tone};
use omp::mechviz::teeth;
use omp::mechviz::{MechGeo, MechViz};
use omp::run::CaseResult;
use std::f32::consts::{PI, TAU};

const DOT_GAP: f32 = 16.0;
const DOT_TRAVEL: f32 = 12.0;

struct Cache {
    key: (usize, usize, usize, usize),
    p_max: f32,
    /// per frame and link: dot displacement [gaps]
    phase: Vec<Vec<f32>>,
    /// largest |deflection| of every spring, largest |speed| of every shaft, largest |v| of bodies
    defl_max: Vec<f32>,
    w_max: Vec<f32>,
    f_max: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FTab {
    Bode,
    Nyquist,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PTab {
    Quantities,
    Energy,
}

pub struct MechView {
    qs: QSel,
    ftab: FTab,
    ptab: PTab,
    /// reference quantity of the frequency-domain transfer functions: (part, channel)
    ref_sel: Option<(usize, String)>,
    pub flows: bool,
    pub dots: bool,
    pub labels: bool,
    pub values: bool,
    pub panel: bool,
    /// detailed drivetrain glyphs: toothed gears with the tooth counts, belt around the pulleys,
    /// planetary sets, motors with housing and rotor
    pub detail: bool,
    pub sel: Option<usize>,
    cam: Cam,
    cache: Option<Cache>,
}

impl Default for MechView {
    fn default() -> Self {
        MechView {
            qs: QSel::default(),
            ftab: FTab::Bode,
            ptab: PTab::Quantities,
            ref_sel: None,
            flows: true,
            dots: true,
            labels: true,
            values: true,
            panel: true,
            detail: true,
            sel: None,
            cam: Cam::default(),
            cache: None,
        }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    // CFD objects alone (a domain with immersed bodies, no Chrono part) make no mechanical schematic
    r.mech.as_ref().is_some_and(|m| {
        m.layout.comps.iter().any(|g| !omp::library::is_kind_family(&g.kind, "cfd")) && !m.energy.is_empty()
    })
}

/// Frame times of the schematic states; of a frequency response the swept frequencies.
pub fn times(r: &CaseResult) -> Vec<f64> {
    match (r.kind, &r.mech) {
        (omp::model::StudyKind::Frequency, Some(mv)) => freqs(r, mv).unwrap_or_else(|| r.time.clone()),
        _ => r.time.clone(),
    }
}

/// Frequencies of the spectra of the mechanical parts (None: no frequency response of them).
fn freqs(r: &CaseResult, mv: &MechViz) -> Option<Vec<f64>> {
    r.spectra
        .iter()
        .find(|s| {
            !s.freq.is_empty() && mv.layout.comps.iter().any(|g| g.name == s.comp) && s.name.ends_with(" amplitude")
        })
        .map(|s| s.freq.clone())
}

/// Complex response (frequencies, `[re, im]`) of channel `key` of part `g`: from its amplitude and phase spectra.
fn freq_series(r: &CaseResult, g: &MechGeo, key: &str) -> Option<(Vec<f64>, Vec<[f64; 2]>)> {
    let find = |n: String| r.spectra.iter().find(|s| s.comp == g.name && s.name == n);
    let (a, p) = (find(format!("{key} amplitude"))?, find(format!("{key} phase"))?);
    let z = a.data.iter().zip(&p.data).map(|(a, p)| [a * p.to_radians().cos(), a * p.to_radians().sin()]).collect();
    Some((a.freq.clone(), z))
}

fn ch(r: &CaseResult, g: &MechGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    r.data.get(i).and_then(|d| d.get(k)).map(|v| *v as f32).filter(|v| v.is_finite())
}

fn ch_max(r: &CaseResult, g: &MechGeo, name: &str) -> f32 {
    let Some(i) = g.ch.iter().find(|x| x.0 == name).map(|x| x.1) else { return 0.0 };
    r.data
        .get(i)
        .map(|d| d.iter().fold(0.0f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m }) as f32)
        .unwrap_or(0.0)
}

impl MechView {
    pub fn refit(&mut self) {
        self.cam.fitted = false;
        self.sel = None;
        self.qs.reset();
        self.ref_sel = None;
        self.ptab = PTab::Quantities;
        self.cache = None;
    }

    pub fn refit_view(&mut self) {
        self.cam.fitted = false;
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult, mv: &MechViz) {
        let key = (case, mv.energy.len(), mv.layout.comps.len(), mv.layout.links.len());
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let p_max = mv
            .flow
            .iter()
            .flat_map(|f| f.iter())
            .fold(0.0f32, |m, x| m.max(x.abs()))
            .max(mv.power.iter().flat_map(|f| f.iter()).fold(0.0f32, |m, x| m.max(x.abs())))
            .max(1e-9);
        let nl = mv.layout.links.len();
        let span = (r.time.last().copied().unwrap_or(1.0) - r.time[0]).max(1e-12) as f32;
        let a = |p: f32| p.signum() * (p.abs() / p_max).sqrt();
        let mut phase: Vec<Vec<f32>> = Vec::with_capacity(mv.flow.len());
        for (k, f) in mv.flow.iter().enumerate() {
            if k == 0 {
                phase.push(vec![0.0; nl]);
                continue;
            }
            let dt = (r.time[k] - r.time[k - 1]) as f32;
            let row: Vec<f32> = (0..nl)
                .map(|l| {
                    phase[k - 1][l]
                        + DOT_TRAVEL
                            * 0.5
                            * (a(f.get(l).copied().unwrap_or(0.0)) + a(mv.flow[k - 1].get(l).copied().unwrap_or(0.0)))
                            * dt
                            / span
                })
                .collect();
            phase.push(row);
        }
        let defl_max = mv
            .layout
            .comps
            .iter()
            .map(|g| {
                ch_max(r, g, "deflection")
                    .max(ch_max(r, g, "angle"))
                    .max(ch_max(r, g, "twist angle"))
                    .max(ch_max(r, g, "lift"))
                    .max(ch_max(r, g, "compression"))
            })
            .collect();
        let w_max = mv.layout.comps.iter().map(|g| ch_max(r, g, "speed").max(ch_max(r, g, "speed |v|"))).collect();
        let f_max = mv
            .layout
            .comps
            .iter()
            .map(|g| {
                ch_max(r, g, "applied force")
                    .max(ch_max(r, g, "motor torque"))
                    .max(ch_max(r, g, "applied torque"))
                    .max(ch_max(r, g, "torque"))
                    .max(ch_max(r, g, "force"))
                    .max(ch_max(r, g, "contact force"))
            })
            .fold(0.0, f32::max)
            .max(1e-9);
        // the part exchanging most power is shown until another one is picked (without power flow: the first body or joint)
        if self.sel.is_none() {
            let nc = mv.layout.comps.len();
            let peak =
                |c: usize| mv.power.iter().map(|p| p.get(c).copied().unwrap_or(0.0).abs()).fold(0.0f32, f32::max);
            let best = (0..nc)
                .filter(|c| !matches!(mv.layout.comps[*c].role.as_str(), "ground" | "body"))
                .max_by(|a, b| peak(*a).partial_cmp(&peak(*b)).unwrap_or(std::cmp::Ordering::Equal));
            self.sel =
                best.filter(|c| peak(*c) > 1e-12).or_else(|| (0..nc).find(|c| mv.layout.comps[*c].role != "ground"));
        }
        self.cache = Some(Cache { key, p_max, phase, defl_max, w_max, f_max });
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(m) = &r.mech else { return };
        ui.label(RichText::new("Display").strong());
        ui.checkbox(&mut self.flows, "power flow on the connections")
            .on_hover_text("Line width ∝ √|P| of the power carried, arrow in the direction of the energy transfer");
        ui.checkbox(&mut self.dots, "energy dots").on_hover_text("Dots moving with the power flow (speed ∝ √|P|)");
        ui.checkbox(&mut self.labels, "labels");
        ui.checkbox(&mut self.values, "values").on_hover_text("Angle / deflection / speed next to the parts");
        ui.checkbox(&mut self.panel, "plots of the checked quantities");
        ui.checkbox(&mut self.detail, "drivetrain detail").on_hover_text("Toothed gears with tooth counts, belt wrapped around the pulleys, planetary sets (sun, planets, ring, carrier) and motors with housing and rotor, turning with the recorded angles");
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Components").strong());
            if !self.qs.is_empty() && ui.small_button("Clear").on_hover_text("Uncheck all plotted quantities").clicked()
            {
                self.qs.clear_all();
            }
        });
        let freq = r.kind == omp::model::StudyKind::Frequency && freqs(r, m).is_some();
        if let Some(ci) = self.sel.filter(|c| *c < m.layout.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, m, ci, freq));
        }
        self.qs.track(self.sel);
        self.qs.begin_tree(m.energy.len().max(r.time.len()).max(r.spectra.first().map_or(0, |s| s.data.len())));
        for (i, g) in m.layout.comps.iter().enumerate().filter(|(_, g)| g.role != "ground") {
            if self.qs.node(ui, i, &format!("{} — {}", g.name, g.kind), self.sel == Some(i), &|| qtys(r, m, i, freq))
            {
                self.sel = Some(i);
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = Some(ci);
        }
        ui.separator();
        ui.label(
            RichText::new(
                "Each part absorbs power (inertias J·ω·ω̇, springs −F·v̇, dampers and clutches their dissipation) or delivers it (sources); the rest goes to the rigid bodies. The power is routed along a spanning tree of the connections. Click a part (or open its node) and tick quantities to plot them, hover for values.",
            )
            .small()
            .weak(),
        );
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(mv) = &r.mech else { return };
        if !has_data(r) {
            viewkit::empty_state(
                ui,
                icons::ui::PHYS_MECHANICS,
                "No mechanical states stored",
                "Run a mechanical simulation with bodies, shafts, springs, gears, or joints to inspect the schematic and power flow.",
            );
            return;
        }
        self.ensure_cache(case, r, mv);
        // frequency response: `k` indexes the swept frequencies and the schematic shows the base state
        let fr = if r.kind == omp::model::StudyKind::Frequency { freqs(r, mv) } else { None };
        let kf = fr.as_ref().and_then(|f| (!f.is_empty()).then(|| k.min(f.len() - 1)));
        let k = if kf.is_some() { 0 } else { k.min(mv.energy.len() - 1) };
        if let Some(ci) = self.sel.filter(|c| *c < mv.layout.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, mv, ci, kf.is_some()));
        }
        let lay = &mv.layout;
        let cache = self.cache.as_ref().unwrap();
        let panel_h = if self.panel {
            (ui.available_height() * if self.ftab_active(r) { 0.5 } else { 0.36 }).clamp(170.0, 440.0)
        } else {
            0.0
        };
        let avail = ui.available_size() - Vec2::new(0.0, panel_h + if panel_h > 0.0 { 6.0 } else { 0.0 });
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(200.0, 160.0)), Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        self.cam.handle(ui, &resp, lay.lo, lay.hi, if kf.is_some() { 110.0 } else { 20.0 });
        let (zoom, pan, origin) = (self.cam.zoom, self.cam.pan, rect.min);
        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
        let painter = painter.with_clip_rect(rect);
        let pointer = resp.hover_pos();
        let small = FontId::proportional((10.5 * zoom.sqrt()).clamp(10.5, 13.0));
        let font = FontId::proportional((11.5 * zoom.sqrt()).clamp(theme::FONT_MIN, 15.0));
        let mut tips: Vec<(f32, String)> = vec![];
        let flow = mv.flow.get(k).cloned().unwrap_or_default();
        let power = mv.power.get(k).cloned().unwrap_or_default();
        let ui_ctx = ui.ctx().clone();
        let p_sel = UnitSel::get(&ui_ctx, "W");
        let shaft_col = theme::warn(dark);
        let frame_col = theme::accent(dark);
        let deliver_col = theme::error(dark);
        let absorb_col = theme::accent(dark);
        let sel_col = theme::iface_active(dark);

        // ------------------------------------------------------------ connections with power flow
        for (li, l) in lay.links.iter().enumerate() {
            let pts: Vec<Pos2> = l.pts.iter().map(|p| to(*p)).collect();
            let p = flow.get(li).copied().unwrap_or(0.0);
            let a = (p.abs() / cache.p_max).sqrt().min(1.0);
            let base = if l.shaft { shaft_col } else { frame_col };
            let (wd, col) = if self.flows && a > 0.02 {
                ((1.6 + 7.0 * a) * zoom.sqrt().min(1.6), mix(wall, base, 0.35 + 0.65 * a))
            } else {
                ((1.4 * zoom.sqrt()).max(1.0), wall.gamma_multiply(0.55))
            };
            painter.add(Shape::line(pts.clone(), Stroke::new(wd, col)));
            if self.flows && a > 0.02 && pts.len() >= 2 {
                let len = poly_len(&pts);
                // direction mark at the middle
                let (mid, t) = along(&pts, len * 0.5);
                let dir = if p >= 0.0 { t } else { -t };
                arrow(
                    &painter,
                    mid - dir * 7.0 * zoom.sqrt(),
                    mid + dir * 7.0 * zoom.sqrt(),
                    if dark { Color32::WHITE } else { Color32::BLACK },
                    1.6,
                    8.0 * zoom.sqrt(),
                );
                if self.dots {
                    let gap = (DOT_GAP * zoom).max(10.0);
                    let n = (len / gap).floor() as i32;
                    let off = cache.phase.get(k).and_then(|f| f.get(li)).copied().unwrap_or(0.0).rem_euclid(1.0);
                    for j in 0..=n {
                        let s = (j as f32 + off) * gap;
                        if s <= len {
                            let (q, _) = along(&pts, s);
                            painter.circle_filled(
                                q,
                                (1.3 + 1.5 * a) * zoom.sqrt(),
                                if dark { Color32::WHITE } else { Color32::from_gray(30) },
                            );
                        }
                    }
                }
            }
            let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
            if d < 6.0 {
                let (na, nb) = (&lay.comps[l.a.0].name, &lay.comps[l.b.0].name);
                let (from, tow) = if p >= 0.0 { (na, nb) } else { (nb, na) };
                tips.push((
                    d + 4.0,
                    format!(
                        "{na}.{} – {nb}.{}\npower {}  {from} → {tow}\n{}",
                        lay.comps[l.a.0].pins[l.a.1].name,
                        lay.comps[l.b.0].pins[l.b.1].name,
                        fmt_unit(p_sel.v(p.abs() as f64), &p_sel.shown),
                        if l.shaft { "rotational (shaft) connection" } else { "frame connection" }
                    ),
                ));
            }
        }

        // ------------------------------------------------------------ components
        let ctx = Ctx { p: &painter, zoom, dark, tc, wall, font: font.clone(), small: small.clone() };
        let angles = lay.comps.iter().any(|g| g.role == "gear").then(|| derive_angles(r, mv, k));
        let mut hit: Option<(usize, f32)> = None;
        for (ci, g) in lay.comps.iter().enumerate() {
            self.draw_comp(&ctx, r, mv, cache, ci, g, k, angles.as_deref(), &to);
            let c = to(g.pos);
            let box_ = Rect::from_center_size(c, Vec2::new(g.size[0], g.size[1]) * zoom);
            if self.sel == Some(ci) {
                painter.rect_stroke(
                    box_.expand(2.0),
                    CornerRadius::same(6),
                    Stroke::new(1.8, sel_col),
                    StrokeKind::Outside,
                );
            }
            // frequency response: ring colored by the amplitude of the checked quantities at this frequency
            if let Some(f) = kf
                && let Some(a) = self.response_level(r, g, ci, f)
            {
                painter.rect_stroke(
                    box_.expand(5.0),
                    CornerRadius::same(8),
                    Stroke::new(2.0 + 4.0 * a, mix(theme::accent(dark), theme::error(dark), a)),
                    StrokeKind::Outside,
                );
            }
            if let Some(p) = pointer
                && box_.contains(p)
            {
                let d = (p - c).length();
                if hit.is_none_or(|h| d < h.1) {
                    hit = Some((ci, d));
                }
            }
            // power badge: delivering (red) or absorbing (blue) as a dot growing with √|P|
            let pw = power.get(ci).copied().unwrap_or(0.0);
            let a = (pw.abs() / cache.p_max).sqrt().min(1.0);
            if self.flows && a > 0.03 && g.role != "ground" {
                let col = if pw < 0.0 { deliver_col } else { absorb_col };
                painter.circle_filled(
                    box_.right_top() + Vec2::new(-4.0, 4.0),
                    (3.0 + 5.0 * a) * zoom.sqrt(),
                    col.gamma_multiply(0.9),
                );
            }
            if self.labels {
                let mut t = g.name.clone();
                if self.values {
                    t += &value_text(&ui_ctx, r, g, k);
                }
                let gl = painter.layout_no_wrap(t, small.clone(), tc);
                let pos = Pos2::new(c.x, box_.top() - 2.0);
                let rr = Align2::CENTER_BOTTOM.anchor_size(pos, gl.size());
                painter.rect_filled(rr.expand(2.0), CornerRadius::same(3), theme::scrim_fill(dark));
                painter.galley(rr.min, gl, tc);
            }
        }
        if let Some((ci, _)) = hit {
            let g = &lay.comps[ci];
            let mut s = format!("{}  ({})", g.name, g.kind);
            let pw = power.get(ci).copied().unwrap_or(0.0);
            if !matches!(g.role.as_str(), "ground" | "joint" | "other") || pw != 0.0 {
                s += &format!(
                    "\npower {} ({})",
                    fmt_unit(p_sel.v(pw.abs() as f64), &p_sel.shown),
                    if pw < 0.0 { "delivers" } else { "absorbs" }
                );
            }
            let mut base_lines = vec![];
            for (n, i) in g.ch.iter().take(14) {
                if let Some(v) = r.data.get(*i).and_then(|d| d.get(k)) {
                    let us = UnitSel::get(&ui_ctx, &r.channels[*i].unit);
                    base_lines.push(format!("{n}: {}", fmt_unit(us.v(*v), &us.shown)));
                }
            }
            if kf.is_some() && !base_lines.is_empty() {
                s += "\nbase state:";
            }
            for line in base_lines {
                s += &format!("\n  {line}");
            }
            if let Some(f) = kf {
                let mut ph_lines = vec![];
                for (n, _) in g.ch.iter().take(14) {
                    if let Some((_, z)) = freq_series(r, g, n)
                        && let Some(zf) = z.get(f)
                    {
                        let u = unit_of(r, g, n);
                        let us = UnitSel::get(&ui_ctx, &u);
                        ph_lines.push(format!(
                            "{n}: {}",
                            viewkit::phasor_text([(zf[0] * us.a) as f32, (zf[1] * us.a) as f32], &us.shown)
                        ));
                    }
                }
                if !ph_lines.is_empty() {
                    s += "\nharmonic phasor:";
                    for line in ph_lines {
                        s += &format!("\n  {line}");
                    }
                }
            }
            tips.push((0.0, s));
            if resp.clicked() {
                self.sel = Some(ci);
            }
        } else if resp.clicked() && tips.is_empty() {
            self.sel = None;
        }
        let hz_sel = UnitSel::get(&ui_ctx, "Hz");
        let title = match (r.kind, kf) {
            (_, Some(f)) => {
                let fv = fr.as_ref().and_then(|x| x.get(f).copied()).unwrap_or(0.0);
                format!(
                    "{} · f = {} (base state shown; ring = response amplitude)",
                    r.case_name,
                    fmt_unit(hz_sel.v(fv), &hz_sel.shown)
                )
            }
            (omp::model::StudyKind::Static, _) => format!("{} · {}", r.case_name, super::results::static_caption(r, k)),
            (omp::model::StudyKind::Modal, _) => {
                format!("{} · base state (modal study, mode shapes in the Modes tab)", r.case_name)
            }
            _ => format!("{} · t = {}", r.case_name, r.time.get(k).copied().map(viewkit::fmt_time).unwrap_or_default()),
        };
        // Clamp title away from top-right response colorbar when present
        let title_pos = rect.left_top() + Vec2::new(10.0, 8.0);
        let right_reserve = if kf.is_some() { 132.0 } else { 16.0 };
        let max_tw = (rect.width() - right_reserve - 14.0).max(60.0);
        let title_font = FontId::proportional(13.0);
        let mut title_g = painter.layout_no_wrap(title.clone(), title_font.clone(), tc);
        if title_g.size().x > max_tw {
            let mut short = title;
            while !short.is_empty() {
                short.pop();
                let cand = painter.layout_no_wrap(format!("{short}…"), title_font.clone(), tc);
                if cand.size().x <= max_tw || short.len() <= 6 {
                    title_g = cand;
                    break;
                }
            }
        }
        painter.galley(title_pos, title_g, tc);
        if kf.is_some() {
            legend(&painter, rect, "norm. |resp|", 0.0, 1.0, tc, &|a| mix(theme::accent(dark), theme::error(dark), a));
        }
        // Legend of the power marks inside a scrim pill, hidden when power flow overlay is off
        if self.flows {
            let leg_font = FontId::proportional(theme::FONT_MIN);
            let rows =
                [(deliver_col, "delivers power (source)"), (absorb_col, "absorbs power (storage / dissipation)")];
            let max_lw = rows
                .iter()
                .map(|(_, t)| painter.layout_no_wrap((*t).to_string(), leg_font.clone(), tc).size().x)
                .fold(0.0_f32, f32::max);
            let pill_w = (max_lw + 28.0).min(rect.width() - 16.0);
            let pill_h = 40.0;
            let pill = Rect::from_min_size(
                Pos2::new(rect.left() + 8.0, rect.bottom() - pill_h - 8.0),
                Vec2::new(pill_w, pill_h),
            );
            painter.rect_filled(pill, CornerRadius::same(theme::R_MD), theme::scrim_fill(dark));
            painter.rect_stroke(
                pill,
                CornerRadius::same(theme::R_MD),
                Stroke::new(1.0, theme::popover_stroke(dark)),
                StrokeKind::Inside,
            );
            for (i, (col, text)) in rows.iter().enumerate() {
                let cy = pill.top() + 12.0 + 16.0 * i as f32;
                painter.circle_filled(Pos2::new(pill.left() + 12.0, cy), 4.5, *col);
                painter.text(Pos2::new(pill.left() + 22.0, cy), Align2::LEFT_CENTER, *text, leg_font.clone(), tc);
            }
        }
        if let (Some(p), Some((_, t))) =
            (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)))
        {
            tip(&painter, rect, p, t, dark);
        }

        // ------------------------------------------------------------ quantities of the selected part
        if panel_h > 0.0 {
            ui.add_space(6.0);
            self.bottom_panel(ui, r, mv, k, kf, fr.as_deref(), panel_h);
        }
    }

    fn ftab_active(&self, r: &CaseResult) -> bool {
        r.kind == omp::model::StudyKind::Frequency && r.mech.as_ref().is_some_and(|m| freqs(r, m).is_some())
    }

    /// Largest amplitude of the checked quantities of part `ci` at frequency index `f`, relative to the
    /// maximum of each over the sweep (None: nothing checked).
    fn response_level(&self, r: &CaseResult, g: &MechGeo, ci: usize, f: usize) -> Option<f32> {
        let mut best: Option<f32> = None;
        for (c, key) in self.qs.items().iter().filter(|(c, _)| *c == ci) {
            let _ = c;
            let Some((_, z)) = freq_series(r, g, key) else { continue };
            let amp: Vec<f64> = z.iter().map(|z| z[0].hypot(z[1])).collect();
            let m = amp.iter().cloned().fold(0.0, f64::max);
            if m > 0.0 {
                best = Some(best.unwrap_or(0.0).max((amp.get(f).copied().unwrap_or(0.0) / m) as f32));
            }
        }
        best
    }

    /// The checked quantities below the schematic: traces (transient), value table and bars (static /
    /// modal base state) or Bode / Nyquist plots (frequency response; `kf` the shown frequency index).
    fn bottom_panel(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        mv: &MechViz,
        k: usize,
        kf: Option<usize>,
        fr: Option<&[f64]>,
        h: f32,
    ) {
        let nc = mv.layout.comps.len();
        let items: Vec<(usize, String)> = self.qs.items().iter().filter(|(c, _)| *c < nc).cloned().collect();
        let info = |ci: usize, key: &str| -> (String, Qty) {
            let q = qtys(r, mv, ci, kf.is_some())
                .into_iter()
                .find(|q| q.key == key)
                .unwrap_or_else(|| Qty::new(key, key, ""));
            (format!("{}: {}", mv.layout.comps[ci].name, q.name), q)
        };
        let dark = ui.visuals().dark_mode;
        if let Some(f) = fr {
            let now = f.get(kf.unwrap_or(0)).copied();
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.ftab, FTab::Bode, "Bode");
                ui.selectable_value(&mut self.ftab, FTab::Nyquist, "Nyquist");
                ui.separator();
                ui.label("reference");
                let cur = match &self.ref_sel {
                    Some((c, k)) if items.iter().any(|(ic, ik)| ic == c && ik == k) => info(*c, k).0,
                    _ => "none (absolute)".to_string(),
                };
                egui::ComboBox::from_id_salt("mech_ref")
                    .selected_text(cur)
                    .width(ui.available_width().clamp(120.0, 200.0))
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(self.ref_sel.is_none(), "none (absolute)").clicked() {
                            self.ref_sel = None;
                        }
                        for (c, key) in &items {
                            if ui
                                .selectable_label(self.ref_sel.as_ref() == Some(&(*c, key.clone())), info(*c, key).0)
                                .clicked()
                            {
                                self.ref_sel = Some((*c, key.clone()));
                            }
                        }
                    })
                    .response
                    .on_hover_text(
                        "Transfer function: every other checked quantity divided by the reference (output / input)",
                    );
            });
            let refz = self
                .ref_sel
                .as_ref()
                .filter(|(c, k)| items.iter().any(|(ic, ik)| ic == c && ik == k))
                .and_then(|(c, k)| freq_series(r, &mv.layout.comps[*c], k));
            let mut curves = vec![];
            for (n, (ci, key)) in items.iter().enumerate() {
                if self.ref_sel.as_ref() == Some(&(*ci, key.clone())) && refz.is_some() {
                    continue;
                }
                let Some((ff, z)) = freq_series(r, &mv.layout.comps[*ci], key) else { continue };
                let mut l = info(*ci, key).0;
                let z: Vec<[f64; 2]> = match &refz {
                    Some((_, rz)) => {
                        l += " / ref";
                        z.iter()
                            .zip(rz)
                            .map(|(a, b)| {
                                let d = b[0] * b[0] + b[1] * b[1];
                                if d > 1e-300 {
                                    [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]
                                } else {
                                    [0.0, 0.0]
                                }
                            })
                            .collect()
                    }
                    None => z,
                };
                let (f2, z2): (Vec<f64>, Vec<[f64; 2]>) = ff
                    .iter()
                    .zip(&z)
                    .filter(|(_, z)| z[0].is_finite() && z[1].is_finite())
                    .map(|(f, z)| (*f, *z))
                    .unzip();
                curves.push(FreqCurve { label: l, f: f2, z: z2, color: viewkit::pal_for(n, dark) });
            }
            let body = (h - 34.0).max(80.0);
            match self.ftab {
                FTab::Bode => viewkit::bode(ui, "mech_bode", &curves, now, body),
                FTab::Nyquist => {
                    let units: Vec<String> = items.iter().map(|(c, k)| info(*c, k).1.unit).collect();
                    let unit = if refz.is_none() && units.windows(2).all(|w| w[0] == w[1]) {
                        units.first().cloned().unwrap_or_default()
                    } else {
                        String::new()
                    };
                    viewkit::nyquist(ui, "mech_nyq", &curves, &unit, now, ui.available_width().min(body * 1.6), body);
                }
            }
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.ptab, PTab::Quantities, "Quantities");
            ui.selectable_value(&mut self.ptab, PTab::Energy, "System Energy");
        });
        let body = (h - 28.0).max(80.0);
        if self.ptab == PTab::Energy {
            self.energy_panel(ui, r, mv, k, body);
            return;
        }
        match r.kind {
            omp::model::StudyKind::Static | omp::model::StudyKind::Modal | omp::model::StudyKind::Frequency => {
                let cols: &[&str] =
                    if r.kind == omp::model::StudyKind::Static { &["initial", "equilibrium"] } else { &["base state"] };
                let rows: Vec<StatRow> = items
                    .iter()
                    .enumerate()
                    .map(|(n, (ci, key))| {
                        let (l, q) = info(*ci, key);
                        StatRow {
                            label: l,
                            unit: q.unit,
                            vals: series(r, mv, *ci, key).iter().map(|p| p[1]).collect(),
                            color: viewkit::pal_for(n, dark),
                        }
                    })
                    .collect();
                if r.kind == omp::model::StudyKind::Modal && !r.modes.is_empty() {
                    let hz = UnitSel::get(ui.ctx(), "Hz");
                    let kg = UnitSel::get(ui.ctx(), "kg");
                    let draw_modes = |ui: &mut egui::Ui, mh: f32| {
                        egui::ScrollArea::both().id_salt("mech_modes").max_height(mh).show(ui, |ui| {
                            egui::Grid::new("mech_mode_grid").striped(true).spacing([10.0, 3.0]).show(ui, |ui| {
                                for hd in [
                                    "mode".to_string(),
                                    format!("f [{}]", hz.shown),
                                    "ζ".to_string(),
                                    format!("m_eff x [{}]", kg.shown),
                                    format!("m_eff y [{}]", kg.shown),
                                    format!("m_eff z [{}]", kg.shown),
                                ] {
                                    ui.label(RichText::new(hd).strong());
                                }
                                ui.end_row();
                                for (i, m) in r.modes.iter().enumerate() {
                                    ui.label(format!("{}", i + 1));
                                    ui.label(fmt2(hz.v(m.freq)));
                                    ui.label(fmt2(m.damping));
                                    for c in m.eff_mass {
                                        ui.label(fmt2(kg.v(c)));
                                    }
                                    ui.end_row();
                                }
                            });
                        });
                    };
                    if ui.available_width() < 560.0 {
                        viewkit::static_panel(ui, "mech_static", cols, &rows, (body * 0.5).max(90.0));
                        ui.add_space(4.0);
                        draw_modes(ui, (body * 0.45).max(80.0));
                    } else {
                        ui.horizontal_top(|ui| {
                            ui.allocate_ui(Vec2::new(ui.available_width() * 0.58, body), |ui| {
                                viewkit::static_panel(ui, "mech_static", cols, &rows, body - 6.0)
                            });
                            draw_modes(ui, body - 6.0);
                        });
                    }
                } else {
                    viewkit::static_panel(ui, "mech_static", cols, &rows, body - 6.0);
                }
            }
            _ => {
                let traces: Vec<Trace> = items
                    .iter()
                    .enumerate()
                    .map(|(n, (ci, key))| {
                        let (l, q) = info(*ci, key);
                        Trace { label: l, unit: q.unit, pts: series(r, mv, *ci, key), color: viewkit::pal_for(n, dark) }
                    })
                    .collect();
                viewkit::trace_plots(ui, "mech_trace", &traces, ("time", "s"), r.time.get(k).copied(), body - 4.0);
            }
        }
    }

    /// System Energy sub-panel visualizing [`MechViz::energy`]: body KE, shaft KE, gravitational PE,
    /// spring elastic energy, cumulative source work, cumulative dissipation, and contact count.
    fn energy_panel(&self, ui: &mut egui::Ui, r: &CaseResult, mv: &MechViz, k: usize, h: f32) {
        const LABELS: [(&str, &str); 7] = [
            ("body kinetic energy", "J"),
            ("shaft kinetic energy", "J"),
            ("gravitational potential energy", "J"),
            ("spring elastic energy", "J"),
            ("cumulative source work", "J"),
            ("cumulative dissipation", "J"),
            ("contact count", "contacts"),
        ];
        let dark = ui.visuals().dark_mode;
        if let Some(e) = mv.energy.get(k) {
            let j_sel = UnitSel::get(ui.ctx(), "J");
            ui.horizontal_wrapped(|ui| {
                for (idx, ((name, unit), val)) in LABELS.iter().zip(e.iter()).enumerate() {
                    let txt = if *unit == "J" {
                        format!("{name}: {}", fmt_unit(j_sel.v(*val as f64), &j_sel.shown))
                    } else {
                        format!("{name}: {}", fmt2(*val as f64))
                    };
                    ui.label(RichText::new(txt).small().color(viewkit::pal_text(idx, dark)));
                    if idx + 1 < LABELS.len() {
                        ui.label(RichText::new("·").small().weak());
                    }
                }
            });
        }
        let body = (h - 24.0).max(70.0);
        let single = r.kind != omp::model::StudyKind::Transient || mv.energy.len() <= 2 || r.time.len() <= 2;
        if single {
            let cols: &[&str] = if r.kind == omp::model::StudyKind::Static && mv.energy.len() >= 2 {
                &["initial", "equilibrium"]
            } else {
                &["base state"]
            };
            let rows: Vec<StatRow> = LABELS
                .iter()
                .enumerate()
                .map(|(j, (name, unit))| StatRow {
                    label: (*name).to_string(),
                    unit: if *unit == "contacts" { String::new() } else { (*unit).to_string() },
                    vals: mv.energy.iter().map(|e| e[j] as f64).collect(),
                    color: viewkit::pal_for(j, dark),
                })
                .collect();
            viewkit::static_panel(ui, "mech_energy_static", cols, &rows, body);
        } else {
            let n = mv.energy.len().min(r.time.len());
            let traces: Vec<Trace> = LABELS
                .iter()
                .enumerate()
                .map(|(j, (name, unit))| Trace {
                    label: (*name).to_string(),
                    unit: (*unit).to_string(),
                    pts: (0..n).map(|i| [r.time[i], mv.energy[i][j] as f64]).collect(),
                    color: viewkit::pal_for(j, dark),
                })
                .collect();
            viewkit::trace_plots(ui, "mech_energy", &traces, ("time", "s"), r.time.get(k).copied(), body);
        }
    }

    fn draw_comp(
        &self,
        ctx: &Ctx,
        r: &CaseResult,
        mv: &MechViz,
        cache: &Cache,
        ci: usize,
        g: &MechGeo,
        k: usize,
        angles: Option<&[Option<f32>]>,
        to: &dyn Fn([f32; 2]) -> Pos2,
    ) {
        let p = ctx.p;
        let z = ctx.zoom;
        let c = to(g.pos);
        let stroke = Stroke::new((1.8 * z.sqrt()).clamp(1.2, 3.4), ctx.tc);
        let v = |n: &str| ch(r, g, n, k);
        let pin_pos = |name: &str| g.pins.iter().find(|x| x.name == name).map(|x| to(x.pos));
        let fill = if ctx.dark { Color32::from_gray(44) } else { Color32::from_rgb(228, 232, 242) };
        let w_max = cache.w_max.get(ci).copied().unwrap_or(0.0);
        let defl_max = cache.defl_max.get(ci).copied().unwrap_or(0.0);
        let w_frac = |n: &str| -> f32 { (v(n).unwrap_or(0.0).abs() / w_max.max(1e-9)).clamp(0.0, 1.0) };
        let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * z;
        // leads from the center to every pin of the compact glyphs
        let leads = |from: Pos2, skip: &[&str]| {
            for pn in &g.pins {
                if skip.contains(&pn.name.as_str()) {
                    continue;
                }
                let q = to(pn.pos);
                p.line_segment([from, q], Stroke::new(1.2 * z.sqrt().max(1.0), ctx.wall.gamma_multiply(0.8)));
                p.circle_filled(q, 2.2 * z.sqrt(), ctx.wall);
            }
        };
        match g.role.as_str() {
            "ground" => {
                // hatched wall under the (top) pin
                let pin = g.pins.first().map(|x| (to(x.pos), x.dir)).unwrap_or((c, [0.0, -1.0]));
                let dir = Vec2::new(-pin.1[0], -pin.1[1]);
                let n = rot(dir);
                let a = pin.0 + dir * 4.0 * z;
                p.line_segment([pin.0, a], stroke);
                p.line_segment([a - n * 16.0 * z, a + n * 16.0 * z], stroke);
                for j in -3..=3 {
                    let q = a + n * (j as f32 * 5.0 * z);
                    p.line_segment([q, q + dir * 6.0 * z + n * 4.0 * z], Stroke::new(1.0, ctx.tc.gamma_multiply(0.8)));
                }
            }
            "shaft" => {
                let rad = 17.0 * z;
                let th = v("angle").unwrap_or(0.0);
                let a = w_frac("speed");
                leads(c, &[]);
                let w_col = theme::warn(ctx.dark);
                p.circle(c, rad, mix(fill, w_col, 0.15 + 0.6 * a), stroke);
                for j in 0..6 {
                    let ang = th + TAU * j as f32 / 6.0;
                    p.line_segment(
                        [
                            c + Vec2::new(ang.cos(), ang.sin()) * rad * 0.3,
                            c + Vec2::new(ang.cos(), ang.sin()) * rad * 0.92,
                        ],
                        Stroke::new(1.3, ctx.tc.gamma_multiply(0.8)),
                    );
                }
                p.circle_filled(c, rad * 0.16, ctx.tc);
                // speed arrow around the disk
                if let Some(w) = v("speed") {
                    let sgn = if w >= 0.0 { 1.0 } else { -1.0 };
                    let a0 = -0.6 * sgn;
                    let pts: Vec<Pos2> = (0..=10)
                        .map(|i| {
                            c + Vec2::new(
                                (a0 + sgn * 1.4 * i as f32 / 10.0).cos(),
                                -(a0 + sgn * 1.4 * i as f32 / 10.0).sin(),
                            ) * rad
                                * 1.22
                        })
                        .collect();
                    p.add(Shape::line(pts.clone(), Stroke::new(1.6, w_col)));
                    if let (Some(l), Some(b)) = (pts.last(), pts.get(pts.len().saturating_sub(2))) {
                        arrow(p, *b, *l, w_col, 1.6, 6.0 * z.sqrt());
                    }
                }
            }
            "body" => {
                let r_ = Rect::from_center_size(c, half * 1.5);
                let a = w_frac("speed |v|");
                let b_col = theme::accent(ctx.dark);
                leads(c, &[]);
                p.rect(r_, CornerRadius::same(5), mix(fill, b_col, 0.1 + 0.6 * a), stroke, StrokeKind::Inside);
                if let Some(s) = v("speed |v|") {
                    let l = (s / w_max.max(1e-9)).clamp(0.0, 1.0) * r_.width() * 0.4;
                    if l > 2.0 {
                        arrow(p, c - Vec2::new(l * 0.5, 0.0), c + Vec2::new(l * 0.5, 0.0), b_col, 2.0, 8.0 * z.sqrt());
                    }
                }
                p.text(
                    c + Vec2::new(0.0, half.y * 0.5),
                    Align2::CENTER_CENTER,
                    "m",
                    ctx.small.clone(),
                    ctx.tc.gamma_multiply(0.6),
                );
            }
            "spring" => {
                let (Some(pa), Some(pb)) = (pin_pos("A"), pin_pos("B")) else { return };
                let dv = pb - pa;
                let l = dv.length();
                let u = dv / l.max(1.0);
                let n = rot(u);
                let x = (v("deflection").unwrap_or(0.0) / defl_max.max(1e-9)).clamp(-1.0, 1.0);
                let col = if x > 0.0 {
                    mix(ctx.tc, theme::accent(ctx.dark), x.abs())
                } else {
                    mix(ctx.tc, theme::error(ctx.dark), x.abs())
                };
                // spring on one side: coil length follows the deflection
                let off = 9.0 * z;
                let cl = l * (0.55 + 0.3 * x);
                let (s0, s1) = (0.5 * (l - cl), 0.5 * (l + cl));
                let amp = (6.0 - 3.0 * x) * z;
                let mut pts = vec![pa + n * off, pa + n * off + u * s0];
                let nn = 9;
                for j in 0..nn {
                    let s = s0 + (j as f32 + 0.5) * cl / nn as f32;
                    pts.push(pa + n * off + u * s + n * (if j % 2 == 0 { amp } else { -amp }));
                }
                pts.push(pa + n * off + u * s1);
                pts.push(pb + n * off);
                p.add(Shape::line(pts, Stroke::new(stroke.width, col)));
                // dashpot on the other side: cylinder fixed to B, piston to A
                let dl = l * 0.5;
                let piston = (0.5 * (l - dl)) + dl * (0.5 + 0.35 * x);
                let o = -off;
                p.line_segment([pa + n * o, pa + n * o + u * piston], stroke);
                let cyl0 = 0.5 * (l + dl) - dl;
                let cyl = [
                    pa + n * (o + 5.0 * z) + u * (0.5 * l - 0.5 * dl),
                    pa + n * (o - 5.0 * z) + u * (0.5 * l - 0.5 * dl),
                ];
                let _ = (cyl0, cyl);
                let (c0, c1) = (0.5 * (l - dl), 0.5 * (l + dl));
                p.add(Shape::line(
                    vec![
                        pa + n * (o + 5.0 * z) + u * c1,
                        pa + n * (o + 5.0 * z) + u * c0,
                        pa + n * (o - 5.0 * z) + u * c0,
                        pa + n * (o - 5.0 * z) + u * c1,
                    ],
                    stroke,
                ));
                p.line_segment(
                    [pa + n * (o + 3.5 * z) + u * piston, pa + n * (o - 3.5 * z) + u * piston],
                    Stroke::new(stroke.width + 1.0, ctx.tc),
                );
                p.line_segment([pa + n * o + u * c1, pb + n * o], stroke);
                p.circle_filled(pa, 2.4 * z.sqrt(), ctx.wall);
                p.circle_filled(pb, 2.4 * z.sqrt(), ctx.wall);
            }
            "rspring" => {
                let rad = 15.0 * z;
                leads(c, &[]);
                p.circle(c, rad * 1.15, fill, Stroke::new(1.0, ctx.wall));
                // spiral spring
                let a = v("angle").or(v("twist angle")).unwrap_or(0.0);
                let pts: Vec<Pos2> = (0..60)
                    .map(|i| {
                        let s = i as f32 / 59.0;
                        let ang = s * 3.0 * TAU;
                        c + Vec2::new(ang.cos(), -ang.sin()) * rad * (0.15 + 0.7 * s)
                    })
                    .collect();
                p.add(Shape::line(pts, Stroke::new(stroke.width, ctx.tc.gamma_multiply(0.9))));
                let x = (a / defl_max.max(1e-9)).clamp(-1.0, 1.0);
                let ang = 1.2 * x + PI * 0.5;
                arrow(
                    p,
                    c,
                    c + Vec2::new(ang.cos(), -ang.sin()) * rad * 1.1,
                    if x >= 0.0 { theme::accent(ctx.dark) } else { theme::error(ctx.dark) },
                    2.0,
                    7.0 * z.sqrt(),
                );
            }
            "gear" => {
                leads(c, &[]);
                if let Some(ang) = angles {
                    if g.kind == "planetary" {
                        draw_planetary(ctx, mv, ci, g, ang, c, stroke, self.detail);
                    } else {
                        draw_gear_pair(ctx, mv, ci, g, ang, c, stroke, self.detail);
                    }
                }
            }
            "clutch" => {
                leads(c, &[]);
                let eng =
                    v("engagement").map(|e| e.clamp(0.0, 1.0)).unwrap_or(if g.kind == "freewheel" { 1.0 } else { 0.5 });
                let gap = (1.0 - eng) * 9.0 * z + 1.5;
                let hh = half.y * 0.7;
                let hot = v("dissipated power")
                    .map(|d| (d.abs() / ch_max(r, g, "dissipated power").max(1e-9)).clamp(0.0, 1.0))
                    .unwrap_or(0.0);
                for s in [-1.0f32, 1.0] {
                    let r_ = Rect::from_center_size(
                        c + Vec2::new(s * (gap * 0.5 + 3.0 * z), 0.0),
                        Vec2::new(6.0 * z, hh * 2.0),
                    );
                    p.rect(
                        r_,
                        CornerRadius::same(2),
                        mix(fill, theme::error(ctx.dark), hot),
                        stroke,
                        StrokeKind::Inside,
                    );
                }
                p.text(
                    c + Vec2::new(0.0, hh + 8.0 * z),
                    Align2::CENTER_CENTER,
                    g.kind.as_str(),
                    ctx.small.clone(),
                    ctx.tc.gamma_multiply(0.7),
                );
            }
            "source" | "load" => {
                leads(c, &[]);
                let rad = 15.0 * z;
                let orange = theme::series_line(1, ctx.dark);
                let arrow_col = theme::warn(ctx.dark);
                let rotary = matches!(
                    g.kind.as_str(),
                    "motor_rot" | "motor_speed" | "motor_angle" | "motor_driveline" | "engine"
                );
                let linear = matches!(
                    g.kind.as_str(),
                    "motor_lin" | "lin_actuator" | "hydraulic_actuator" | "motor_driveline_lin"
                );
                if self.detail && rotary {
                    // stator housing with end bells, rotor disc with spokes turning with the recorded angle
                    let hb = Rect::from_center_size(c, Vec2::new(rad * 2.6, rad * 2.1));
                    p.rect(hb, CornerRadius::same(4), mix(fill, orange, 0.12), stroke, StrokeKind::Inside);
                    for s in [-1.0f32, 1.0] {
                        let x = c.x + s * rad * 1.05;
                        p.line_segment(
                            [Pos2::new(x, hb.top() + 2.0), Pos2::new(x, hb.bottom() - 2.0)],
                            Stroke::new(1.0, ctx.wall),
                        );
                    }
                    let th = ch(r, g, "angle", k).unwrap_or(0.0);
                    p.circle(c, rad * 0.62, mix(fill, orange, 0.3), Stroke::new(1.2, ctx.tc.gamma_multiply(0.85)));
                    for j in 0..3 {
                        let a0 = th + TAU * j as f32 / 3.0;
                        p.line_segment(
                            [c, c + Vec2::new(a0.cos(), -a0.sin()) * rad * 0.6],
                            Stroke::new(1.4, ctx.tc.gamma_multiply(0.85)),
                        );
                    }
                    p.circle_filled(c, rad * 0.14, ctx.tc);
                } else if self.detail && linear {
                    // cylinder housing with a rod that extends with the recorded position
                    let hb = Rect::from_center_size(c - Vec2::new(rad * 0.55, 0.0), Vec2::new(rad * 1.7, rad * 1.1));
                    p.rect(hb, CornerRadius::same(2), mix(fill, orange, 0.12), stroke, StrokeKind::Inside);
                    let frac =
                        v("position").map(|x| (x / ch_max(r, g, "position").max(1e-9)).clamp(-1.0, 1.0)).unwrap_or(0.0);
                    let tip = Pos2::new(hb.right() + rad * (0.5 + 0.5 * frac), c.y);
                    p.line_segment([Pos2::new(hb.center().x, c.y), tip], Stroke::new(stroke.width + 0.8, ctx.tc));
                    p.line_segment(
                        [tip - Vec2::new(0.0, rad * 0.4), tip + Vec2::new(0.0, rad * 0.4)],
                        Stroke::new(stroke.width + 1.0, ctx.tc),
                    );
                } else {
                    p.circle(c, rad, mix(fill, orange, 0.18), stroke);
                }
                let q = v("motor torque")
                    .or(v("applied torque"))
                    .or(v("torque"))
                    .or(v("engine torque"))
                    .or(v("force"))
                    .or(v("applied force"))
                    .unwrap_or(0.0);
                let a = (q.abs() / cache.f_max).clamp(0.0, 1.0);
                let lin = matches!(
                    g.kind.as_str(),
                    "force" | "motor_lin" | "lin_actuator" | "motor_driveline_lin" | "hydraulic_actuator" | "pressure"
                );
                if lin {
                    let l = (0.3 + 0.7 * a) * rad * 1.6;
                    let d = if q >= 0.0 { 1.0 } else { -1.0 };
                    // above the cylinder of the detailed linear motors
                    let ac = if self.detail && linear { c - Vec2::new(0.0, rad * 1.25) } else { c };
                    arrow(
                        p,
                        ac - Vec2::new(l * 0.5 * d, 0.0),
                        ac + Vec2::new(l * 0.5 * d, 0.0),
                        arrow_col,
                        2.4,
                        9.0 * z.sqrt(),
                    );
                } else {
                    let sgn = if q >= 0.0 { 1.0 } else { -1.0 };
                    let a0 = -sgn;
                    // between the rotor disc and the housing of the detailed rotary motors
                    let (ra0, ra1) = if self.detail && rotary { (0.72, 0.25) } else { (0.35, 0.5) };
                    let pts: Vec<Pos2> = (0..=12)
                        .map(|i| {
                            let ang = a0 + sgn * 2.1 * i as f32 / 12.0 + PI * 0.5;
                            c + Vec2::new(ang.cos(), -ang.sin()) * rad * (ra0 + ra1 * a)
                        })
                        .collect();
                    p.add(Shape::line(pts.clone(), Stroke::new(2.4, arrow_col)));
                    if pts.len() > 2 {
                        arrow(p, pts[pts.len() - 2], pts[pts.len() - 1], arrow_col, 2.4, 8.0 * z.sqrt());
                    }
                }
                p.text(
                    c + Vec2::new(0.0, rad + 7.0 * z),
                    Align2::CENTER_CENTER,
                    g.kind.as_str(),
                    ctx.small.clone(),
                    ctx.tc.gamma_multiply(0.7),
                );
            }
            "joint" => {
                leads(c, &[]);
                let rad = 9.0 * z;
                let f = v("reaction |F|").unwrap_or(0.0);
                let a = (f / ch_max(r, g, "reaction |F|").max(1e-9)).clamp(0.0, 1.0);
                match g.kind.as_str() {
                    "revolute" | "rev_sph" | "rev_trans" => {
                        p.circle(c, rad, fill, stroke);
                        p.circle_filled(c, rad * 0.35, ctx.tc);
                    }
                    "prismatic" => {
                        p.rect(
                            Rect::from_center_size(c, Vec2::new(rad * 3.2, rad * 1.4)),
                            CornerRadius::same(2),
                            fill,
                            stroke,
                            StrokeKind::Inside,
                        );
                        p.rect_filled(Rect::from_center_size(c, Vec2::new(rad * 1.1, rad * 1.0)), 1.0, ctx.tc);
                    }
                    "spherical" => {
                        p.circle_filled(c, rad, mix(fill, ctx.tc, 0.5));
                        p.circle_stroke(c, rad, stroke);
                    }
                    "cylindrical" if self.detail => {
                        // rail with a sleeve that also turns
                        p.line_segment(
                            [c - Vec2::new(rad * 1.8, 0.0), c + Vec2::new(rad * 1.8, 0.0)],
                            Stroke::new(stroke.width + 1.0, ctx.wall),
                        );
                        p.rect(
                            Rect::from_center_size(c, Vec2::new(rad * 1.5, rad * 1.5)),
                            CornerRadius::same(3),
                            fill,
                            stroke,
                            StrokeKind::Inside,
                        );
                        p.circle_stroke(c, rad * 0.45, Stroke::new(1.2, ctx.tc));
                    }
                    "universal" if self.detail => {
                        p.circle(c, rad, fill, stroke);
                        p.line_segment([c - Vec2::new(rad, 0.0), c + Vec2::new(rad, 0.0)], Stroke::new(1.3, ctx.tc));
                        p.line_segment([c - Vec2::new(0.0, rad), c + Vec2::new(0.0, rad)], Stroke::new(1.3, ctx.tc));
                    }
                    "fixed_joint" if self.detail => {
                        let sq = Rect::from_center_size(c, Vec2::splat(rad * 1.8));
                        p.rect(sq, CornerRadius::same(1), fill, stroke, StrokeKind::Inside);
                        p.line_segment([sq.left_top(), sq.right_bottom()], Stroke::new(1.2, ctx.tc));
                        p.line_segment([sq.right_top(), sq.left_bottom()], Stroke::new(1.2, ctx.tc));
                    }
                    _ => {
                        p.rect(
                            Rect::from_center_size(c, Vec2::splat(rad * 1.8)),
                            CornerRadius::same(3),
                            fill,
                            stroke,
                            StrokeKind::Inside,
                        );
                    }
                }
                // reaction force as a ring that glows with the load
                p.circle_stroke(
                    c,
                    rad * 1.5,
                    Stroke::new(1.0 + 2.5 * a, theme::series_line(1, ctx.dark).gamma_multiply(0.25 + 0.75 * a)),
                );
                p.text(
                    c + Vec2::new(0.0, rad * 2.6),
                    Align2::CENTER_CENTER,
                    g.kind.as_str(),
                    ctx.small.clone(),
                    ctx.tc.gamma_multiply(0.7),
                );
            }
            "vt_cam" => {
                leads(c, &[]);
                let rad = 14.0 * z;
                let th = v("angle").unwrap_or(0.0).to_radians();
                let f = v("contact force").unwrap_or(0.0);
                let a = (f.abs() / cache.f_max).clamp(0.0, 1.0);
                // egg-shaped cam lobe turning with the recorded cam angle
                let pts: Vec<Pos2> = (0..24)
                    .map(|i| {
                        let al = TAU * i as f32 / 24.0;
                        let nose = al.cos().max(0.0).powi(2);
                        let rr = rad * (0.68 + 0.55 * nose);
                        let phi = al + th;
                        c + Vec2::new(phi.cos(), -phi.sin()) * rr
                    })
                    .collect();
                p.add(Shape::convex_polygon(pts, mix(fill, theme::warn(ctx.dark), 0.15 + 0.55 * a), stroke));
                p.circle_filled(c, rad * 0.18, ctx.tc);
                p.text(
                    c + Vec2::new(0.0, rad * 1.45),
                    Align2::CENTER_CENTER,
                    "cam",
                    ctx.small.clone(),
                    ctx.tc.gamma_multiply(0.7),
                );
            }
            "vt_valve" => {
                leads(c, &[]);
                let lift_f = (v("lift").unwrap_or(0.0) / defl_max.max(1e-9)).clamp(0.0, 1.0);
                let seat = v("seat force").unwrap_or(0.0) > 1.0;
                let sep = v("cam separation (fraction of the step)").unwrap_or(0.0) > 0.01;
                let col = if seat {
                    mix(fill, theme::error(ctx.dark), 0.7)
                } else if sep {
                    mix(fill, theme::warn(ctx.dark), 0.65)
                } else {
                    mix(fill, theme::accent(ctx.dark), 0.15 + 0.5 * lift_f)
                };
                let dy = lift_f * 6.0 * z;
                let top = c + Vec2::new(0.0, -12.0 * z + dy);
                let head_y = c.y + 4.0 * z + dy;
                p.line_segment([top, Pos2::new(c.x, head_y)], Stroke::new(stroke.width + 0.6, ctx.tc));
                let head = vec![
                    Pos2::new(c.x - 13.0 * z, head_y),
                    Pos2::new(c.x + 13.0 * z, head_y),
                    Pos2::new(c.x + 8.0 * z, head_y + 6.0 * z),
                    Pos2::new(c.x - 8.0 * z, head_y + 6.0 * z),
                ];
                p.add(Shape::convex_polygon(head, col, stroke));
                // seat shoulders (stationary)
                let sy = c.y + 11.0 * z;
                p.line_segment(
                    [Pos2::new(c.x - 16.0 * z, sy), Pos2::new(c.x - 8.0 * z, sy)],
                    Stroke::new(2.0 * z.sqrt(), ctx.wall),
                );
                p.line_segment(
                    [Pos2::new(c.x + 8.0 * z, sy), Pos2::new(c.x + 16.0 * z, sy)],
                    Stroke::new(2.0 * z.sqrt(), ctx.wall),
                );
            }
            "vt_spring" => {
                leads(c, &[]);
                let comp = (v("compression").unwrap_or(0.0) / defl_max.max(1e-9)).clamp(0.0, 1.0);
                let f = v("force").unwrap_or(0.0);
                let fa = (f.abs() / cache.f_max).clamp(0.0, 1.0);
                let col = mix(ctx.tc, theme::accent(ctx.dark), fa);
                let h_tot = 26.0 * z * (1.0 - 0.35 * comp);
                let y0 = c.y + 13.0 * z;
                let y1 = y0 - h_tot;
                let mut pts = vec![Pos2::new(c.x, y0)];
                let nn = 7;
                for j in 0..nn {
                    let s = (j as f32 + 0.5) / nn as f32;
                    let sx = if j % 2 == 0 { 7.5 * z } else { -7.5 * z };
                    pts.push(Pos2::new(c.x + sx, y0 - s * h_tot));
                }
                pts.push(Pos2::new(c.x, y1));
                p.add(Shape::line(pts, Stroke::new(stroke.width, col)));
                p.line_segment(
                    [Pos2::new(c.x - 10.0 * z, y0), Pos2::new(c.x + 10.0 * z, y0)],
                    Stroke::new(1.5, ctx.wall),
                );
            }
            "vt_actuator" => {
                leads(c, &[]);
                let pmax = ch_max(r, g, "pressure").max(1.0);
                let pf = (v("pressure").unwrap_or(0.0).abs() / pmax).clamp(0.0, 1.0);
                let f = v("force").unwrap_or(0.0);
                let box_r = Rect::from_center_size(c, Vec2::new(20.0 * z, 22.0 * z));
                p.rect(
                    box_r,
                    CornerRadius::same(3),
                    mix(fill, theme::series_line(1, ctx.dark), pf * 0.7),
                    stroke,
                    StrokeKind::Inside,
                );
                let open = v("spool opening").or(v("command")).unwrap_or(0.0).clamp(0.0, 1.0);
                let py = box_r.center().y - open * 5.0 * z;
                p.line_segment(
                    [Pos2::new(box_r.left() + 2.0, py), Pos2::new(box_r.right() - 2.0, py)],
                    Stroke::new(2.0, ctx.tc),
                );
                p.line_segment(
                    [Pos2::new(c.x, py), Pos2::new(c.x, box_r.top() - 7.0 * z)],
                    Stroke::new(stroke.width, ctx.tc),
                );
                if f.abs() > 1e-3 {
                    let d = if f >= 0.0 { -1.0 } else { 1.0 };
                    arrow(p, c, c + Vec2::new(0.0, d * 12.0 * z), theme::warn(ctx.dark), 2.0, 7.0 * z.sqrt());
                }
            }
            "valvetrain" => {
                leads(c, &[]);
                let lift_f = (v("lift").unwrap_or(0.0) / defl_max.max(1e-9)).clamp(0.0, 1.0);
                match g.kind.as_str() {
                    "vt_tappet" => {
                        let dy = -lift_f * 5.0 * z;
                        let r_ = Rect::from_center_size(c + Vec2::new(0.0, dy), Vec2::new(22.0 * z, 14.0 * z));
                        p.rect(
                            r_,
                            CornerRadius::same(3),
                            mix(fill, Color32::from_rgb(110, 180, 230), lift_f * 0.5),
                            stroke,
                            StrokeKind::Inside,
                        );
                        p.line_segment([r_.center_bottom(), r_.center_bottom() + Vec2::new(0.0, 8.0 * z)], stroke);
                    }
                    "vt_pushrod" => {
                        let load = v("load to buckling load").unwrap_or(0.0).clamp(0.0, 1.0);
                        let col = mix(ctx.tc, Color32::from_rgb(235, 90, 70), load);
                        p.line_segment(
                            [c - Vec2::new(14.0 * z, 0.0), c + Vec2::new(14.0 * z, 0.0)],
                            Stroke::new(stroke.width + 1.0, col),
                        );
                        p.circle_filled(c - Vec2::new(14.0 * z, 0.0), 3.0 * z.sqrt(), col);
                        p.circle_filled(c + Vec2::new(14.0 * z, 0.0), 3.0 * z.sqrt(), col);
                    }
                    "vt_rocker" | "vt_desmo" => {
                        let ang = (lift_f - 0.3) * 0.45;
                        let arm = Vec2::new(ang.cos(), -ang.sin()) * 16.0 * z;
                        p.line_segment([c - arm, c + arm], Stroke::new(stroke.width + 1.2, ctx.tc));
                        p.circle(c, 4.0 * z.sqrt(), fill, stroke);
                    }
                    "vt_hydraulic" => {
                        let pmax = ch_max(r, g, "pressure").max(1.0);
                        let pf = (v("pressure").unwrap_or(0.0).abs() / pmax).clamp(0.0, 1.0);
                        let r_ = Rect::from_center_size(c, Vec2::new(24.0 * z, 18.0 * z));
                        p.rect(
                            r_,
                            CornerRadius::same(3),
                            mix(fill, Color32::from_rgb(90, 160, 240), 0.15 + 0.65 * pf),
                            stroke,
                            StrokeKind::Inside,
                        );
                        let px = c.x + (lift_f - 0.5) * 8.0 * z;
                        p.line_segment(
                            [Pos2::new(px, r_.top() + 2.0), Pos2::new(px, r_.bottom() - 2.0)],
                            Stroke::new(2.0, ctx.tc),
                        );
                    }
                    _ => {
                        let r_ = Rect::from_center_size(c, half * 1.4);
                        p.rect(r_, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
                    }
                }
                p.text(
                    c + Vec2::new(0.0, 16.0 * z),
                    Align2::CENTER_CENTER,
                    g.kind.trim_start_matches("vt_"),
                    ctx.small.clone(),
                    ctx.tc.gamma_multiply(0.7),
                );
            }
            _ => {
                leads(c, &[]);
                let r_ = Rect::from_center_size(c, half * 1.4);
                p.rect(r_, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
                p.text(c, Align2::CENTER_CENTER, g.kind.as_str(), ctx.small.clone(), ctx.tc.gamma_multiply(0.8));
            }
        }
        let _ = (viewkit::theme, ctx.font.clone(), ctx.wall);
    }
}

struct Ctx<'a> {
    p: &'a egui::Painter,
    zoom: f32,
    dark: bool,
    tc: Color32,
    wall: Color32,
    font: FontId,
    small: FontId,
}

fn gpar(g: &MechGeo, k: &str) -> Option<f32> {
    g.par.iter().find(|x| x.0 == k).map(|x| x.1 as f32)
}

fn pin_idx(g: &MechGeo, name: &str) -> Option<usize> {
    g.pins.iter().position(|x| x.name == name)
}

/// The part connected to pin `pi` of part `ci`.
fn pin_peer(mv: &MechViz, ci: usize, pi: usize) -> Option<usize> {
    mv.layout.links.iter().find_map(|l| {
        if l.a == (ci, pi) {
            Some(l.b.0)
        } else if l.b == (ci, pi) {
            Some(l.a.0)
        } else {
            None
        }
    })
}

/// Drawing data of a gear pair, belt drive or gearbox.
struct GearSpec {
    /// pitch radius of the first (input) gear over that of the second
    rho: f32,
    /// tooth counts, when given by the attributes
    teeth: Option<(u32, u32)>,
    internal: bool,
    /// angle of the second gear over that of the first (kinematics of the contact)
    ratio: f32,
    pins: (&'static str, &'static str),
}

fn gear_spec(g: &MechGeo) -> GearSpec {
    let teeth_of = |a: &str, b: &str| match (gpar(g, a), gpar(g, b)) {
        (Some(x), Some(y)) if x >= 1.0 && y >= 1.0 => Some((x.round() as u32, y.round() as u32)),
        _ => None,
    };
    // pitch radius ratio ra / rb: from the tooth counts (common module), else from the radii
    let radii = |t: Option<(u32, u32)>| match t {
        Some((a, b)) => a as f32 / b as f32,
        None => match (gpar(g, "ra"), gpar(g, "rb")) {
            (Some(a), Some(b)) if b > 1e-9 && a > 1e-9 => a / b,
            _ => 1.0,
        },
    };
    match g.kind.as_str() {
        "gear" | "gearbox" => {
            let t = teeth_of("teeth_in", "teeth_out");
            let mut ratio = gpar(g, "ratio").unwrap_or(-1.0);
            if let Some((a, b)) = t {
                ratio = teeth::speed_ratio(ratio as f64, a as i64, b as i64).map(|x| x as f32).unwrap_or(ratio);
            }
            // no slip at the contact: ω_out / ω_in = r_in / r_out
            GearSpec { rho: ratio.abs().max(1e-3), teeth: t, internal: false, ratio, pins: ("in", "out") }
        }
        "pulley" => {
            let t = teeth_of("teeth_a", "teeth_b");
            let rho = radii(t);
            GearSpec { rho, teeth: t, internal: false, ratio: rho, pins: ("A", "B") }
        }
        _ => {
            let t = teeth_of("teeth_a", "teeth_b");
            let rho = radii(t);
            let internal = gpar(g, "epicyclic").unwrap_or(0.0) > 0.5 || gpar(g, "internal").unwrap_or(0.0) > 0.5;
            GearSpec { rho, teeth: t, internal, ratio: if internal { rho } else { -rho }, pins: ("A", "B") }
        }
    }
}

/// Rotation angle of every part at frame `k`: the recorded angles of shafts and motors, the rotor
/// body of a rotary motor, and the shafts / bodies reached through gear pairs and belts
/// (θ_b = ratio · θ_a), so that the gears of a 3D model turn with the motor that drives them.
fn derive_angles(r: &CaseResult, mv: &MechViz, k: usize) -> Vec<Option<f32>> {
    let comps = &mv.layout.comps;
    let mut a: Vec<Option<f32>> = comps.iter().map(|g| ch(r, g, "angle", k)).collect();
    for l in &mv.layout.links {
        for (me, other) in [(l.a, l.b), (l.b, l.a)] {
            if comps[me.0].kind == "motor_rot"
                && comps[me.0].pins[me.1].name == "rotor"
                && comps[other.0].role == "body"
                && a[other.0].is_none()
            {
                a[other.0] = a[me.0];
            }
        }
    }
    for _ in 0..comps.len().min(8) {
        let mut changed = false;
        for (gi, g) in comps.iter().enumerate().filter(|(_, g)| g.role == "gear" && g.kind != "planetary") {
            let sp = gear_spec(g);
            let peer = |n: &str| pin_idx(g, n).and_then(|i| pin_peer(mv, gi, i));
            let (Some(pa), Some(pb)) = (peer(sp.pins.0), peer(sp.pins.1)) else { continue };
            if comps[pa].role == "ground" || comps[pb].role == "ground" {
                continue;
            }
            match (a[pa], a[pb]) {
                (Some(x), None) => {
                    a[pb] = Some(x * sp.ratio);
                    changed = true;
                }
                (None, Some(y)) if sp.ratio.abs() > 1e-6 => {
                    a[pa] = Some(y / sp.ratio);
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    a
}

/// Gear pair or belt drive: toothed pitch outlines meshing on the line of centers (radii ∝ the
/// pitch radii or, with tooth counts, ∝ z over a common module), or the belt wrapped around both
/// pulleys; both turn with the angles of the connected parts. Shared geometry with the 3D viewer
/// (`omp::mechviz::glyph`).
fn draw_gear_pair(
    ctx: &Ctx,
    mv: &MechViz,
    ci: usize,
    g: &MechGeo,
    ang: &[Option<f32>],
    c: Pos2,
    stroke: Stroke,
    detail: bool,
) {
    let (p, z) = (ctx.p, ctx.zoom);
    let sp = gear_spec(g);
    let rho = sp.rho.clamp(0.36, 2.8);
    let pulley = g.kind == "pulley";
    let (r1, r2) = if sp.internal {
        (23.0 * z * rho.clamp(0.3, 0.75), 23.0 * z)
    } else {
        (15.0 * z * rho.sqrt(), 15.0 * z / rho.sqrt())
    };
    let th = |n: &str| {
        pin_idx(g, n).and_then(|i| pin_peer(mv, ci, i)).and_then(|j| ang.get(j).copied().flatten()).unwrap_or(0.0)
    };
    let (th1, th2) = (th(sp.pins.0), th(sp.pins.1));
    // centers relative to c: pitch circles touch (gears) or are spread for the belt
    let (x1, x2) = if sp.internal {
        (-(r2 - r1), 0.0)
    } else if pulley {
        let d = 1.35 * (r1 + r2);
        (-(d + r2 - r1) * 0.5, (d - r2 + r1) * 0.5)
    } else {
        (-r2, r1)
    };
    let dot = Stroke::new(1.2, ctx.tc.gamma_multiply(0.8));
    if !detail {
        for (x, rr, t) in [(x1, r1, th1), (x2, r2, th2)] {
            let cc = c + Vec2::new(x, 0.0);
            p.circle_stroke(cc, rr, stroke);
            p.line_segment([cc, cc + Vec2::new(t.cos(), -t.sin()) * rr], dot);
            p.circle_filled(cc, 2.0 * z.sqrt(), ctx.tc);
        }
        return;
    }
    // drawn tooth counts: those given, scaled down together when too fine for the glyph
    let cap = |r: f32| ((TAU * r / (4.5 * z)).floor() as u32).max(6);
    let (n1, n2) = match sp.teeth {
        Some((a, b)) => {
            let s = (cap(r1) as f32 / a as f32).min(cap(r2) as f32 / b as f32).min(1.0);
            (((a as f32 * s).round() as u32).max(6), ((b as f32 * s).round() as u32).max(6))
        }
        None => {
            let n1 = teeth::DRAW_DEFAULT.min(cap(r1));
            (n1, (((n1 as f32) * r2 / r1).round() as u32).clamp(6, cap(r2)))
        }
    };
    let gl = Glyph::coupling(
        if pulley { GlyphKind::Pulley } else { GlyphKind::Gear },
        [0.0, 0.0, 1.0],
        [r1 as f64, r2 as f64],
        [n1, n2],
        sp.internal,
    );
    let sides = (
        Side { pos: [x1 as f64, 0.0, 0.0], phase: th1 as f64 },
        Side { pos: [x2 as f64, 0.0, 0.0], phase: th2 as f64 },
    );
    let accent = theme::warn(ctx.dark);
    for poly in glyph::polys(&gl, [0.0, 0.0, 1.0], (12.0 * z) as f64, sides.0, sides.1) {
        let pts: Vec<Pos2> = poly.pts.iter().map(|q| c + Vec2::new(q[0] as f32, -(q[1] as f32))).collect();
        if pts.len() < 2 {
            continue;
        }
        let st = match poly.tone {
            Tone::Housing => Stroke::new(1.0, ctx.wall),
            Tone::Moving => Stroke::new(stroke.width * 0.8, ctx.tc),
            Tone::Pin => continue,
            Tone::Belt => Stroke::new(2.4 * z.sqrt(), mix(ctx.tc, accent, 0.6)),
            Tone::Tick => Stroke::new(1.0, ctx.tc.gamma_multiply(0.5)),
        };
        p.add(Shape::line(pts, st));
    }
    for x in [x1, x2] {
        p.circle_filled(c + Vec2::new(x, 0.0), 2.0 * z.sqrt(), ctx.tc);
    }
    if let Some((a, b)) = sp.teeth {
        p.text(
            c + Vec2::new(0.0, r1.max(r2) + 9.0 * z),
            Align2::CENTER_CENTER,
            format!("z {a} : {b}"),
            ctx.small.clone(),
            ctx.tc.gamma_multiply(0.8),
        );
    }
}

/// Planetary set: ring with inner teeth, sun, three planets on the carrier. Sun, ring and carrier
/// turn with the angles of their shafts; the planets spin by Willis' relation
/// θ_p − θ_c = −(θ_s − θ_c) r_s / r_p. The sun / ring radius ratio follows the tooth counts or t0.
fn draw_planetary(
    ctx: &Ctx,
    mv: &MechViz,
    ci: usize,
    g: &MechGeo,
    ang: &[Option<f32>],
    c: Pos2,
    stroke: Stroke,
    detail: bool,
) {
    let (p, z) = (ctx.p, ctx.zoom);
    let t0 = match (gpar(g, "teeth_sun"), gpar(g, "teeth_ring")) {
        (Some(s), Some(r)) if s >= 1.0 && r >= 1.0 => -r / s,
        _ => gpar(g, "t0").unwrap_or(-2.5),
    };
    // z_sun / z_ring = 1 / |t0| (drawn within sensible limits)
    let rr = 24.0 * z;
    let rs = rr * (1.0 / t0.abs().max(1e-3)).clamp(0.2, 0.7);
    let rp = (rr - rs) * 0.5;
    let th = |n: &str| {
        pin_idx(g, n).and_then(|i| pin_peer(mv, ci, i)).and_then(|j| ang.get(j).copied().flatten()).unwrap_or(0.0)
    };
    let (ths, thr, thc) = (th("sun"), th("ring"), th("carrier"));
    let pt = |a: f32, r: f32| c + Vec2::new(a.cos(), -a.sin()) * r;
    if !detail {
        p.circle_stroke(c, rr, stroke);
        p.circle_stroke(c, rs, stroke);
        p.line_segment([c, pt(ths, rs)], Stroke::new(1.2, ctx.tc.gamma_multiply(0.8)));
        return;
    }
    let n_s = ((TAU * rs / (5.0 * z)).round() as u32).clamp(8, 40);
    let m = 2.0 * rs / n_s as f32;
    let n_p = ((2.0 * rp / m).round() as u32).max(6);
    let n_r = ((2.0 * rr / m).round() as u32).max(12);
    let outline = |center: Pos2, rad: f32, n: u32, phi: f32, internal: bool| -> Vec<Pos2> {
        glyph::outline_2d(rad as f64, n, phi as f64, internal)
            .into_iter()
            .map(|q| center + Vec2::new(q[0] as f32, -(q[1] as f32)))
            .collect()
    };
    p.add(Shape::closed_line(outline(c, rr, n_r, thr, true), Stroke::new(1.0, ctx.wall)));
    p.circle_stroke(c, rr * 1.14, Stroke::new(1.0, ctx.wall));
    let thp = thc - (ths - thc) * rs / rp;
    for kk in 0..3 {
        let al = thc + TAU * kk as f32 / 3.0;
        let pc = pt(al, rs + rp);
        p.line_segment([c, pc], Stroke::new(1.0, ctx.wall.gamma_multiply(0.8)));
        p.add(Shape::closed_line(
            outline(pc, rp, n_p, thp, false),
            Stroke::new(stroke.width * 0.8, ctx.tc.gamma_multiply(0.9)),
        ));
        p.circle_filled(pc, 1.6 * z.sqrt(), ctx.tc);
    }
    p.add(Shape::closed_line(outline(c, rs, n_s, ths, false), Stroke::new(stroke.width * 0.8, ctx.tc)));
    p.circle_filled(c, 2.0 * z.sqrt(), ctx.tc);
}

/// Short value text under a part's name.
fn value_text(ctx: &egui::Context, r: &CaseResult, g: &MechGeo, k: usize) -> String {
    let f = |name: &str| -> Option<String> {
        let val = ch(r, g, name, k)? as f64;
        let u = unit_of(r, g, name);
        let us = UnitSel::get(ctx, &u);
        Some(fmt_unit(us.v(val), &us.shown))
    };
    let mut parts = vec![];
    match g.role.as_str() {
        "shaft" => {
            if let Some(s) = f("speed (rpm)") {
                parts.push(s);
            }
        }
        "body" => {
            if let Some(s) = f("speed |v|") {
                parts.push(format!("|v| {s}"));
            }
        }
        "spring" => {
            if let Some(d) = f("deflection") {
                parts.push(format!("Δl {d}"));
            }
            if let Some(fv) = f("force") {
                parts.push(format!("F {fv}"));
            }
        }
        "rspring" => {
            if let Some(a) = f("angle").or_else(|| f("twist angle")) {
                parts.push(a);
            }
            if let Some(t) = f("torque") {
                parts.push(t);
            }
        }
        "source" | "load" => {
            if let Some(p) = f("power") {
                parts.push(format!("delivers {p}"));
            } else if let Some(af) = f("applied force") {
                parts.push(af);
            }
        }
        "clutch" => {
            if let Some(e) = f("engagement") {
                parts.push(format!("engaged {e}"));
            }
        }
        "vt_cam" => {
            if let Some(l) = f("lift") {
                parts.push(format!("h {l}"));
            }
            if let Some(s) = f("speed") {
                parts.push(s);
            }
        }
        "vt_valve" => {
            if let Some(l) = f("lift") {
                parts.push(format!("h {l}"));
            }
        }
        "vt_spring" => {
            if let Some(c) = f("compression") {
                parts.push(format!("Δ {c}"));
            }
            if let Some(fv) = f("force") {
                parts.push(format!("F {fv}"));
            }
        }
        "vt_actuator" => {
            if let Some(fv) = f("force") {
                parts.push(format!("F {fv}"));
            }
            if let Some(p) = f("pressure") {
                parts.push(p);
            }
        }
        "valvetrain" => {
            if let Some(l) = f("lift") {
                parts.push(format!("h {l}"));
            } else if let Some(c) = f("compression") {
                parts.push(format!("Δ {c}"));
            }
            if let Some(p) = f("pressure") {
                parts.push(p);
            } else if let Some(fv) = f("force").or_else(|| f("contact force")) {
                parts.push(format!("F {fv}"));
            }
        }
        _ => {}
    }
    if parts.is_empty() { String::new() } else { format!("\n{}", parts.join(", ")) }
}

fn unit_of(r: &CaseResult, g: &MechGeo, name: &str) -> String {
    g.ch.iter().find(|x| x.0 == name).and_then(|x| r.channels.get(x.1)).map(|c| c.unit.clone()).unwrap_or_default()
}

/// The channels worth a graph per glyph class, in the order they are listed (the others follow).
fn preferred(g: &MechGeo) -> &'static [&'static str] {
    match g.role.as_str() {
        "body" => &[
            "speed |v|",
            "velocity x",
            "velocity y",
            "velocity z",
            "acceleration x",
            "acceleration y",
            "acceleration z",
            "angular speed |ω|",
            "contact force |F|",
            "position x",
            "position y",
            "position z",
        ],
        "joint" => &[
            "reaction |F|",
            "reaction |T|",
            "reaction Fx",
            "reaction Fy",
            "reaction Fz",
            "reaction Tx",
            "reaction Ty",
            "reaction Tz",
        ],
        "shaft" => &["speed", "speed (rpm)", "acceleration", "angle"],
        "spring" => &["force", "deflection", "length rate"],
        "rspring" => &["torque", "angle", "twist angle", "angular rate", "twist rate"],
        "clutch" => &["transmitted torque", "slip speed", "relative speed", "engagement", "dissipated power"],
        "source" | "load" => &[
            "motor torque",
            "applied torque",
            "engine torque",
            "torque",
            "actuator force",
            "applied force",
            "force",
            "speed",
            "engine speed",
            "relative speed",
            "power",
            "angle",
            "position",
            "relative angle",
        ],
        "gear" => &[
            "torque on input",
            "torque on output",
            "torque on carrier",
            "torque on ring",
            "torque on sun",
            "impeller torque",
            "turbine torque",
            "speed ratio",
            "contact force",
        ],
        "vt_cam" => &[
            "lift",
            "contact force",
            "Hertz stress",
            "load torque on the shaft",
            "lift velocity",
            "lift acceleration",
            "speed",
            "angle",
        ],
        "vt_valve" => &[
            "lift",
            "velocity",
            "drive force at the tip",
            "seat force",
            "seating velocity",
            "bounces",
            "spring force",
            "kinematic lift",
            "cam separation (fraction of the step)",
            "closing force",
            "acceleration",
        ],
        "vt_spring" => &["force", "compression"],
        "vt_actuator" => &["force", "pressure", "command", "spool opening"],
        "valvetrain" => &[
            "lift",
            "contact force",
            "force",
            "compression",
            "load to buckling load",
            "pressure",
            "force on the output piston",
            "velocity",
            "acceleration",
            "clearance",
            "lash adjuster extension",
            "spill valve open",
        ],
        _ => &[],
    }
}

/// Quantities of part `ci`: its recorded channels (preferred ones first; in a frequency response only
/// those with amplitude and phase spectra) and the absorbed power of the energy-storing / dissipating
/// parts. The first two of the preferred list are the defaults (shafts: speed and absorbed power).
fn qtys(r: &CaseResult, mv: &MechViz, ci: usize, freq: bool) -> Vec<Qty> {
    let g = &mv.layout.comps[ci];
    let mut names: Vec<&str> = preferred(g).iter().copied().filter(|n| g.ch.iter().any(|c| c.0 == *n)).collect();
    let rest: Vec<&str> = g.ch.iter().map(|c| c.0.as_str()).filter(|n| !names.contains(n)).collect();
    names.extend(rest);
    let mut out: Vec<Qty> = names
        .into_iter()
        .filter(|n| !freq || freq_series(r, g, n).is_some())
        .map(|n| Qty::new(n, n, unit_of(r, g, n)))
        .collect();
    if !freq
        && matches!(
            g.role.as_str(),
            "shaft"
                | "spring"
                | "rspring"
                | "clutch"
                | "source"
                | "load"
                | "gear"
                | "vt_cam"
                | "vt_valve"
                | "vt_spring"
                | "vt_actuator"
        )
    {
        let q = Qty::new("@power", "absorbed power", "W");
        out.insert(if g.role == "shaft" { out.len().min(1) } else { out.len() }, q);
    }
    for q in out.iter_mut().take(2) {
        q.primary = true;
    }
    for q in &mut out {
        q.near_zero = if freq {
            freq_series(r, g, &q.key)
                .is_some_and(|(_, z)| viewkit::is_near_zero_iter(z.iter().map(|p| p[0].hypot(p[1]))))
        } else if q.key == "@power" {
            viewkit::is_near_zero_iter(
                mv.power.iter().take(r.time.len()).map(|row| row.get(ci).copied().unwrap_or(0.0) as f64),
            )
        } else if let Some(idx) = g.ch.iter().find(|x| x.0 == q.key).map(|x| x.1) {
            r.data.get(idx).is_some_and(|d| viewkit::is_near_zero_slice(d))
        } else {
            false
        };
    }
    out
}

/// Samples `[t, value]` of quantity `key` of part `ci`.
fn series(r: &CaseResult, mv: &MechViz, ci: usize, key: &str) -> Vec<[f64; 2]> {
    if key == "@power" {
        return (0..mv.power.len().min(r.time.len()))
            .map(|i| [r.time[i], mv.power[i].get(ci).copied().unwrap_or(0.0) as f64])
            .collect();
    }
    let g = &mv.layout.comps[ci];
    let Some(i) = g.ch.iter().find(|x| x.0 == key).map(|x| x.1) else { return vec![] };
    r.time.iter().zip(r.data.get(i).map(|d| d.as_slice()).unwrap_or(&[])).map(|(t, y)| [*t, *y]).collect()
}
