//! Flow view of gas dynamics results: the network drawn on the model-map layout with its real
//! geometry. Pipes are shaded tubes whose width follows their diameter / area profile, colored
//! cell by cell (pressure, acoustic pressure, temperature, velocity, Mach number, density,
//! species), with markers moving at the local gas velocity; volumes are vessels, annular ducts
//! rings, engine cylinders a cutaway with piston, rod, crank and poppet valves (sized by bore and stroke, piston
//! and valve lifts from the crank angle, gas colored like the pipes, by default on a scale of their own because
//! combustion pressures and temperatures would swamp the pipe range; click one to plot its pressure, temperature,
//! volume, piston position, valve lifts, burned fraction and heat release rate); valves, orifices,
//! nozzles (thrust plume), turbomachines (spinning rotor), injectors, sources and microphones
//! have glyphs of their own. The tree lists the pipes, vessels and flow elements as collapsible nodes with
//! their quantities (pressure, temperature, velocity, density, Mach number of a pipe at its ends and
//! middle; pressure, temperature, density of a vessel; mass flow, opening, thrust, pressure ratio of a flow
//! element) nested under them (opened for the selected one or one with quantities checked). Below: the
//! checked quantities (traces, one plot per unit; value table and bars for a single state such as the
//! static or linearization state of a frequency study) or the profile along the selected pipe and its x–t
//! diagram.

use super::icons::{self, ui as ui_icons, views};
use super::viewer_layout;
use super::theme;
use super::viewkit::{self, ChartSeries, ColorScaleCfg, Hover, KpiItem, QSel, Qty, StatRow, Trace, UnitSel, fmt2, mix, rot};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::LineStyle;
use omp::gas::viz::{CELL_STRIDE, FlowFrame, FlowLayout, OutlineGeo, PipeGeo};
use omp::library::Domain;
use omp::run::CaseResult;
use omp::colormap::{self, Colormap};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FField {
    Pressure,
    /// pressure minus its time mean at the same place
    Acoustic,
    Temperature,
    Velocity,
    Mach,
    Density,
    Species(usize),
}

impl FField {
    fn name(self, l: &FlowLayout) -> String {
        match self {
            FField::Pressure => "pressure".into(),
            FField::Acoustic => "acoustic pressure (p − mean)".into(),
            FField::Temperature => "temperature".into(),
            FField::Velocity => "velocity".into(),
            FField::Mach => "Mach number".into(),
            FField::Density => "density".into(),
            FField::Species(k) => format!("X {}", l.species.get(k).cloned().unwrap_or_default()),
        }
    }
    fn unit(self) -> &'static str {
        match self {
            FField::Pressure | FField::Acoustic => "Pa",
            FField::Temperature => "K",
            FField::Velocity => "m/s",
            FField::Mach | FField::Species(_) => "-",
            FField::Density => "kg/m³",
        }
    }
    fn signed(self) -> bool {
        matches!(self, FField::Acoustic | FField::Velocity)
    }
    fn default_cmap(self) -> Colormap {
        match self {
            FField::Acoustic | FField::Velocity => Colormap::Coolwarm,
            _ => Colormap::Viridis,
        }
    }
}

/// Derived data of a result (recomputed when the result changes).
struct Cache {
    key: (usize, usize, usize),
    /// time-mean pressure per pipe cell and per volume
    mean_pipe: Vec<Vec<f32>>,
    mean_vol: Vec<f32>,
    /// fluid displacement ∫u dt per frame, pipe and cell [m] (moving markers)
    xi: Vec<Vec<Vec<f32>>>,
    ranges: std::collections::HashMap<FField, (f32, f32)>,
    /// color ranges of the cylinder gas over the whole run
    cyl_ranges: std::collections::HashMap<FField, (f32, f32)>,
    umax: f32,
    /// per flow element: largest |ṁ| and |aux|
    flow_max: Vec<(f32, f32)>,
    /// per cylinder: largest heat release rate
    cyl_q: Vec<f32>,
    vol_hrr: Vec<f32>,
    mic_max: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FPanel {
    Wave,
    Profile,
}

pub struct FlowView {
    qs: QSel,
    fpanel: FPanel,
    pub field: FField,
    pub cmap: Option<Colormap>,
    /// color range over the whole run (stable colors) instead of the shown frame
    pub global_range: bool,
    /// diameter scale of the drawn tubes
    pub width: f32,
    pub markers: bool,
    pub labels: bool,
    pub values: bool,
    /// cylinder gas colored on its own range (combustion pressures swamp the pipe range)
    pub cyl_own: bool,
    /// ECU control wires and sensor taps always on (otherwise only while hovering an ECU)
    pub wires: bool,
    /// pipe shown in the profile / x–t panel
    pub pipe: Option<usize>,
    /// volume (`true`) or flow element (`false`) shown in the time-history panel
    pub comp: Option<(bool, usize)>,
    /// ECU (`false`) or microphone (`true`) shown in the time-history panel
    extra_comp: Option<(bool, usize)>,
    pub panel: bool,
    /// components with a geometry outline (2D wall contour, area profile) drawn to scale instead of as schematic tubes
    pub to_scale: bool,
    /// the selected to-scale component alone at full size
    pub detail: bool,
    detail_cam: viewkit::Cam,
    cam: viewkit::Cam,
    pub fitted: bool,
    scale: ColorScaleCfg,
    last_k: usize,
    seek_k: Option<usize>,
    cache: Option<Cache>,
    xt: Option<((usize, usize, usize, FField, &'static str, usize), egui::TextureHandle)>,
    /// Selected component name when rendering a hydraulic (`hyd_*`) fallback schematic.
    hyd_sel: Option<String>,
}

impl Default for FlowView {
    fn default() -> Self {
        FlowView {
            qs: QSel::default(),
            fpanel: FPanel::Wave,
            field: FField::Pressure,
            cmap: None,
            global_range: true,
            width: 1.0,
            markers: true,
            labels: true,
            values: true,
            cyl_own: true,
            wires: false,
            pipe: None,
            comp: None,
            extra_comp: None,
            panel: true,
            to_scale: true,
            detail: false,
            detail_cam: viewkit::Cam::default(),
            cam: viewkit::Cam::default(),
            fitted: false,
            scale: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            last_k: 0,
            seek_k: None,
            cache: None,
            xt: None,
            hyd_sel: None,
        }
    }
}

fn lerp(a: Pos2, b: Pos2, t: f32) -> Pos2 {
    a + (b - a) * t
}

fn cell_val(f: FField, fr: &FlowFrame, pi: usize, c: usize, mean: &[Vec<f32>]) -> f32 {
    let Some(v) = fr.pipes.get(pi) else { return 0.0 };
    let b = c * CELL_STRIDE;
    if b + CELL_STRIDE > v.len() {
        return 0.0;
    }
    match f {
        FField::Pressure => v[b],
        FField::Acoustic => v[b] - mean.get(pi).and_then(|m| m.get(c)).copied().unwrap_or(v[b]),
        FField::Temperature => v[b + 1],
        FField::Velocity => v[b + 2],
        FField::Mach => v[b + 2].abs() / v[b + 4].max(1e-6),
        FField::Density => v[b + 3],
        FField::Species(k) => {
            let x = &fr.pipe_x[pi];
            let ns = x.len() / (v.len() / CELL_STRIDE).max(1);
            x.get(c * ns + k).copied().unwrap_or(0.0)
        }
    }
}

fn vol_val(f: FField, fr: &FlowFrame, vi: usize, mean: &[f32]) -> Option<f32> {
    let v = fr.vols.get(vi)?;
    Some(match f {
        FField::Pressure => v[0],
        FField::Acoustic => v[0] - mean.get(vi).copied().unwrap_or(v[0]),
        FField::Temperature => v[1],
        FField::Density => v[2],
        FField::Species(k) => fr.vol_x.get(vi)?.get(k).copied()?,
        FField::Velocity | FField::Mach => return None,
    })
}

/// Color range from the extremes of a field: symmetric for signed fields, widened a little for a constant one.
fn finish_range(lo: f32, hi: f32, signed: bool) -> (f32, f32) {
    if !lo.is_finite() {
        return (0.0, 1.0);
    }
    if signed {
        let m = lo.abs().max(hi.abs()).max(1e-12);
        return (-m, m);
    }
    if hi - lo < 1e-9 * hi.abs().max(1e-12) {
        return (lo - 0.5 * lo.abs().max(1e-6) * 0.01, hi + 0.5 * hi.abs().max(1e-6) * 0.01);
    }
    (lo, hi)
}

/// Index of the cylinder whose gas volume is volume `vi`.
fn cyl_of(l: &FlowLayout, vi: usize) -> Option<usize> {
    l.cyls.iter().position(|c| c.vol == vi)
}

/// Arc length parametrization of a polyline.
struct PathS {
    pts: Vec<Pos2>,
    cum: Vec<f32>,
}

impl PathS {
    fn new(pts: Vec<Pos2>) -> PathS {
        let mut cum = vec![0.0];
        for w in pts.windows(2) {
            cum.push(cum.last().unwrap() + (w[1] - w[0]).length());
        }
        PathS { pts, cum }
    }
    fn len(&self) -> f32 {
        *self.cum.last().unwrap_or(&0.0)
    }
    /// position and unit tangent at the fraction s of the length
    fn at(&self, s: f32) -> (Pos2, Vec2) {
        let l = self.len().max(1e-6);
        let d = s.clamp(0.0, 1.0) * l;
        let k = self.cum.partition_point(|c| *c < d).clamp(1, self.pts.len().max(2) - 1);
        let (a, b) = (self.pts[k - 1], self.pts[k]);
        let seg = (self.cum[k] - self.cum[k - 1]).max(1e-6);
        let t = ((d - self.cum[k - 1]) / seg).clamp(0.0, 1.0);
        (lerp(a, b, t), (b - a).normalized())
    }
    /// fractions of the vertices
    fn vertex_s(&self) -> Vec<f32> {
        let l = self.len().max(1e-6);
        self.cum.iter().map(|c| c / l).collect()
    }
}

impl FlowView {
    /// Returns and clears any pending frame seek requested by clicking/dragging the x–t diagram.
    pub fn take_seek(&mut self) -> Option<usize> {
        self.seek_k.take()
    }

    pub fn reset_views(&mut self) {
        self.fitted = false;
        self.cam.fitted = false;
        self.detail_cam.fitted = false;
    }
    fn ensure_cache(&mut self, case: usize, r: &CaseResult) {
        let key = (case, r.flow_frames.len(), r.flow_frames.as_ptr() as usize);
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let Some(l) = &r.flow else { return };
        let nf = r.flow_frames.len().max(1) as f32;
        let mut mean_pipe: Vec<Vec<f32>> = l.pipes.iter().map(|p| vec![0.0; p.n]).collect();
        let mut mean_vol = vec![0.0f32; l.vols.len()];
        let mut umax = 0.0f32;
        let mut flow_max = vec![(0.0f32, 0.0f32); l.flows.len()];
        let mut cyl_q = vec![0.0f32; l.cyls.len()];
        let mut vol_hrr = vec![0.0f32; l.vols.len()];
        let mut mic_max = vec![0.0f32; l.mics.len()];
        for fr in &r.flow_frames {
            for (pi, v) in fr.pipes.iter().enumerate() {
                for (c, m) in mean_pipe.get_mut(pi).into_iter().flatten().enumerate() {
                    if let Some(p) = v.get(c * CELL_STRIDE) {
                        *m += p / nf;
                        umax = umax.max(v[c * CELL_STRIDE + 2].abs());
                    }
                }
            }
            for (vi, v) in fr.vols.iter().enumerate() {
                if let Some(m) = mean_vol.get_mut(vi) {
                    *m += v[0] / nf;
                    vol_hrr[vi] = vol_hrr[vi].max(v[4].abs());
                }
            }
            for (fi, f) in fr.flows.iter().enumerate() {
                if let Some(m) = flow_max.get_mut(fi) {
                    m.0 = m.0.max(f[0].abs());
                    m.1 = m.1.max(f[2].abs());
                }
            }
            for (ci, c) in fr.cyls.iter().enumerate() {
                if let Some(m) = cyl_q.get_mut(ci) {
                    *m = m.max(c[5].abs());
                }
            }
            for (mi, p) in fr.mics.iter().enumerate() {
                if let Some(m) = mic_max.get_mut(mi) {
                    *m = m.max(p.abs());
                }
            }
        }
        // fluid displacement for the moving markers
        let mut xi: Vec<Vec<Vec<f32>>> = Vec::with_capacity(r.flow_frames.len());
        for (k, fr) in r.flow_frames.iter().enumerate() {
            let cur: Vec<Vec<f32>> = l
                .pipes
                .iter()
                .enumerate()
                .map(|(pi, p)| {
                    (0..p.n)
                        .map(|c| {
                            if k == 0 {
                                return 0.0;
                            }
                            let prev = &r.flow_frames[k - 1];
                            let u = |f: &FlowFrame| {
                                f.pipes.get(pi).and_then(|v| v.get(c * CELL_STRIDE + 2)).copied().unwrap_or(0.0)
                            };
                            let dt = (fr.t - prev.t) as f32;
                            xi[k - 1][pi][c] + 0.5 * (u(fr) + u(prev)) * dt
                        })
                        .collect()
                })
                .collect();
            xi.push(cur);
        }
        self.cache = Some(Cache {
            key,
            mean_pipe,
            mean_vol,
            xi,
            ranges: Default::default(),
            cyl_ranges: Default::default(),
            umax,
            flow_max,
            cyl_q,
            vol_hrr,
            mic_max,
        });
        self.xt = None;
        if self.pipe.is_none_or(|p| p >= l.pipes.len()) {
            // the pipe with the most wave activity: frame-to-frame pressure changes at mid length
            // (not the slow load changes of the run)
            let var = |pi: usize| -> f32 {
                let c = l.pipes[pi].n / 2;
                let v: Vec<f32> = r
                    .flow_frames
                    .iter()
                    .filter_map(|f| f.pipes.get(pi).and_then(|x| x.get(c * CELL_STRIDE)).copied())
                    .collect();
                v.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum::<f32>()
            };
            self.pipe =
                (0..l.pipes.len()).max_by(|a, b| var(*a).partial_cmp(&var(*b)).unwrap_or(std::cmp::Ordering::Equal));
        }
        if let FField::Species(k) = self.field
            && k >= l.species.len()
        {
            self.field = FField::Pressure;
        }
    }

    /// Color range of a field: over the whole run or the frame `fr`.
    fn range(&mut self, l: &FlowLayout, frames: &[FlowFrame], fr: usize) -> (f32, f32) {
        let f = self.field;
        let c = self.cache.as_mut().unwrap();
        let calc = |frames: &[FlowFrame], c: &Cache| -> (f32, f32) {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for x in frames {
                for (pi, p) in l.pipes.iter().enumerate() {
                    for cell in 0..p.n {
                        let v = cell_val(f, x, pi, cell, &c.mean_pipe);
                        if v.is_finite() {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                }
                // engine cylinders (tens of bar, combustion temperatures) would swamp the pipes:
                // they show clamped colors and print their values
                for (vi, vg) in l.vols.iter().enumerate() {
                    if vg.show
                        && !vg.fixed
                        && let Some(v) = vol_val(f, x, vi, &c.mean_vol).filter(|v| v.is_finite())
                    {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            finish_range(lo, hi, f.signed())
        };
        if self.global_range {
            if let Some(r) = c.ranges.get(&f) {
                return *r;
            }
            let r = calc(frames, c);
            c.ranges.insert(f, r);
            r
        } else {
            calc(&frames[fr.min(frames.len() - 1)..=fr.min(frames.len() - 1)], c)
        }
    }

    /// Color range of the cylinder / rotary gas for the field (None: no cylinders/rotors, or the field has no value).
    fn cyl_range(&mut self, l: &FlowLayout, frames: &[FlowFrame], fr: usize) -> Option<(f32, f32)> {
        if l.cyls.is_empty() && l.rotors.is_empty() {
            return None;
        }
        let f = self.field;
        let c = self.cache.as_mut().unwrap();
        let calc = |frames: &[FlowFrame], c: &Cache| -> Option<(f32, f32)> {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for x in frames {
                for cy in &l.cyls {
                    if let Some(v) = vol_val(f, x, cy.vol, &c.mean_vol).filter(|v| v.is_finite()) {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                for ro in &l.rotors {
                    for &vi in &ro.vols {
                        if let Some(v) = vol_val(f, x, vi, &c.mean_vol).filter(|v| v.is_finite()) {
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                    }
                }
            }
            lo.is_finite().then(|| finish_range(lo, hi, f.signed()))
        };
        if self.global_range {
            if let Some(r) = c.cyl_ranges.get(&f) {
                return Some(*r);
            }
            let r = calc(frames, c)?;
            c.cyl_ranges.insert(f, r);
            Some(r)
        } else {
            let k = fr.min(frames.len() - 1);
            calc(&frames[k..=k], c)
        }
    }

    fn cmap(&self) -> Colormap {
        self.cmap.unwrap_or(self.field.default_cmap())
    }

    /// Settings in the tree on the left.
    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(l) = &r.flow else {
            if has_hyd_data(r) {
                self.hyd_tree(ui, r);
            }
            return;
        };
        let u_len = UnitSel::get(ui.ctx(), "m");
        let dark = ui.visuals().dark_mode;
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::semibold("Color by").size(12.0).color(theme::ink_primary(dark)));
            icons::tool_button(
                ui,
                ui_icons::HELP,
                14.0,
                "Drag to pan, scroll / pinch to zoom, double-click to fit.\nClick a pipe, vessel, cylinder or flow element to inspect & plot quantities; hover for values.\nClick the colorbar to configure colormap, Auto/Global/Manual range or log scale.\nIn the x–t diagram, click or drag vertically to seek time.",
            );
        });
        let mut fields = vec![
            FField::Pressure,
            FField::Acoustic,
            FField::Temperature,
            FField::Velocity,
            FField::Mach,
            FField::Density,
        ];
        fields.extend((0..l.species.len()).map(FField::Species));
        for f in fields {
            let us = field_sel(ui.ctx(), f);
            let lbl = if us.shown.is_empty() { f.name(l) } else { format!("{} [{}]", f.name(l), us.shown) };
            if ui.radio(self.field == f, lbl).clicked() {
                self.field = f;
                self.scale.manual = false;
                self.xt = None;
            }
        }
        let n_comps = l.pipes.len() + l.vols.len() + l.flows.len() + l.ecus.len() + l.mics.len();
        self.qs.header(ui, "Components", n_comps);
        let (np, nv, nf) = (l.pipes.len(), l.vols.len(), l.flows.len());
        if let Some(ci) = self.sel_index(l) {
            self.qs.ensure_defaults(ci, &qtys(r, l, ci));
        }
        self.qs.track(self.sel_index(l));
        self.qs.begin_tree(r.flow_frames.len().max(r.sample_count()));
        let sel = self.sel_index(l);
        for (i, p) in l.pipes.iter().enumerate() {
            let txt = format!("{} — {} {}, {} cells", p.comp, fmt2(u_len.v(p.len)), u_len.shown, p.n);
            if self.qs.node(ui, i, &txt, sel == Some(i), &|| qtys(r, l, i)) {
                self.pipe = Some(i);
                self.comp = None;
                self.extra_comp = None;
                self.xt = None;
                self.detail_cam.fitted = false;
            }
        }
        for (i, v) in l.vols.iter().enumerate().filter(|(_, v)| v.show && v.kind != "junction") {
            let label =
                if v.kind == "gas_ambient" { format!("{} (ambient)", v.comp) } else { format!("{} (volume)", v.comp) };
            if self.qs.node(ui, np + i, &label, sel == Some(np + i), &|| qtys(r, l, np + i)) {
                self.comp = Some((true, i));
                self.pipe = None;
                self.extra_comp = None;
            }
        }
        for cy in &l.cyls {
            if self.qs.node(ui, np + cy.vol, &format!("{} (cylinder)", cy.comp), sel == Some(np + cy.vol), &|| {
                qtys(r, l, np + cy.vol)
            }) {
                self.comp = Some((true, cy.vol));
                self.pipe = None;
                self.extra_comp = None;
            }
        }
        for ro in &l.rotors {
            if self.qs.node(
                ui,
                np + ro.vols[0],
                &format!("{} (rotary rotor)", ro.comp),
                sel == Some(np + ro.vols[0]),
                &|| qtys(r, l, np + ro.vols[0]),
            ) {
                self.comp = Some((true, ro.vols[0]));
                self.pipe = None;
                self.extra_comp = None;
            }
        }
        for (i, f) in l.flows.iter().enumerate().filter(|(_, f)| f.show) {
            if self.qs.node(
                ui,
                np + nv + i,
                &format!("{} — {}", f.comp, f.kind.trim_start_matches("gas_")),
                sel == Some(np + nv + i),
                &|| qtys(r, l, np + nv + i),
            ) {
                self.comp = Some((false, i));
                self.pipe = None;
                self.extra_comp = None;
            }
        }
        for (i, e) in l.ecus.iter().enumerate() {
            let ci = np + nv + nf + i;
            if self.qs.node(ui, ci, &format!("{} (ECU)", e.comp), sel == Some(ci), &|| qtys(r, l, ci)) {
                self.extra_comp = Some((false, i));
                self.pipe = None;
                self.comp = None;
            }
        }
        for (i, m) in l.mics.iter().enumerate() {
            let ci = np + nv + nf + l.ecus.len() + i;
            if self.qs.node(ui, ci, &format!("{} (microphone)", m.comp), sel == Some(ci), &|| qtys(r, l, ci)) {
                self.extra_comp = Some((true, i));
                self.pipe = None;
                self.comp = None;
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.select_index(l, ci);
        }
    }

    /// The network at frame `k` of `r` (case `case`).
    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(l) = &r.flow else {
            if has_hyd_data(r) {
                self.show_hyd(ui, case, r, k);
                return;
            }
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_FLUIDS,
                "No flow network",
                "This case does not contain a 1D gas-dynamics or hydraulic network.",
            );
            return;
        };
        if r.flow_frames.is_empty() {
            if has_hyd_data(r) {
                self.show_hyd(ui, case, r, k);
                return;
            }
            super::mech_view::not_recorded_state(
                ui,
                ui_icons::PHYS_FLUIDS,
                "No flow states stored",
                "Run the study to record gas-network flow frames.",
            );
            return;
        }
        self.ensure_cache(case, r);
        if k != self.last_k {
            self.last_k = k;
            self.seek_k = None;
        }
        let k = self.seek_k.unwrap_or(k).min(r.flow_frames.len() - 1);
        if let Some(ci) = self.sel_index(l) {
            self.qs.ensure_defaults(ci, &qtys(r, l, ci));
        }
        let fr = &r.flow_frames[k];
        // Unit selections for schematic readouts, labels, hover & colorbar
        let u_field = field_sel(ui.ctx(), self.field);
        let u_p = pressure_sel(ui.ctx());
        let u_pa = UnitSel::get(ui.ctx(), "Pa"); // sound pressure
        let u_t = UnitSel::get(ui.ctx(), "K");
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
        let u_rho = UnitSel::get(ui.ctx(), "kg/m³");
        let u_len = UnitSel::get(ui.ctx(), "m");
        let u_force = UnitSel::get(ui.ctx(), "N");

        self.scale.global_range = self.global_range;
        self.scale.auto_cmap = self.cmap.is_none();
        if let Some(w) = self.cmap.and_then(|c| c.as_wbm()) {
            self.scale.cmap = w;
        }
        let (auto_lo, auto_hi) = self.range(l, &r.flow_frames, k);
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
        let log_scale = self.scale.log_scale && !self.field.signed() && hi_d > 0.0;
        let (c_lo, c_hi) = if log_scale {
            let lhi = hi_d.max(1e-30).log10();
            let llo = lo_d.max(hi_d * 1e-6).max(1e-30).log10().min(lhi - 0.1);
            (llo, lhi)
        } else {
            (lo_d, hi_d)
        };
        let cmap = self.cmap();
        let cm_disp = move |vd: f32| -> Color32 {
            let mv = if log_scale { vd.max(1e-30).log10() } else { vd };
            let t = ((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0);
            let c = colormap::eval_rgb(cmap, t as f64);
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let u_fa = u_field.a;
        let u_fb = u_field.b;
        let cm = move |v_native: f32| -> Color32 { cm_disp((u_fa * v_native as f64 + u_fb) as f32) };

        let cyl_rng = if self.cyl_own { self.cyl_range(l, &r.flow_frames, k) } else { None };
        let (clo_d, chi_d) = match cyl_rng {
            Some((a, b)) => {
                let da = u_field.v(a as f64) as f32;
                let db = u_field.v(b as f64) as f32;
                if da <= db { (da, db) } else { (db, da) }
            }
            None => (lo_d, hi_d),
        };
        let cmc_disp = move |vd: f32| -> Color32 {
            let t = ((vd - clo_d) / (chi_d - clo_d).max(1e-30)).clamp(0.0, 1.0);
            let c = colormap::eval_rgb(cmap, t as f64);
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let cmc = move |v_native: f32| -> Color32 { cmc_disp((u_fa * v_native as f64 + u_fb) as f32) };

        let shaped_sel = self.pipe.filter(|i| l.pipes.get(*i).is_some_and(|g| g.outline.is_some()));
        let ctx = ui.ctx().clone();
        let vis_net = viewer_layout::is_visible(&ctx, "flow", "network", true);
        let vis_wave = viewer_layout::is_visible(&ctx, "flow", "wave", true);
        let vis_plots = viewer_layout::is_visible(&ctx, "flow", "plots", true);
        self.panel = vis_plots;
        let has_bottom_data = !l.pipes.is_empty()
            || self.comp.is_some()
            || self.extra_comp.is_some()
            || !self.qs.is_empty();
        let show_bottom = (vis_wave || vis_plots) && has_bottom_data;
        let panel_h = if show_bottom {
            viewer_layout::scaled_height(&ctx, "flow", "bottom", 230.0, 140.0, 760.0)
        } else {
            0.0
        };
        if self.detail && vis_net {
            match shaped_sel {
                Some(pi) => {
                    self.detail_view(ui, case, r, k, pi, panel_h, (auto_lo, auto_hi));
                    return;
                }
                None => self.detail = false,
            }
        }
        let dark = ui.visuals().dark_mode;
        let vp_h = ui.available_height();
        let tf = viewkit::TimeFormat::for_span(
            r.flow_frames.first().map_or(0.0, |f| f.t),
            r.flow_frames.last().map_or(0.0, |f| f.t),
            r.flow_frames.len(),
        );
        let subtitle = if self.seek_k.is_some() {
            format!("{} · {} · t = {} (x–t seek)", r.case_name, self.field.name(l), tf.fmt_with_unit(fr.t))
        } else {
            format!("{} · {} · t = {}", r.case_name, self.field.name(l), tf.fmt_with_unit(fr.t))
        };
        let mut do_fit = false;
        let old_cmap = self.cmap;
        let mut hdr_cmap = self.cmap;
        let mut hdr_markers = self.markers;
        let mut hdr_labels = self.labels;
        let mut hdr_values = self.values;
        let mut hdr_wires = self.wires;
        let mut hdr_panel = self.panel;
        let mut hdr_global = self.global_range;
        let mut hdr_cyl = self.cyl_own;
        let mut hdr_to_scale = self.to_scale;
        let mut hdr_width = self.width;
        let mut hdr_detail = false;
        let has_cyl = !l.cyls.is_empty() || !l.rotors.is_empty();
        let has_shaped = l.pipes.iter().any(|p| p.outline.is_some());

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("flow_dash_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        // ------------------------------------------------ KPI strip
                        self.render_kpi_strip(ui, l, fr);

                        let base_canvas_h = if show_bottom {
                            (vp_h * 0.48).clamp(250.0, 460.0)
                        } else {
                            (vp_h - 140.0).max(260.0)
                        };
                        let net_h = viewer_layout::scaled_height(&ctx, "flow", "network", base_canvas_h, 180.0, 900.0);

                        // ------------------------------------------------ Top wide flow network card
                        if vis_net {
                        viewkit::viz_card(
                            ui,
                            "Flow network",
                            Some(&subtitle),
                            |ui| {
                                if viewkit::fit_button(ui).clicked() {
                                    do_fit = true;
                                }
                                viewkit::toggle_chip(ui, &mut hdr_markers, "Markers", "Show moving gas-velocity direction markers");
                                viewkit::toggle_chip(ui, &mut hdr_labels, "Labels", "Show component name labels on the schematic");
                                viewkit::toggle_chip(ui, &mut hdr_values, "Values", "State values next to volumes, cylinders and flow elements");
                                viewkit::toggle_chip(ui, &mut hdr_panel, "Plots", "Result panel: checked quantities, profile and x–t diagram");
                                ui.menu_button("Display", |ui| {
                                    ui.checkbox(&mut hdr_global, "Range over the whole run")
                                        .on_hover_text("Stable colors over the animation; off: the range of the shown frame");
                                    if has_cyl {
                                        ui.checkbox(&mut hdr_cyl, "Cylinders on their own color range").on_hover_text("Cylinder/rotor gas is colored on its own scale (legend at the bottom right): combustion pressures and temperatures would otherwise saturate the pipe range; off: the same scale as the pipes");
                                    }
                                    ui.checkbox(&mut hdr_wires, "Control wires").on_hover_text("ECU wires to throttles, injectors and spark plugs, and its sensor taps (always shown; otherwise only while hovering the ECU)");
                                    ui.add(egui::Slider::new(&mut hdr_width, 0.2..=5.0).logarithmic(true).text("tube width ×"))
                                        .on_hover_text("Drawn diameter scale (diameters stay proportional to each other)");
                                    if has_shaped {
                                        ui.separator();
                                        ui.label("Shaped components");
                                        ui.selectable_value(&mut hdr_to_scale, true, "To scale").on_hover_text("Components with a known geometry (a nozzle wall contour, a duct with a varying area) are drawn to scale inside their box: true contour, equal scaling in x and r, colored per cell");
                                        ui.selectable_value(&mut hdr_to_scale, false, "Schematic").on_hover_text("Every pipe as a tube along its wiring on the map (diameters in proportion, lengths not)");
                                        if shaped_sel.is_some()
                                            && ui
                                                .button("Detail view of the selected component")
                                                .on_hover_text("The selected component alone at full size (also: double-click it on the map)")
                                                .clicked()
                                        {
                                            hdr_detail = true;
                                            ui.close();
                                        }
                                    }
                                });
                                viewkit::colormap_option_combo(ui, "flow_hdr_cmap", 92.0, "Auto", &mut hdr_cmap);
                                ui.label("Colormap");
                            },
                            |ui| {
                                let canvas_h = net_h;
                                let (resp, painter) = ui.allocate_painter(
                                    Vec2::new(ui.available_width().max(200.0), canvas_h),
                                    Sense::click_and_drag(),
                                );
                                let rect = resp.rect;
                                let (_bg, tc, wall) = viewkit::theme(dark);
                                let sel_col = theme::iface_active(dark);
                                let sel_halo = Color32::from_rgba_unmultiplied(
                                    sel_col.r(),
                                    sel_col.g(),
                                    sel_col.b(),
                                    if dark { 90 } else { 115 },
                                );
                                let sel_stroke_col =
                                    Color32::from_rgba_unmultiplied(sel_col.r(), sel_col.g(), sel_col.b(), 220);
                                viewkit::paint_viewport_backdrop(&painter, rect, dark);
        // camera (shared viewkit::Cam, synced with external `pub fitted`)
        if !self.fitted {
            self.cam.fitted = false;
        }
        self.cam.handle(ui, &resp, l.lo, l.hi, 115.0);
        self.fitted = self.cam.fitted;
        let (zoom, pan, origin) = (self.cam.zoom, self.cam.pan, rect.min);
        let pointer = resp.hover_pos();
        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
        let painter = painter.with_clip_rect(rect);
        let cache = self.cache.as_ref().unwrap();
        // drawn tube width: the median pipe diameter is 8 canvas units
        let mut ds: Vec<f32> = l.pipes.iter().flat_map(|p| p.d.iter().copied()).filter(|d| *d > 0.0).collect();
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let d_med = ds.get(ds.len() / 2).copied().unwrap_or(0.04).max(1e-6);
        let dscale = self.width * 11.0 / d_med;
        let half_w = |d: f32| (0.5 * d * dscale).min(24.0 * self.width) * zoom;
        let font = FontId::proportional((11.5 * zoom.sqrt()).clamp(11.0, 14.5));
        let small = FontId::proportional((10.5 * zoom.sqrt()).clamp(theme::FONT_MIN, 13.0));
        let mut labels: Vec<(Pos2, String)> = vec![];
        let mut tips: Vec<(f32, String)> = vec![];
        let mut clicked_pipe: Option<usize> = None;
        let mut open_detail: Option<usize> = None;
        let mut clicked_comp: Option<(bool, usize)> = None;
        let mut clicked_extra: Option<(bool, usize)> = None;
        let hover_d = |p: Pos2| pointer.map(|q| (q - p).length()).unwrap_or(f32::INFINITY);

        // ------------------------------------------------------------ connector lines
        for ln in &l.links {
            painter.line_segment(
                [to(ln[0]), to(ln[1])],
                Stroke::new((1.6 * zoom.sqrt()).max(1.0), wall.gamma_multiply(0.7)),
            );
        }
        // ECU read-outs (boxes are laid out first: hovering one reveals its control wires)
        let ecu_font = FontId::monospace((10.5 * zoom.sqrt()).clamp(theme::FONT_MIN, 13.0));
        let ecu_boxes: Vec<(Rect, Vec<String>, f64)> = l
            .ecus
            .iter()
            .enumerate()
            .map(|(ei, eg)| {
                let e = fr.ecus.get(ei).cloned().unwrap_or_default();
                let g = |k: usize| e.get(k).copied().unwrap_or(f32::NAN) as f64;
                let lines = vec![
                    format!("{} rpm", fmt2(g(0))),
                    format!("pedal {} %  thr {} %", fmt2(g(1)), fmt2(g(2))),
                    format!("MAP {} {}", fmt2(u_p.v(g(3) * 1e5)), u_p.shown),
                    format!("spark {}° BTDC", fmt2(g(4))),
                    format!("fuel {} mg / {} ms", fmt2(g(5)), fmt2(g(6))),
                    if g(7).is_finite() && g(7) > 0.0 {
                        format!("λ {}  trim {} %", fmt2(g(7)), fmt2(g(8)))
                    } else {
                        "λ –".into()
                    },
                ];
                let lh = ecu_font.size * 1.25;
                let w =
                    lines.iter().map(|t| t.chars().count()).max().unwrap_or(10) as f32 * ecu_font.size * 0.62 + 14.0;
                (Rect::from_center_size(to(eg.pos), Vec2::new(w, lh * (lines.len() as f32 + 1.0) + 8.0)), lines, g(9))
            })
            .collect();
        let ecu_hot = ecu_boxes.iter().any(|(r, _, _)| pointer.is_some_and(|p| r.expand(4.0).contains(p)));
        // control wires (ECU → throttles, injectors, spark plugs) and sensor taps: only on demand
        if self.wires || ecu_hot {
            let sub_c = theme::subassembly(dark);
            let sig_col = Color32::from_rgba_unmultiplied(sub_c.r(), sub_c.g(), sub_c.b(), 205);
            for ln in &l.signals {
                for sh in Shape::dashed_line(&[to(ln[0]), to(ln[1])], Stroke::new(1.3, sig_col), 4.0, 3.0) {
                    painter.add(sh);
                }
            }
            let tap_c = theme::domain_color(Domain::Gas, dark);
            let tap_stroke = Color32::from_rgba_unmultiplied(tap_c.r(), tap_c.g(), tap_c.b(), 205);
            for ln in &l.sensors {
                for sh in Shape::dashed_line(&[to(ln[0]), to(ln[1])], Stroke::new(1.3, tap_stroke), 2.0, 3.0) {
                    painter.add(sh);
                }
                painter.circle_filled(to(ln[1]), 2.5, tap_c);
            }
        }

        // ------------------------------------------------------------ pipes
        for (pi, p) in l.pipes.iter().enumerate() {
            if p.n == 0 || p.path.len() < 2 {
                continue;
            }
            // components with a geometry outline: to scale inside their box on the map
            if self.to_scale
                && !p.periodic
                && let Some(o) = p.outline.as_ref()
            {
                let tgt =
                    Rect::from_center_size(to([o.frame[0], o.frame[1]]), Vec2::new(o.frame[2], o.frame[3]) * zoom)
                        .shrink(4.0 * zoom);
                let cx = ScaleCtx {
                    field: self.field,
                    fr,
                    mean: &cache.mean_pipe,
                    r,
                    k,
                    l,
                    cm: &cm,
                    wall,
                    tc,
                    dark,
                    selected: self.pipe == Some(pi) && self.panel,
                    u_field: &u_field,
                    u_p: &u_p,
                    u_t: &u_t,
                    u_vel: &u_vel,
                };
                let ends = [to(p.path[0]), to(p.path[p.path.len() - 1])];
                if let Some(t) = draw_scaled(&painter, &cx, pi, p, o, tgt, false, pointer, Some(ends)) {
                    tips.push((0.0, t));
                    if resp.clicked() {
                        clicked_pipe = Some(pi);
                    }
                    if resp.double_clicked() {
                        open_detail = Some(pi);
                    }
                }
                if self.labels {
                    labels.push((Pos2::new(tgt.center().x, tgt.bottom() + 9.0 * zoom.sqrt()), p.comp.clone()));
                }
                continue;
            }
            let path = PathS::new(p.path.iter().map(|q| to(*q)).collect());
            let sel = self.pipe == Some(pi) && self.panel;
            // stations: the cell faces and the path vertices
            let mut st: Vec<f32> = (0..=p.n).map(|j| j as f32 / p.n as f32).collect();
            st.extend(path.vertex_s());
            st.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            st.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
            let val_at = |s: f32| -> f32 {
                let x = s * p.n as f32 - 0.5;
                let (c0, w) = if p.periodic {
                    (x.floor(), x - x.floor())
                } else {
                    (
                        x.floor().clamp(0.0, (p.n - 1) as f32),
                        (x - x.floor().clamp(0.0, (p.n - 1) as f32)).clamp(0.0, 1.0),
                    )
                };
                let ci = |c: f32| -> usize {
                    if p.periodic { (c as isize).rem_euclid(p.n as isize) as usize } else { (c as usize).min(p.n - 1) }
                };
                let (a, b) = (
                    cell_val(self.field, fr, pi, ci(c0), &cache.mean_pipe),
                    cell_val(self.field, fr, pi, ci(c0 + 1.0), &cache.mean_pipe),
                );
                a + (b - a) * w
            };
            let d_at = |s: f32| -> f32 {
                let x = (s * p.n as f32).clamp(0.0, p.n as f32);
                let j = (x.floor() as usize).min(p.n.saturating_sub(1));
                let w = x - j as f32;
                p.d[j] + (p.d[(j + 1).min(p.d.len() - 1)] - p.d[j]) * w
            };
            let mut mesh = Mesh::default();
            let mut left = vec![];
            let mut right = vec![];
            for (i, s) in st.iter().enumerate() {
                let (c, t) = path.at(*s);
                let nrm = rot(t);
                let w = half_w(d_at(*s)).max(1.2);
                let col = cm(val_at(*s));
                let (lp, rp) = (c + nrm * w, c - nrm * w);
                left.push(lp);
                right.push(rp);
                mesh.colored_vertex(lp, mix(col, Color32::BLACK, 0.28));
                mesh.colored_vertex(c, mix(col, Color32::WHITE, 0.22));
                mesh.colored_vertex(rp, mix(col, Color32::BLACK, 0.28));
                if i > 0 {
                    let b = (3 * i) as u32;
                    let a = b - 3;
                    mesh.add_triangle(a, a + 1, b);
                    mesh.add_triangle(a + 1, b + 1, b);
                    mesh.add_triangle(a + 1, a + 2, b + 1);
                    mesh.add_triangle(a + 2, b + 2, b + 1);
                }
                // hover: nearest station
                let dh = hover_d(c);
                if dh <= w + 3.0 {
                    let cell = ((*s * p.n as f32) as usize).min(p.n - 1);
                    let v = fr.pipes.get(pi).map(|v| &v[cell * CELL_STRIDE..cell * CELL_STRIDE + CELL_STRIDE]);
                    if let Some(v) = v {
                        tips.push((
                            dh,
                            format!(
                                "{} at x = {} {} (cell {})\np = {} {}\nT = {} {}\nu = {} {},  Ma = {}\nρ = {} {}\nd = {} mm",
                                p.comp,
                                fmt2(u_len.v(p.len * (cell as f64 + 0.5) / p.n as f64)),
                                u_len.shown,
                                cell + 1,
                                fmt2(u_p.v(v[0] as f64)),
                                u_p.shown,
                                fmt2(u_t.v(v[1] as f64)),
                                u_t.shown,
                                fmt2(u_vel.v(v[2] as f64)),
                                u_vel.shown,
                                fmt2((v[2].abs() / v[4].max(1e-6)) as f64),
                                fmt2(u_rho.v(v[3] as f64)),
                                u_rho.shown,
                                fmt2(d_at(*s) as f64 * 1e3)
                            ),
                        ));
                        if resp.clicked() {
                            clicked_pipe = Some(pi);
                        }
                    }
                }
            }
            if sel {
                // selection halo behind the tube
                painter.add(Shape::line(left.clone(), Stroke::new(7.0, sel_halo)));
                painter.add(Shape::line(right.clone(), Stroke::new(7.0, sel_halo)));
            }
            painter.add(Shape::mesh(mesh));
            let ws = Stroke::new(1.2, wall);
            painter.add(Shape::line(left.clone(), ws));
            painter.add(Shape::line(right.clone(), ws));
            // closed ends: an end wall
            for (e, closed) in p.closed.iter().enumerate() {
                if *closed && !p.periodic {
                    let i = if e == 0 { 0 } else { left.len() - 1 };
                    painter.line_segment([left[i], right[i]], Stroke::new((3.0 * zoom.sqrt()).max(2.0), wall));
                }
            }
            // flow markers (luminance-adaptive ink over pipe fill)
            if self.markers && cache.umax > 0.0 {
                let m = ((path.len() / 26.0).floor() as usize).clamp(2, 400);
                for i in 0..m {
                    let s0 = (i as f32 + 0.5) / m as f32;
                    let c0 = ((s0 * p.n as f32) as usize).min(p.n - 1);
                    let xi = cache.xi.get(k).and_then(|f| f.get(pi)).and_then(|v| v.get(c0)).copied().unwrap_or(0.0);
                    let frac = (0.5 + xi / p.len.max(1e-9) as f32 * m as f32).rem_euclid(1.0);
                    let s = (i as f32 + frac) / m as f32;
                    let cell = ((s * p.n as f32) as usize).min(p.n - 1);
                    let u = fr.pipes.get(pi).and_then(|v| v.get(cell * CELL_STRIDE + 2)).copied().unwrap_or(0.0);
                    let a = (u.abs() / cache.umax * 2.0).clamp(0.0, 1.0);
                    if a < 0.04 {
                        continue;
                    }
                    let (c, t) = path.at(s);
                    let w = half_w(d_at(s)).max(1.2);
                    let sz = (0.75 * w).clamp(2.0, 7.0);
                    let dir = if u >= 0.0 { t } else { -t };
                    let n = rot(dir);
                    let pipe_col = mix(cm(val_at(s)), Color32::WHITE, 0.14);
                    let ink = theme::contrast_ink(pipe_col);
                    let col = Color32::from_rgba_unmultiplied(ink.r(), ink.g(), ink.b(), (90.0 + 165.0 * a) as u8);
                    painter.add(Shape::line(
                        vec![c - dir * sz * 0.5 + n * sz * 0.7, c + dir * sz * 0.5, c - dir * sz * 0.5 - n * sz * 0.7],
                        Stroke::new((sz * 0.35).clamp(1.0, 2.2), col),
                    ));
                }
            }
            if self.labels {
                if p.periodic {
                    // ring: the name in its middle
                    let n = path.pts.len().max(1) as f32;
                    let c = path.pts.iter().fold(Vec2::ZERO, |a, q| a + q.to_vec2()) / n;
                    labels.push((c.to_pos2(), p.comp.clone()));
                } else {
                    let (c, t) = path.at(0.5);
                    labels.push((c + rot(t) * (half_w(d_at(0.5)) + 9.0), p.comp.clone()));
                }
            }
            if p.periodic {
                // tracked wave: peak pressure position
                if let Some(v) = fr.pipes.get(pi) {
                    let (imax, _) = (0..p.n).fold((0, f32::NEG_INFINITY), |a, c| {
                        if v[c * CELL_STRIDE] > a.1 { (c, v[c * CELL_STRIDE]) } else { a }
                    });
                    let (c, t) = path.at((imax as f32 + 0.5) / p.n as f32);
                    let w = half_w(p.d[0]) + 5.0;
                    painter.line_segment([c + rot(t) * w, c - rot(t) * w], Stroke::new(2.2, sel_col));
                }
            }
        }

        // ------------------------------------------------------------ volumes
        let vmax = l.vols.iter().filter(|v| v.show && !v.fixed).map(|v| v.v).fold(0.0f64, f64::max).max(1e-12);
        let amb_col = theme::domain_color(Domain::Gas, dark);
        for (vi, v) in l.vols.iter().enumerate() {
            if !v.show {
                continue;
            }
            let c = to(v.pos);
            let val = vol_val(self.field, fr, vi, &cache.mean_vol);
            let fill = val.map(&cm).unwrap_or_else(|| theme::border_strong(dark));
            let st = fr.vols.get(vi).copied().unwrap_or([0.0; 5]);
            let (rect_v, rad) = match v.kind.as_str() {
                "junction" => {
                    let r = (5.0 * zoom).max(3.0);
                    painter.circle_filled(c, r, fill);
                    painter.circle_stroke(c, r, Stroke::new(1.0, wall));
                    (Rect::from_center_size(c, Vec2::splat(2.0 * r)), r)
                }
                "gas_ambient" => {
                    let r = 15.0 * zoom;
                    painter.circle_filled(
                        c,
                        r,
                        Color32::from_rgba_unmultiplied(amb_col.r(), amb_col.g(), amb_col.b(), 48),
                    );
                    for i in 0..3 {
                        painter.circle_stroke(
                            c,
                            r * (0.55 + 0.25 * i as f32),
                            Stroke::new(
                                1.1,
                                Color32::from_rgba_unmultiplied(amb_col.r(), amb_col.g(), amb_col.b(), 160 - 40 * i),
                            ),
                        );
                    }
                    icons::paint(
                        &painter,
                        Rect::from_center_size(c, Vec2::splat(18.0 * zoom.sqrt())),
                        views::WAVE,
                        amb_col,
                    );
                    (Rect::from_center_size(c, Vec2::splat(2.0 * r)), r)
                }
                _ => {
                    let s = if v.tag == "cavity" {
                        10.0 + 22.0 * (v.v / vmax).cbrt() as f32
                    } else {
                        22.0 + 30.0 * (v.v / vmax).cbrt() as f32
                    };
                    let sz = if v.kind == "gas_combustor" {
                        Vec2::new(1.7 * s, s)
                    } else if v.tag == "cavity" {
                        Vec2::splat(s)
                    } else {
                        Vec2::new(1.15 * s, s)
                    } * zoom;
                    let r = Rect::from_center_size(c, sz);
                    let cr = if v.tag == "cavity" { (0.5 * sz.y) as u8 } else { (0.22 * sz.y).min(255.0) as u8 };
                    painter.rect_filled(r, CornerRadius::same(cr), fill);
                    // highlight band: a vessel look
                    painter.rect_filled(
                        Rect::from_min_max(
                            r.min + Vec2::new(sz.x * 0.12, sz.y * 0.12),
                            Pos2::new(r.max.x - sz.x * 0.12, r.min.y + sz.y * 0.28),
                        ),
                        CornerRadius::same(cr / 2),
                        Color32::from_white_alpha(28),
                    );
                    painter.rect_stroke(
                        r,
                        CornerRadius::same(cr),
                        Stroke::new((2.2 * zoom.sqrt()).max(1.4), wall),
                        StrokeKind::Outside,
                    );
                    // combustion: a flame by the heat release rate
                    let hm = cache.vol_hrr.get(vi).copied().unwrap_or(0.0);
                    if hm > 0.0 && st[4] > 0.0 {
                        let a = (st[4] / hm).clamp(0.0, 1.0);
                        flame(
                            &painter,
                            r.center_bottom() - Vec2::new(0.0, sz.y * 0.12),
                            sz.y * 0.7 * (0.4 + 0.6 * a),
                            a,
                        );
                    }
                    (r, 0.5 * sz.y)
                }
            };
            let _ = rad;
            if self.comp == Some((true, vi)) {
                painter.rect_stroke(
                    rect_v.expand(5.0 * zoom.sqrt()),
                    CornerRadius::same(6),
                    Stroke::new(3.0, sel_stroke_col),
                    StrokeKind::Outside,
                );
            }
            if pointer.is_some_and(|p| rect_v.expand(2.0).contains(p)) {
                if resp.clicked() && v.kind != "junction" {
                    clicked_comp = Some((true, vi));
                }
                tips.push((
                    0.0,
                    format!(
                        "{}{}\np = {} {}\nT = {} {}\nρ = {} {}\nφ = {}{}\nV = {} L",
                        v.comp,
                        if v.tag.is_empty() { String::new() } else { format!(" {}", v.tag) },
                        fmt2(u_p.v(st[0] as f64)),
                        u_p.shown,
                        fmt2(u_t.v(st[1] as f64)),
                        u_t.shown,
                        fmt2(u_rho.v(st[2] as f64)),
                        u_rho.shown,
                        fmt2(st[3] as f64),
                        if st[4] != 0.0 { format!("\nheat release {} W", fmt2(st[4] as f64)) } else { String::new() },
                        fmt2(v.v * 1e3)
                    ),
                ));
            }
            if v.kind != "junction" {
                if self.labels && v.tag.is_empty() {
                    labels.push((rect_v.center_top() - Vec2::new(0.0, 8.0), v.comp.clone()));
                }
                if self.values && !v.fixed {
                    painter.text(
                        rect_v.center(),
                        Align2::CENTER_CENTER,
                        format!(
                            "{} {}\n{} {}",
                            fmt2(u_p.v(st[0] as f64)),
                            u_p.shown,
                            fmt2(u_t.v(st[1] as f64)),
                            u_t.shown
                        ),
                        small.clone(),
                        contrast(fill),
                    );
                }
            }
        }

        // ------------------------------------------------------------ flow elements
        let heat_c = theme::domain_color(Domain::Heat, dark);
        let fluid_c = theme::domain_color(Domain::Fluid, dark);
        let ac_c = theme::domain_color(Domain::Acoustic, dark);
        for (fi, f) in l.flows.iter().enumerate() {
            if !f.show {
                continue;
            }
            let st = fr.flows.get(fi).copied().unwrap_or([0.0; 3]);
            let (mmax, amax) = cache.flow_max.get(fi).copied().unwrap_or((0.0, 0.0));
            let c = to(f.pos);
            let dir = match f.b {
                Some(b) => (Vec2::new(b[0] - f.a[0], b[1] - f.a[1])).normalized(),
                None => (Vec2::new(f.a[0] - f.pos[0], f.a[1] - f.pos[1])).normalized(),
            };
            let dir = if dir.x.is_finite() && dir.length() > 0.5 { dir } else { Vec2::X };
            let n = rot(dir);
            let (lg, hg) = (34.0 * zoom, 20.0 * zoom);
            let open = st[1].clamp(0.0, 1.0);
            let body = theme::border_strong(dark);
            let q = |a: f32, b: f32| c + dir * a * lg * 0.5 + n * b * hg * 0.5;
            match f.kind.as_str() {
                "gas_orifice" | "gas_valve" => {
                    // housing
                    painter.add(Shape::closed_line(
                        vec![q(-1.0, 1.0), q(1.0, 1.0), q(1.0, -1.0), q(-1.0, -1.0)],
                        Stroke::new(1.2, wall),
                    ));
                    if f.kind == "gas_orifice" {
                        let g = 0.12 + 0.75 * open;
                        for sgn in [1.0, -1.0] {
                            painter.add(Shape::convex_polygon(
                                vec![q(-0.12, sgn), q(0.12, sgn), q(0.12, sgn * g), q(-0.12, sgn * g)],
                                body,
                                Stroke::new(1.0, wall),
                            ));
                        }
                    } else {
                        let col = mix(body, theme::success(dark), open);
                        painter.add(Shape::convex_polygon(
                            vec![q(-0.9, 0.9), q(0.0, 0.0), q(-0.9, -0.9)],
                            col,
                            Stroke::new(1.0, wall),
                        ));
                        painter.add(Shape::convex_polygon(
                            vec![q(0.9, 0.9), q(0.9, -0.9), q(0.0, 0.0)],
                            col,
                            Stroke::new(1.0, wall),
                        ));
                        // stem: lifted by the opening
                        painter.line_segment([q(0.0, 0.0), q(0.0, 1.2 + 0.8 * open)], Stroke::new(2.0, wall));
                    }
                }
                "gas_nozzle" => {
                    let ratio = if f.d > 0.0 { (f.d2 / f.d) as f32 } else { 1.5 };
                    let (wi, wt, we) = (1.0, 0.45, (0.45 * ratio).clamp(0.45, 1.6));
                    let pts_top = [q(-1.0, wi), q(0.1, wt), q(1.0, we)];
                    let pts_bot = [q(-1.0, -wi), q(0.1, -wt), q(1.0, -we)];
                    let mut m = Mesh::default();
                    for (a, b) in pts_top.iter().zip(pts_bot.iter()) {
                        m.colored_vertex(*a, body);
                        m.colored_vertex(*b, body);
                    }
                    for i in 0..2u32 {
                        m.add_triangle(2 * i, 2 * i + 1, 2 * i + 2);
                        m.add_triangle(2 * i + 1, 2 * i + 3, 2 * i + 2);
                    }
                    painter.add(Shape::mesh(m));
                    painter.add(Shape::line(pts_top.to_vec(), Stroke::new(1.6, wall)));
                    painter.add(Shape::line(pts_bot.to_vec(), Stroke::new(1.6, wall)));
                    // plume
                    if amax > 0.0 && st[2] > 0.0 {
                        let a = (st[2] / amax).clamp(0.0, 1.0);
                        let len = lg * (0.4 + 2.2 * a);
                        let e = c + dir * lg * 0.5;
                        let mut m = Mesh::default();
                        let hot =
                            Color32::from_rgba_unmultiplied(heat_c.r(), heat_c.g(), heat_c.b(), (200.0 * a) as u8 + 30);
                        let cold = Color32::from_rgba_unmultiplied(heat_c.r(), heat_c.g(), heat_c.b(), 0);
                        m.colored_vertex(e + n * we * hg * 0.5, hot);
                        m.colored_vertex(e - n * we * hg * 0.5, hot);
                        m.colored_vertex(e + dir * len + n * we * hg * 0.9, cold);
                        m.colored_vertex(e + dir * len - n * we * hg * 0.9, cold);
                        m.add_triangle(0, 1, 2);
                        m.add_triangle(1, 3, 2);
                        painter.add(Shape::mesh(m));
                        if self.values {
                            painter.text(
                                e + dir * (len + 6.0),
                                Align2::LEFT_CENTER,
                                format!("{} {}", fmt2(u_force.v(st[2] as f64)), u_force.shown),
                                small.clone(),
                                tc,
                            );
                        }
                    }
                }
                "gas_compressor" | "gas_turbine" => {
                    let (wa, wb) = if f.kind == "gas_compressor" { (1.0, 0.55) } else { (0.55, 1.0) };
                    let pts = vec![q(-1.0, wa), q(1.0, wb), q(1.0, -wb), q(-1.0, -wa)];
                    painter.add(Shape::convex_polygon(pts, body, Stroke::new(1.6, wall)));
                    // rotor: blades turning with the shaft
                    let th = f.shaft.and_then(|s| fr.shafts.get(s)).copied().unwrap_or(0.0);
                    let rr = 0.42 * hg;
                    painter.circle_stroke(c, rr, Stroke::new(1.0, wall));
                    let blade_c = if f.kind == "gas_compressor" { fluid_c } else { heat_c };
                    for b in 0..5 {
                        let a = th + b as f32 * std::f32::consts::TAU / 5.0;
                        let tip = c + Vec2::new(a.cos(), a.sin()) * rr;
                        painter.line_segment([c, tip], Stroke::new(1.8, blade_c));
                    }
                    if self.values {
                        painter.text(
                            c + n * (hg * 0.5 + 8.0),
                            Align2::CENTER_CENTER,
                            format!("π = {}", fmt2(st[2] as f64)),
                            small.clone(),
                            tc,
                        );
                    }
                }
                "gas_throttle" => {
                    painter.add(Shape::closed_line(
                        vec![q(-1.0, 1.0), q(1.0, 1.0), q(1.0, -1.0), q(-1.0, -1.0)],
                        Stroke::new(1.4, wall),
                    ));
                    // butterfly plate: perpendicular to the flow when closed, parallel wide open
                    let th = st[2].to_radians();
                    let pv = n * th.cos() + dir * th.sin();
                    let half = 0.5 * hg * 0.95;
                    painter.line_segment([c - pv * half, c + pv * half], Stroke::new((3.0 * zoom.sqrt()).max(2.0), tc));
                    painter.circle_filled(c, 2.5 * zoom.sqrt(), wall);
                    if self.values {
                        painter.text(
                            c + n * (hg * 0.5 + 8.0),
                            Align2::CENTER_CENTER,
                            format!("{} %", fmt2((open * 100.0) as f64)),
                            small.clone(),
                            tc,
                        );
                    }
                }
                "gas_fuel_injector" => {
                    let tip = c + dir * lg * 0.25;
                    painter.add(Shape::convex_polygon(
                        vec![
                            c - dir * lg * 0.35 + n * hg * 0.22,
                            c - dir * lg * 0.05 + n * hg * 0.22,
                            tip,
                            c - dir * lg * 0.05 - n * hg * 0.22,
                            c - dir * lg * 0.35 - n * hg * 0.22,
                        ],
                        body,
                        Stroke::new(1.2, wall),
                    ));
                    // solenoid band
                    painter.line_segment(
                        [c - dir * lg * 0.2 + n * hg * 0.22, c - dir * lg * 0.2 - n * hg * 0.22],
                        Stroke::new(2.5, theme::warn(dark)),
                    );
                    if st[1] > 0.5 {
                        // the spray ends at the pipe centerline / cylinder wall the injector aims at
                        let reach = ((to(f.a) - tip).length() * 1.05).clamp(lg * 0.4, lg * 1.5);
                        let sp_c = theme::iface_active(dark);
                        for i in 0..14 {
                            let s = (i as f32 * 0.29 + fr.t as f32 * 1777.0).fract();
                            let off = ((i as f32 * 2.3).sin()) * s * hg * 0.45;
                            painter.circle_filled(
                                tip + dir * s * reach + n * off,
                                1.6 * zoom.sqrt(),
                                Color32::from_rgba_unmultiplied(
                                    sp_c.r(),
                                    sp_c.g(),
                                    sp_c.b(),
                                    (240.0 * (1.0 - s)) as u8,
                                ),
                            );
                        }
                    }
                    if self.values {
                        painter.text(
                            c + n * (hg * 0.5 + 8.0),
                            Align2::CENTER_CENTER,
                            format!("{} mg", fmt2(st[2] as f64)),
                            small.clone(),
                            tc,
                        );
                    }
                }
                "gas_injector" => {
                    let tip = c + dir * lg * 0.25;
                    painter.add(Shape::convex_polygon(
                        vec![c - dir * lg * 0.3 + n * hg * 0.25, tip, c - dir * lg * 0.3 - n * hg * 0.25],
                        body,
                        Stroke::new(1.2, wall),
                    ));
                    if st[0].abs() > 0.0 {
                        let a = if mmax > 0.0 { (st[0].abs() / mmax).clamp(0.2, 1.0) } else { 1.0 };
                        for i in 0..9 {
                            let s = (i as f32 * 0.37 + fr.t as f32 * 977.0).fract();
                            let off = ((i as f32 * 1.7).sin()) * s * hg * 0.35;
                            painter.circle_filled(
                                tip + dir * s * lg * 0.6 + n * off,
                                1.5 * zoom.sqrt(),
                                Color32::from_rgba_unmultiplied(
                                    amb_col.r(),
                                    amb_col.g(),
                                    amb_col.b(),
                                    (220.0 * a * (1.0 - s)) as u8,
                                ),
                            );
                        }
                    }
                }
                "gas_source" => {
                    painter.add(Shape::convex_polygon(
                        vec![q(-0.6, 0.35), q(-0.2, 0.35), q(0.3, 0.9), q(0.3, -0.9), q(-0.2, -0.35), q(-0.6, -0.35)],
                        body,
                        Stroke::new(1.2, wall),
                    ));
                    let a = if amax > 0.0 { (st[2].abs() / amax).clamp(0.0, 1.0) } else { 0.0 };
                    for i in 1..=3 {
                        let rr = hg * (0.4 + 0.3 * i as f32);
                        let pts: Vec<Pos2> = (0..=10)
                            .map(|j| {
                                let ang = -0.7 + 1.4 * j as f32 / 10.0;
                                c + dir * (lg * 0.15) + (dir * ang.cos() + n * ang.sin()) * rr
                            })
                            .collect();
                        painter.add(Shape::line(
                            pts,
                            Stroke::new(
                                1.3,
                                Color32::from_rgba_unmultiplied(
                                    ac_c.r(),
                                    ac_c.g(),
                                    ac_c.b(),
                                    (60.0 + 190.0 * a) as u8 / i as u8,
                                ),
                            ),
                        ));
                    }
                }
                _ => {
                    painter.circle_filled(c, 6.0 * zoom, body);
                }
            }
            // mass flow arrow
            if matches!(
                f.kind.as_str(),
                "gas_orifice" | "gas_valve" | "gas_nozzle" | "gas_compressor" | "gas_turbine" | "gas_throttle"
            ) && mmax > 0.0
                && st[0].abs() > 1e-3 * mmax
            {
                let a = (st[0].abs() / mmax).clamp(0.0, 1.0);
                let d = if st[0] >= 0.0 { dir } else { -dir };
                let base = c - n * (hg * 0.5 + 7.0 * zoom.sqrt());
                let len = lg * (0.3 + 0.5 * a);
                let col =
                    Color32::from_rgba_unmultiplied(amb_col.r(), amb_col.g(), amb_col.b(), (110.0 + 145.0 * a) as u8);
                let tip = base + d * len * 0.5;
                painter.line_segment([base - d * len * 0.5, tip], Stroke::new(1.0 + 2.5 * a, col));
                painter.add(Shape::convex_polygon(
                    vec![tip + d * 5.0, tip + rot(d) * 3.5, tip - rot(d) * 3.5],
                    col,
                    Stroke::NONE,
                ));
            }
            if self.comp == Some((false, fi)) {
                painter.rect_stroke(
                    Rect::from_center_size(c, Vec2::new(lg * 1.25, hg * 1.5)),
                    CornerRadius::same(5),
                    Stroke::new(3.0, sel_stroke_col),
                    StrokeKind::Outside,
                );
            }
            if hover_d(c) < 0.6 * lg {
                if resp.clicked() {
                    clicked_comp = Some((false, fi));
                }
                let has_open = matches!(
                    f.kind.as_str(),
                    "gas_orifice" | "gas_valve" | "gas_throttle" | "gas_injector" | "gas_fuel_injector"
                );
                let open_str = if has_open { format!("\nopening {}", fmt2(st[1] as f64)) } else { String::new() };
                tips.push((
                    hover_d(c) * 0.5,
                    format!(
                        "{}\nmass flow {} kg/s{}{}",
                        f.comp,
                        fmt2(st[0] as f64),
                        open_str,
                        match f.kind.as_str() {
                            "gas_nozzle" => format!("\nthrust {} {}", fmt2(u_force.v(st[2] as f64)), u_force.shown),
                            "gas_compressor" | "gas_turbine" => format!("\npressure ratio {}", fmt2(st[2] as f64)),
                            "gas_source" => format!("\nq = {} m³/s", fmt2(st[2] as f64)),
                            "gas_throttle" => format!("\nplate angle {}°", fmt2(st[2] as f64)),
                            "gas_fuel_injector" => format!("\nfuel per cycle {} mg", fmt2(st[2] as f64)),
                            _ => String::new(),
                        }
                    ),
                ));
            }
            if self.labels {
                labels.push((c + n * (hg * 0.5 + 18.0 * zoom.sqrt()), f.comp.clone()));
            }
        }

        // ------------------------------------------------------------ cylinders
        // one scale for all cylinders: the largest bore is 46 canvas units wide, stroke and the others follow
        let bore_max = l.cyls.iter().map(|c| c.bore).fold(1e-6f64, f64::max) as f32;
        let spark_c = theme::accent(dark);
        let (vin_c, vex_c) = (viewkit::pal_for(0, dark), viewkit::pal_for(6, dark));
        for (ci, cy) in l.cyls.iter().enumerate() {
            let st = fr.cyls.get(ci).copied().unwrap_or([0.0; 7]);
            let vs = fr.vols.get(cy.vol).copied().unwrap_or([0.0; 5]);
            let fill = vol_val(self.field, fr, cy.vol, &cache.mean_vol).map(&cmc).unwrap_or_else(|| theme::ink_muted(dark));
            let k_ = 46.0 * zoom / bore_max;
            let w = cy.bore as f32 * k_;
            let c = to(cy.pos);
            let y_h = c.y - 14.0 * zoom;
            let r_c = 0.5 * cy.stroke as f32 * k_;
            let l_r = cy.rod as f32 * k_;
            let clear = cy.clearance as f32 * k_;
            let ph = 0.42 * w;
            let x = st[1] * k_;
            let y_p = y_h + clear + x;
            let liner_bot = y_h + clear + cy.stroke as f32 * k_ + ph;
            let xl = c.x - 0.5 * w;
            let xr = c.x + 0.5 * w;
            // gas
            let gas = Rect::from_min_max(Pos2::new(xl, y_h), Pos2::new(xr, y_p));
            painter.rect_filled(gas, 0.0, fill);
            let qm = cache.cyl_q.get(ci).copied().unwrap_or(0.0);
            if qm > 0.0 && st[5] > 0.0 {
                let a = (st[5] / qm).clamp(0.0, 1.0);
                painter.rect_filled(
                    gas,
                    0.0,
                    Color32::from_rgba_unmultiplied(heat_c.r(), heat_c.g(), heat_c.b(), (150.0 * a) as u8),
                );
                flame(&painter, Pos2::new(c.x, y_h + 0.7 * (y_p - y_h)), (y_p - y_h) * 0.8 * (0.3 + 0.7 * a), a);
            }
            // piston, rings and pin
            let pr = Rect::from_min_max(Pos2::new(xl + 1.0, y_p), Pos2::new(xr - 1.0, y_p + ph));
            painter.rect_filled(pr, CornerRadius::same(2), theme::ink_muted(dark));
            for i in 1..=3 {
                let yy = y_p + ph * 0.09 * i as f32;
                painter.line_segment(
                    [Pos2::new(pr.left(), yy), Pos2::new(pr.right(), yy)],
                    Stroke::new(0.8, theme::border_strong(dark)),
                );
            }
            let pin = Pos2::new(c.x, y_p + 0.55 * ph);
            // crank: center from the TDC geometry
            let y_crank = y_h + clear + 0.55 * ph + r_c + l_r;
            let cc = Pos2::new(c.x, y_crank);
            let th = st[0];
            let cp = cc + Vec2::new(th.sin(), -th.cos()) * r_c;
            painter.circle_filled(cc, r_c * 1.35, theme::panel_alt_fill(dark));
            painter.circle_stroke(cc, r_c * 1.35, Stroke::new(1.2, wall));
            // counterweight opposite the pin
            let cw = cc - Vec2::new(th.sin(), -th.cos()) * r_c * 0.8;
            painter.circle_filled(cw, r_c * 0.5, theme::border_strong(dark));
            painter.line_segment(
                [pin, cp],
                Stroke::new((0.16 * w).max(2.0), theme::ink_secondary(dark)),
            );
            painter.circle_filled(pin, 0.06 * w, wall);
            painter.circle_filled(cp, 0.07 * w, wall);
            painter.circle_filled(cc, 0.05 * w, wall);
            // spark plug in the head: a flash at the spark
            let spk = fr.sparks.get(ci).copied().unwrap_or([0.0; 4]);
            if spk[3] > 0.5 {
                let tip = Pos2::new(c.x, y_h + 2.0);
                if spk[1] < 25.0 {
                    let a = 1.0 - spk[1] / 25.0;
                    painter.circle_filled(
                        tip + Vec2::new(0.0, 3.0),
                        (4.0 + 6.0 * a) * zoom.sqrt(),
                        Color32::from_rgba_unmultiplied(spark_c.r(), spark_c.g(), spark_c.b(), (230.0 * a) as u8),
                    );
                    painter.circle_filled(tip + Vec2::new(0.0, 3.0), 2.0 * zoom.sqrt(), theme::contrast_ink(spark_c));
                }
            }
            // liner and head
            let ls = Stroke::new((2.4 * zoom.sqrt()).max(1.5), wall);
            painter.line_segment([Pos2::new(xl, y_h), Pos2::new(xl, liner_bot)], ls);
            painter.line_segment([Pos2::new(xr, y_h), Pos2::new(xr, liner_bot)], ls);
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(xl - 4.0 * zoom, y_h - 10.0 * zoom), Pos2::new(xr + 4.0 * zoom, y_h)),
                0.0,
                theme::border_strong(dark),
            );
            // valves and interfaces
            for (vi, sgn) in [(0usize, -1.0f32), (1, 1.0)] {
                let vx = c.x + sgn * 0.25 * w;
                let vw = (cy.valve_d[vi] as f32 * k_).clamp(4.0, (0.44 * w).max(4.0));
                let lift = st[2 + vi] * k_;
                let col = if vi == 0 { vin_c } else { vex_c };
                // channel to the map interface, tinted by the valve opening
                let pp = to(cy.interfaces[vi]);
                let mouth = Pos2::new(vx, y_h - 6.0 * zoom);
                let open = (st[2 + vi] / (cy.valve_lift[vi] as f32).max(1e-9)).clamp(0.0, 1.0);
                painter.line_segment(
                    [pp, mouth],
                    Stroke::new(
                        (0.6 * vw).max(2.0),
                        mix(theme::well_fill(dark), col, 0.55 * open),
                    ),
                );
                painter.line_segment([pp, mouth], Stroke::new(1.0, wall.gamma_multiply(0.6)));
                // stem and head
                painter.line_segment(
                    [Pos2::new(vx, y_h - 14.0 * zoom + lift), Pos2::new(vx, y_h + lift)],
                    Stroke::new(1.6, col),
                );
                painter.add(Shape::convex_polygon(
                    vec![
                        Pos2::new(vx - 0.5 * vw, y_h + lift + 1.5),
                        Pos2::new(vx - 0.15 * vw, y_h + lift - 2.0),
                        Pos2::new(vx + 0.15 * vw, y_h + lift - 2.0),
                        Pos2::new(vx + 0.5 * vw, y_h + lift + 1.5),
                    ],
                    col,
                    Stroke::new(0.8, wall),
                ));
            }
            let body = Rect::from_min_max(Pos2::new(xl, y_h - 10.0 * zoom), Pos2::new(xr, liner_bot));
            if self.comp == Some((true, cy.vol)) {
                painter.rect_stroke(
                    body.expand(5.0 * zoom.sqrt()),
                    CornerRadius::same(6),
                    Stroke::new(3.0, sel_stroke_col),
                    StrokeKind::Outside,
                );
            }
            if pointer.is_some_and(|p| body.contains(p)) {
                if resp.clicked() {
                    clicked_comp = Some((true, cy.vol));
                }
                let vol = cy.bore * cy.bore * std::f64::consts::FRAC_PI_4 * (cy.clearance + st[1] as f64);
                tips.push((
                    0.0,
                    format!(
                        "{}\n{} stroke, cycle angle {}°\np = {} {}, T = {} {}, V = {} cm³\nburned fraction {}\nheat release {} W\nvalve lift in / ex {} / {} mm (max {} / {} mm)",
                        cy.comp,
                        stroke_name(st[6], cy.period),
                        fmt2(st[6] as f64),
                        fmt2(u_p.v(vs[0] as f64)),
                        u_p.shown,
                        fmt2(u_t.v(vs[1] as f64)),
                        u_t.shown,
                        fmt2(vol * 1e6),
                        fmt2(st[4] as f64),
                        fmt2(st[5] as f64),
                        fmt2(st[2] as f64 * 1e3),
                        fmt2(st[3] as f64 * 1e3),
                        fmt2(cy.valve_lift[0] * 1e3),
                        fmt2(cy.valve_lift[1] * 1e3)
                    ),
                ));
            }
            if self.values {
                painter.text(
                    // clear of the selection frame around the cylinder
                    Pos2::new(xr + 5.0 * zoom.sqrt() + 8.0, y_h + 4.0),
                    Align2::LEFT_TOP,
                    format!(
                        "{}°\n{} {}\n{} {}\n{}",
                        fmt2(st[6] as f64),
                        fmt2(u_p.v(vs[0] as f64)),
                        u_p.shown,
                        fmt2(u_t.v(vs[1] as f64)),
                        u_t.shown,
                        stroke_name(st[6], cy.period)
                    ),
                    small.clone(),
                    tc,
                );
            }
            if self.labels {
                let up = if l.plugs.iter().any(|p| p.cyl == Some(ci)) { 36.0 } else { 18.0 };
                labels.push((Pos2::new(c.x, y_h - up * zoom), cy.comp.clone()));
            }
        }

        // ------------------------------------------------------------ rotary rotors
        for (ri, ro) in l.rotors.iter().enumerate() {
            let st = fr.rotors.get(ri).copied().unwrap_or([0.0; 10]);
            let c = to(ro.pos);
            let scale = 34.0 * zoom / (ro.r_gen + ro.e).max(1e-6) as f32;
            let epi: Vec<Pos2> = omp::gas::rotary::epitrochoid_housing_points(ro.e, ro.r_gen, 0.0, 48)
                .into_iter()
                .map(|[u, v]| Pos2::new(c.x + u as f32 * scale, c.y - v as f32 * scale))
                .collect();
            let th_yam = st[0] as f64 + std::f64::consts::FRAC_PI_2;
            let (cy, cz) = (-ro.e * th_yam.sin(), ro.e * th_yam.cos());
            let rot_rad = std::f64::consts::FRAC_PI_2 + th_yam / 3.0;
            let (sr, cr) = rot_rad.sin_cos();
            let tri: Vec<Pos2> = omp::gas::rotary::rotor_flank_points(ro.e, ro.r_gen, 0.0, 36)
                .into_iter()
                .map(|[rx, ry]| {
                    let wy = cy + cr * rx - sr * ry;
                    let wz = cz + sr * rx + cr * ry;
                    Pos2::new(c.x + wy as f32 * scale, c.y - wz as f32 * scale)
                })
                .collect();
            let chamber_fill =
                vol_val(self.field, fr, ro.vols[0], &cache.mean_vol).map(&cmc).unwrap_or_else(|| theme::ink_muted(dark));
            painter.add(Shape::convex_polygon(epi, chamber_fill, Stroke::new((2.2 * zoom.sqrt()).max(1.4), wall)));
            painter.add(Shape::convex_polygon(
                tri,
                theme::border_strong(dark),
                Stroke::new(1.2, wall),
            ));
            painter.circle_filled(
                Pos2::new(c.x + cy as f32 * scale, c.y - cz as f32 * scale),
                (ro.e as f32 * scale).max(2.5),
                wall,
            );
            for (pi_iface, col, frac) in [(ro.interfaces[0], vin_c, st[7]), (ro.interfaces[1], vex_c, st[8])] {
                let pp = to(pi_iface);
                painter.line_segment(
                    [pp, c],
                    Stroke::new(
                        (5.0 * zoom).max(2.0),
                        mix(theme::well_fill(dark), col, 0.65 * frac.clamp(0.0, 1.0)),
                    ),
                );
            }
            if self.values {
                painter.text(
                    c + Vec2::new(38.0 * zoom, -18.0 * zoom),
                    Align2::LEFT_TOP,
                    format!(
                        "{} {}\n{} K\n{} N·m",
                        fmt2(u_p.v(st[1] as f64)),
                        u_p.shown,
                        fmt2(st[4] as f64),
                        fmt2(st[6] as f64)
                    ),
                    small.clone(),
                    tc,
                );
            }
            if self.labels {
                labels.push((Pos2::new(c.x, c.y - 44.0 * zoom), ro.comp.clone()));
            }
        }

        // ------------------------------------------------------------ spark plugs and ECUs
        for pg in &l.plugs {
            let c = to(pg.pos);
            let spk = pg.cyl.and_then(|ci| fr.sparks.get(ci)).copied().unwrap_or([0.0; 4]);
            painter.rect_filled(
                Rect::from_center_size(c - Vec2::new(0.0, 5.0 * zoom), Vec2::new(7.0, 14.0) * zoom),
                CornerRadius::same(2),
                theme::panel_fill(false),
            );
            painter.rect_stroke(
                Rect::from_center_size(c - Vec2::new(0.0, 5.0 * zoom), Vec2::new(7.0, 14.0) * zoom),
                CornerRadius::same(2),
                Stroke::new(0.8, wall),
                StrokeKind::Inside,
            );
            painter.rect_filled(
                Rect::from_center_size(c + Vec2::new(0.0, 4.0 * zoom), Vec2::new(9.0, 5.0) * zoom),
                CornerRadius::same(1),
                theme::ink_muted(dark),
            );
            painter.line_segment(
                [c + Vec2::new(0.0, 6.5 * zoom), c + Vec2::new(0.0, 10.0 * zoom)],
                Stroke::new(1.5, wall),
            );
            if spk[3] > 0.5 && spk[1] < 25.0 {
                let a = 1.0 - spk[1] / 25.0;
                painter.circle_filled(
                    c + Vec2::new(0.0, 11.0 * zoom),
                    6.0 * zoom * a + 2.0,
                    Color32::from_rgba_unmultiplied(spark_c.r(), spark_c.g(), spark_c.b(), (230.0 * a) as u8),
                );
            }
            if self.values && spk[3] > 0.5 {
                let (off, al) = if pg.cyl.is_some() {
                    (Vec2::new(-9.0 * zoom, 0.0), Align2::RIGHT_CENTER)
                } else {
                    (Vec2::new(9.0 * zoom, 0.0), Align2::LEFT_CENTER)
                };
                painter.text(c + off, al, format!("{}°", fmt2(spk[0] as f64)), small.clone(), tc);
            }
            if self.labels && pg.cyl.is_none() {
                labels.push((c - Vec2::new(0.0, 18.0 * zoom), pg.comp.clone()));
            }
            if hover_d(c) < 12.0 * zoom {
                tips.push((
                    0.0,
                    format!(
                        "{}\nspark advance {}° BTDC\nknock integral {}",
                        pg.comp,
                        fmt2(spk[0] as f64),
                        fmt2(spk[2] as f64)
                    ),
                ));
            }
        }
        let ecu_hdr_col = theme::subassembly(dark);
        for (ei, (eg, (r, lines, cut))) in l.ecus.iter().zip(ecu_boxes.iter()).enumerate() {
            let (fnt, lh) = (ecu_font.clone(), ecu_font.size * 1.25);
            let is_sel = self.extra_comp == Some((false, ei));
            painter.rect_filled(*r, CornerRadius::same(5), theme::card_fill(dark, false));
            painter.rect_stroke(
                *r,
                CornerRadius::same(5),
                Stroke::new(if is_sel { 2.5 } else { 1.5 }, if is_sel { sel_col } else { ecu_hdr_col }),
                StrokeKind::Outside,
            );
            painter.text(
                r.left_top() + Vec2::new(7.0, 4.0),
                Align2::LEFT_TOP,
                format!("ECU {}", eg.comp),
                fnt.clone(),
                ecu_hdr_col,
            );
            for (i, t) in lines.iter().enumerate() {
                painter.text(
                    r.left_top() + Vec2::new(7.0, 4.0 + lh * (i as f32 + 1.0)),
                    Align2::LEFT_TOP,
                    t,
                    fnt.clone(),
                    tc,
                );
            }
            if *cut > 0.5 {
                painter.text(
                    r.right_top() + Vec2::new(-6.0, 4.0),
                    Align2::RIGHT_TOP,
                    "FUEL CUT",
                    fnt.clone(),
                    theme::error(dark),
                );
            }
            if pointer.is_some_and(|p| r.contains(p)) && resp.clicked() {
                clicked_extra = Some((false, ei));
            }
        }

        // ------------------------------------------------------------ microphones
        let mic_ring_c = theme::warn(dark);
        for (mi, m) in l.mics.iter().enumerate() {
            let c = to(m.pos);
            if let Some(h) = m.hub {
                for s in Shape::dashed_line(&[c, to(h)], Stroke::new(1.0, wall.gamma_multiply(0.7)), 5.0, 4.0) {
                    painter.add(s);
                }
            }
            let p = fr.mics.get(mi).copied().unwrap_or(0.0);
            let pm = cache.mic_max.get(mi).copied().unwrap_or(0.0);
            let a = if pm > 0.0 { (p.abs() / pm).clamp(0.0, 1.0) } else { 0.0 };
            for i in 1..=3 {
                painter.circle_stroke(
                    c,
                    (6.0 + 5.0 * i as f32 * (0.5 + a)) * zoom,
                    Stroke::new(
                        1.1,
                        Color32::from_rgba_unmultiplied(
                            mic_ring_c.r(),
                            mic_ring_c.g(),
                            mic_ring_c.b(),
                            ((75.0 + 170.0 * a) / i as f32) as u8,
                        ),
                    ),
                );
            }
            painter.circle_filled(c - Vec2::new(0.0, 3.0 * zoom), 5.0 * zoom, tc);
            painter.line_segment([c, c + Vec2::new(0.0, 9.0 * zoom)], Stroke::new(2.0, tc));
            if self.extra_comp == Some((true, mi)) {
                painter.circle_stroke(c, 12.0 * zoom, Stroke::new(2.5, sel_stroke_col));
            }
            if self.values {
                let spl = 20.0 * ((p.abs() as f64).max(1e-9) / 2e-5).log10();
                painter.text(
                    c + Vec2::new(0.0, 12.0 * zoom),
                    Align2::CENTER_TOP,
                    format!("{} {}\n{} dB", fmt2(u_pa.v(p as f64)), u_pa.shown, fmt2(spl)),
                    small.clone(),
                    tc,
                );
            }
            if self.labels {
                labels.push((c - Vec2::new(0.0, 16.0 * zoom), m.comp.clone()));
            }
            if hover_d(c) < 14.0 * zoom {
                if resp.clicked() {
                    clicked_extra = Some((true, mi));
                }
                tips.push((
                    0.0,
                    format!(
                        "{} (r = {} {})\nsound pressure {} {}",
                        m.comp,
                        fmt2(u_len.v(m.r)),
                        u_len.shown,
                        fmt2(u_pa.v(p as f64)),
                        u_pa.shown
                    ),
                ));
            }
        }

        // De-overlapped schematic labels with subtle scrim pills
        let mut placed_lbls: Vec<Rect> = vec![];
        for (p, t) in labels {
            let g = painter.layout_no_wrap(t, font.clone(), tc);
            let mut r = Rect::from_center_size(p, g.size() + Vec2::new(6.0, 2.0));
            for _ in 0..5 {
                if let Some(hit) = placed_lbls.iter().find(|pr| pr.intersects(r)) {
                    let dy = (hit.bottom() - r.top() + 2.0).max(r.height() + 2.0);
                    r = r.translate(Vec2::new(0.0, dy));
                } else {
                    break;
                }
            }
            painter.rect_filled(r, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
            painter.galley(r.min + Vec2::new(3.0, 1.0), g, tc);
            placed_lbls.push(r);
        }

        // interactive colorbar (title and time are shown in the viz_card header)
        let leg_title = if u_field.shown.is_empty() {
            if log_scale { format!("{} (log)", self.field.name(l)) } else { self.field.name(l) }
        } else if log_scale {
            format!("{} [{}] (log)", self.field.name(l), u_field.shown)
        } else {
            format!("{} [{}]", self.field.name(l), u_field.shown)
        };
        let (leg_lo, leg_hi) = if log_scale { (10f32.powf(c_lo), 10f32.powf(c_hi)) } else { (lo_d, hi_d) };
        // Shrink rect bottom slightly when cylinder horizontal legend is also visible so vertical & horizontal legends never collide
        let v_leg_rect = if cyl_rng.is_some() {
            Rect::from_min_max(rect.min, Pos2::new(rect.right(), (rect.bottom() - 74.0).max(rect.top() + 80.0)))
        } else {
            rect
        };
        if viewkit::legend_interactive(
            ui,
            &painter,
            v_leg_rect,
            ui.scope_id().with("flow_pipe_legend"),
            &leg_title,
            leg_lo,
            leg_hi,
            &mut self.scale,
            &cm_disp,
        ) {
            self.global_range = self.scale.global_range;
            self.cmap = if self.scale.auto_cmap { None } else { Some(self.scale.cmap.into()) };
            self.xt = None;
        }
        if cyl_rng.is_some() {
            let cyl_lbl = if u_field.shown.is_empty() {
                format!("cylinders: {}", self.field.name(l))
            } else {
                format!("cylinders: {} [{}]", self.field.name(l), u_field.shown)
            };
            legend_h(&painter, rect, &cyl_lbl, clo_d, chi_d, tc, dark, &cmc_disp);
        }
        // tooltip of the nearest item (clamped inside viewport via viewkit::tip)
        if let (Some(p), Some((_, t))) =
            (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)))
        {
            viewkit::tip(&painter, rect, p, t, dark);
        }
        if let Some(ec) = clicked_extra {
            self.extra_comp = Some(ec);
            self.comp = None;
            self.pipe = None;
            self.panel = true;
            viewer_layout::set_visible(&ctx, "flow", "plots", true);
        } else if let Some(c) = clicked_comp {
            self.comp = Some(c);
            self.extra_comp = None;
            self.pipe = None;
            self.panel = true;
            viewer_layout::set_visible(&ctx, "flow", "plots", true);
        } else if let Some(pi) = clicked_pipe {
            self.pipe = Some(pi);
            self.comp = None;
            self.extra_comp = None;
            self.panel = true;
            viewer_layout::set_visible(&ctx, "flow", "plots", true);
            self.xt = None;
            self.detail_cam.fitted = false;
        }
        if let Some(pi) = open_detail {
            self.pipe = Some(pi);
            self.comp = None;
            self.extra_comp = None;
            self.panel = true;
            viewer_layout::set_visible(&ctx, "flow", "plots", true);
            self.detail = true;
            self.detail_cam.fitted = false;
        }
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "flow", "network", net_h, base_canvas_h, 180.0, 900.0);
                        }

                        if do_fit {
                            self.fitted = false;
                            self.cam.fitted = false;
                            ui.ctx().request_repaint();
                        }
                        if hdr_cmap != old_cmap {
                            self.cmap = hdr_cmap;
                            self.xt = None;
                        }
                        self.markers = hdr_markers;
                        self.labels = hdr_labels;
                        self.values = hdr_values;
                        self.wires = hdr_wires;
                        if hdr_panel != self.panel {
                            self.panel = hdr_panel;
                            viewer_layout::set_visible(&ctx, "flow", "plots", hdr_panel);
                        }
                        self.cyl_own = hdr_cyl;
                        self.to_scale = hdr_to_scale;
                        self.width = hdr_width;
                        if hdr_global != self.global_range {
                            self.global_range = hdr_global;
                            self.scale.global_range = hdr_global;
                            self.scale.manual = false;
                        }
                        if hdr_detail {
                            self.detail = true;
                            self.to_scale = true;
                        }

                        // ------------------------------------------------------------ Bottom 2-column grid
                        if show_bottom {
                            ui.add_space(6.0);
                            self.bottom_panel(ui, case, r, k, panel_h, (auto_lo, auto_hi));
                        } else if !vis_net {
                            ui.label(RichText::new("All flow panels are hidden — use Layout ▾ to restore.").small().weak());
                        }
                    });
            });
    }

    /// Top KPI summary strip computed from the active gas-network frame.
    fn render_kpi_strip(&self, ui: &mut egui::Ui, l: &FlowLayout, fr: &FlowFrame) {
        let u_p = pressure_sel(ui.ctx());
        let u_t = UnitSel::get(ui.ctx(), "K");
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
        let (mut p_min, mut p_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut t_max = f64::NEG_INFINITY;
        let mut u_max = 0.0_f64;
        let mut mach_max = 0.0_f64;
        for pipe in &fr.pipes {
            for cell in pipe.chunks_exact(CELL_STRIDE) {
                let p = cell[0] as f64;
                let t = cell[1] as f64;
                let u = cell[2] as f64;
                let a = cell[4] as f64;
                if p.is_finite() {
                    p_min = p_min.min(p);
                    p_max = p_max.max(p);
                }
                if t.is_finite() {
                    t_max = t_max.max(t);
                }
                if u.is_finite() {
                    u_max = u_max.max(u.abs());
                    if a.is_finite() && a > 1e-6 {
                        mach_max = mach_max.max(u.abs() / a);
                    }
                }
            }
        }
        for vol in &fr.vols {
            let (p, t) = (vol[0] as f64, vol[1] as f64);
            if p.is_finite() {
                p_min = p_min.min(p);
                p_max = p_max.max(p);
            }
            if t.is_finite() {
                t_max = t_max.max(t);
            }
        }
        let mut mdot_max = 0.0_f64;
        let mut has_mdot = false;
        for fl in &fr.flows {
            let m = fl[0] as f64;
            if m.is_finite() {
                mdot_max = mdot_max.max(m.abs());
                has_mdot = true;
            }
        }
        let p_val = if p_max.is_finite() { viewkit::fmt_live(u_p.v(p_max), 0.0) } else { "–".into() };
        let p_note = if p_min.is_finite() && p_max.is_finite() {
            format!(
                "min {} {} · ΔP {} {}",
                viewkit::fmt_live(u_p.v(p_min), u_p.v(p_max)),
                u_p.shown,
                viewkit::fmt_live(u_p.a * (p_max - p_min), u_p.v(p_max)),
                u_p.shown
            )
        } else {
            String::new()
        };
        let t_val = if t_max.is_finite() { viewkit::fmt_live(u_t.v(t_max), 0.0) } else { "–".into() };
        let mach_note = format!("max |u| {} {}", viewkit::fmt_live(u_vel.v(u_max), 0.0), u_vel.shown);
        let net_note = format!("{} pipes · {} vols", l.pipes.len(), l.vols.len());

        let mut k1 = KpiItem::new("Max pressure now", p_val, &u_p.shown);
        if !p_note.is_empty() {
            k1 = k1.with_note(&p_note, None);
        }
        let k2 = KpiItem::new("Max temperature now", t_val, &u_t.shown);
        let k3 = if has_mdot {
            KpiItem::new("Max mass flow now", viewkit::fmt_live(mdot_max, 0.0), "kg/s").with_note(&net_note, None)
        } else {
            KpiItem::new("Network", format!("{} pipes", l.pipes.len()), "").with_note(&net_note, None)
        };
        let k4 = KpiItem::new("Max Mach now", viewkit::fmt_live(mach_max, 1.0), "").with_note(&mach_note, None);
        viewkit::kpi_strip(ui, &[k1, k2, k3, k4]);
        ui.add_space(4.0);
    }

    /// One to-scale component alone at full size: equal scaling in x and r, labelled stations, a length
    /// scale bar and the hover read-out (x, r, A/A_t and the shown quantity).
    fn detail_view(
        &mut self,
        ui: &mut egui::Ui,
        case: usize,
        r: &CaseResult,
        k: usize,
        pi: usize,
        panel_h: f32,
        range: (f32, f32),
    ) {
        let Some(l) = r.flow.as_ref() else { return };
        let (p, fr) = (&l.pipes[pi], &r.flow_frames[k]);
        let Some(o) = p.outline.as_ref() else { return };
        let u_field = field_sel(ui.ctx(), self.field);
        let u_p = pressure_sel(ui.ctx());
        let u_t = UnitSel::get(ui.ctx(), "K");
        let u_vel = UnitSel::get(ui.ctx(), "m/s");
        let (auto_lo, auto_hi) = range;
        let (disp_lo, disp_hi) = {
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
            (disp_lo, disp_hi)
        };
        let log_scale = self.scale.log_scale && !self.field.signed() && hi_d > 0.0;
        let (c_lo, c_hi) = if log_scale {
            let lhi = hi_d.max(1e-30).log10();
            let llo = lo_d.max(hi_d * 1e-6).max(1e-30).log10().min(lhi - 0.1);
            (llo, lhi)
        } else {
            (lo_d, hi_d)
        };
        let cmap = self.cmap();
        let cm_disp = move |vd: f32| -> Color32 {
            let mv = if log_scale { vd.max(1e-30).log10() } else { vd };
            let t = ((mv - c_lo) / (c_hi - c_lo).max(1e-30)).clamp(0.0, 1.0);
            let c = colormap::eval_rgb(cmap, t as f64);
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let (u_fa, u_fb) = (u_field.a, u_field.b);
        let cm = move |v_native: f32| -> Color32 { cm_disp((u_fa * v_native as f64 + u_fb) as f32) };

        let dark = ui.visuals().dark_mode;
        let vp_h = ui.available_height();
        let mut do_back = false;
        let mut do_fit = false;
        let old_cmap = self.cmap;
        let mut hdr_cmap = self.cmap;
        let card_title = format!("{} — to scale", p.comp);
        let tf = viewkit::TimeFormat::for_span(
            r.flow_frames.first().map_or(0.0, |f| f.t),
            r.flow_frames.last().map_or(0.0, |f| f.t),
            r.flow_frames.len(),
        );
        let card_sub = format!("{} · {} · t = {}", r.case_name, self.field.name(l), tf.fmt_with_unit(fr.t));

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("flow_detail_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_kpi_strip(ui, l, fr);

                        let ctx = ui.ctx().clone();
                        let base_det_h = if panel_h > 0.0 {
                            (vp_h * 0.48).clamp(250.0, 460.0)
                        } else {
                            (vp_h - 140.0).max(260.0)
                        };
                        let det_h = viewer_layout::scaled_height(&ctx, "flow", "network", base_det_h, 180.0, 900.0);
                        viewkit::viz_card(
                            ui,
                            &card_title,
                            Some(&card_sub),
                            |ui| {
                                if ui.small_button("Back to network").clicked() {
                                    do_back = true;
                                }
                                if viewkit::fit_button(ui).clicked() {
                                    do_fit = true;
                                }
                                viewkit::colormap_option_combo(ui, "flow_det_cmap", 92.0, "Auto", &mut hdr_cmap);
                                ui.label("Colormap");
                            },
                            |ui| {
                                let canvas_h = det_h;
                                let (resp, painter) = ui.allocate_painter(
                                    Vec2::new(ui.available_width().max(200.0), canvas_h),
                                    Sense::click_and_drag(),
                                );
                                let rect = resp.rect;
                                let (_bg, tc, wall) = viewkit::theme(dark);
                                viewkit::paint_viewport_backdrop(&painter, rect, dark);
                                let len_w = o.wall.last().map(|q| q[0]).unwrap_or(1.0).max(1e-9);
                                let rmax = o.wall.iter().map(|q| q[1]).fold(0.0f32, f32::max).max(1e-9);
                                let box_w = 560.0_f32;
                                let box_h = (box_w * (2.0 * rmax / len_w)).clamp(80.0, 560.0);
                                if !self.fitted {
                                    self.detail_cam.fitted = false;
                                    self.fitted = true;
                                }
                                self.detail_cam.handle(ui, &resp, [0.0, 0.0], [box_w, box_h], 115.0);
                                let painter = painter.with_clip_rect(rect);
                                let Some(cache) = self.cache.as_ref() else { return };
                                let cx = ScaleCtx {
                                    field: self.field,
                                    fr,
                                    mean: &cache.mean_pipe,
                                    r,
                                    k,
                                    l,
                                    cm: &cm,
                                    wall,
                                    tc,
                                    dark,
                                    selected: false,
                                    u_field: &u_field,
                                    u_p: &u_p,
                                    u_t: &u_t,
                                    u_vel: &u_vel,
                                };
                                let tgt = Rect::from_min_size(
                                    rect.min + self.detail_cam.pan,
                                    Vec2::new(box_w, box_h) * self.detail_cam.zoom,
                                );
                                let tip = draw_scaled(&painter, &cx, pi, p, o, tgt, true, resp.hover_pos(), None);
                                // dimensions scrim pill clamped so it never collides with colorbar
                                let len = o.wall.last().map(|q| q[0]).unwrap_or(0.0);
                                let r_in = o.wall.first().map(|q| q[1]).unwrap_or(0.0);
                                let r_ex = o.wall.last().map(|q| q[1]).unwrap_or(0.0);
                                let r_t = o
                                    .throat
                                    .map(|x| wall_r(o, x))
                                    .unwrap_or_else(|| o.wall.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min));
                                let max_hdr_w = (rect.width() - 140.0).max(120.0);
                                let dim_str = format!(
                                    "length {} · inlet r {} · {} r {} · exit r {}   r_exit / r_throat = {}   A_exit / A_throat = {}",
                                    viewkit::fmt_length(len as f64),
                                    viewkit::fmt_length(r_in as f64),
                                    if o.throat.is_some() { "throat" } else { "narrowest" },
                                    viewkit::fmt_length(r_t as f64),
                                    viewkit::fmt_length(r_ex as f64),
                                    fmt2((r_ex / r_t.max(1e-12)) as f64),
                                    fmt2(area_ratio(o, r_ex, r_t) as f64)
                                );
                                let g_dim = painter.layout(dim_str, FontId::proportional(11.5), tc, max_hdr_w);
                                let pill_w = g_dim.size().x + 14.0;
                                let pill_h = g_dim.size().y + 10.0;
                                let hdr_pill = Rect::from_min_size(
                                    rect.left_top() + Vec2::new(8.0, 6.0),
                                    Vec2::new(pill_w, pill_h),
                                );
                                painter.rect_filled(hdr_pill, CornerRadius::same(theme::r_md()), theme::scrim_fill(dark));
                                painter.rect_stroke(
                                    hdr_pill,
                                    CornerRadius::same(theme::r_md()),
                                    Stroke::new(1.0, theme::popover_stroke(dark)),
                                    StrokeKind::Inside,
                                );
                                painter.galley(hdr_pill.min + Vec2::new(7.0, 5.0), g_dim, tc);

                                let leg_title = if u_field.shown.is_empty() {
                                    if log_scale {
                                        format!("{} (log)", self.field.name(l))
                                    } else {
                                        self.field.name(l)
                                    }
                                } else if log_scale {
                                    format!("{} [{}] (log)", self.field.name(l), u_field.shown)
                                } else {
                                    format!("{} [{}]", self.field.name(l), u_field.shown)
                                };
                                let (leg_lo, leg_hi) = if log_scale { (10f32.powf(c_lo), 10f32.powf(c_hi)) } else { (lo_d, hi_d) };
                                if viewkit::legend_interactive(
                                    ui,
                                    &painter,
                                    rect,
                                    ui.scope_id().with("flow_detail_legend"),
                                    &leg_title,
                                    leg_lo,
                                    leg_hi,
                                    &mut self.scale,
                                    &cm_disp,
                                ) {
                                    self.global_range = self.scale.global_range;
                                    self.cmap = if self.scale.auto_cmap { None } else { Some(self.scale.cmap.into()) };
                                    self.xt = None;
                                }
                                if let (Some(t), Some(pos)) = (tip, resp.hover_pos()) {
                                    viewkit::tip(&painter, rect, pos, &t, dark);
                                }
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "flow", "network", det_h, base_det_h, 180.0, 900.0);

                        if do_back {
                            self.detail = false;
                        }
                        if do_fit {
                            self.detail_cam.fitted = false;
                            ui.ctx().request_repaint();
                        }
                        if hdr_cmap != old_cmap {
                            self.cmap = hdr_cmap;
                            self.xt = None;
                        }

                        if panel_h > 0.0 {
                            ui.add_space(6.0);
                            self.bottom_panel(ui, case, r, k, panel_h, (auto_lo, auto_hi));
                        }
                    });
            });
    }

    /// New results: forgets the checked quantities and selects the first vessel (else pipe, else flow element).
    pub fn reset_sel(&mut self, r: &CaseResult) {
        self.qs.reset();
        self.xt = None;
        self.pipe = None;
        self.comp = None;
        self.extra_comp = None;
        self.detail = false;
        self.detail_cam.fitted = false;
        self.seek_k = None;
        self.scale.manual = false;
        let Some(l) = &r.flow else { return };
        if let Some(i) = l.vols.iter().position(|v| v.show && v.kind != "junction" && v.kind != "gas_ambient") {
            self.comp = Some((true, i));
        } else if let Some(cy) = l.cyls.first() {
            self.comp = Some((true, cy.vol));
        } else if !l.pipes.is_empty() {
            self.pipe = Some(0);
        } else if let Some(i) = l.flows.iter().position(|f| f.show) {
            self.comp = Some((false, i));
        } else if let Some(i) = l.vols.iter().position(|v| v.show && v.kind == "gas_ambient") {
            self.comp = Some((true, i));
        } else if !l.ecus.is_empty() {
            self.extra_comp = Some((false, 0));
        } else if !l.mics.is_empty() {
            self.extra_comp = Some((true, 0));
        }
    }

    /// Selected pipe / vessel / flow element / ECU / microphone as a unified index.
    fn sel_index(&self, l: &FlowLayout) -> Option<usize> {
        let (np, nv, nf) = (l.pipes.len(), l.vols.len(), l.flows.len());
        match (self.pipe, self.comp, self.extra_comp) {
            (Some(p), _, _) => Some(p),
            (_, Some((true, i)), _) => Some(np + i),
            (_, Some((false, i)), _) => Some(np + nv + i),
            (_, _, Some((false, i))) => Some(np + nv + nf + i),
            (_, _, Some((true, i))) => Some(np + nv + nf + l.ecus.len() + i),
            _ => None,
        }
    }

    /// Inverse of [`Self::sel_index`]: selects the pipe / vessel / flow element / ECU / microphone for `ci`.
    fn select_index(&mut self, l: &FlowLayout, ci: usize) {
        let (np, nv, nf) = (l.pipes.len(), l.vols.len(), l.flows.len());
        self.pipe = None;
        self.comp = None;
        self.extra_comp = None;
        if ci < np {
            self.pipe = Some(ci);
            self.xt = None;
            self.detail_cam.fitted = false;
        } else if ci < np + nv {
            self.comp = Some((true, ci - np));
        } else if ci < np + nv + nf {
            self.comp = Some((false, ci - np - nv));
        } else if ci < np + nv + nf + l.ecus.len() {
            self.extra_comp = Some((false, ci - np - nv - nf));
        } else if ci < np + nv + nf + l.ecus.len() + l.mics.len() {
            self.extra_comp = Some((true, ci - np - nv - nf - l.ecus.len()));
        }
    }

    /// Bottom 2-column dashboard grid: Left `viz_card` for pipe pressure wave (x–t) / spatial profile,
    /// Right `chart_card` for checked runner/node pressure, mass flow, and component traces.
    fn bottom_panel(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize, h: f32, range: (f32, f32)) {
        let Some(l) = &r.flow else { return };
        let frames = &r.flow_frames;
        let dark = ui.visuals().dark_mode;
        let ncomp = l.pipes.len() + l.vols.len() + l.flows.len() + l.ecus.len() + l.mics.len();
        let items: Vec<(usize, String)> =
            self.qs.plotted(self.sel_index(l)).into_iter().filter(|(c, _)| *c < ncomp).collect();
        let has_xt =
            frames.len() >= 2 && r.kind == omp::model::StudyKind::Transient && frames.last().unwrap().t > frames[0].t;
        let active_pipe = if l.pipes.is_empty() {
            None
        } else {
            Some(self.pipe.filter(|p| *p < l.pipes.len()).unwrap_or(0))
        };

        // Pre-build right-card data before layout so left/right cards have zero borrow overlap
        let info = |ci: usize, key: &str| -> (String, Qty) {
            let q = qtys(r, l, ci).into_iter().find(|q| q.key == key).unwrap_or_else(|| Qty::new(key, key, ""));
            (format!("{}: {}", comp_name(l, ci), q.name), q)
        };
        let is_static = frames.len() < 3 || r.kind != omp::model::StudyKind::Transient;
        let static_cols: &[&str] = match (r.kind, frames.len()) {
            (omp::model::StudyKind::Static, _) => &["Initial", "Equilibrium"],
            (_, 1) => &["state"],
            _ => &["first frame", "last frame"],
        };
        let static_rows: Vec<StatRow> = if is_static {
            items
                .iter()
                .map(|(ci, key)| {
                    let (lb, q) = info(*ci, key);
                    let (unit, s) = in_bar(&q.unit, key, series(r, l, frames, *ci, key));
                    let vals: Vec<f64> = if static_cols.len() == 1 {
                        s.last().map(|p| vec![p[1]]).unwrap_or_default()
                    } else {
                        [s.first(), s.last()].into_iter().flatten().map(|p| p[1]).collect()
                    };
                    StatRow { label: lb, unit, vals, color: self.qs.color(*ci, key, dark) }
                })
                .collect()
        } else {
            vec![]
        };
        let traces: Vec<Trace> = if !is_static {
            items
                .iter()
                .map(|(ci, key)| {
                    let (lb, q) = info(*ci, key);
                    let (unit, pts) = in_bar(&q.unit, key, series(r, l, frames, *ci, key));
                    Trace {
                        label: lb,
                        unit,
                        pts,
                        color: self.qs.color(*ci, key, dark),
                    }
                })
                .collect()
        } else {
            vec![]
        };

        let ctx = ui.ctx().clone();
        let vis_wave = viewer_layout::is_visible(&ctx, "flow", "wave", true);
        let vis_plots = viewer_layout::is_visible(&ctx, "flow", "plots", true);
        let chart_h = h.max(140.0);
        let avail_w = ui.available_width().max(220.0);

        let mut next_fpanel = self.fpanel;
        let mut next_pipe = active_pipe;
        let mut do_reset_seek = false;
        let cur_fpanel = if has_xt { self.fpanel } else { FPanel::Profile };
        let has_seek = self.seek_k.is_some();

        let mut draw_left = |ui: &mut egui::Ui, view: &mut Self, pi: usize| {
            let p = &l.pipes[pi];
            let left_title = if cur_fpanel == FPanel::Wave {
                format!("{} — wave diagram (x–t)", p.comp)
            } else {
                format!("{} — spatial profile", p.comp)
            };
            let left_sub = view.field.name(l);
            let field = view.field;
            // one point per cell of the shown frame, for the profile card's export menu
            let profile_export = view.cache.as_ref().filter(|_| cur_fpanel != FPanel::Wave).map(|cache| {
                let u = field_sel(ui.ctx(), field);
                let pts: Vec<[f64; 2]> = (0..p.n)
                    .map(|c| {
                        let x = p.len * (c as f64 + 0.5) / p.n as f64;
                        [x, u.v(cell_val(field, &frames[k], pi, c, &cache.mean_pipe) as f64)]
                    })
                    .collect();
                (u.shown, pts)
            });
            viewkit::viz_card(
                ui,
                &left_title,
                Some(&left_sub),
                |ui| {
                    if let Some((unit, pts)) = profile_export {
                        let title = format!("{} profile", p.comp);
                        viewkit::chart_menu(ui, &title, ("x", "m"), || {
                            vec![ChartSeries { name: field.name(l), unit, pts: Arc::new(pts) }]
                        });
                    }
                    if has_seek
                        && ui.small_button("Reset seek").on_hover_text("Return to the playback slider frame").clicked()
                    {
                        do_reset_seek = true;
                    }
                    if has_xt {
                        viewkit::segmented(
                            ui,
                            &mut next_fpanel,
                            &[(FPanel::Profile, "Profile"), (FPanel::Wave, "x–t wave")],
                        );
                    }
                    if l.pipes.len() > 1 {
                        egui::ComboBox::from_id_salt("flow_left_pipe")
                            .selected_text(&p.comp)
                            .width(120.0)
                            .show_ui(ui, |ui| {
                                for (i, pp) in l.pipes.iter().enumerate() {
                                    if ui.selectable_label(next_pipe == Some(i), &pp.comp).clicked() {
                                        next_pipe = Some(i);
                                    }
                                }
                            });
                    }
                },
                |ui| {
                    if cur_fpanel == FPanel::Wave && has_xt {
                        view.xt_diagram(ui, case, l, p, pi, frames, k, chart_h, range);
                    } else {
                        view.profile(ui, l, p, pi, frames, k, chart_h);
                    }
                },
            );
        };

        let sel_label = self.sel_index(l).map(|ci| comp_name(l, ci));
        // what "Check the main quantities" offers: the selected component, else the first pipe or vessel
        let cta_ci = self.sel_index(l).unwrap_or(0);
        let each = self.qs.each;
        let mut qsel = std::mem::take(&mut self.qs);
        let draw_right = |ui: &mut egui::Ui, qsel: &mut QSel| {
            let right_title = if is_static { "Component states" } else { "Runner & node traces" };
            viewkit::chart_card_with(
                ui,
                right_title,
                sel_label.as_deref(),
                qsel,
                |ui, qs| qs.plot_controls(ui, sel_label.as_deref()),
                |ui, qs| {
                    if traces.is_empty() && static_rows.is_empty() {
                        super::mech_view::no_quantities_state(ui, qs, || vec![(cta_ci, qtys(r, l, cta_ci))]);
                    } else if is_static {
                        viewkit::static_panel(ui, "flow_static", static_cols, &static_rows, chart_h);
                    } else {
                        viewkit::trace_plots_by(
                            ui,
                            "flow_trace",
                            &traces,
                            ("time", "s"),
                            frames.get(k).map(|f| f.t),
                            chart_h,
                            each,
                        );
                    }
                },
            );
        };

        let show_left = active_pipe.is_some() && vis_wave;
        let show_right = vis_plots;
        viewer_layout::split_horizontal(
            ui,
            "flow",
            "bottom",
            avail_w,
            740.0,
            0.50,
            260.0,
            260.0,
            show_left,
            show_right,
            |ui, _w| {
                if let Some(pi) = active_pipe {
                    draw_left(ui, self, pi);
                }
            },
            |ui, _w| {
                draw_right(ui, &mut qsel);
            },
        );
        if show_left || show_right {
            viewer_layout::resize_height_handle(ui, "flow", "bottom", chart_h, 230.0, 140.0, 760.0);
        }
        self.qs = qsel;

        self.fpanel = next_fpanel;
        if do_reset_seek {
            self.seek_k = None;
        }
        if let Some(np) = next_pipe
            && Some(np) != active_pipe
        {
            self.pipe = Some(np);
            self.comp = None;
            self.extra_comp = None;
            self.xt = None;
            self.detail_cam.fitted = false;
        }
    }

    fn profile(
        &mut self,
        ui: &mut egui::Ui,
        l: &FlowLayout,
        p: &PipeGeo,
        pi: usize,
        frames: &[FlowFrame],
        k: usize,
        h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let cache = self.cache.as_ref().unwrap();
        let x = |c: usize| p.len * (c as f64 + 0.5) / p.n as f64;
        let cur: Vec<[f64; 2]> =
            (0..p.n).map(|c| [x(c), cell_val(self.field, &frames[k], pi, c, &cache.mean_pipe) as f64]).collect();
        let (mut lo, mut hi) = (vec![f64::INFINITY; p.n], vec![f64::NEG_INFINITY; p.n]);
        for fr in frames {
            for c in 0..p.n {
                let v = cell_val(self.field, fr, pi, c, &cache.mean_pipe) as f64;
                lo[c] = lo[c].min(v);
                hi[c] = hi[c].max(v);
            }
        }
        let name = self.field.name(l);
        let unit = self.field.unit();
        let (xs, ys) = (
            viewkit::UnitSel::get(ui.ctx(), "m"),
            field_sel(ui.ctx(), self.field),
        );
        // the unit the axis chip offers choices from (pressure: bar, see `pressure_sel`)
        let y_native = match self.field {
            FField::Pressure => "bar",
            _ if unit == "-" => "",
            _ => unit,
        };
        let env_col = theme::ink_muted(dark);
        let resp = viewkit::with_legend(ui, viewkit::plot(("flow_profile", pi, &xs.shown, &ys.shown)).height(h)).show(
            ui,
            |pu| {
                let mut hv = Hover::begin(pu, None);
                if frames.len() > 1 {
                    hv.line(
                        pu,
                        "minimum over the run",
                        env_col,
                        1.2,
                        LineStyle::dashed_dense(),
                        &ys.shown,
                        ys.xy(&xs, (0..p.n).map(|c| (x(c), lo[c]))),
                    );
                    hv.line(
                        pu,
                        "maximum over the run",
                        env_col,
                        1.2,
                        LineStyle::dashed_dense(),
                        &ys.shown,
                        ys.xy(&xs, (0..p.n).map(|c| (x(c), hi[c]))),
                    );
                }
                let tf_prof = viewkit::TimeFormat::for_span(
                    frames.first().map_or(0.0, |f| f.t),
                    frames.last().map_or(0.0, |f| f.t),
                    frames.len(),
                );
                hv.line(
                    pu,
                    format!("t = {}", tf_prof.fmt_with_unit(frames[k].t)),
                    viewkit::pal_for(0, dark),
                    2.2,
                    LineStyle::Solid,
                    &ys.shown,
                    ys.xy(&xs, cur.into_iter().map(|p| (p[0], p[1]))),
                );
                hv
            },
        );
        resp.inner.paint(ui, &resp.transform, "x", &xs.shown);
        viewkit::axis_chips(
            ui,
            &resp.response,
            &resp.transform,
            Some((format!("x along {}", p.comp).as_str(), "m")),
            Some((name.as_str(), y_native)),
        );
    }

    fn xt_diagram(
        &mut self,
        ui: &mut egui::Ui,
        case: usize,
        l: &FlowLayout,
        p: &PipeGeo,
        pi: usize,
        frames: &[FlowFrame],
        k: usize,
        h: f32,
        range: (f32, f32),
    ) {
        let cmap = self.cmap();
        let field = self.field;
        let rows = frames.len().clamp(1, 900);
        let key = (case, pi, frames.len(), field, cmap.name(), self.global_range as usize);
        if self.xt.as_ref().map(|x| x.0) != Some(key) {
            let cache = self.cache.as_ref().unwrap();
            // over the whole run (the per-frame range would flicker)
            let (lo, hi) = if self.global_range {
                range
            } else {
                let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
                for fr in frames {
                    for c in 0..p.n {
                        let v = cell_val(field, fr, pi, c, &cache.mean_pipe);
                        a = a.min(v);
                        b = b.max(v);
                    }
                }
                if field.signed() {
                    let m = a.abs().max(b.abs());
                    (-m, m)
                } else {
                    (a, b)
                }
            };
            let cols = p.n.clamp(1, 2048);
            let mut img = egui::ColorImage {
                size: [cols, rows],
                pixels: vec![Color32::BLACK; cols * rows],
                source_size: Vec2::new(cols as f32, rows as f32),
            };
            for row in 0..rows {
                let fi = if rows == frames.len() { row } else { row * (frames.len() - 1) / (rows - 1).max(1) };
                let fr = &frames[fi];
                for col in 0..cols {
                    let c = col * p.n / cols;
                    let v = cell_val(field, fr, pi, c, &cache.mean_pipe);
                    let t = ((v - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0);
                    let rgb = colormap::eval_rgb(cmap, t as f64);
                    // time grows upward
                    img.pixels[(rows - 1 - row) * cols + col] = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                }
            }
            let tex = ui.ctx().load_texture("flow_xt", img, egui::TextureOptions::LINEAR);
            self.xt = Some((key, tex));
        }
        let u_len = UnitSel::get(ui.ctx(), "m");
        let u_field = field_sel(ui.ctx(), field);
        let (resp, raw_painter) = ui.allocate_painter(Vec2::new(ui.available_width(), h), Sense::click_and_drag());
        let painter = raw_painter.with_clip_rect(resp.rect);
        let dark = ui.visuals().dark_mode;
        let (_, tc, _) = viewkit::theme(dark);
        let (t0, t1) = (frames[0].t, frames[frames.len() - 1].t);
        let t0_lbl = viewkit::fmt_time(t0);
        let t1_lbl = viewkit::fmt_time(t1);
        let lf = FontId::proportional(theme::FONT_MIN);
        let left_margin = painter
            .layout_no_wrap(t0_lbl.clone(), lf.clone(), tc)
            .size()
            .x
            .max(painter.layout_no_wrap(t1_lbl.clone(), lf.clone(), tc).size().x)
            .max(42.0)
            + 12.0;
        let plot =
            Rect::from_min_max(resp.rect.min + Vec2::new(left_margin, 20.0), resp.rect.max - Vec2::new(8.0, 24.0));
        if plot.width() > 4.0 && plot.height() > 4.0 {
            if let Some((_, tex)) = &self.xt {
                painter.image(tex.id(), plot, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            }
            painter.rect_stroke(plot, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.5)), StrokeKind::Outside);
            painter.text(
                resp.rect.min + Vec2::new(left_margin, 2.0),
                Align2::LEFT_TOP,
                format!("x–t of {} ({}) · click to seek", p.comp, field.name(l)),
                FontId::proportional(11.5),
                tc,
            );
            painter.text(plot.left_bottom() + Vec2::new(0.0, 4.0), Align2::LEFT_TOP, "x = 0", lf.clone(), tc);
            painter.text(
                plot.right_bottom() + Vec2::new(0.0, 4.0),
                Align2::RIGHT_TOP,
                format!("x = {} {}", fmt2(u_len.v(p.len)), u_len.shown),
                lf.clone(),
                tc,
            );
            painter.text(plot.left_bottom() + Vec2::new(-4.0, 0.0), Align2::RIGHT_BOTTOM, t0_lbl, lf.clone(), tc);
            painter.text(plot.left_top() + Vec2::new(-4.0, 0.0), Align2::RIGHT_TOP, t1_lbl, lf, tc);
            if t1 > t0 {
                let y = plot.bottom() - ((frames[k].t - t0) / (t1 - t0)) as f32 * plot.height();
                painter.line_segment(
                    [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
                    Stroke::new(2.5, Color32::from_black_alpha(150)),
                );
                painter.line_segment(
                    [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
                    Stroke::new(1.4, theme::cursor_now(dark)),
                );
                // Click or drag vertically inside x-t plot to seek playback time
                if (resp.clicked() || resp.dragged())
                    && let Some(q) = resp.interact_pointer_pos()
                    && plot.contains(q)
                {
                    let t = t0 + ((plot.bottom() - q.y) as f64 / plot.height() as f64).clamp(0.0, 1.0) * (t1 - t0);
                    let fi = frames.partition_point(|f| f.t < t).min(frames.len() - 1);
                    let fi =
                        if fi > 0 && (t - frames[fi - 1].t).abs() < (frames[fi].t - t).abs() { fi - 1 } else { fi };
                    self.seek_k = Some(fi);
                    ui.ctx().request_repaint();
                }
            }
            if let Some(q) = resp.hover_pos()
                && plot.contains(q)
                && t1 > t0
            {
                let x = (q.x - plot.left()) / plot.width() * p.len as f32;
                let t = t0 + (plot.bottom() - q.y) as f64 / plot.height() as f64 * (t1 - t0);
                let c = ((x as f64 / p.len.max(1e-30)) * p.n as f64).floor().clamp(0.0, p.n as f64 - 1.0) as usize;
                let fi = frames.partition_point(|f| f.t < t).min(frames.len() - 1);
                let fi = if fi > 0 && (t - frames[fi - 1].t).abs() < (frames[fi].t - t).abs() { fi - 1 } else { fi };
                let v = self
                    .cache
                    .as_ref()
                    .map(|ch| cell_val(field, &frames[fi], pi, c, &ch.mean_pipe))
                    .unwrap_or(f32::NAN);
                let guide_c = if dark { Color32::from_white_alpha(155) } else { Color32::from_black_alpha(155) };
                let guide = Stroke::new(1.0, guide_c);
                painter.line_segment([Pos2::new(q.x, plot.top()), Pos2::new(q.x, plot.bottom())], guide);
                painter.line_segment([Pos2::new(plot.left(), q.y), Pos2::new(plot.right(), q.y)], guide);
                let u_lbl = if u_field.shown.is_empty() { String::new() } else { format!(" {}", u_field.shown) };
                viewkit::tip(
                    &painter,
                    resp.rect,
                    q,
                    &format!(
                        "x = {} {}\nt = {}\n{} = {}{u_lbl}\n(click/drag to seek)",
                        fmt2(u_len.v(x as f64)),
                        u_len.shown,
                        viewkit::fmt_time(t),
                        field.name(l),
                        fmt2(u_field.v(v as f64))
                    ),
                    dark,
                );
            }
        }
    }
}

/// Text color readable on `bg`.
fn contrast(bg: Color32) -> Color32 {
    theme::contrast_ink(bg)
}

/// A flame of height `h` standing on `base`, opacity `a`.
fn flame(painter: &egui::Painter, base: Pos2, h: f32, a: f32) {
    let w = 0.45 * h;
    for (s, col) in [
        (1.0, Color32::from_rgba_unmultiplied(255, 120, 30, (180.0 * a) as u8)),
        (0.6, Color32::from_rgba_unmultiplied(255, 220, 90, (220.0 * a) as u8)),
    ] {
        let pts = vec![
            base + Vec2::new(-w * s * 0.5, 0.0),
            base + Vec2::new(-w * s * 0.45, -h * s * 0.45),
            base + Vec2::new(0.0, -h * s),
            base + Vec2::new(w * s * 0.45, -h * s * 0.45),
            base + Vec2::new(w * s * 0.5, 0.0),
        ];
        painter.add(Shape::convex_polygon(pts, col, Stroke::NONE));
    }
}

/// Stroke of a cycle angle [deg] (0 = firing TDC): intake, compression, power and exhaust of a four-stroke
/// cycle, compression and expansion of a two-stroke cycle.
fn stroke_name(cyc: f32, period: f64) -> &'static str {
    if period > 540.0 {
        match cyc {
            c if c < -180.0 => "intake",
            c if c < 0.0 => "compression",
            c if c < 180.0 => "power",
            _ => "exhaust",
        }
    } else if cyc < 0.0 {
        "compression"
    } else {
        "expansion"
    }
}

/// Horizontal color bar in the bottom right corner (scale of the cylinder gas) with a tight
/// backdrop around the gradient strip and separate compact pills for the title and min/max labels.
fn legend_h(
    painter: &egui::Painter,
    rect: Rect,
    label: &str,
    lo: f32,
    hi: f32,
    tc: Color32,
    dark: bool,
    cm: &dyn Fn(f32) -> Color32,
) {
    let font = FontId::proportional(theme::FONT_MIN);
    let g_lbl = painter.layout_no_wrap(label.to_string(), font.clone(), tc);
    let g_lo = painter.layout_no_wrap(fmt2(lo as f64), font.clone(), tc);
    let g_hi = painter.layout_no_wrap(fmt2(hi as f64), font, tc);

    let edge_pad = 8.0;
    let bar_h = 10.0;
    let bar_pad = 3.0;
    let title_px = 6.0;
    let title_py = 3.0;
    let tick_px = 4.0;
    let tick_py = 1.5;
    let gap_y = 4.0;

    let lo_w = g_lo.size().x + 2.0 * tick_px;
    let hi_w = g_hi.size().x + 2.0 * tick_px;
    let ticks_h = g_lo.size().y.max(g_hi.size().y) + 2.0 * tick_py;
    let bar_w = 136.0_f32.max(g_lbl.size().x).max(lo_w + hi_w + 10.0).min((rect.width() - 28.0).max(60.0));
    let bar_box_w = bar_w + 2.0 * bar_pad;
    let bar_box_h = bar_h + 2.0 * bar_pad;

    let right_x = rect.right() - edge_pad;
    let bottom_y = rect.bottom() - edge_pad;
    let bar_box_left = (right_x - bar_box_w).max(rect.left() + 4.0);
    let ticks_top = (bottom_y - ticks_h).max(rect.top() + 4.0);

    // Tight background box ONLY around the horizontal gradient bar strip
    let bar_box_top = (ticks_top - gap_y - bar_box_h).max(rect.top() + 4.0);
    let bar_box = Rect::from_min_size(Pos2::new(bar_box_left, bar_box_top), Vec2::new(bar_box_w, bar_box_h));
    viewkit::paint_colorbar_pill(painter, bar_box, dark);
    let bar = bar_box.shrink(bar_pad);
    let n = 40;
    for i in 0..n {
        let (x0, x1) = (bar.left() + bar_w * i as f32 / n as f32, bar.left() + bar_w * (i + 1) as f32 / n as f32);
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(x0, bar.top()), Pos2::new(x1 + 0.5, bar.bottom())),
            0.0,
            cm(lo + (i as f32 + 0.5) / n as f32 * (hi - lo)),
        );
    }
    painter.rect_stroke(bar, 0.0, Stroke::new(1.0, theme::border_strong(dark)), StrokeKind::Outside);

    // Separate compact title pill above the bar box
    let title_w = (g_lbl.size().x + 2.0 * title_px).min((rect.width() - 12.0).max(40.0));
    let title_h = g_lbl.size().y.max(13.0) + 2.0 * title_py;
    let title_box = Rect::from_min_size(
        Pos2::new((right_x - title_w).max(rect.left() + 4.0), (bar_box.top() - gap_y - title_h).max(rect.top() + 4.0)),
        Vec2::new(title_w, title_h),
    );
    viewkit::paint_colorbar_pill(painter, title_box, dark);
    let title_clip = Rect::from_min_max(
        Pos2::new(title_box.left() + title_px, title_box.top()),
        Pos2::new((title_box.right() - title_px).max(title_box.left() + title_px), title_box.bottom()),
    );
    painter.with_clip_rect(title_clip).galley(
        Pos2::new(title_clip.left(), title_box.center().y - 0.5 * g_lbl.size().y),
        g_lbl,
        tc,
    );

    // Separate compact min/max tick pills below the bar box
    let lo_pill = Rect::from_min_size(Pos2::new(bar_box.left(), ticks_top), Vec2::new(lo_w, ticks_h));
    viewkit::paint_colorbar_pill(painter, lo_pill, dark);
    painter.galley(Pos2::new(lo_pill.left() + tick_px, lo_pill.center().y - 0.5 * g_lo.size().y), g_lo, tc);

    let hi_left = bar_box.right() - hi_w;
    if hi_left >= lo_pill.right() + 4.0 {
        let hi_pill = Rect::from_min_size(Pos2::new(hi_left, ticks_top), Vec2::new(hi_w, ticks_h));
        viewkit::paint_colorbar_pill(painter, hi_pill, dark);
        painter.galley(Pos2::new(hi_pill.left() + tick_px, hi_pill.center().y - 0.5 * g_hi.size().y), g_hi, tc);
    }
}

fn comp_name(l: &FlowLayout, ci: usize) -> String {
    let (np, nv, nf) = (l.pipes.len(), l.vols.len(), l.flows.len());
    if ci < np {
        l.pipes[ci].comp.clone()
    } else if ci < np + nv {
        l.vols[ci - np].comp.clone()
    } else if ci < np + nv + nf {
        l.flows[ci - np - nv].comp.clone()
    } else if ci < np + nv + nf + l.ecus.len() {
        l.ecus[ci - np - nv - nf].comp.clone()
    } else {
        l.mics.get(ci - np - nv - nf - l.ecus.len()).map(|m| m.comp.clone()).unwrap_or_default()
    }
}

/// Appends result channels recorded for `comp` (with optional tag prefix) that are not in `skip`.
fn push_channels(r: &CaseResult, comp: &str, tag: &str, skip: &[&str], q: &mut Vec<Qty>) {
    let prefix = if tag.is_empty() { String::new() } else { format!("{tag} ") };
    for c in r.channels.iter().filter(|c| c.comp == comp) {
        let name = if prefix.is_empty() {
            c.name.as_str()
        } else if let Some(rest) = c.name.strip_prefix(&prefix) {
            rest
        } else {
            continue;
        };
        if skip.contains(&name) || q.iter().any(|x| x.name == name) {
            continue;
        }
        let mut item = Qty::new(format!("@ch:{}", c.name), name.to_string(), c.unit.clone());
        item.channel = Some((c.comp.clone(), c.name.clone()));
        if matches!(
            name,
            "thrust"
                | "mass flow into network"
                | "outflow temperature"
                | "engine speed (rpm)"
                | "manifold pressure"
                | "sound pressure"
        ) {
            item.primary = true;
        }
        q.push(item);
    }
}

/// Display unit of the gas pressure (data in Pa): one choice, "bar" by default, for the schematic, its
/// color bar, the key figures and the plots.
fn pressure_sel(ctx: &egui::Context) -> UnitSel {
    let bar = UnitSel::get(ctx, "bar");
    UnitSel { native: "Pa".into(), shown: bar.shown, a: bar.a * 1e-5, b: bar.b }
}

/// Display unit of a field's values.
fn field_sel(ctx: &egui::Context, field: FField) -> UnitSel {
    match field {
        FField::Pressure => pressure_sel(ctx),
        f => UnitSel::get(ctx, if f.unit() == "-" { "" } else { f.unit() }),
    }
}

/// Plotted data of a pressure in Pa moved to bar, the unit its plot axis offers choices from.
fn in_bar(unit: &str, key: &str, mut pts: Vec<[f64; 2]>) -> (String, Vec<[f64; 2]>) {
    if unit != "Pa" || key == "mic" {
        return (unit.to_string(), pts);
    }
    for p in &mut pts {
        p[1] *= 1e-5;
    }
    ("bar".to_string(), pts)
}

/// Quantities of a pipe (at its inlet, middle and outlet cell), vessel, flow element, ECU or microphone.
fn qtys(r: &CaseResult, l: &FlowLayout, ci: usize) -> Vec<Qty> {
    let (np, nv, nf) = (l.pipes.len(), l.vols.len(), l.flows.len());
    let mut q = vec![];
    if ci < np {
        let p = &l.pipes[ci];
        for (j, pos) in ["inlet", "middle", "outlet"].iter().enumerate() {
            q.push(Qty::new(format!("p:{j}"), format!("pressure ({pos})"), "Pa"));
        }
        for (key, name, unit) in [
            ("u", "velocity", "m/s"),
            ("T", "temperature", "K"),
            ("rho", "density", "kg/m³"),
            ("M", "Mach number", "-"),
        ] {
            for (j, pos) in ["inlet", "middle", "outlet"].iter().enumerate() {
                q.push(Qty::new(format!("{key}:{j}"), format!("{name} ({pos})"), unit));
            }
        }
        for (k, s) in l.species.iter().enumerate() {
            for (j, pos) in ["inlet", "middle", "outlet"].iter().enumerate() {
                q.push(Qty::new(format!("x:{k}:{j}"), format!("X {s} ({pos})"), "-"));
            }
        }
        push_channels(
            r,
            &p.comp,
            "",
            &["pressure a", "pressure mid", "pressure b", "temperature a", "temperature b", "velocity a", "velocity b"],
            &mut q,
        );
        for x in q.iter_mut().filter(|x| x.key == "p:1" || x.key == "u:1") {
            x.primary = true;
        }
    } else if ci < np + nv {
        let vi = ci - np;
        let v = &l.vols[vi];
        if v.kind == "gas_ambient" || v.fixed {
            push_channels(r, &v.comp, &v.tag, &[], &mut q);
            if q.is_empty() {
                q.push(Qty::new("p", "pressure", "Pa").primary());
                q.push(Qty::new("T", "temperature", "K").primary());
                q.push(Qty::new("rho", "density", "kg/m³"));
            }
        } else {
            q.push(Qty::new("p", "pressure", "Pa").primary());
            q.push(Qty::new("T", "temperature", "K").primary());
            q.push(Qty::new("rho", "density", "kg/m³"));
            q.push(Qty::new("phi", "equivalence ratio φ", "-"));
            q.push(Qty::new("q", "heat release", "W"));
            for (k, s) in l.species.iter().enumerate() {
                q.push(Qty::new(format!("x:{k}"), format!("X {s}"), "-"));
            }
            if cyl_of(l, vi).is_some() {
                q.push(Qty::new("V", "volume", "m³"));
                q.push(Qty::new("x", "piston position (from TDC)", "m"));
                q.push(Qty::new("lift_in", "intake valve lift", "m"));
                q.push(Qty::new("lift_ex", "exhaust valve lift", "m"));
                q.push(Qty::new("xb", "burned fraction", "-"));
                q.push(Qty::new("qc", "combustion heat release rate", "W"));
                q.push(Qty::new("cyc", "crank angle (cycle)", "deg"));
            }
            push_channels(
                r,
                &v.comp,
                &v.tag,
                &[
                    "pressure",
                    "pressure (bar)",
                    "temperature",
                    "equivalence ratio",
                    "heat release rate",
                    "volume",
                    "burned fraction",
                    "crank angle (cycle)",
                ],
                &mut q,
            );
            q.retain(|item| {
                !(item.key.starts_with("@ch:X ") && l.species.iter().any(|s| item.name == format!("X {s}")))
            });
        }
    } else if ci < np + nv + nf {
        let f = &l.flows[ci - np - nv];
        q.push(Qty::new("mdot", "mass flow", "kg/s").primary());
        match f.kind.as_str() {
            "gas_nozzle" => q.push(Qty::new("aux", "thrust", "N")),
            "gas_compressor" | "gas_turbine" => q.push(Qty::new("aux", "pressure ratio", "-")),
            "gas_source" => q.push(Qty::new("aux", "volume flow", "m³/s")),
            "gas_throttle" => {
                q.push(Qty::new("open", "opening", "-").primary());
                q.push(Qty::new("aux", "plate angle", "°"));
            }
            "gas_fuel_injector" => {
                q.push(Qty::new("open", "opening", "-").primary());
                q.push(Qty::new("aux", "fuel per cycle", "mg"));
            }
            "gas_orifice" | "gas_valve" | "gas_injector" => q.push(Qty::new("open", "opening", "-").primary()),
            _ => {}
        }
        if matches!(f.kind.as_str(), "gas_compressor" | "gas_turbine") && f.shaft.is_some() {
            q.push(Qty::new("rpm", "spool speed", "rpm").primary());
        }
        push_channels(
            r,
            &f.comp,
            "",
            &["mass flow", "thrust", "pressure ratio", "plate angle", "fuel per cycle"],
            &mut q,
        );
    } else if ci < np + nv + nf + l.ecus.len() {
        let e = &l.ecus[ci - np - nv - nf];
        push_channels(r, &e.comp, "", &[], &mut q);
        if q.is_empty() {
            for (idx, (nm, u)) in [
                (0, ("engine speed (rpm)", "rpm")),
                (1, ("pedal", "%")),
                (2, ("throttle command", "%")),
                (3, ("manifold pressure", "bar")),
                (4, ("spark advance", "deg BTDC")),
                (5, ("fuel per cycle", "mg")),
                (6, ("injector pulse width", "ms")),
                (7, ("lambda (exhaust)", "-")),
                (8, ("fuel trim", "%")),
            ] {
                let item = Qty::new(format!("ecu:{idx}"), nm, u);
                q.push(if idx == 0 || idx == 3 { item.primary() } else { item });
            }
        }
    } else if let Some(m) = l.mics.get(ci - np - nv - nf - l.ecus.len()) {
        push_channels(r, &m.comp, "", &[], &mut q);
        if q.is_empty() {
            q.push(Qty::new("mic", "sound pressure", "Pa").primary());
        }
    }
    for item in &mut q {
        let pts = series(r, l, &r.flow_frames, ci, &item.key);
        item.near_zero = viewkit::is_near_zero_iter(pts.iter().map(|p| p[1]));
    }
    q
}

/// Samples `[t, value]` of quantity `key` of pipe / vessel / flow element / ECU / microphone `ci`.
fn series(r: &CaseResult, l: &FlowLayout, frames: &[FlowFrame], ci: usize, key: &str) -> Vec<[f64; 2]> {
    if let Some(ch_name) = key.strip_prefix("@ch:") {
        let comp = comp_name(l, ci);
        if let Some(idx) = r.channels.iter().position(|c| c.comp == comp && c.name == ch_name) {
            let time = r.time_cow();
            let data = r.channel_cow(idx);
            return time.iter().zip(data.iter()).filter(|(_, v)| v.is_finite()).map(|(t, v)| [*t, *v]).collect();
        }
        return vec![];
    }
    let (np, nv, nf) = (l.pipes.len(), l.vols.len(), l.flows.len());
    let pts = |f: &dyn Fn(&FlowFrame) -> Option<f32>| -> Vec<[f64; 2]> {
        frames.iter().filter_map(|fr| f(fr).filter(|v| v.is_finite()).map(|v| [fr.t, v as f64])).collect()
    };
    if ci < np {
        let p = &l.pipes[ci];
        let mut parts = key.split(':');
        let name = parts.next().unwrap_or(key);
        if name == "x" {
            let k: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            let pos = parts.next().unwrap_or("1");
            let cell = match pos {
                "0" => 0,
                "2" => p.n.saturating_sub(1),
                _ => p.n / 2,
            };
            return pts(&|fr| {
                let x = fr.pipe_x.get(ci)?;
                let v = fr.pipes.get(ci)?;
                let ns = x.len() / (v.len() / CELL_STRIDE).max(1);
                x.get(cell * ns + k).copied()
            });
        }
        let pos = parts.next().unwrap_or("1");
        let cell = match pos {
            "0" => 0,
            "2" => p.n.saturating_sub(1),
            _ => p.n / 2,
        };
        return pts(&|fr| {
            let v = fr.pipes.get(ci)?;
            let b = cell * CELL_STRIDE;
            let g = |o: usize| v.get(b + o).copied();
            match name {
                "p" => g(0),
                "T" => g(1),
                "u" => g(2),
                "rho" => g(3),
                _ => Some(g(2)?.abs() / g(4)?.max(1e-6)),
            }
        });
    }
    if ci < np + nv {
        let i = ci - np;
        if let Some(k_str) = key.strip_prefix("x:") {
            let k: usize = k_str.parse().unwrap_or(0);
            return pts(&|fr| fr.vol_x.get(i)?.get(k).copied());
        }
        if let Some(k) = cyl_of(l, i).filter(|_| matches!(key, "V" | "x" | "lift_in" | "lift_ex" | "xb" | "qc" | "cyc"))
        {
            let cy = &l.cyls[k];
            let (area, clear) = (cy.bore * cy.bore * std::f64::consts::FRAC_PI_4, cy.clearance);
            return pts(&|fr| {
                let c = fr.cyls.get(k)?;
                Some(match key {
                    "V" => (area * (clear + c[1] as f64)) as f32,
                    "x" => c[1],
                    "lift_in" => c[2],
                    "lift_ex" => c[3],
                    "xb" => c[4],
                    "qc" => c[5],
                    _ => c[6],
                })
            });
        }
        let j = match key {
            "p" => 0,
            "T" => 1,
            "rho" => 2,
            "phi" => 3,
            _ => 4,
        };
        return pts(&|fr| fr.vols.get(i).map(|v| v[j]));
    }
    if ci < np + nv + nf {
        let i = ci - np - nv;
        if key == "rpm" {
            let Some(sh) = l.flows.get(i).and_then(|f| f.shaft) else { return vec![] };
            let ang: Vec<f32> = frames.iter().map(|fr| fr.shafts.get(sh).copied().unwrap_or(f32::NAN)).collect();
            let n = frames.len();
            return (0..n)
                .filter_map(|j| {
                    let (a, b) = (j.saturating_sub(1), (j + 1).min(n - 1));
                    let dt = (frames[b].t - frames[a].t) as f32;
                    let v = if dt > 0.0 { (ang[b] - ang[a]) / dt * 60.0 / std::f32::consts::TAU } else { 0.0 };
                    v.is_finite().then_some([frames[j].t, v as f64])
                })
                .collect();
        }
        let j = match key {
            "mdot" => 0,
            "open" => 1,
            _ => 2,
        };
        return pts(&|fr| fr.flows.get(i).map(|v| v[j]));
    }
    if ci < np + nv + nf + l.ecus.len() {
        let ei = ci - np - nv - nf;
        let idx: usize = key.strip_prefix("ecu:").and_then(|s| s.parse().ok()).unwrap_or(0);
        return pts(&|fr| fr.ecus.get(ei).and_then(|e| e.get(idx).copied()));
    }
    let mi = ci - np - nv - nf - l.ecus.len();
    pts(&|fr| fr.mics.get(mi).copied())
}

// ---------------------------------------------------------------------------- to-scale components

/// What [`draw_scaled`] needs from the view of the frame being drawn.
struct ScaleCtx<'a> {
    field: FField,
    fr: &'a FlowFrame,
    mean: &'a [Vec<f32>],
    r: &'a CaseResult,
    k: usize,
    l: &'a FlowLayout,
    cm: &'a dyn Fn(f32) -> Color32,
    wall: Color32,
    tc: Color32,
    dark: bool,
    selected: bool,
    u_field: &'a UnitSel,
    u_p: &'a UnitSel,
    u_t: &'a UnitSel,
    u_vel: &'a UnitSel,
}

/// Value of a result channel at frame `k` (the last sample when the channel is shorter).
fn channel_at(r: &CaseResult, comp: &str, name: &str, k: usize) -> Option<f64> {
    let i = r.channels.iter().position(|c| c.comp == comp && c.name == name)?;
    let len = r.channel_len(i);
    if len == 0 {
        return None;
    }
    r.channel_at(i, k.min(len - 1)).filter(|v| v.is_finite())
}

/// Wall radius at axial position `x` (linear between the stored points, clamped at the ends).
fn wall_r(o: &OutlineGeo, x: f32) -> f32 {
    let w = &o.wall;
    let n = w.len();
    if n == 0 {
        return 0.0;
    }
    if x <= w[0][0] {
        return w[0][1];
    }
    if x >= w[n - 1][0] {
        return w[n - 1][1];
    }
    let i = w.partition_point(|q| q[0] <= x).clamp(1, n - 1);
    let t = (x - w[i - 1][0]) / (w[i][0] - w[i - 1][0]).max(1e-12);
    w[i - 1][1] + t * (w[i][1] - w[i - 1][1])
}

/// Area ratio of the section at radius `r` to the one at `r0`.
fn area_ratio(o: &OutlineGeo, r: f32, r0: f32) -> f32 {
    let q = r / r0.max(1e-12);
    if o.axisymmetric { q * q } else { q }
}

/// Draws a component to scale from its outline: the wall contour mirrored about the axis with the same
/// scale in x and r, letterboxed into `tgt`, filled per cell with the shown quantity, the stations of the
/// outline at their true x, the wall on top and the axis. `detail` adds labels, the length scale bar and
/// the hover marker; `ends` are the map positions of the inlet / outlet connections (drawn as lines to the
/// ends of the axis). Returns the tooltip text while the pointer is over the component.
fn draw_scaled(
    painter: &egui::Painter,
    cx: &ScaleCtx,
    pi: usize,
    p: &PipeGeo,
    o: &OutlineGeo,
    tgt: Rect,
    detail: bool,
    pointer: Option<Pos2>,
    ends: Option<[Pos2; 2]>,
) -> Option<String> {
    if o.wall.len() < 2 || p.n == 0 || tgt.width() < 4.0 || tgt.height() < 4.0 {
        return None;
    }
    let len = o.wall[o.wall.len() - 1][0].max(1e-9);
    let rmax = o.wall.iter().map(|q| q[1]).fold(0.0f32, f32::max).max(1e-9);
    // one scale for both axes: the true aspect ratio
    let s = (tgt.width() / len).min(tgt.height() / (2.0 * rmax));
    let x_left = tgt.center().x - 0.5 * len * s;
    let cy = tgt.center().y;
    let px = |x: f32| x_left + x * s;
    let top = |x: f32, r: f32| Pos2::new(px(x), cy - r * s);
    let bot = |x: f32, r: f32| Pos2::new(px(x), cy + r * s);
    let faces: Vec<f32> = if o.stations.len() == p.n + 1 {
        o.stations.clone()
    } else {
        (0..=p.n).map(|j| len * j as f32 / p.n as f32).collect()
    };
    let r_ref =
        o.throat.map(|x| wall_r(o, x)).unwrap_or_else(|| o.wall.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min));

    if let Some([a, b]) = ends {
        let st = Stroke::new(1.4, cx.wall.gamma_multiply(0.8));
        painter.line_segment([a, Pos2::new(px(0.0), cy)], st);
        painter.line_segment([Pos2::new(px(len), cy), b], st);
    }
    // selection halo
    let upper: Vec<Pos2> = o.wall.iter().map(|q| top(q[0], q[1])).collect();
    let lower: Vec<Pos2> = o.wall.iter().map(|q| bot(q[0], q[1])).collect();
    if cx.selected {
        let sc = theme::iface_active(cx.dark);
        let glow =
            Stroke::new(7.0, Color32::from_rgba_unmultiplied(sc.r(), sc.g(), sc.b(), if cx.dark { 90 } else { 115 }));
        painter.add(Shape::line(upper.clone(), glow));
        painter.add(Shape::line(lower.clone(), glow));
    }
    // fill: one flat color per cell between the true cell faces, following the wall inside the cell
    let mut mesh = Mesh::default();
    for c in 0..p.n {
        let (xa, xb) = (faces[c], faces[c + 1]);
        let col = (cx.cm)(cell_val(cx.field, cx.fr, pi, c, cx.mean));
        let i0 = o.wall.partition_point(|q| q[0] <= xa);
        let i1 = o.wall.partition_point(|q| q[0] < xb);
        let mut first = true;
        let mut emit = |mesh: &mut Mesh, x: f32| {
            let r = wall_r(o, x);
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(top(x, r), col);
            mesh.colored_vertex(bot(x, r), col);
            if !first {
                mesh.add_triangle(base - 2, base - 1, base);
                mesh.add_triangle(base - 1, base + 1, base);
            }
            first = false;
        };
        emit(&mut mesh, xa);
        for q in &o.wall[i0.min(i1)..i1] {
            emit(&mut mesh, q[0]);
        }
        emit(&mut mesh, xb);
    }
    painter.add(Shape::mesh(mesh));
    // axis
    let weak = cx.tc.gamma_multiply(0.55);
    for sh in Shape::dashed_line(
        &[Pos2::new(px(0.0) - 6.0, cy), Pos2::new(px(len) + 6.0, cy)],
        Stroke::new(1.0, weak),
        7.0,
        4.0,
    ) {
        painter.add(sh);
    }
    // stations at their true x (with bounding-box de-overlap for detail labels)
    let font = FontId::proportional(theme::FONT_MIN);
    let mut placed_marks: Vec<Rect> = vec![];
    let mut mark = |x: f32, label: &str, col: Color32, w: f32| {
        let r = wall_r(o, x);
        let top_pt = top(x, r + 0.06 * rmax);
        painter.line_segment([top_pt, bot(x, r + 0.06 * rmax)], Stroke::new(w, col));
        if detail {
            let g = painter.layout_no_wrap(label.to_string(), font.clone(), col);
            let mut pill = Rect::from_center_size(
                Pos2::new(top_pt.x, top_pt.y - 4.0 - g.size().y * 0.5),
                g.size() + Vec2::new(6.0, 2.0),
            );
            for _ in 0..8 {
                if let Some(hit) = placed_marks.iter().find(|pr| pr.intersects(pill)) {
                    let up = (pill.bottom() - hit.top() + 3.0).max(pill.height() + 3.0);
                    pill = pill.translate(Vec2::new(0.0, -up));
                } else {
                    break;
                }
            }
            if (pill.bottom() - top_pt.y).abs() > 8.0 {
                painter.line_segment(
                    [top_pt, Pos2::new(pill.center().x, pill.bottom())],
                    Stroke::new(0.9, col.gamma_multiply(0.7)),
                );
            }
            painter.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(cx.dark));
            painter.galley(pill.min + Vec2::new(3.0, 1.0), g, col);
            placed_marks.push(pill);
        }
    };
    for (label, x) in &o.marks {
        mark(*x, &format!("{label}  x = {}", viewkit::fmt_length(*x as f64)), weak, 1.0);
    }
    for dm in &o.dyn_marks {
        if let Some(v) = channel_at(cx.r, &dm.comp, &dm.channel, cx.k).filter(|v| *v > 0.0) {
            let x = (dm.offset + v as f32).min(len);
            let ar = area_ratio(o, wall_r(o, x), r_ref);
            mark(
                x,
                &format!("{}  x = {}, A/A_t = {}", dm.label, viewkit::fmt_length(x as f64), fmt2(ar as f64)),
                theme::error(cx.dark),
                2.5,
            );
        }
    }
    // flow separation: the first supersonic cell downstream of the throat whose pressure is below 0.4 of the back pressure
    if let (Some((c, n)), Some(v)) = (&o.back_pressure, cx.fr.pipes.get(pi))
        && let Some(pb) = channel_at(cx.r, c, n, cx.k).filter(|pb| *pb > 0.0)
    {
        let c0 = o.throat.map(|x| faces.partition_point(|f| *f <= x).saturating_sub(1)).unwrap_or(0);
        let hit = (c0..p.n).find(|&c| {
            let b = c * CELL_STRIDE;
            b + CELL_STRIDE <= v.len() && v[b + 2].abs() / v[b + 4].max(1e-6) > 1.0 && (v[b] as f64) < 0.4 * pb
        });
        if let Some(c) = hit {
            mark(
                faces[c],
                &format!("flow separation  x = {}", viewkit::fmt_length(faces[c] as f64)),
                theme::warn(cx.dark),
                2.5,
            );
        }
    }
    // wall on top
    let ws = Stroke::new(if detail { 2.2 } else { 1.5 }, cx.wall);
    painter.add(Shape::line(upper, ws));
    painter.add(Shape::line(lower, ws));
    // length scale bar
    if detail {
        let l_bar = viewkit::nice_length((0.25 * tgt.width() / s) as f64);
        let (a, b) =
            (Pos2::new(tgt.left(), tgt.bottom() + 20.0), Pos2::new(tgt.left() + l_bar as f32 * s, tgt.bottom() + 20.0));
        let st = Stroke::new(2.0, cx.tc);
        painter.line_segment([a, b], st);
        painter.line_segment([a - Vec2::new(0.0, 4.0), a + Vec2::new(0.0, 4.0)], st);
        painter.line_segment([b - Vec2::new(0.0, 4.0), b + Vec2::new(0.0, 4.0)], st);
        painter.text(
            Pos2::new(0.5 * (a.x + b.x), a.y - 5.0),
            Align2::CENTER_BOTTOM,
            viewkit::fmt_length(l_bar),
            font.clone(),
            cx.tc,
        );
        painter.text(Pos2::new(b.x + 10.0, a.y), Align2::LEFT_CENTER, "equal scale in x and r", font, weak);
    }
    // hover: station, radius, area ratio and the quantity in the cell
    let pp = pointer?;
    if pp.x < px(0.0) || pp.x > px(len) {
        return None;
    }
    let x = ((pp.x - x_left) / s).clamp(0.0, len);
    let r = wall_r(o, x);
    if (pp.y - cy).abs() > r * s + 4.0 {
        return None;
    }
    if detail {
        painter.line_segment([top(x, r), bot(x, r)], Stroke::new(1.0, cx.tc.gamma_multiply(0.8)));
    }
    let cell = faces.partition_point(|f| *f <= x).saturating_sub(1).min(p.n - 1);
    let v = cx.fr.pipes.get(pi).and_then(|v| v.get(cell * CELL_STRIDE..cell * CELL_STRIDE + CELL_STRIDE))?;
    let fv = cx.u_field.v(cell_val(cx.field, cx.fr, pi, cell, cx.mean) as f64);
    let fv_str = if cx.u_field.shown.is_empty() { fmt2(fv) } else { format!("{} {}", fmt2(fv), cx.u_field.shown) };
    Some(format!(
        "{} at x = {}, r = {}\nA/A_t = {}  (cell {})\n{} = {}\np = {} {}\nT = {} {}\nu = {} {},  Ma = {}",
        p.comp,
        viewkit::fmt_length(x as f64),
        viewkit::fmt_length(r as f64),
        fmt2(area_ratio(o, r, r_ref) as f64),
        cell + 1,
        cx.field.name(cx.l),
        fv_str,
        fmt2(cx.u_p.v(v[0] as f64)),
        cx.u_p.shown,
        fmt2(cx.u_t.v(v[1] as f64)),
        cx.u_t.shown,
        fmt2(cx.u_vel.v(v[2] as f64)),
        cx.u_vel.shown,
        fmt2((v[2].abs() / v[4].max(1e-6)) as f64)
    ))
}

// -----------------------------------------------------------------------------
// Hydraulic network (hyd_*) schematic fallback when no gas network layout exists
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HydRole {
    Pump,
    Tank,
    Accumulator,
    Pipe,
    Valve,
    Orifice,
    Cylinder,
    Turbine,
    Junction,
}

impl HydRole {
    fn label(self) -> &'static str {
        match self {
            HydRole::Pump => "Pump",
            HydRole::Tank => "Tank",
            HydRole::Accumulator => "Accumulator",
            HydRole::Pipe => "Pipe",
            HydRole::Valve => "Valve",
            HydRole::Orifice => "Orifice",
            HydRole::Cylinder => "Cylinder",
            HydRole::Turbine => "Turbine",
            HydRole::Junction => "Node",
        }
    }

    fn sort_rank(self) -> u8 {
        match self {
            HydRole::Tank => 0,
            HydRole::Pump => 1,
            HydRole::Accumulator => 2,
            HydRole::Pipe => 3,
            HydRole::Valve => 4,
            HydRole::Orifice => 5,
            HydRole::Cylinder => 6,
            HydRole::Turbine => 7,
            HydRole::Junction => 8,
        }
    }
}

struct HydCompSummary {
    comp: String,
    role: HydRole,
    pressure_ch: Option<usize>,
    flow_ch: Option<usize>,
    extra_ch: Option<usize>,
    all_ch: Vec<usize>,
}

/// True when `r` carries hydraulic network (`hyd_*`) pressure/flow channels without a gas layout.
pub fn has_hyd_data(r: &CaseResult) -> bool {
    if r.flow.is_some() && !r.flow_frames.is_empty() {
        return false;
    }
    let has_hyd_sig = r.channels.iter().any(|c| {
        c.unit == "L/min"
            || matches!(
                c.name.as_str(),
                "pressure rise"
                    | "flow into the network"
                    | "cavity volume"
                    | "wave speed"
                    | "gate opening"
                    | "hydraulic power"
                    | "pressure A"
                    | "pressure B"
                    | "pressure P"
            )
    });
    let has_pressure = r.channels.iter().any(|c| {
        c.unit == "Pa"
            && c.name.to_ascii_lowercase().contains("pressure")
            && !c.name.to_ascii_lowercase().contains("stress")
    });
    has_hyd_sig && has_pressure
}

/// True when `RTab::Flow` has either gas-dynamics frames or hydraulic network channels to display.
pub fn has_data(r: &CaseResult) -> bool {
    (r.flow.is_some() && !r.flow_frames.is_empty()) || has_hyd_data(r)
}

/// Timeline samples for the Flow tab (gas frames when present, otherwise result time vector).
pub fn times(r: &CaseResult) -> Vec<f64> {
    if r.flow.is_some() && !r.flow_frames.is_empty() {
        return r.flow_frames.iter().map(|f| f.t).collect();
    }
    r.time_cow().into_owned()
}

fn is_hyd_channel(c: &omp_core::result::ChannelMeta) -> bool {
    let ln = c.name.to_ascii_lowercase();
    c.unit == "L/min"
        || c.unit == "m³/s"
        || (c.unit == "Pa" && ln.contains("pressure") && !ln.contains("stress"))
        || matches!(
            c.name.as_str(),
            "head"
                | "opening"
                | "gate opening"
                | "level"
                | "gas volume"
                | "cavity volume"
                | "wave speed"
                | "velocity"
                | "Reynolds number"
                | "hydraulic power"
                | "shaft power"
                | "temperature"
                | "inlet temperature"
                | "outlet temperature"
        )
}

fn classify_hyd_role(comp: &str, ch_names: &[&str]) -> HydRole {
    let lc = comp.to_ascii_lowercase();
    let has = |needle: &str| ch_names.iter().any(|n| *n == needle);
    if lc.contains("pump") || has("pressure rise") {
        HydRole::Pump
    } else if lc.contains("turb") || has("gate opening") || has("bucket-speed ratio u/c1") {
        HydRole::Turbine
    } else if lc.contains("accum") || (has("gas volume") && !has("cavity volume")) {
        HydRole::Accumulator
    } else if lc.contains("tank") || lc.contains("reservoir") || has("level") {
        HydRole::Tank
    } else if lc.contains("cyl") || lc.contains("actuator") || (has("pressure A") && has("pressure B")) {
        HydRole::Cylinder
    } else if lc.contains("orif") || lc.contains("restrict") {
        HydRole::Orifice
    } else if lc.contains("valve") || lc.contains("thermostat") || has("opening") || has("flow common-a") {
        HydRole::Valve
    } else if lc.contains("pipe") || lc.contains("line") || lc.contains("hose") || has("wave speed") || has("Reynolds number") {
        HydRole::Pipe
    } else {
        HydRole::Junction
    }
}

fn hyd_components(r: &CaseResult) -> Vec<HydCompSummary> {
    let mut by_comp: std::collections::BTreeMap<String, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, c) in r.channels.iter().enumerate() {
        if is_hyd_channel(c) {
            by_comp.entry(c.comp.clone()).or_default().push(i);
        }
    }
    let mut out: Vec<HydCompSummary> = by_comp
        .into_iter()
        .filter_map(|(comp, idxs)| {
            let names: Vec<&str> = idxs.iter().map(|&i| r.channels[i].name.as_str()).collect();
            let has_pf = idxs.iter().any(|&i| r.channels[i].unit == "L/min" || r.channels[i].unit == "Pa");
            if !has_pf {
                return None;
            }
            let role = classify_hyd_role(&comp, &names);
            let pressure_ch = idxs
                .iter()
                .copied()
                .find(|&i| {
                    matches!(
                        r.channels[i].name.as_str(),
                        "pressure" | "outlet pressure" | "pressure rise" | "pressure drop" | "pressure A" | "pressure P" | "inlet pressure"
                    )
                })
                .or_else(|| idxs.iter().copied().find(|&i| r.channels[i].unit == "Pa"));
            let flow_ch = idxs
                .iter()
                .copied()
                .find(|&i| {
                    matches!(
                        r.channels[i].name.as_str(),
                        "flow" | "flow at inlet" | "flow into the network" | "flow to port A" | "flow side 1" | "flow common-a"
                    )
                })
                .or_else(|| idxs.iter().copied().find(|&i| r.channels[i].unit == "L/min"));
            let extra_ch = idxs.iter().copied().find(|&i| {
                matches!(
                    r.channels[i].name.as_str(),
                    "head" | "opening" | "gate opening" | "level" | "gas volume" | "hydraulic power" | "velocity"
                )
            });
            Some(HydCompSummary { comp, role, pressure_ch, flow_ch, extra_ch, all_ch: idxs })
        })
        .collect();
    out.sort_by(|a, b| a.role.sort_rank().cmp(&b.role.sort_rank()).then_with(|| a.comp.cmp(&b.comp)));
    out
}

impl FlowView {
    fn hyd_tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let comps = hyd_components(r);
        let dark = ui.visuals().dark_mode;
        ui.label(theme::semibold("Hydraulic network").size(12.0).color(theme::ink_primary(dark)));
        ui.label(
            RichText::new("Pressure / flow schematic derived from hyd_* result channels.")
                .small()
                .weak(),
        );
        ui.add_space(4.0);
        if ui.selectable_label(self.hyd_sel.is_none(), "All components").clicked() {
            self.hyd_sel = None;
        }
        ui.separator();
        for hc in &comps {
            let sel = self.hyd_sel.as_deref() == Some(hc.comp.as_str());
            let lbl = format!("{}  ({})", hc.comp, hc.role.label());
            if ui.selectable_label(sel, lbl).clicked() {
                self.hyd_sel = if sel { None } else { Some(hc.comp.clone()) };
            }
        }
    }

    fn show_hyd(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let dark = ui.visuals().dark_mode;
        let comps = hyd_components(r);
        if comps.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::PHYS_FLUIDS,
                "No hydraulic network channels",
                "Add hyd_* components (pump, pipe, valve, cylinder, tank, orifice) and run a study to inspect pressure/flow schematics.",
            );
            return;
        }
        let time = r.time_cow();
        let ki = k.min(time.len().saturating_sub(1));
        let t_now = time.get(ki).copied().unwrap_or(0.0);
        let u_p = UnitSel::get(ui.ctx(), "Pa");
        let u_q = UnitSel::get(ui.ctx(), "L/min");

        let (mut p_min, mut p_max, mut q_max) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
        for hc in &comps {
            if let Some(ci) = hc.pressure_ch
                && let Some(v) = r.channel_at(ci, ki)
                && v.is_finite()
            {
                p_min = p_min.min(v);
                p_max = p_max.max(v);
            }
            if let Some(ci) = hc.flow_ch
                && let Some(v) = r.channel_at(ci, ki)
                && v.is_finite()
            {
                q_max = q_max.max(v.abs());
            }
        }
        let p_lo = if p_min.is_finite() { p_min } else { 0.0 };
        let p_hi = if p_max.is_finite() { p_max.max(p_lo + 1.0) } else { 1.0 };

        let mut traces: Vec<Trace> = Vec::new();
        let picked: Vec<&HydCompSummary> = match &self.hyd_sel {
            Some(name) => comps.iter().filter(|hc| hc.comp == *name).collect(),
            None => comps.iter().take(6).collect(),
        };
        for (idx, hc) in picked.iter().enumerate() {
            for ch_opt in [hc.pressure_ch, hc.flow_ch] {
                if let Some(ci) = ch_opt {
                    let ch = &r.channels[ci];
                    let vals = r.channel_cow(ci);
                    let pts: Vec<[f64; 2]> =
                        time.iter().zip(vals.iter()).filter(|(_, v)| v.is_finite()).map(|(&t, &v)| [t, v]).collect();
                    if !pts.is_empty() {
                        traces.push(Trace {
                            label: format!("{}: {}", ch.comp, ch.name),
                            unit: ch.unit.clone(),
                            pts,
                            color: viewkit::pal_for(idx * 2 + usize::from(ch.unit == "L/min"), dark),
                        });
                    }
                }
            }
        }

        let tf = viewkit::TimeFormat::for_span(
            time.first().copied().unwrap_or(0.0),
            time.last().copied().unwrap_or(0.0),
            time.len(),
        );
        let t_str = tf.fmt_with_unit(t_now);
        let dp_txt = if p_min.is_finite() && p_max.is_finite() {
            fmt2(u_p.v((p_max - p_min).max(0.0)))
        } else {
            "–".into()
        };
        let dp_note = if p_min.is_finite() && p_max.is_finite() {
            format!("{} … {} {}", fmt2(u_p.v(p_min)), fmt2(u_p.v(p_max)), u_p.shown)
        } else {
            String::new()
        };
        let kpis = [
            KpiItem::new("Max flow now", fmt2(u_q.v(q_max)), &u_q.shown),
            if dp_note.is_empty() {
                KpiItem::new("Pressure span now", dp_txt, &u_p.shown)
            } else {
                KpiItem::new("Pressure span now", dp_txt, &u_p.shown).with_note(&dp_note, None)
            },
            KpiItem::new("Components", format!("{}", comps.len()), ""),
            KpiItem::new("Time", t_str.as_str(), ""),
        ];

        egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("hyd_flow_scroll").auto_shrink([false, false]).show(ui, |ui| {
                viewkit::kpi_strip(ui, &kpis);
                ui.add_space(8.0);
                let mut clicked: Option<String> = None;
                viewkit::viz_card(
                    ui,
                    "Hydraulic network schematic",
                    Some("ordered by role — click a component to filter plots"),
                    |ui| {
                        ui.label(
                            RichText::new(format!("Color: pressure ({})", u_p.shown))
                                .size(theme::FONT_MIN)
                                .color(theme::ink_muted(dark)),
                        );
                    },
                    |ui| {
                        let avail_w = ui.available_width().max(320.0);
                        let cell_w = 132.0_f32;
                        let cell_h = 92.0_f32;
                        let cols = ((avail_w / (cell_w + 18.0)).floor() as usize).clamp(1, comps.len().max(1));
                        let rows = comps.len().div_ceil(cols);
                        let canvas_h = (rows as f32 * (cell_h + 24.0) + 28.0).clamp(160.0, 460.0);
                        let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, canvas_h), Sense::click());
                        let painter = ui.painter_at(rect);
                        let (bg, tc, wall) = viewkit::theme(dark);
                        painter.rect_filled(rect, CornerRadius::same(theme::r_sm()), bg);
                        painter.rect_stroke(
                            rect,
                            CornerRadius::same(theme::r_sm()),
                            Stroke::new(1.0, wall.gamma_multiply(0.5)),
                            StrokeKind::Inside,
                        );
                        let gap_x = ((avail_w - cols as f32 * cell_w) / (cols as f32 + 1.0)).max(12.0);
                        let gap_y = 20.0_f32;
                        let mut centers: Vec<Pos2> = Vec::with_capacity(comps.len());
                        for idx in 0..comps.len() {
                            let row = idx / cols;
                            let col = idx % cols;
                            let cx = rect.left() + gap_x + cell_w * 0.5 + col as f32 * (cell_w + gap_x);
                            let cy = rect.top() + 20.0 + cell_h * 0.5 + row as f32 * (cell_h + gap_y);
                            centers.push(Pos2::new(cx, cy));
                        }
                        // Connect consecutive components with directional flow pipes
                        for w in centers.windows(2) {
                            let (a, b) = (w[0], w[1]);
                            let st = Stroke::new(2.2, wall.gamma_multiply(0.75));
                            if (a.y - b.y).abs() < 4.0 {
                                painter.line_segment([a, b], st);
                                let mid = Pos2::new(0.5 * (a.x + b.x), a.y);
                                let tip = Pos2::new(mid.x + 5.0, mid.y);
                                painter.add(Shape::convex_polygon(
                                    vec![tip, Pos2::new(mid.x - 4.0, mid.y - 4.0), Pos2::new(mid.x - 4.0, mid.y + 4.0)],
                                    wall,
                                    Stroke::NONE,
                                ));
                            } else {
                                let mid_y = 0.5 * (a.y + b.y);
                                painter.add(Shape::line(
                                    vec![
                                        a,
                                        Pos2::new(a.x, mid_y),
                                        Pos2::new(b.x, mid_y),
                                        b,
                                    ],
                                    st,
                                ));
                            }
                        }
                        let ptr = resp.hover_pos();
                        for (idx, hc) in comps.iter().enumerate() {
                            let c = centers[idx];
                            let box_r = Rect::from_center_size(c, Vec2::new(cell_w, cell_h));
                            let is_sel = self.hyd_sel.as_deref() == Some(hc.comp.as_str());
                            let p_val = hc.pressure_ch.and_then(|ci| r.channel_at(ci, ki)).filter(|v| v.is_finite());
                            let q_val = hc.flow_ch.and_then(|ci| r.channel_at(ci, ki)).filter(|v| v.is_finite());
                            let p_norm = p_val.map(|v| ((v - p_lo) / (p_hi - p_lo).max(1e-9)).clamp(0.0, 1.0)).unwrap_or(0.35);
                            let rgb = colormap::eval_rgb(Colormap::Viridis, p_norm);
                            let fill = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                            let hovered = ptr.is_some_and(|mp| box_r.contains(mp));
                            let stroke_col = if is_sel { theme::accent(dark) } else { wall };
                            painter.rect_filled(box_r, CornerRadius::same(theme::r_sm()), theme::card_fill(dark, hovered));
                            painter.rect_stroke(
                                box_r,
                                CornerRadius::same(theme::r_sm()),
                                Stroke::new(if is_sel { 2.2 } else { 1.0 }, stroke_col),
                                StrokeKind::Inside,
                            );
                            // Typed schematic glyph centered in the top portion of the card
                            let gc = Pos2::new(c.x, box_r.top() + 26.0);
                            draw_hyd_glyph(&painter, hc.role, gc, fill, tc);
                            // Labels & live readouts
                            painter.text(
                                Pos2::new(c.x, box_r.top() + 50.0),
                                Align2::CENTER_CENTER,
                                &hc.comp,
                                FontId::proportional(theme::FONT_MIN),
                                tc,
                            );
                            let pq = match (p_val, q_val) {
                                (Some(p), Some(q)) => format!(
                                    "{} {} · {} {}",
                                    fmt2(u_p.v(p)),
                                    u_p.shown,
                                    fmt2(u_q.v(q)),
                                    u_q.shown
                                ),
                                (Some(p), None) => format!("{} {}", fmt2(u_p.v(p)), u_p.shown),
                                (None, Some(q)) => format!("{} {}", fmt2(u_q.v(q)), u_q.shown),
                                (None, None) => hc.role.label().to_string(),
                            };
                            painter.text(
                                Pos2::new(c.x, box_r.top() + 68.0),
                                Align2::CENTER_CENTER,
                                pq,
                                FontId::monospace(theme::FONT_MIN),
                                theme::ink_muted(dark),
                            );
                            if let Some(ei) = hc.extra_ch
                                && let Some(ev) = r.channel_at(ei, ki)
                                && ev.is_finite()
                            {
                                let ec = &r.channels[ei];
                                painter.text(
                                    Pos2::new(c.x, box_r.bottom() - 8.0),
                                    Align2::CENTER_CENTER,
                                    format!("{} {}", fmt2(ev), ec.unit),
                                    FontId::monospace(theme::FONT_MIN),
                                    theme::ink_muted(dark),
                                );
                            }
                            if let Some(mp) = ptr
                                && box_r.contains(mp)
                            {
                                if resp.clicked() {
                                    clicked = Some(hc.comp.clone());
                                }
                                let mut tip = format!("{} ({})", hc.comp, hc.role.label());
                                for &ci in &hc.all_ch {
                                    if let Some(v) = r.channel_at(ci, ki)
                                        && v.is_finite()
                                    {
                                        let ch = &r.channels[ci];
                                        tip.push_str(&format!("\n{}: {} {}", ch.name, fmt2(v), ch.unit));
                                    }
                                }
                                resp.clone().on_hover_text(tip);
                            }
                        }
                    },
                );
                if let Some(name) = clicked {
                    self.hyd_sel = if self.hyd_sel.as_deref() == Some(name.as_str()) { None } else { Some(name) };
                }
                ui.add_space(10.0);
                let title = match &self.hyd_sel {
                    Some(name) => format!("Pressure & flow — {name}"),
                    None => "Pressure & flow traces".to_string(),
                };
                let salt = format!("hyd_trace_{case}");
                let chart_h = 260.0_f32;
                viewkit::chart_card(ui, &title, None, |_| {}, |ui| {
                    viewkit::trace_plots_by(ui, &salt, &traces, ("time", "s"), Some(t_now), chart_h, false);
                });
            });
        });
    }
}

fn draw_hyd_glyph(p: &egui::Painter, role: HydRole, c: Pos2, fill: Color32, ink: Color32) {
    let st = Stroke::new(1.5, ink);
    match role {
        HydRole::Pump => {
            p.circle(c, 12.0, fill, st);
            p.add(Shape::convex_polygon(
                vec![c + Vec2::new(7.0, 0.0), c + Vec2::new(-5.0, -6.5), c + Vec2::new(-5.0, 6.5)],
                ink,
                Stroke::NONE,
            ));
        }
        HydRole::Turbine => {
            p.add(Shape::convex_polygon(
                vec![
                    c + Vec2::new(-13.0, -10.0),
                    c + Vec2::new(13.0, -6.0),
                    c + Vec2::new(13.0, 6.0),
                    c + Vec2::new(-13.0, 10.0),
                ],
                fill,
                st,
            ));
        }
        HydRole::Valve => {
            p.add(Shape::convex_polygon(
                vec![c + Vec2::new(-12.0, -8.0), c + Vec2::new(-12.0, 8.0), c],
                fill,
                st,
            ));
            p.add(Shape::convex_polygon(
                vec![c + Vec2::new(12.0, -8.0), c + Vec2::new(12.0, 8.0), c],
                fill,
                st,
            ));
        }
        HydRole::Orifice => {
            p.line_segment([c + Vec2::new(-14.0, -5.0), c + Vec2::new(14.0, -5.0)], st);
            p.line_segment([c + Vec2::new(-14.0, 5.0), c + Vec2::new(14.0, 5.0)], st);
            p.line_segment([c + Vec2::new(-4.0, -9.0), c + Vec2::new(0.0, -2.5)], Stroke::new(2.0, fill));
            p.line_segment([c + Vec2::new(-4.0, 9.0), c + Vec2::new(0.0, 2.5)], Stroke::new(2.0, fill));
        }
        HydRole::Cylinder => {
            let r = Rect::from_center_size(c, Vec2::new(26.0, 16.0));
            p.rect(r, CornerRadius::same(2), fill.gamma_multiply(0.65), st, StrokeKind::Inside);
            p.line_segment([Pos2::new(c.x - 2.0, r.top()), Pos2::new(c.x - 2.0, r.bottom())], Stroke::new(2.2, ink));
            p.line_segment([Pos2::new(c.x - 2.0, c.y), Pos2::new(r.right() + 7.0, c.y)], Stroke::new(2.0, ink));
        }
        HydRole::Tank => {
            let r = Rect::from_center_size(c, Vec2::new(24.0, 18.0));
            p.rect_filled(r, CornerRadius::same(2), fill.gamma_multiply(0.35));
            let liq = Rect::from_min_max(Pos2::new(r.left(), c.y + 1.0), r.max);
            p.rect_filled(liq, CornerRadius::same(1), fill);
            p.line_segment([r.left_top(), r.left_bottom()], st);
            p.line_segment([r.left_bottom(), r.right_bottom()], st);
            p.line_segment([r.right_bottom(), r.right_top()], st);
        }
        HydRole::Accumulator => {
            let r = Rect::from_center_size(c, Vec2::new(20.0, 22.0));
            p.rect(r, CornerRadius::same(8), fill.gamma_multiply(0.55), st, StrokeKind::Inside);
            p.line_segment([Pos2::new(r.left() + 2.0, c.y), Pos2::new(r.right() - 2.0, c.y)], Stroke::new(1.5, ink));
        }
        HydRole::Pipe => {
            let r = Rect::from_center_size(c, Vec2::new(32.0, 10.0));
            p.rect(r, CornerRadius::same(2), fill, st, StrokeKind::Inside);
        }
        HydRole::Junction => {
            p.circle(c, 7.0, fill, st);
        }
    }
}
