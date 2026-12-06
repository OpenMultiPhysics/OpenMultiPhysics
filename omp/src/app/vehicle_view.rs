//! Vehicle view: the vehicles of the results by subsystem. The plan view shows the vehicle at the shown
//! frame from above (front up): the chassis with its velocity vector (sideslip), the wheels turned by their
//! steer angle and filled by their vertical load, the horizontal tire forces as arrows, suspension travel
//! gauges and a brake / drive torque mark on every wheel (tracked vehicles: both tracks with their sprocket
//! torque). A dashboard lists speed, gear, engine speed, driver inputs and accelerations, an inset the path
//! driven so far. Hovering a wheel lists its values, clicking it selects it.
//!
//! The tree groups the quantities by subsystem (chassis, driver, engine, transmission, driveline, tracks,
//! steering, suspension, brakes) and by wheel (every quantity of one wheel: tire forces and moments, slip,
//! steer angle, travel, spring / shock force, brake and drive torque). Checked quantities are plotted below
//! (one plot per unit, the shown frame marked); static studies list them in a value table instead.

use super::viewkit::{self, arrow, fmt2, fmt_unit, mix, theme, tip, Cam, StatRow, Trace, UnitSel};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2};
use omp::model::StudyKind;
use omp::run::CaseResult;
use omp::vehicle::{VehicleViz, DERIVED_CHANNELS, SUBSYSTEMS, VEHICLE_CHANNELS, WHEEL_CHANNELS};
use std::collections::HashMap;

const DRIVE_COL: Color32 = Color32::from_rgb(90, 200, 120);
const BRAKE_COL: Color32 = Color32::from_rgb(235, 80, 70);
const FORCE_COL: Color32 = Color32::from_rgb(255, 150, 50);
const VEL_COL: Color32 = Color32::from_rgb(90, 160, 240);

/// Canvas units per meter for the vehicle plan-view [`Cam`] (fits `Cam::handle`'s zoom bounds).
const CAM_SCALE: f32 = 100.0;

/// Tree node of the vehicle: a subsystem (index into `SUBSYSTEMS`), a wheel, terrain, or performance metrics.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Node {
    Sub(usize),
    Wheel(usize),
    Terrain,
    Perf,
}

/// Per vehicle and case: channel lookup, KPI metrics, and scales of the plan view.
struct Cache {
    key: (usize, usize, usize, usize),
    /// channel name -> data index (vehicle, linked SCM terrain, and vehicle_metrics channels)
    idx: HashMap<String, usize>,
    /// KPIs from `vehicle_metrics` components: (metric name, value, unit)
    kpis: Vec<(String, f64, String)>,
    /// largest horizontal tire force [N], vertical load [N], |wheel travel| [m], |brake / drive torque| [N·m]
    f_max: f64,
    fz_max: f64,
    travel_max: f64,
    torque_max: f64,
    /// wheels with a steer angle / drive torque / SCM soil sinkage during the run
    steered: Vec<bool>,
    driven: Vec<bool>,
    has_sinkage: bool,
}

pub struct VehicleView {
    /// shown vehicle (index into `CaseResult::vehicles`)
    pub veh: usize,
    /// checked quantities: (vehicle, channel name) in the order of checking (stable trace colors)
    on: Vec<(usize, String)>,
    defaulted: Vec<usize>,
    sel: Option<Node>,
    /// the node seen as selected in the last tree; `refocus`: it changed, so the nodes open / close accordingly
    focus: Option<Node>,
    refocus: bool,
    pub forces: bool,
    pub loads: bool,
    pub gauges: bool,
    pub path: bool,
    pub panel: bool,
    cam: Cam,
    cache: Option<Cache>,
}

impl Default for VehicleView {
    fn default() -> Self {
        VehicleView { veh: 0, on: vec![], defaulted: vec![], sel: None, focus: None, refocus: false, forces: true, loads: true, gauges: true, path: true, panel: true, cam: Cam::default(), cache: None }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    !r.vehicles.is_empty() && !r.time.is_empty() && r.vehicles.iter().any(|v| r.channels.iter().any(|c| c.comp == v.name))
}

/// Frame times of the plan view.
pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time.clone()
}

fn max_abs(d: &[f64]) -> f64 {
    d.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()))
}

fn is_vehicle_metric_name(name: &str) -> bool {
    matches!(
        name,
        "max. speed"
            | "max. longitudinal acceleration"
            | "max. deceleration"
            | "max. lateral acceleration"
            | "max. yaw rate"
            | "max. roll angle"
            | "stopping distance"
            | "stopping time"
            | "ride: RMS vertical acceleration"
    ) || name.starts_with("time to ")
}

impl Cache {
    fn new(key: (usize, usize, usize, usize), r: &CaseResult, v: &VehicleViz, veh_idx: usize) -> Cache {
        let mut idx: HashMap<String, usize> = r.channels.iter().enumerate().filter(|(_, c)| c.comp == v.name).map(|(i, c)| (c.name.clone(), i)).collect();
        // attach SCM soil sinkage and terrain sum channels (stored under the terrain component)
        let mut terrain_comps: Vec<String> = vec![];
        for c in &r.channels {
            if c.comp != v.name && (c.name.ends_with(" soil sinkage") || c.name == "vertical load (sum of tire Fz)") && !terrain_comps.contains(&c.comp) {
                terrain_comps.push(c.comp.clone());
            }
        }
        let terrain_comp = terrain_comps.get(veh_idx).or_else(|| terrain_comps.first()).cloned();
        let mut has_sinkage = false;
        if let Some(tc) = &terrain_comp {
            for (i, c) in r.channels.iter().enumerate() {
                if &c.comp == tc {
                    if c.name.ends_with(" soil sinkage") {
                        has_sinkage = true;
                    }
                    idx.entry(c.name.clone()).or_insert(i);
                }
            }
        }
        // attach `vehicle_metrics` channels and KPIs
        let mut metrics_comps: Vec<String> = vec![];
        for (comp, name, _, _) in &r.metrics {
            if is_vehicle_metric_name(name) && !metrics_comps.contains(comp) {
                metrics_comps.push(comp.clone());
            }
        }
        for c in &r.channels {
            if c.comp != v.name && c.name == "vertical acceleration" && !metrics_comps.contains(&c.comp) {
                metrics_comps.push(c.comp.clone());
            }
        }
        let m_comp = metrics_comps.get(veh_idx).or_else(|| (metrics_comps.len() == 1).then(|| &metrics_comps[0])).cloned();
        let mut kpis = vec![];
        if let Some(mc) = &m_comp {
            for (i, c) in r.channels.iter().enumerate() {
                if &c.comp == mc {
                    idx.entry(c.name.clone()).or_insert(i);
                }
            }
            for (comp, name, val, unit) in &r.metrics {
                if comp == mc {
                    kpis.push((name.clone(), *val, unit.clone()));
                }
            }
        }
        let data = |n: &str| idx.get(n).and_then(|i| r.data.get(*i)).map(|d| d.as_slice()).unwrap_or(&[]);
        let (mut f_max, mut fz_max, mut travel_max, mut torque_max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut steered, mut driven) = (vec![], vec![]);
        for w in &v.wheels {
            let (fx, fy) = (data(&format!("{} tire force Fx", w.label)), data(&format!("{} tire force Fy", w.label)));
            f_max = f_max.max(fx.iter().zip(fy).map(|(a, b)| a.hypot(*b)).filter(|x| x.is_finite()).fold(0.0, f64::max));
            fz_max = fz_max.max(max_abs(data(&format!("{} tire force Fz", w.label))));
            travel_max = travel_max.max(max_abs(data(&format!("{} wheel travel", w.label))));
            let td = max_abs(data(&format!("{} drive torque", w.label)));
            torque_max = torque_max.max(td).max(max_abs(data(&format!("{} brake torque", w.label))));
            steered.push(max_abs(data(&format!("{} steer angle", w.label))) > 1e-3);
            driven.push(td > 1e-6);
        }
        for s in ["sprocket torque L", "sprocket torque R"] {
            torque_max = torque_max.max(max_abs(data(s)));
        }
        Cache { key, idx, kpis, f_max: f_max.max(1e-9), fz_max: fz_max.max(1e-9), travel_max: travel_max.max(1e-6), torque_max: torque_max.max(1e-9), steered, driven, has_sinkage }
    }

    fn val(&self, r: &CaseResult, name: &str, k: usize) -> Option<f64> {
        self.idx.get(name).and_then(|i| r.data.get(*i)).and_then(|d| d.get(k)).copied().filter(|v| v.is_finite())
    }

    fn unit<'a>(&self, r: &'a CaseResult, name: &str) -> &'a str {
        self.idx.get(name).and_then(|i| r.channels.get(*i)).map(|c| c.unit.as_str()).unwrap_or("")
    }
}

/// Quantities of a tree node: (label in the tree, channel name) of the channels the vehicle has.
fn node_qtys(v: &VehicleViz, c: &Cache, node: Node) -> Vec<(String, String)> {
    let mut out = vec![];
    match node {
        Node::Sub(s) => {
            let sub = SUBSYSTEMS[s];
            for (ss, n, _) in VEHICLE_CHANNELS.iter().chain(DERIVED_CHANNELS) {
                if *ss == sub && c.idx.contains_key(*n) {
                    out.push((n.to_string(), n.to_string()));
                }
            }
            // per-wheel channels of the subsystem: steered / driven wheels only for steering / driveline
            for (wi, w) in v.wheels.iter().enumerate() {
                for (ss, n, _) in WHEEL_CHANNELS {
                    let keep = match *n {
                        "steer angle" => c.steered.get(wi).copied().unwrap_or(true),
                        "drive torque" => c.driven.get(wi).copied().unwrap_or(true),
                        _ => true,
                    };
                    let name = format!("{} {n}", w.label);
                    if *ss == sub && keep && c.idx.contains_key(&name) {
                        out.push((name.clone(), name));
                    }
                }
            }
        }
        Node::Wheel(wi) => {
            if let Some(w) = v.wheels.get(wi) {
                for (_, n, _) in WHEEL_CHANNELS {
                    let name = format!("{} {n}", w.label);
                    if c.idx.contains_key(&name) {
                        out.push((n.to_string(), name));
                    }
                }
                let sink = format!("{} soil sinkage", w.label);
                if c.idx.contains_key(&sink) {
                    out.push(("soil sinkage".to_string(), sink));
                }
            }
        }
        Node::Terrain => {
            for w in &v.wheels {
                let sink = format!("{} soil sinkage", w.label);
                if c.idx.contains_key(&sink) {
                    out.push((sink.clone(), sink));
                }
            }
            for n in ["tire force Fx (sum)", "tire force Fy (sum)", "vertical load (sum of tire Fz)"] {
                if c.idx.contains_key(n) {
                    out.push((n.to_string(), n.to_string()));
                }
            }
        }
        Node::Perf => {
            for n in ["vertical acceleration", "longitudinal acceleration", "lateral acceleration", "yaw rate"] {
                if c.idx.contains_key(n) {
                    out.push((n.to_string(), n.to_string()));
                }
            }
        }
    }
    out
}

impl VehicleView {
    pub fn refit(&mut self) {
        self.cache = None;
        self.sel = None;
        self.focus = None;
        self.on.clear();
        self.defaulted.clear();
        self.cam.fitted = false;
    }

    #[allow(dead_code)]
    pub fn refit_view(&mut self) {
        self.cam.fitted = false;
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult) {
        self.veh = self.veh.min(r.vehicles.len().saturating_sub(1));
        let key = (case, self.veh, r.channels.len(), r.metrics.len());
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let v = &r.vehicles[self.veh];
        let c = Cache::new(key, r, v, self.veh);
        // first look at a vehicle: its speed and the vertical load of every wheel (load transfer)
        if !self.defaulted.contains(&self.veh) {
            self.defaulted.push(self.veh);
            if !self.on.iter().any(|(vi, _)| *vi == self.veh) {
                let mut pick = vec!["speed".to_string()];
                pick.extend(v.wheels.iter().map(|w| format!("{} tire force Fz", w.label)));
                if v.tracked {
                    pick.push("sprocket torque L".into());
                    pick.push("sprocket torque R".into());
                }
                for n in pick.into_iter().filter(|n| c.idx.contains_key(n)) {
                    self.on.push((self.veh, n));
                }
            }
        }
        self.cache = Some(c);
    }

    fn is_on(&self, name: &str) -> bool {
        self.on.iter().any(|(v, n)| *v == self.veh && n == name)
    }

    fn set_on(&mut self, name: &str, on: bool) {
        let at = self.on.iter().position(|(v, n)| *v == self.veh && n == name);
        match (on, at) {
            (true, None) => self.on.push((self.veh, name.to_string())),
            (false, Some(i)) => {
                self.on.remove(i);
            }
            _ => {}
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult) {
        if !has_data(r) {
            return;
        }
        self.ensure_cache(case, r);
        if r.vehicles.len() > 1 {
            ui.label(RichText::new("Vehicle").strong());
            let cur = r.vehicles[self.veh].name.clone();
            egui::ComboBox::from_id_salt("veh_pick").selected_text(cur).width(220.0).show_ui(ui, |ui| {
                for (i, v) in r.vehicles.iter().enumerate() {
                    if ui.selectable_label(self.veh == i, &v.name).clicked() {
                        self.veh = i;
                        self.sel = None;
                        self.cam.fitted = false;
                    }
                }
            });
            self.ensure_cache(case, r);
            ui.separator();
        }
        ui.label(RichText::new("Display").strong());
        ui.checkbox(&mut self.forces, "tire forces").on_hover_text("Horizontal tire force of every wheel (Fx, Fy in the tire frame) as an arrow");
        ui.checkbox(&mut self.loads, "vertical load").on_hover_text("Wheels filled by their vertical load Fz (one scale for the whole run)");
        ui.checkbox(&mut self.gauges, "travel and torque marks").on_hover_text("Suspension travel gauge next to every wheel (up: jounce) and a bar for the drive (green) or brake (red) torque");
        ui.checkbox(&mut self.path, "path inset").on_hover_text("The path driven so far, seen from above (x right, y up)");
        ui.checkbox(&mut self.panel, "plots of the checked quantities");
        ui.separator();
        let v = r.vehicles[self.veh].clone();
        let Some(c) = self.cache.take() else { return };
        // a changed selection opens its node and collapses all the others
        self.refocus = self.sel.is_some() && self.sel != self.focus;
        self.focus = self.sel;
        ui.label(RichText::new(format!("{} — {}", v.name, v.model)).strong());
        let is_zero = |ch: &str| c.idx.get(ch).and_then(|i| r.data.get(*i)).is_some_and(|d| viewkit::is_near_zero_slice(d));
        let mut zero_nodes: Vec<(Node, String, Vec<(String, String)>)> = vec![];
        ui.label(RichText::new("Subsystems").small().weak());
        for (s, sub) in SUBSYSTEMS.iter().enumerate() {
            // the wheel quantities are listed per wheel below
            if *sub == "Wheels & tires" {
                continue;
            }
            let qs = node_qtys(&v, &c, Node::Sub(s));
            if qs.is_empty() {
                continue;
            }
            let (zero_qs, nz_qs): (Vec<_>, Vec<_>) = qs.into_iter().partition(|(_, ch)| is_zero(ch));
            if !zero_qs.is_empty() {
                zero_nodes.push((Node::Sub(s), (*sub).to_string(), zero_qs));
            }
            if !nz_qs.is_empty() {
                self.node(ui, r, &c, Node::Sub(s), sub, &nz_qs);
            }
        }
        if !v.wheels.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new("Wheels").small().weak());
            for (wi, w) in v.wheels.iter().enumerate() {
                let qs = node_qtys(&v, &c, Node::Wheel(wi));
                let title = format!("{}{}", w.label, if c.steered.get(wi) == Some(&true) { " · steered" } else { "" });
                let title = if c.driven.get(wi) == Some(&true) { format!("{title} · driven") } else { title };
                let (zero_qs, nz_qs): (Vec<_>, Vec<_>) = qs.into_iter().partition(|(_, ch)| is_zero(ch));
                let has_zero = !zero_qs.is_empty();
                if has_zero {
                    zero_nodes.push((Node::Wheel(wi), title.clone(), zero_qs));
                }
                if !nz_qs.is_empty() || !has_zero {
                    self.node(ui, r, &c, Node::Wheel(wi), &title, &nz_qs);
                }
            }
        }
        let terr_qs = node_qtys(&v, &c, Node::Terrain);
        if !terr_qs.is_empty() {
            let title = if c.has_sinkage { "Soil & terrain (SCM)" } else { "Terrain" };
            let (zero_qs, nz_qs): (Vec<_>, Vec<_>) = terr_qs.into_iter().partition(|(_, ch)| is_zero(ch));
            if !zero_qs.is_empty() {
                zero_nodes.push((Node::Terrain, title.to_string(), zero_qs));
            }
            if !nz_qs.is_empty() {
                ui.add_space(4.0);
                self.node(ui, r, &c, Node::Terrain, title, &nz_qs);
            }
        }
        let perf_qs = node_qtys(&v, &c, Node::Perf);
        let (perf_zero, perf_nz): (Vec<_>, Vec<_>) = perf_qs.into_iter().partition(|(_, ch)| is_zero(ch));
        let perf_has_zero = !perf_zero.is_empty();
        if perf_has_zero {
            zero_nodes.push((Node::Perf, "Performance (metrics)".to_string(), perf_zero));
        }
        if !perf_nz.is_empty() || !c.kpis.is_empty() {
            ui.add_space(4.0);
            if !perf_nz.is_empty() || !perf_has_zero {
                self.node(ui, r, &c, Node::Perf, "Performance (metrics)", &perf_nz);
            }
            if !c.kpis.is_empty() {
                let ctx = ui.ctx().clone();
                egui::Grid::new(("veh_kpi_tree", self.veh)).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    for (name, val, unit) in &c.kpis {
                        let us = UnitSel::get(&ctx, unit);
                        ui.label(RichText::new(name).small());
                        ui.label(RichText::new(fmt_unit(us.v(*val), &us.shown)).small().strong());
                        ui.end_row();
                    }
                });
            }
        }
        if !zero_nodes.is_empty() {
            let total: usize = zero_nodes.iter().map(|(_, _, qs)| qs.len()).sum();
            let nsel: usize = zero_nodes.iter().map(|(_, _, qs)| qs.iter().filter(|(_, ch)| self.is_on(ch)).count()).sum();
            let hdr = if nsel > 0 { format!("Zero value  ({nsel}/{total})") } else { format!("Zero value  ({total})") };
            ui.add_space(4.0);
            let resp = egui::CollapsingHeader::new(RichText::new(hdr).strong().weak())
                .id_salt(("veh_zero_value", self.veh))
                .default_open(nsel > 0)
                .show(ui, |ui| {
                    let has_sub = zero_nodes.iter().any(|(n, _, _)| matches!(n, Node::Sub(_)));
                    let has_wheel = zero_nodes.iter().any(|(n, _, _)| matches!(n, Node::Wheel(_)));
                    if has_sub {
                        ui.label(RichText::new("Subsystems").small().weak());
                        for (node, title, qs) in zero_nodes.iter().filter(|(n, _, _)| matches!(n, Node::Sub(_))) {
                            self.node_with_salt(ui, r, &c, *node, title, qs, "veh_node_zero");
                        }
                    }
                    if has_wheel {
                        if has_sub {
                            ui.add_space(4.0);
                        }
                        ui.label(RichText::new("Wheels").small().weak());
                        for (node, title, qs) in zero_nodes.iter().filter(|(n, _, _)| matches!(n, Node::Wheel(_))) {
                            self.node_with_salt(ui, r, &c, *node, title, qs, "veh_node_zero");
                        }
                    }
                    let mut extra_spaced = false;
                    for (node, title, qs) in zero_nodes.iter().filter(|(n, _, _)| matches!(n, Node::Terrain | Node::Perf)) {
                        if (has_sub || has_wheel) && !extra_spaced {
                            ui.add_space(4.0);
                            extra_spaced = true;
                        }
                        self.node_with_salt(ui, r, &c, *node, title, qs, "veh_node_zero");
                    }
                });
            resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
        }
        self.cache = Some(c);
        ui.separator();
        ui.label(
            RichText::new("Click a wheel in the plan view (or open a node) and tick quantities to plot them; hover the plan view for values. Tire forces are in the tire frame at the contact patch; wheel travel is the spindle height in the chassis frame relative to the start of the run.")
                .small()
                .weak(),
        );
    }

    /// One node of the tree: a collapsible header (click selects it) with the check boxes of its quantities.
    fn node(&mut self, ui: &mut egui::Ui, r: &CaseResult, c: &Cache, node: Node, title: &str, qs: &[(String, String)]) {
        self.node_with_salt(ui, r, c, node, title, qs, "veh_node");
    }

    #[allow(clippy::too_many_arguments)]
    fn node_with_salt(&mut self, ui: &mut egui::Ui, r: &CaseResult, c: &Cache, node: Node, title: &str, qs: &[(String, String)], salt: &str) {
        let n = qs.iter().filter(|(_, ch)| self.is_on(ch)).count();
        let selected = self.sel == Some(node);
        let id = ui.make_persistent_id((salt, self.veh, format!("{node:?}")));
        let mut st = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, n > 0);
        if self.refocus {
            st.set_open(selected);
        }
        let text = if n > 0 { format!("{title}  ({n})") } else { title.to_string() };
        let mut clicked = false;
        st.show_header(ui, |ui| {
            clicked = ui.selectable_label(selected, text).on_hover_text("Click to select; the arrow lists the quantities").clicked();
        })
        .body(|ui| {
            for (label, ch) in qs {
                let unit = c.unit(r, ch);
                let mut on = self.is_on(ch);
                let l = if unit.is_empty() || unit == "-" { label.clone() } else { format!("{label} [{unit}]") };
                if ui.checkbox(&mut on, l).changed() {
                    self.set_on(ch, on);
                }
            }
        });
        if clicked {
            self.sel = if selected { None } else { Some(node) };
            ui.ctx().request_repaint();
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        if !has_data(r) {
            ui.label(RichText::new("This case has no vehicle with results to show.").weak());
            return;
        }
        self.ensure_cache(case, r);
        let k = k.min(r.time.len() - 1);
        let v = r.vehicles[self.veh].clone();
        let Some(c) = self.cache.take() else { return };
        let single = r.kind != StudyKind::Transient || r.time.len() <= 2;
        let panel_h = if self.panel { (ui.available_height() * 0.38).clamp(170.0, 420.0) } else { 0.0 };
        let avail = ui.available_size() - Vec2::new(0.0, panel_h + if panel_h > 0.0 { 6.0 } else { 0.0 });
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(260.0, 200.0)), Sense::click_and_drag());
        let rect = resp.rect;
        let painter = painter.with_clip_rect(rect);
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        let pointer = resp.hover_pos();
        let val = |n: &str| c.val(r, n, k);
        let ctx_ui = ui.ctx().clone();

        // ------------------------------------------------------------ plan view geometry (front up)
        let [hl, hw, xc] = v.chassis;
        let has_wheels = !v.wheels.is_empty();
        let show_forces = self.forces && has_wheels;
        let show_loads = self.loads && has_wheels;
        let show_gauges = self.gauges && has_wheels;
        let legend_h = legend_height(show_forces, show_gauges, show_loads, v.tracked);
        let dash_w = 190.0;
        let max_inset_h = (rect.height() - 42.0 - legend_h).max(0.0);
        let max_inset_w = (rect.width() - dash_w - 20.0).max(0.0);
        let max_inset = max_inset_h.min(max_inset_w);
        let inset = if self.path && max_inset >= 64.0 { (rect.width() * 0.24).clamp(96.0, 210.0).min(max_inset) } else { 0.0 };
        let mut bx0 = -(hw as f32) - 1.2;
        let mut bx1 = (hw as f32) + 1.2;
        let mut by0 = -(hl as f32) - 0.8;
        let mut by1 = (hl as f32) + 0.8;
        for w in &v.wheels {
            let (rw, ww) = (w.radius.max(0.3) as f32, w.width.max(0.2) as f32);
            let px = -(w.y as f32);
            let py = -((w.x - xc) as f32);
            bx0 = bx0.min(px - ww - 0.6);
            bx1 = bx1.max(px + ww + 0.6);
            by0 = by0.min(py - rw - 0.5);
            by1 = by1.max(py + rw + 0.5);
        }
        let was_fitted = self.cam.fitted;
        self.cam.handle(ui, &resp, [bx0 * CAM_SCALE, by0 * CAM_SCALE], [bx1 * CAM_SCALE, by1 * CAM_SCALE], inset + dash_w + 16.0);
        if !was_fitted {
            self.cam.pan.x += dash_w;
        }
        let s = self.cam.zoom * CAM_SCALE;
        let origin = rect.min;
        let pan = self.cam.pan;
        // chassis frame (x forward, y left) -> screen
        let to = move |x: f64, y: f64| -> Pos2 { origin + pan + Vec2::new(-(y as f32), -((x - xc) as f32)) * s };
        let font = FontId::proportional(11.0);
        let small = FontId::proportional(10.0);
        let mut tips: Vec<(f32, String)> = vec![];

        // chassis
        let body = Rect::from_two_pos(to(xc + hl, hw), to(xc - hl, -hw));
        painter.rect_filled(body, CornerRadius::same((0.25 * s).min(30.0) as u8), if dark { Color32::from_rgb(52, 56, 64) } else { Color32::from_rgb(222, 226, 232) });
        painter.rect_stroke(body, CornerRadius::same((0.25 * s).min(30.0) as u8), Stroke::new(1.5, wall), StrokeKind::Inside);
        // front mark
        let nose = to(xc + hl, 0.0);
        painter.add(Shape::convex_polygon(vec![nose + Vec2::new(0.0, 4.0), nose + Vec2::new(-9.0, 16.0), nose + Vec2::new(9.0, 16.0)], wall, Stroke::NONE));
        if body.contains(pointer.unwrap_or(Pos2::new(-1e5, -1e5))) {
            tips.push((50.0, chassis_text(&ctx_ui, r, &c, k)));
        }

        // velocity of the chassis in the chassis frame: direction shows the sideslip
        let v_sel = UnitSel::get(&ctx_ui, "m/s");
        if let (Some(vx), Some(vy), Some(yaw)) = (val("velocity x"), val("velocity y"), val("yaw")) {
            let (u, w) = (vx * yaw.cos() + vy * yaw.sin(), -vx * yaw.sin() + vy * yaw.cos());
            let sp = u.hypot(w);
            if sp > 0.05 {
                let len = (hl * 0.9).min(0.25 * hl * (1.0 + sp / 10.0));
                let a = to(xc, 0.0);
                let b = to(xc + len * u / sp, len * w / sp);
                arrow(&painter, a, b, VEL_COL, 2.2, 10.0);
                painter.text(b + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, fmt_unit(v_sel.v(sp), &v_sel.shown), small.clone(), VEL_COL);
            }
        }

        // tracks of a tracked vehicle
        let tracks_sub = SUBSYSTEMS.iter().position(|sub| *sub == "Tracks");
        let mut hit_tracks = false;
        if v.tracked {
            let w_sel = UnitSel::get(&ctx_ui, "rad/s");
            let tq_sel = UnitSel::get(&ctx_ui, "N·m");
            let n_sel = UnitSel::get(&ctx_ui, "N");
            let tracks_sel = tracks_sub.is_some_and(|si| self.sel == Some(Node::Sub(si)));
            for (side, label) in [(1.0, "L"), (-1.0, "R")] {
                let y = side * (hw + 0.25);
                let tr = Rect::from_two_pos(to(xc + hl * 0.95, y + 0.25), to(xc - hl * 0.95, y - 0.25));
                let tq = val(&format!("sprocket torque {label}")).unwrap_or(0.0);
                let a = (tq.abs() / c.torque_max).min(1.0) as f32;
                let col = mix(if dark { Color32::from_rgb(70, 72, 78) } else { Color32::from_rgb(120, 122, 128) }, if tq >= 0.0 { DRIVE_COL } else { BRAKE_COL }, 0.8 * a);
                let stroke = if tracks_sel { Stroke::new(2.5, Color32::from_rgb(255, 210, 60)) } else { Stroke::new(1.0, wall) };
                painter.rect_filled(tr, CornerRadius::same(6), col);
                painter.rect_stroke(tr, CornerRadius::same(6), stroke, StrokeKind::Inside);
                if tr.contains(pointer.unwrap_or(Pos2::new(-1e5, -1e5))) {
                    hit_tracks = true;
                    let w = val(&format!("sprocket speed {label}")).unwrap_or(f64::NAN);
                    let mut txt = format!(
                        "track {label}\nsprocket speed: {}\nsprocket torque: {}",
                        fmt_unit(w_sel.v(w), &w_sel.shown),
                        fmt_unit(tq_sel.v(tq), &tq_sel.shown)
                    );
                    if let Some(ten) = val(&format!("max. track shoe tension {label}")) {
                        txt += &format!("\nmax. shoe tension: {}", fmt_unit(n_sel.v(ten), &n_sel.shown));
                    }
                    txt += "\n(click to select Tracks)";
                    tips.push((10.0, txt));
                }
            }
        }

        // wheels
        let f_sel = UnitSel::get(&ctx_ui, "N");
        let mut hit: Option<(usize, f32)> = None;
        for (wi, w) in v.wheels.iter().enumerate() {
            let q = |n: &str| val(&format!("{} {n}", w.label));
            let steer = q("steer angle").unwrap_or(0.0);
            let (r_w, w_w) = (if w.radius > 0.0 { w.radius } else { 0.4 }, if w.width > 0.0 { w.width } else { 0.25 });
            let (cs, sn) = (steer.cos(), steer.sin());
            // corners of the tire footprint rotated by the steer angle
            let corner = |dx: f64, dy: f64| to(w.x + dx * cs - dy * sn, w.y + dx * sn + dy * cs);
            let pts = vec![corner(r_w, w_w / 2.0), corner(r_w, -w_w / 2.0), corner(-r_w, -w_w / 2.0), corner(-r_w, w_w / 2.0)];
            let fz = q("tire force Fz").unwrap_or(0.0);
            let load = (fz / c.fz_max).clamp(0.0, 1.0) as f32;
            let base = if dark { Color32::from_rgb(38, 40, 46) } else { Color32::from_rgb(70, 72, 78) };
            let fill = if show_loads { load_color(load, base) } else { base };
            let stroke = if self.sel == Some(Node::Wheel(wi)) { Stroke::new(2.5, Color32::from_rgb(255, 210, 60)) } else { Stroke::new(1.0, wall) };
            painter.add(Shape::convex_polygon(pts.clone(), fill, stroke));
            let wc = to(w.x, w.y);
            let outer = if w.y >= 0.0 { -1.0 } else { 1.0 };
            if show_gauges {
                // suspension travel gauge on the outer side (up: jounce)
                let gx = wc.x + outer * ((w_w / 2.0) as f32 * s + 9.0);
                let gh = (r_w as f32 * s).max(14.0);
                painter.line_segment([Pos2::new(gx, wc.y - gh), Pos2::new(gx, wc.y + gh)], Stroke::new(1.0, wall.gamma_multiply(0.6)));
                painter.line_segment([Pos2::new(gx - 4.0, wc.y), Pos2::new(gx + 4.0, wc.y)], Stroke::new(1.0, wall));
                if let Some(t) = q("wheel travel") {
                    let f = (t / c.travel_max).clamp(-1.0, 1.0) as f32;
                    painter.line_segment([Pos2::new(gx, wc.y), Pos2::new(gx, wc.y - f * gh)], Stroke::new(4.0, Color32::from_rgb(170, 120, 230)));
                }
                // drive (green) or brake (red) torque bar on the inner side
                let td = q("drive torque").unwrap_or(0.0);
                let tb = q("brake torque").unwrap_or(0.0).abs();
                let bx = wc.x - outer * ((w_w / 2.0) as f32 * s + 8.0);
                for (t, col, sign) in [(td, DRIVE_COL, -1.0f32), (tb, BRAKE_COL, 1.0)] {
                    let f = (t.abs() / c.torque_max).min(1.0) as f32;
                    if f > 0.01 {
                        painter.line_segment([Pos2::new(bx, wc.y), Pos2::new(bx, wc.y + sign * f * gh)], Stroke::new(4.0, col));
                    }
                }
            }
            // horizontal tire force (tire frame, turned with the wheel)
            if show_forces
                && let (Some(fx), Some(fy)) = (q("tire force Fx"), q("tire force Fy")) {
                    let f = fx.hypot(fy);
                    if f > 1e-3 * c.f_max {
                        let len = 1.4 * hl.max(1.0) * 0.45 * f / c.f_max;
                        let (gx, gy) = (fx * cs - fy * sn, fx * sn + fy * cs);
                        arrow(&painter, wc, to(w.x + len * gx / f, w.y + len * gy / f), FORCE_COL, 2.4, 9.0);
                    }
                }
            let fz_txt = fmt_unit(f_sel.v(fz), &f_sel.shown);
            painter.text(wc + Vec2::new(outer * ((w_w / 2.0) as f32 * s + 18.0), 0.0), if outer < 0.0 { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER }, format!("{}\n{fz_txt}", w.label.trim_start_matches("wheel ")), small.clone(), tc);
            if let Some(p) = pointer {
                let d = (p - wc).length();
                if d < (r_w as f32 * s).max(14.0) && hit.is_none_or(|h| d < h.1) {
                    hit = Some((wi, d));
                }
            }
        }
        if let Some((wi, _)) = hit {
            tips.push((0.0, wheel_text(&ctx_ui, r, &c, &v, wi, k)));
            if resp.clicked() {
                self.sel = Some(Node::Wheel(wi));
            }
        } else if hit_tracks && resp.clicked() {
            if let Some(si) = tracks_sub {
                self.sel = Some(Node::Sub(si));
            }
        } else if resp.clicked() && tips.is_empty() {
            self.sel = None;
        }

        // ------------------------------------------------------------ dashboard
        self.dashboard(&ctx_ui, &painter, rect, r, &c, k, tc, wall, dark);
        // ------------------------------------------------------------ path inset
        if self.path && inset > 0.0 {
            let ir = Rect::from_min_size(Pos2::new(rect.right() - inset - 8.0, rect.top() + 30.0), Vec2::splat(inset));
            path_inset(&ctx_ui, &painter, ir, r, &c, k, tc, wall, dark);
        }
        let title = match r.kind {
            StudyKind::Static => format!("{} · {} · {}", r.case_name, v.name, if k == 0 { "initial state" } else { "static equilibrium" }),
            _ => format!("{} · {} · t = {}", r.case_name, v.name, viewkit::fmt_time(r.time[k])),
        };
        let title_pos = rect.left_top() + Vec2::new(10.0, 8.0);
        let tg = painter.layout_no_wrap(title, FontId::proportional(13.0), tc);
        let fit_x = title_pos.x + tg.size().x + 10.0;
        painter.galley(title_pos, tg, tc);
        if fit_x + 36.0 < rect.right() - inset - 16.0 {
            let fr = Rect::from_min_size(Pos2::new(fit_x, rect.top() + 6.0), Vec2::new(32.0, 18.0));
            let f_resp = ui.interact(fr, ui.make_persistent_id(("veh_fit", self.veh)), Sense::click()).on_hover_text("Fit plan view (or double-click)");
            let f_bg = if f_resp.hovered() { wall.gamma_multiply(0.3) } else { wall.gamma_multiply(0.15) };
            painter.rect_filled(fr, CornerRadius::same(4), f_bg);
            painter.text(fr.center(), Align2::CENTER_CENTER, "Fit", FontId::proportional(10.5), tc);
            if f_resp.clicked() {
                self.cam.fitted = false;
            }
        }
        legend(&painter, rect, &font, tc, show_forces, show_gauges, show_loads, v.tracked);
        if let (Some(p), Some((_, t))) = (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))) {
            tip(&painter, rect, p, t, dark);
        }

        // ------------------------------------------------------------ checked quantities
        if panel_h > 0.0 {
            ui.add_space(6.0);
            let many = r.vehicles.len() > 1;
            let items: Vec<(usize, String)> = self.on.iter().filter(|(vi, _)| *vi < r.vehicles.len()).cloned().collect();
            let data = |vi: usize, n: &str| {
                if vi == self.veh {
                    c.idx.get(n).copied()
                } else {
                    r.channels.iter().position(|ch| ch.comp == r.vehicles[vi].name && ch.name == n)
                }
            };
            let label = |vi: usize, n: &str| if many { format!("{}: {n}", r.vehicles[vi].name) } else { n.to_string() };
            if single {
                let rows: Vec<StatRow> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(j, (vi, n))| data(*vi, n).map(|i| StatRow { label: label(*vi, n), unit: r.channels[i].unit.clone(), vals: r.data[i].clone(), color: viewkit::pal(j) }))
                    .collect();
                let cols: &[&str] = if r.kind == StudyKind::Static { &["initial", "equilibrium"] } else { &["value"] };
                viewkit::static_panel(ui, "veh_static", cols, &rows, panel_h);
            } else {
                let traces: Vec<Trace> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(j, (vi, n))| {
                        data(*vi, n).map(|i| Trace { label: label(*vi, n), unit: r.channels[i].unit.clone(), pts: r.time.iter().zip(&r.data[i]).map(|(t, y)| [*t, *y]).collect(), color: viewkit::pal(j) })
                    })
                    .collect();
                viewkit::trace_plots(ui, "veh_trace", &traces, ("time", "s"), r.time.get(k).copied(), panel_h);
            }
        }
        self.cache = Some(c);
    }

    #[allow(clippy::too_many_arguments)]
    fn dashboard(&self, ctx: &egui::Context, painter: &egui::Painter, rect: Rect, r: &CaseResult, c: &Cache, k: usize, tc: Color32, wall: Color32, dark: bool) {
        let val = |n: &str| c.val(r, n, k);
        let x0 = rect.left() + 12.0;
        let y0 = rect.top() + 34.0;
        let big = FontId::proportional(20.0);
        let font = FontId::proportional(11.0);
        let small = FontId::proportional(10.0);
        let weak = tc.gamma_multiply(0.65);

        let v_sel = UnitSel::get(ctx, "m/s");
        let w_sel = UnitSel::get(ctx, "rad/s");
        let tq_sel = UnitSel::get(ctx, "N·m");
        let p_sel = UnitSel::get(ctx, "W");
        let a_sel = UnitSel::get(ctx, "m/s²");
        let ang_sel = UnitSel::get(ctx, "rad");
        let d_sel = UnitSel::get(ctx, "m");

        let mut lines: Vec<String> = vec![];
        if let Some(g) = val("gear") {
            lines.push(format!("gear {}", g.round() as i64));
        }
        if let Some(w) = val("engine speed") {
            lines.push(format!("engine {}", fmt_unit(w_sel.v(w), &w_sel.shown)));
        }
        if let Some(tq) = val("engine torque") {
            lines.push(format!("engine torque {}", fmt_unit(tq_sel.v(tq), &tq_sel.shown)));
        }
        if let Some(p) = val("engine power") {
            lines.push(format!("engine power {}", fmt_unit(p_sel.v(p), &p_sel.shown)));
        }
        for (n, label) in [("longitudinal acceleration", "a long"), ("lateral acceleration", "a lat"), ("vertical acceleration", "a vert")] {
            if let Some(a) = val(n) {
                lines.push(format!("{label} {}", fmt_unit(a_sel.v(a), &a_sel.shown)));
            }
        }
        if let Some(b) = val("sideslip angle") {
            lines.push(format!("sideslip {}", fmt_unit(ang_sel.v(b), &ang_sel.shown)));
        }
        if let Some(d) = val("distance travelled") {
            lines.push(format!("distance {}", fmt_unit(d_sel.v(d), &d_sel.shown)));
        }

        let has_steer = val("steering input").is_some();
        let mut need_h = 26.0 + lines.len() as f32 * 15.0 + 6.0 + 30.0 + if has_steer { 52.0 } else { 4.0 } + 10.0;
        if !c.kpis.is_empty() {
            need_h += 18.0 + c.kpis.len() as f32 * 14.0;
        }
        let max_h = (rect.height() - 36.0).max(40.0);
        let panel = Rect::from_min_size(Pos2::new(rect.left() + 4.0, rect.top() + 28.0), Vec2::new(180.0, need_h.min(max_h)));
        painter.rect_filled(panel, CornerRadius::same(6), if dark { Color32::from_rgba_unmultiplied(30, 33, 38, 220) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 230) });
        let dp = painter.with_clip_rect(panel);

        let mut y = y0;
        let speed = val("speed").unwrap_or(0.0);
        dp.text(Pos2::new(x0, y), Align2::LEFT_TOP, fmt_unit(v_sel.v(speed), &v_sel.shown), big, tc);
        y += 26.0;
        for t in &lines {
            if y + 14.0 > panel.bottom() {
                return;
            }
            dp.text(Pos2::new(x0, y), Align2::LEFT_TOP, t, font.clone(), tc);
            y += 15.0;
        }
        // driver inputs: throttle and brake bars, steering dial
        y += 6.0;
        let bar_w = 154.0;
        for (n, label, col) in [("throttle input", "throttle", DRIVE_COL), ("braking input", "brake", BRAKE_COL)] {
            if y + 14.0 > panel.bottom() {
                return;
            }
            let f = val(n).unwrap_or(0.0).clamp(0.0, 1.0) as f32;
            dp.text(Pos2::new(x0, y), Align2::LEFT_TOP, label, small.clone(), weak);
            let b = Rect::from_min_size(Pos2::new(x0 + 50.0, y + 2.0), Vec2::new(bar_w - 50.0, 9.0));
            dp.rect_filled(b, CornerRadius::same(3), wall.gamma_multiply(0.25));
            dp.rect_filled(Rect::from_min_size(b.min, Vec2::new(b.width() * f, b.height())), CornerRadius::same(3), col);
            y += 15.0;
        }
        if let Some(st) = val("steering input")
            && y + 46.0 <= panel.bottom()
        {
            let cpos = Pos2::new(x0 + 75.0, y + 24.0);
            let rad = 18.0;
            dp.circle_stroke(cpos, rad, Stroke::new(3.0, wall));
            // full lock drawn as a half turn
            let a = -(st as f32) * std::f32::consts::FRAC_PI_2;
            let dir = Vec2::new(a.sin(), -a.cos());
            dp.line_segment([cpos, cpos + dir * rad], Stroke::new(3.0, wall));
            dp.line_segment([cpos - Vec2::new(dir.y, -dir.x) * rad, cpos + Vec2::new(dir.y, -dir.x) * rad], Stroke::new(3.0, wall));
            dp.text(Pos2::new(x0, y + 18.0), Align2::LEFT_TOP, "steering", small.clone(), weak);
            dp.text(Pos2::new(x0 + 100.0, y + 18.0), Align2::LEFT_TOP, fmt2(st), small.clone(), weak);
            y += 50.0;
        }
        if !c.kpis.is_empty() && y + 20.0 <= panel.bottom() {
            y += 4.0;
            dp.text(Pos2::new(x0, y), Align2::LEFT_TOP, "metrics", small.clone(), weak);
            y += 14.0;
            for (name, v, unit) in &c.kpis {
                if y + 13.0 > panel.bottom() {
                    break;
                }
                let us = UnitSel::get(ctx, unit);
                let short = name
                    .replace("longitudinal acceleration", "a_long")
                    .replace("lateral acceleration", "a_lat")
                    .replace("RMS vertical acceleration", "RMS a_z")
                    .replace("deceleration", "decel");
                dp.text(Pos2::new(x0, y), Align2::LEFT_TOP, format!("{short}: {}", fmt_unit(us.v(*v), &us.shown)), small.clone(), tc);
                y += 14.0;
            }
        }
    }
}

/// Fill color of a wheel by its vertical load (0: no load, 1: the largest load of the run).
fn load_color(f: f32, base: Color32) -> Color32 {
    let hot = if f < 0.5 { mix(Color32::from_rgb(70, 130, 240), Color32::from_rgb(240, 200, 70), f * 2.0) } else { mix(Color32::from_rgb(240, 200, 70), Color32::from_rgb(235, 80, 60), (f - 0.5) * 2.0) };
    mix(base, hot, 0.25 + 0.75 * f)
}

fn chassis_text(ctx: &egui::Context, r: &CaseResult, c: &Cache, k: usize) -> String {
    let mut s = String::from("chassis");
    for n in ["speed", "yaw", "roll", "pitch", "yaw rate", "longitudinal acceleration", "lateral acceleration", "vertical acceleration", "sideslip angle"] {
        if let Some(v) = c.val(r, n, k) {
            let u = c.unit(r, n);
            let us = UnitSel::get(ctx, u);
            s += &format!("\n{n}: {}", fmt_unit(us.v(v), &us.shown));
        }
    }
    s
}

fn wheel_text(ctx: &egui::Context, r: &CaseResult, c: &Cache, v: &VehicleViz, wi: usize, k: usize) -> String {
    let w = &v.wheels[wi];
    let mut s = w.label.clone();
    for (_, n, _) in WHEEL_CHANNELS {
        let name = format!("{} {n}", w.label);
        if let Some(x) = c.val(r, &name, k) {
            let u = c.unit(r, &name);
            let us = UnitSel::get(ctx, u);
            s += &format!("\n{n}: {}", fmt_unit(us.v(x), &us.shown));
        }
    }
    let sink = format!("{} soil sinkage", w.label);
    if let Some(x) = c.val(r, &sink, k) {
        let us = UnitSel::get(ctx, c.unit(r, &sink));
        s += &format!("\nsoil sinkage: {}", fmt_unit(us.v(x), &us.shown));
    }
    s + "\n(click to select)"
}

#[allow(clippy::too_many_arguments)]
fn path_inset(ctx: &egui::Context, painter: &egui::Painter, ir: Rect, r: &CaseResult, c: &Cache, k: usize, tc: Color32, wall: Color32, dark: bool) {
    let (Some(ix), Some(iy)) = (c.idx.get("position x"), c.idx.get("position y")) else { return };
    let (px, py) = (&r.data[*ix], &r.data[*iy]);
    painter.rect_filled(ir, CornerRadius::same(6), if dark { Color32::from_rgba_unmultiplied(30, 33, 38, 220) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 230) });
    painter.rect_stroke(ir, CornerRadius::same(6), Stroke::new(1.0, wall.gamma_multiply(0.5)), StrokeKind::Inside);
    let ip = painter.with_clip_rect(ir);
    ip.text(ir.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, "path", FontId::proportional(10.0), tc.gamma_multiply(0.7));
    let pts: Vec<(usize, [f64; 2])> = px.iter().zip(py).enumerate().filter(|(_, (x, y))| x.is_finite() && y.is_finite()).map(|(i, (x, y))| (i, [*x, *y])).collect();
    if pts.len() < 2 {
        return;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for (_, p) in &pts {
        for d in 0..2 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1.0);
    let inner = ir.shrink(14.0);
    let sc = inner.width() as f64 / span;
    let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
    let m = |p: [f64; 2]| inner.center() + Vec2::new(((p[0] - mid[0]) * sc) as f32, (-(p[1] - mid[1]) * sc) as f32);
    let all: Vec<Pos2> = pts.iter().map(|(_, p)| m(*p)).collect();
    ip.add(Shape::line(all, Stroke::new(1.0, wall.gamma_multiply(0.35))));
    let done: Vec<Pos2> = pts.iter().filter(|(i, _)| *i <= k).map(|(_, p)| m(*p)).collect();
    if done.len() > 1 {
        ip.add(Shape::line(done, Stroke::new(2.0, VEL_COL)));
    }
    if let Some((_, hp)) = pts.iter().rev().find(|(i, _)| *i <= k).or_else(|| pts.first()) {
        let here = m(*hp);
        ip.circle_filled(here, 4.0, Color32::from_rgb(255, 210, 60));
        if let Some(yaw) = c.val(r, "yaw", k) {
            let d = Vec2::new(yaw.cos() as f32, -(yaw.sin() as f32));
            ip.line_segment([here, here + d * 12.0], Stroke::new(2.0, Color32::from_rgb(255, 210, 60)));
        }
    }
    let d_sel = UnitSel::get(ctx, "m");
    ip.text(ir.right_bottom() - Vec2::new(6.0, 4.0), Align2::RIGHT_BOTTOM, fmt_unit(d_sel.v(span), &d_sel.shown), FontId::proportional(9.0), tc.gamma_multiply(0.6));
}

fn legend_height(forces: bool, gauges: bool, loads: bool, tracked: bool) -> f32 {
    let mut n = 1; // velocity
    if forces {
        n += 1;
    }
    if gauges {
        n += 3;
    } else if tracked {
        n += 2;
    }
    if loads {
        n += 1;
    }
    n as f32 * 16.0 + 16.0
}

#[allow(clippy::too_many_arguments)]
fn legend(painter: &egui::Painter, rect: Rect, font: &FontId, tc: Color32, forces: bool, gauges: bool, loads: bool, tracked: bool) {
    let mut y = rect.bottom() - 14.0;
    let x = rect.right() - 12.0;
    let mut item = |col: Color32, text: &str| {
        painter.text(Pos2::new(x, y), Align2::RIGHT_CENTER, text, font.clone(), tc);
        let w = painter.layout_no_wrap(text.to_string(), font.clone(), tc).size().x;
        painter.rect_filled(Rect::from_center_size(Pos2::new(x - w - 12.0, y), Vec2::new(12.0, 4.0)), CornerRadius::same(1), col);
        y -= 16.0;
    };
    item(VEL_COL, "chassis velocity (sideslip)");
    if forces {
        item(FORCE_COL, "horizontal tire force");
    }
    if gauges {
        item(Color32::from_rgb(170, 120, 230), "wheel travel (up: jounce)");
        item(DRIVE_COL, "drive torque");
        item(BRAKE_COL, "brake torque");
    } else if tracked {
        item(DRIVE_COL, "sprocket drive torque");
        item(BRAKE_COL, "sprocket brake torque");
    }
    if loads {
        item(Color32::from_rgb(235, 80, 60), "wheel fill: vertical load");
    }
}
