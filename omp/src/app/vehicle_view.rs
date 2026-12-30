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

use super::icons;
use super::viewer_layout;
use super::theme;
use super::viewkit::{self, Cam, Hover, QSel, Qty, StatRow, Trace, UnitSel, arrow, fmt_unit, fmt2, mix, tip};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Line, LineStyle, PlotPoints, Points};
use omp::model::StudyKind;
use omp::run::CaseResult;
use omp::vehicle::{DERIVED_CHANNELS, SUBSYSTEMS, VEHICLE_CHANNELS, VehicleViz, WHEEL_CHANNELS};
use std::collections::HashMap;

fn drive_col(dark: bool) -> Color32 {
    theme::success(dark)
}
fn brake_col(dark: bool) -> Color32 {
    theme::error(dark)
}
fn force_col(dark: bool) -> Color32 {
    theme::warn(dark)
}
fn vel_col(dark: bool) -> Color32 {
    theme::accent(dark)
}
fn travel_col(dark: bool) -> Color32 {
    theme::series_line(3, dark)
}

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

fn node_ci(veh: usize, node: Node) -> usize {
    let base = veh * 1000;
    match node {
        Node::Sub(s) => base + s,
        Node::Wheel(w) => base + 100 + w,
        Node::Terrain => base + 500,
        Node::Perf => base + 501,
    }
}

fn ci_to_node(veh: usize, ci: usize) -> Option<Node> {
    let base = veh * 1000;
    if ci < base || ci >= base + 1000 {
        return None;
    }
    let off = ci - base;
    if off < SUBSYSTEMS.len() {
        Some(Node::Sub(off))
    } else if (100..500).contains(&off) {
        Some(Node::Wheel(off - 100))
    } else if off == 500 {
        Some(Node::Terrain)
    } else if off == 501 {
        Some(Node::Perf)
    } else {
        None
    }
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
    has_friction_circle: bool,
}

pub struct VehicleView {
    /// shown vehicle (index into `CaseResult::vehicles`)
    pub veh: usize,
    qs: QSel,
    defaulted_veh: Vec<usize>,
    sel: Option<Node>,
    pub forces: bool,
    pub loads: bool,
    pub gauges: bool,
    pub path: bool,
    pub panel: bool,
    pub friction_circle: bool,
    cam: Cam,
    cache: Option<Cache>,
}

impl Default for VehicleView {
    fn default() -> Self {
        VehicleView {
            veh: 0,
            qs: QSel::default(),
            defaulted_veh: vec![],
            sel: None,
            forces: true,
            loads: true,
            gauges: true,
            path: true,
            panel: true,
            friction_circle: false,
            cam: Cam::default(),
            cache: None,
        }
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    !r.vehicles.is_empty()
        && r.sample_count() > 0
        && r.vehicles.iter().any(|v| r.channels.iter().any(|c| c.comp == v.name))
}

/// Frame times of the plan view.
pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time_cow().into_owned()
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
        let mut idx: HashMap<String, usize> =
            r.channels.iter().enumerate().filter(|(_, c)| c.comp == v.name).map(|(i, c)| (c.name.clone(), i)).collect();
        // attach SCM soil sinkage and terrain sum channels (stored under the terrain component)
        let mut terrain_comps: Vec<String> = vec![];
        for c in &r.channels {
            if c.comp != v.name
                && (c.name.ends_with(" soil sinkage") || c.name == "vertical load (sum of tire Fz)")
                && !terrain_comps.contains(&c.comp)
            {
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
        let m_comp =
            metrics_comps.get(veh_idx).or_else(|| (metrics_comps.len() == 1).then(|| &metrics_comps[0])).cloned();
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
        let data = |n: &str| -> std::borrow::Cow<'_, [f64]> {
            idx.get(n).map(|i| r.channel_cow(*i)).unwrap_or(std::borrow::Cow::Borrowed(&[]))
        };
        let (mut f_max, mut fz_max, mut travel_max, mut torque_max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut steered, mut driven) = (vec![], vec![]);
        let mut has_friction_circle = false;
        for w in &v.wheels {
            let (fx, fy) = (data(&format!("{} tire force Fx", w.label)), data(&format!("{} tire force Fy", w.label)));
            if !fx.is_empty() && !fy.is_empty() {
                has_friction_circle = true;
            }
            f_max = f_max.max(
                fx.iter().zip(fy.iter()).map(|(a, b)| a.hypot(*b)).filter(|x| x.is_finite()).fold(0.0, f64::max),
            );
            fz_max = fz_max.max(max_abs(&data(&format!("{} tire force Fz", w.label))));
            travel_max = travel_max.max(max_abs(&data(&format!("{} wheel travel", w.label))));
            let td = max_abs(&data(&format!("{} drive torque", w.label)));
            torque_max = torque_max.max(td).max(max_abs(&data(&format!("{} brake torque", w.label))));
            steered.push(max_abs(&data(&format!("{} steer angle", w.label))) > 1e-3);
            driven.push(td > 1e-6);
        }
        for s in ["sprocket torque L", "sprocket torque R"] {
            torque_max = torque_max.max(max_abs(&data(s)));
        }
        Cache {
            key,
            idx,
            kpis,
            f_max: f_max.max(1e-9),
            fz_max: fz_max.max(1e-9),
            travel_max: travel_max.max(1e-6),
            torque_max: torque_max.max(1e-9),
            steered,
            driven,
            has_sinkage,
            has_friction_circle,
        }
    }

    fn val(&self, r: &CaseResult, name: &str, k: usize) -> Option<f64> {
        self.idx.get(name).and_then(|i| r.channel_at(*i, k)).filter(|v| v.is_finite())
    }

    fn unit<'a>(&self, r: &'a CaseResult, name: &str) -> &'a str {
        self.idx.get(name).and_then(|i| r.channels.get(*i)).map(|c| c.unit.as_str()).unwrap_or("")
    }
}

/// Quantities of a tree node as `viewkit::Qty` entries with `near_zero` classification.
fn node_qsel_qtys(r: &CaseResult, v: &VehicleViz, c: &Cache, node: Node) -> Vec<Qty> {
    let raw = node_qtys(v, c, node);
    raw.into_iter()
        .map(|(label, ch)| {
            let unit = c.unit(r, &ch);
            let nz = c.idx.get(&ch).is_some_and(|i| viewkit::is_near_zero_slice(&r.channel_cow(*i)));
            let is_primary = ch == "speed"
                || ch.ends_with(" tire force Fz")
                || ch.ends_with(" tire force Fx")
                || ch.ends_with(" tire force Fy");
            let mut q = Qty::new(ch.clone(), label, unit).near_zero(nz);
            q.channel = c.idx.get(&ch).and_then(|i| r.channels.get(*i)).map(|m| (m.comp.clone(), m.name.clone()));
            if is_primary {
                q = q.primary();
            }
            q
        })
        .collect()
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
    /// Refits the plan-view camera; the selection and the checked quantities stay.
    pub fn reset_views(&mut self) {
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
        // First look at a vehicle: check its speed and the vertical load of every wheel (load transfer)
        if !self.defaulted_veh.contains(&self.veh) {
            self.defaulted_veh.push(self.veh);
            let veh_base = self.veh * 1000;
            let has_any = self.qs.items().iter().any(|(ci, _)| *ci >= veh_base && *ci < veh_base + 1000);
            if !has_any {
                if let Some(ch_sub) = SUBSYSTEMS.iter().position(|s| *s == "Chassis")
                    && c.idx.contains_key("speed")
                {
                    self.qs.set_default(node_ci(self.veh, Node::Sub(ch_sub)), "speed");
                }
                for (wi, w) in v.wheels.iter().enumerate() {
                    let fz_ch = format!("{} tire force Fz", w.label);
                    if c.idx.contains_key(&fz_ch) {
                        self.qs.set_default(node_ci(self.veh, Node::Wheel(wi)), &fz_ch);
                    }
                }
                if v.tracked
                    && let Some(tr_sub) = SUBSYSTEMS.iter().position(|s| *s == "Tracks")
                {
                    for n in ["sprocket torque L", "sprocket torque R"] {
                        if c.idx.contains_key(n) {
                            self.qs.set_default(node_ci(self.veh, Node::Sub(tr_sub)), n);
                        }
                    }
                }
            }
        }
        self.cache = Some(c);
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult) {
        if !has_data(r) {
            return;
        }
        self.ensure_cache(case, r);
        if r.vehicles.len() > 1 {
            viewkit::section_header(ui, "Vehicle", None);
            let cur = r.vehicles[self.veh].name.clone();
            let cb_w = ui.available_width().clamp(120.0, 220.0);
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("veh_pick").selected_text(cur).width(cb_w).show_ui(ui, |ui| {
                    for (i, v) in r.vehicles.iter().enumerate() {
                        if ui.selectable_label(self.veh == i, &v.name).clicked() {
                            self.veh = i;
                            self.sel = None;
                            self.cam.fitted = false;
                        }
                    }
                });
            });
            self.ensure_cache(case, r);
            ui.add_space(4.0);
        }
        let v = r.vehicles[self.veh].clone();
        let Some(c) = self.cache.take() else { return };
        let sel_ci = self.sel.map(|n| node_ci(self.veh, n));
        self.qs.track(sel_ci);
        self.qs.begin_tree(r.sample_count());

        let n_comps = SUBSYSTEMS
            .iter()
            .enumerate()
            .filter(|(s, sub)| **sub != "Wheels & tires" && !node_qtys(&v, &c, Node::Sub(*s)).is_empty())
            .count()
            + v.wheels.len()
            + usize::from(!node_qtys(&v, &c, Node::Terrain).is_empty())
            + usize::from(!node_qtys(&v, &c, Node::Perf).is_empty());
        ui.scope(|ui| self.qs.header(ui, "Components", n_comps)).response.on_hover_text(
            "Click a wheel in the plan view (or open a node) and tick quantities to plot them; hover the plan view for values. Tire forces are in the tire frame at the contact patch; wheel travel is the spindle height in the chassis frame relative to the start of the run.",
        );
        ui.label(RichText::new(format!("{} — {}", v.name, v.model)).small().weak());

        ui.label(RichText::new("Subsystems").small().weak());
        for (s, sub) in SUBSYSTEMS.iter().enumerate() {
            if *sub == "Wheels & tires" {
                continue;
            }
            let node = Node::Sub(s);
            let raw = node_qtys(&v, &c, node);
            if raw.is_empty() {
                continue;
            }
            let ci = node_ci(self.veh, node);
            let selected = self.sel == Some(node);
            if self.qs.node(ui, ci, sub, selected, &|| node_qsel_qtys(r, &v, &c, node)) {
                self.sel = if selected { None } else { Some(node) };
            }
        }
        if !v.wheels.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new("Wheels").small().weak());
            for (wi, w) in v.wheels.iter().enumerate() {
                let node = Node::Wheel(wi);
                let title = format!("{}{}", w.label, if c.steered.get(wi) == Some(&true) { " · steered" } else { "" });
                let title = if c.driven.get(wi) == Some(&true) { format!("{title} · driven") } else { title };
                let ci = node_ci(self.veh, node);
                let selected = self.sel == Some(node);
                if self.qs.node(ui, ci, &title, selected, &|| node_qsel_qtys(r, &v, &c, node)) {
                    self.sel = if selected { None } else { Some(node) };
                }
            }
        }
        let terr_raw = node_qtys(&v, &c, Node::Terrain);
        if !terr_raw.is_empty() {
            ui.add_space(4.0);
            let title = if c.has_sinkage { "Soil & terrain (SCM)" } else { "Terrain" };
            let ci = node_ci(self.veh, Node::Terrain);
            let selected = self.sel == Some(Node::Terrain);
            if self.qs.node(ui, ci, title, selected, &|| node_qsel_qtys(r, &v, &c, Node::Terrain)) {
                self.sel = if selected { None } else { Some(Node::Terrain) };
            }
        }
        let perf_raw = node_qtys(&v, &c, Node::Perf);
        if !perf_raw.is_empty() || !c.kpis.is_empty() {
            ui.add_space(4.0);
            if !perf_raw.is_empty() {
                let ci = node_ci(self.veh, Node::Perf);
                let selected = self.sel == Some(Node::Perf);
                if self.qs.node(ui, ci, "Performance (metrics)", selected, &|| node_qsel_qtys(r, &v, &c, Node::Perf)) {
                    self.sel = if selected { None } else { Some(Node::Perf) };
                }
            }
            if !c.kpis.is_empty() {
                let ctx = ui.ctx().clone();
                viewkit::card(ui, "", None, |ui| {
                    egui::Grid::new(("veh_kpi_tree", self.veh)).spacing([10.0, 3.0]).show(ui, |ui| {
                        for (name, val, unit) in &c.kpis {
                            let us = UnitSel::get(&ctx, unit);
                            ui.label(RichText::new(name).small());
                            ui.label(RichText::new(fmt_unit(us.v(*val), &us.shown)).small().strong());
                            ui.end_row();
                        }
                    });
                });
            }
        }
        if let Some(ci) = self.qs.zero_section(ui)
            && let Some(node) = ci_to_node(self.veh, ci)
        {
            self.sel = if self.sel == Some(node) { None } else { Some(node) };
        }
        self.cache = Some(c);
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        if !has_data(r) {
            super::mech_view::not_recorded_state(
                ui,
                icons::ui::VEHICLE,
                "No vehicle results",
                "Run a vehicle simulation to inspect the top-down chassis plan view, tire loads, suspension gauges, and subsystem traces.",
            );
            return;
        }
        self.ensure_cache(case, r);
        let n_samples = r.sample_count();
        let k = k.min(n_samples.saturating_sub(1));
        let v = r.vehicles[self.veh].clone();
        let Some(c) = self.cache.take() else { return };
        let single = r.kind != StudyKind::Transient || n_samples <= 2;
        let dark = ui.visuals().dark_mode;
        let ctx_ui = ui.ctx().clone();
        let st_veh = viewer_layout::load(&ctx_ui, "vehicle");
        let vis_plan = st_veh.is_panel_visible("plan", true);
        let vis_tel = st_veh.is_panel_visible("telemetry", true);
        let vis_fc = if st_veh.solo.is_some() || st_veh.visibility.contains_key("friction") {
            st_veh.is_panel_visible("friction", true)
        } else {
            self.friction_circle
        };
        self.panel = vis_tel;
        self.friction_circle = vis_fc;
        let show_fc = vis_fc && c.has_friction_circle;
        let show_bottom = vis_tel || show_fc;
        let val = |n: &str| c.val(r, n, k);

        // Precompute KPI tile strings and units so borrows outlive kpi_strip
        let u_spd = UnitSel::get(&ctx_ui, c.unit(r, "speed"));
        let u_alat = UnitSel::get(&ctx_ui, c.unit(r, "lateral acceleration"));
        let u_along = UnitSel::get(&ctx_ui, c.unit(r, "longitudinal acceleration"));
        let u_yawr = UnitSel::get(&ctx_ui, c.unit(r, "yaw rate"));
        let u_roll = UnitSel::get(&ctx_ui, c.unit(r, "roll"));
        let u_slip = UnitSel::get(&ctx_ui, c.unit(r, "sideslip angle"));
        let u_dist = UnitSel::get(&ctx_ui, c.unit(r, "distance travelled"));
        let u_f_fc = UnitSel::get(&ctx_ui, "N");

        let gear_note = val("gear").map(|g| format!("gear {}", g.round() as i64)).unwrap_or_default();
        let along_note = val("longitudinal acceleration")
            .map(|a| format!("a_long {}", fmt_unit(u_along.v(a), &u_along.shown)))
            .unwrap_or_default();
        let extra_kpi_disp: Vec<(String, String, String)> = c
            .kpis
            .iter()
            .take(2)
            .map(|(name, val_k, unit)| {
                let us = UnitSel::get(&ctx_ui, unit);
                let short = name
                    .replace("longitudinal acceleration", "a_long")
                    .replace("lateral acceleration", "a_lat")
                    .replace("RMS vertical acceleration", "RMS a_z");
                (short, fmt2(us.v(*val_k)), us.shown)
            })
            .collect();

        let timed = r.kind != StudyKind::Static;
        let now = |a: &'static str, b: &'static str| if timed { a } else { b };
        let mut kpis: Vec<viewkit::KpiItem<'_>> = vec![{
            let spd_s = val("speed").map(|s| viewkit::fmt_live(u_spd.v(s), 0.0)).unwrap_or_else(|| "–".into());
            let item = viewkit::KpiItem::new(now("Speed now", "Speed"), spd_s, &u_spd.shown);
            if !gear_note.is_empty() { item.with_note(&gear_note, None) } else { item }
        }];
        if let Some(a_lat) = val("lateral acceleration") {
            let item = viewkit::KpiItem::new(now("Lateral acceleration now", "Lateral acceleration"), viewkit::fmt_live(u_alat.v(a_lat), 10.0), &u_alat.shown);
            kpis.push(if !along_note.is_empty() { item.with_note(&along_note, None) } else { item });
        }
        if let Some(yr) = val("yaw rate") {
            kpis.push(viewkit::KpiItem::new(now("Yaw rate now", "Yaw rate"), viewkit::fmt_live(u_yawr.v(yr), 1.0), &u_yawr.shown));
        }
        if let Some(rl) = val("roll") {
            kpis.push(viewkit::KpiItem::new(now("Roll now", "Roll"), viewkit::fmt_live(u_roll.v(rl), 1.0), &u_roll.shown));
        }
        if let Some(sl) = val("sideslip angle") {
            kpis.push(viewkit::KpiItem::new(now("Sideslip now", "Sideslip"), viewkit::fmt_live(u_slip.v(sl), 1.0), &u_slip.shown));
        } else if let Some(d) = val("distance travelled") {
            kpis.push(viewkit::KpiItem::new(now("Distance now", "Distance"), viewkit::fmt_live(u_dist.v(d), 0.0), &u_dist.shown));
        }
        if kpis.len() < 5 {
            for (lbl, val_s, unit_s) in &extra_kpi_disp {
                if kpis.len() >= 6 {
                    break;
                }
                kpis.push(viewkit::KpiItem::new(lbl.as_str(), val_s.clone(), unit_s.as_str()));
            }
        }

        let sub_title = match r.kind {
            StudyKind::Static => format!("{} · {}", v.name, super::results::static_caption(r, k)),
            _ => {
                let n = r.sample_count();
                let t0 = r.time_at(0).unwrap_or(0.0);
                let t1 = r.time_at(n.saturating_sub(1)).unwrap_or(0.0);
                let tf = viewkit::TimeFormat::for_span(t0, t1, n);
                format!("{} · t = {}", v.name, tf.fmt_with_unit(r.time_at(k).unwrap_or(0.0)))
            }
        };
        let well_r = CornerRadius::same(theme::r_sm());
        let well_border = theme::border_subtle(dark);
        let has_wheels = !v.wheels.is_empty();

        let draw_plan_card = |this: &mut Self, ui: &mut egui::Ui, card_w: f32, canvas_h: f32| {
            ui.vertical(|ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                viewkit::viz_card_with(
                    ui,
                    "Vehicle plan and tire forces",
                    Some(&sub_title),
                    this,
                    |ui, this| {
                        if viewkit::fit_button(ui).on_hover_text("Fit the plan view (or double-click)").clicked() {
                            this.cam.fitted = false;
                        }
                        viewkit::toggle_chip(ui, &mut this.path, "Path", "Driven path inset");
                        if has_wheels {
                            viewkit::toggle_chip(ui, &mut this.gauges, "Gauges", "Suspension travel gauges at the wheels");
                            viewkit::toggle_chip(ui, &mut this.loads, "Loads", "Vertical tire loads");
                            viewkit::toggle_chip(ui, &mut this.forces, "Forces", "Tire forces at the contact patches");
                        }
                        let prev_panel = this.panel;
                        viewkit::toggle_chip(ui, &mut this.panel, "Plots", "Plots of the checked quantities next to the plan view");
                        if this.panel != prev_panel {
                            viewer_layout::set_visible(&ctx_ui, "vehicle", "telemetry", this.panel);
                        }
                        if c.has_friction_circle {
                            let prev_fc = this.friction_circle;
                            viewkit::toggle_chip(ui, &mut this.friction_circle, "Friction circle", "Lateral vs longitudinal tire force envelope (Fx vs Fy) next to the plan view");
                            if this.friction_circle != prev_fc {
                                viewer_layout::set_visible(&ctx_ui, "vehicle", "friction", this.friction_circle);
                            }
                        }
                        if r.vehicles.len() > 1 {
                            egui::ComboBox::from_id_salt("veh_hdr_sel")
                                .selected_text(&v.name)
                                .width(108.0)
                                .show_ui(ui, |ui| {
                                    for (vi, vh) in r.vehicles.iter().enumerate() {
                                        if ui.selectable_value(&mut this.veh, vi, &vh.name).clicked() {
                                            this.cam.fitted = false;
                                        }
                                    }
                                });
                        }
                    },
                    |ui, this| {
                        let inner_w = ui.available_width().max(240.0);
                        let (resp, painter) =
                            ui.allocate_painter(Vec2::new(inner_w, canvas_h.max(260.0)), Sense::click_and_drag());
                        let rect = resp.rect;
                        let painter = painter.with_clip_rect(rect);
                        let (bg, tc, wall) = viewkit::theme(dark);
                        painter.rect_filled(rect, well_r, bg);
                        painter.rect_stroke(rect, well_r, Stroke::new(1.0, well_border), StrokeKind::Inside);
                        let pointer = resp.hover_pos();

                        let sel_col = theme::iface_active(dark);
                        let v_col = vel_col(dark);
                        let d_col = drive_col(dark);
                        let b_col = brake_col(dark);
                        let f_col = force_col(dark);
                        let tr_col = travel_col(dark);

                        // Plan view geometry (front up)
                        let [hl, hw, xc] = v.chassis;
                        let show_forces = this.forces && has_wheels;
                        let show_loads = this.loads && has_wheels;
                        let show_gauges = this.gauges && has_wheels;
                        let legend_h = legend_height(show_forces, show_gauges, show_loads, v.tracked);
                        let dash_w = 186.0_f32.min((rect.width() * 0.36).max(136.0));
                        let max_inset_h = (rect.height() - 24.0 - legend_h).max(0.0);
                        let max_inset_w = (rect.width() - dash_w - 20.0).max(0.0);
                        let max_inset = max_inset_h.min(max_inset_w);
                        let inset = if this.path && max_inset >= 64.0 {
                            (rect.width() * 0.24).clamp(96.0, 200.0).min(max_inset)
                        } else {
                            0.0
                        };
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
                        let was_fitted = this.cam.fitted;
                        this.cam.handle(
                            ui,
                            &resp,
                            [bx0 * CAM_SCALE, by0 * CAM_SCALE],
                            [bx1 * CAM_SCALE, by1 * CAM_SCALE],
                            inset + dash_w + 16.0,
                        );
                        if !was_fitted {
                            this.cam.pan.x += dash_w;
                        }
                        let s = this.cam.zoom * CAM_SCALE;
                        let origin = rect.min;
                        let pan = this.cam.pan;
                        let to =
                            move |x: f64, y: f64| -> Pos2 { origin + pan + Vec2::new(-(y as f32), -((x - xc) as f32)) * s };
                        let font = FontId::proportional(theme::FONT_MIN);
                        let mut tips: Vec<(f32, String)> = vec![];

                        // Chassis
                        let body = Rect::from_two_pos(to(xc + hl, hw), to(xc - hl, -hw));
                        painter.rect_filled(
                            body,
                            CornerRadius::same((0.25 * s).min(30.0) as u8),
                            theme::panel_alt_fill(dark),
                        );
                        painter.rect_stroke(
                            body,
                            CornerRadius::same((0.25 * s).min(30.0) as u8),
                            Stroke::new(1.5, wall),
                            StrokeKind::Inside,
                        );
                        let nose = to(xc + hl, 0.0);
                        painter.add(Shape::convex_polygon(
                            vec![nose + Vec2::new(0.0, 4.0), nose + Vec2::new(-9.0, 16.0), nose + Vec2::new(9.0, 16.0)],
                            wall,
                            Stroke::NONE,
                        ));
                        if body.contains(pointer.unwrap_or(Pos2::new(-1e5, -1e5))) {
                            tips.push((50.0, chassis_text(&ctx_ui, r, &c, k)));
                        }

                        // Velocity vector (sideslip)
                        let v_sel = UnitSel::get(&ctx_ui, "m/s");
                        if let (Some(vx), Some(vy), Some(yaw)) = (val("velocity x"), val("velocity y"), val("yaw")) {
                            let (u, w) = (vx * yaw.cos() + vy * yaw.sin(), -vx * yaw.sin() + vy * yaw.cos());
                            let sp = u.hypot(w);
                            if sp > 0.05 {
                                let len = (hl * 0.9).min(0.25 * hl * (1.0 + sp / 10.0));
                                let a = to(xc, 0.0);
                                let b = to(xc + len * u / sp, len * w / sp);
                                arrow(&painter, a, b, v_col, 2.2, 10.0);
                                let v_txt = fmt_unit(v_sel.v(sp), &v_sel.shown);
                                let g = painter.layout_no_wrap(v_txt, font.clone(), v_col);
                                let pr = Rect::from_min_size(
                                    Pos2::new(b.x + 4.0, b.y - 0.5 * g.size().y - 2.0),
                                    g.size() + Vec2::new(8.0, 4.0),
                                );
                                painter.rect_filled(pr, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
                                painter.galley(pr.min + Vec2::new(4.0, 2.0), g, v_col);
                            }
                        }

                        // Tracks
                        let tracks_sub = SUBSYSTEMS.iter().position(|sub| *sub == "Tracks");
                        let mut hit_tracks = false;
                        if v.tracked {
                            let w_sel = UnitSel::get(&ctx_ui, "rad/s");
                            let tq_sel = UnitSel::get(&ctx_ui, "N·m");
                            let n_sel = UnitSel::get(&ctx_ui, "N");
                            let tracks_sel = tracks_sub.is_some_and(|si| this.sel == Some(Node::Sub(si)));
                            for (side, label) in [(1.0, "L"), (-1.0, "R")] {
                                let y = side * (hw + 0.25);
                                let tr = Rect::from_two_pos(to(xc + hl * 0.95, y + 0.25), to(xc - hl * 0.95, y - 0.25));
                                let tq = val(&format!("sprocket torque {label}")).unwrap_or(0.0);
                                let a = (tq.abs() / c.torque_max).min(1.0) as f32;
                                let col = mix(
                                    theme::geom_solid_preview(dark),
                                    if tq >= 0.0 { d_col } else { b_col },
                                    0.8 * a,
                                );
                                let stroke = if tracks_sel { Stroke::new(2.5, sel_col) } else { Stroke::new(1.0, wall) };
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

                        // Wheels
                        let f_sel = UnitSel::get(&ctx_ui, "N");
                        let mut hit: Option<(usize, f32)> = None;
                        for (wi, w) in v.wheels.iter().enumerate() {
                            let q = |n: &str| val(&format!("{} {n}", w.label));
                            let steer = q("steer angle").unwrap_or(0.0);
                            let (r_w, w_w) = (
                                if w.radius > 0.0 { w.radius } else { 0.4 },
                                if w.width > 0.0 { w.width } else { 0.25 },
                            );
                            let (cs, sn) = (steer.cos(), steer.sin());
                            let corner = |dx: f64, dy: f64| to(w.x + dx * cs - dy * sn, w.y + dx * sn + dy * cs);
                            let pts = vec![
                                corner(r_w, w_w / 2.0),
                                corner(r_w, -w_w / 2.0),
                                corner(-r_w, -w_w / 2.0),
                                corner(-r_w, w_w / 2.0),
                            ];
                            let fz = q("tire force Fz").unwrap_or(0.0);
                            let load = (fz / c.fz_max).clamp(0.0, 1.0) as f32;
                            let base = if dark { theme::well_fill(true) } else { theme::ink_secondary(false) };
                            let fill = if show_loads { load_color(load, base) } else { base };
                            let stroke = if this.sel == Some(Node::Wheel(wi)) {
                                Stroke::new(2.5, sel_col)
                            } else {
                                Stroke::new(1.0, wall)
                            };
                            painter.add(Shape::convex_polygon(pts.clone(), fill, stroke));
                            let wc = to(w.x, w.y);
                            let outer = if w.y >= 0.0 { -1.0 } else { 1.0 };
                            if show_gauges {
                                let gx = wc.x + outer * ((w_w / 2.0) as f32 * s + 9.0);
                                let gh = (r_w as f32 * s).max(14.0);
                                painter.line_segment(
                                    [Pos2::new(gx, wc.y - gh), Pos2::new(gx, wc.y + gh)],
                                    Stroke::new(1.0, wall.gamma_multiply(0.6)),
                                );
                                painter.line_segment(
                                    [Pos2::new(gx - 4.0, wc.y), Pos2::new(gx + 4.0, wc.y)],
                                    Stroke::new(1.0, wall),
                                );
                                if let Some(t) = q("wheel travel") {
                                    let f = (t / c.travel_max).clamp(-1.0, 1.0) as f32;
                                    painter.line_segment(
                                        [Pos2::new(gx, wc.y), Pos2::new(gx, wc.y - f * gh)],
                                        Stroke::new(4.0, tr_col),
                                    );
                                }
                                let td = q("drive torque").unwrap_or(0.0);
                                let tb = q("brake torque").unwrap_or(0.0).abs();
                                let bx = wc.x - outer * ((w_w / 2.0) as f32 * s + 8.0);
                                for (t, col, sign) in [(td, d_col, -1.0f32), (tb, b_col, 1.0)] {
                                    let f = (t.abs() / c.torque_max).min(1.0) as f32;
                                    if f > 0.01 {
                                        painter.line_segment(
                                            [Pos2::new(bx, wc.y), Pos2::new(bx, wc.y + sign * f * gh)],
                                            Stroke::new(4.0, col),
                                        );
                                    }
                                }
                            }
                            if show_forces && let (Some(fx), Some(fy)) = (q("tire force Fx"), q("tire force Fy")) {
                                let f = fx.hypot(fy);
                                if f > 1e-3 * c.f_max {
                                    let len = 1.4 * hl.max(1.0) * 0.45 * f / c.f_max;
                                    let (gx, gy) = (fx * cs - fy * sn, fx * sn + fy * cs);
                                    arrow(&painter, wc, to(w.x + len * gx / f, w.y + len * gy / f), f_col, 2.4, 9.0);
                                }
                            }
                            let fz_txt = fmt_unit(f_sel.v(fz), &f_sel.shown);
                            let lbl = format!("{}\n{fz_txt}", w.label.trim_start_matches("wheel "));
                            let g = painter.layout_no_wrap(lbl, font.clone(), tc);
                            let anchor_x = wc.x + outer * ((w_w / 2.0) as f32 * s + 18.0);
                            let pill_min_x = if outer < 0.0 { anchor_x - g.size().x - 8.0 } else { anchor_x };
                            let pill = Rect::from_min_size(
                                Pos2::new(pill_min_x, wc.y - 0.5 * g.size().y - 2.0),
                                g.size() + Vec2::new(8.0, 4.0),
                            );
                            painter.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
                            if this.sel == Some(Node::Wheel(wi)) {
                                painter.rect_stroke(
                                    pill,
                                    CornerRadius::same(theme::R_SM),
                                    Stroke::new(1.0, sel_col),
                                    StrokeKind::Inside,
                                );
                            }
                            painter.galley(pill.min + Vec2::new(4.0, 2.0), g, tc);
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
                                this.sel = Some(Node::Wheel(wi));
                                let w_ci = node_ci(this.veh, Node::Wheel(wi));
                                let w_qs = node_qsel_qtys(r, &v, &c, Node::Wheel(wi));
                                this.qs.ensure_defaults(w_ci, &w_qs);
                            }
                        } else if hit_tracks && resp.clicked() {
                            if let Some(si) = tracks_sub {
                                this.sel = Some(Node::Sub(si));
                            }
                        } else if resp.clicked() && tips.is_empty() {
                            this.sel = None;
                        }

                        // Scrollable left driver dashboard HUD
                        let dash_rect = Rect::from_min_size(
                            Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
                            Vec2::new(dash_w - 8.0, (rect.height() - 16.0).max(40.0)),
                        );
                        this.dashboard_ui(ui, dash_rect, r, &c, k, dark);

                        // Path inset
                        if this.path && inset > 0.0 {
                            let ir = Rect::from_min_size(
                                Pos2::new(rect.right() - inset - 8.0, rect.top() + 8.0),
                                Vec2::splat(inset),
                            );
                            path_inset(&ctx_ui, &painter, ir, r, &c, k, tc, wall, dark);
                        }

                        legend(&painter, rect, &font, tc, dark, show_forces, show_gauges, show_loads, v.tracked);
                        if let (Some(p), Some((_, t))) = (
                            pointer,
                            tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)),
                        ) {
                            tip(&painter, rect, p, t, dark);
                        }
                    },
                );
            });
        };

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                egui::ScrollArea::vertical()
                    .id_salt("veh_dash_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = (ui.available_width() - 2.0).max(240.0);
                        let avail_h = ui.available_height().max(480.0);

                        // Top KPI strip
                        viewkit::kpi_strip(ui, &kpis);
                        ui.add_space(4.0);

                        let base_body_h = (avail_h - 90.0).clamp(400.0, 640.0);
                        let body_h = viewer_layout::scaled_height(&ctx_ui, "vehicle", "main", base_body_h, 220.0, 960.0);
                        let mut qsel_loc = std::mem::take(&mut self.qs);
                        let veh_sel = self.sel;
                        let veh_idx = self.veh;
                        let veh_panel = self.panel;

                        let draw_right_split = |ui: &mut egui::Ui, card_w: f32, total_h: f32, qsel: &mut QSel| {
                            ui.vertical(|ui| {
                                ui.set_width(card_w);
                                ui.set_max_width(card_w);
                                let many = r.vehicles.len() > 1;
                                let sel_wheel_prefix = match veh_sel {
                                    Some(Node::Wheel(wi)) => v.wheels.get(wi).map(|w| format!("{} ", w.label)),
                                    _ => None,
                                };
                                let sel_ci = veh_sel.map(|n| node_ci(veh_idx, n));
                                let sel_name: Option<String> = veh_sel.map(|n| match n {
                                    Node::Sub(s) => SUBSYSTEMS[s].to_string(),
                                    Node::Wheel(wi) => v.wheels.get(wi).map(|w| w.label.clone()).unwrap_or_default(),
                                    Node::Terrain => "Terrain".to_string(),
                                    Node::Perf => "Performance".to_string(),
                                });
                                let each = qsel.each;
                                let mut items: Vec<(usize, String)> = vec![];
                                let mut colors: Vec<Color32> = vec![];
                                for (ci, ch) in qsel.plotted(sel_ci) {
                                    let vi = ci / 1000;
                                    if vi < r.vehicles.len() && !items.iter().any(|(ev, ec)| *ev == vi && *ec == ch) {
                                        colors.push(qsel.color(ci, &ch, dark));
                                        items.push((vi, ch));
                                    }
                                }
                                let data = |vi: usize, n: &str| {
                                    if vi == veh_idx {
                                        c.idx.get(n).copied()
                                    } else {
                                        r.channels.iter().position(|ch| ch.comp == r.vehicles[vi].name && ch.name == n)
                                    }
                                };
                                let label = |vi: usize, n: &str| {
                                    let is_sel_w = vi == veh_idx && sel_wheel_prefix.as_ref().is_some_and(|p| n.starts_with(p));
                                    let base = if many { format!("{}: {n}", r.vehicles[vi].name) } else { n.to_string() };
                                    if is_sel_w { format!("{base} (selected)") } else { base }
                                };
                                let (tr_h, fc_h) = if veh_panel && show_fc {
                                    let h1 = ((total_h - 10.0) * 0.52 - 38.0).max(165.0);
                                    let h2 = ((total_h - 10.0) * 0.48 - 38.0).max(165.0);
                                    (h1, h2)
                                } else {
                                    ((total_h - 38.0).max(220.0), (total_h - 38.0).max(220.0))
                                };
                                if veh_panel {
                                    let title = if single { "Vehicle state values" } else { "Wheel loads and telemetry" };
                                    viewkit::chart_card_with(ui, title, None, qsel, |ui, qs| qs.plot_controls(ui, sel_name.as_deref()), |ui, qs| {
                                        if items.is_empty() {
                                            super::mech_view::no_quantities_state(ui, qs, || {
                                                let chassis = SUBSYSTEMS.iter().position(|s| *s == "Chassis").map(Node::Sub);
                                                veh_sel.into_iter()
                                                    .chain(chassis)
                                                    .chain((0..v.wheels.len()).map(Node::Wheel))
                                                    .map(|n| (node_ci(veh_idx, n), node_qsel_qtys(r, &v, &c, n)))
                                                    .collect()
                                            });
                                        } else if single {
                                            let rows: Vec<StatRow> = items
                                                .iter()
                                                .enumerate()
                                                .filter_map(|(j, (vi, n))| {
                                                    data(*vi, n).map(|i| StatRow {
                                                        label: label(*vi, n),
                                                        unit: r.channels[i].unit.clone(),
                                                        vals: r.channel_cow(i).into_owned(),
                                                        color: colors[j],
                                                    })
                                                })
                                                .collect();
                                            let cols: &[&str] =
                                                if r.kind == StudyKind::Static { &["Initial", "Equilibrium"] } else { &["value"] };
                                            viewkit::static_panel(ui, "veh_static", cols, &rows, tr_h);
                                        } else {
                                            let time = r.time_cow();
                                            let traces: Vec<Trace> = items
                                                .iter()
                                                .enumerate()
                                                .filter_map(|(j, (vi, n))| {
                                                    data(*vi, n).map(|i| {
                                                        let base_col = colors[j];
                                                        let col = if sel_wheel_prefix.is_some()
                                                            && !(*vi == veh_idx
                                                                && sel_wheel_prefix.as_ref().is_some_and(|p| n.starts_with(p)))
                                                        {
                                                            base_col.gamma_multiply(0.55)
                                                        } else {
                                                            base_col
                                                        };
                                                        let vals = r.channel_cow(i);
                                                        Trace {
                                                            label: label(*vi, n),
                                                            unit: r.channels[i].unit.clone(),
                                                            pts: time.iter().zip(vals.iter()).map(|(t, y)| [*t, *y]).collect(),
                                                            color: col,
                                                        }
                                                    })
                                                })
                                                .collect();
                                            viewkit::trace_plots_by(ui, "veh_trace", &traces, ("time", "s"), time.get(k).copied(), tr_h, each);
                                        }
                                    });
                                }
                                if show_fc {
                                    if veh_panel {
                                        ui.add_space(10.0);
                                    }
                                    let title = "Tire friction circle";
                                    let menu = |ui: &mut egui::Ui| {
                                        viewkit::chart_menu(ui, title, ("lateral Fy", &u_f_fc.shown), || {
                                            v.wheels
                                                .iter()
                                                .filter_map(|wh| {
                                                    let (ix, iy) = (
                                                        c.idx.get(&format!("{} tire force Fx", wh.label))?,
                                                        c.idx.get(&format!("{} tire force Fy", wh.label))?,
                                                    );
                                                    let (fx, fy) = (r.channel_cow(*ix), r.channel_cow(*iy));
                                                    Some(viewkit::ChartSeries {
                                                        name: format!("{} longitudinal Fx", wh.label),
                                                        unit: u_f_fc.shown.clone(),
                                                        pts: std::sync::Arc::new(
                                                            fx.iter().zip(fy.iter()).map(|(x, y)| [u_f_fc.v(*y), u_f_fc.v(*x)]).collect(),
                                                        ),
                                                    })
                                                })
                                                .collect()
                                        });
                                    };
                                    viewkit::chart_card(ui, title, Some(&u_f_fc.shown), menu, |ui| {
                                        let inner_w = ui.available_width().max(180.0);
                                        draw_friction_circle(ui, case, veh_idx, inner_w, fc_h, r, &c, &v, veh_sel, k, dark);
                                    });
                                }
                            });
                        };

                        viewer_layout::split_horizontal(
                            ui,
                            "vehicle",
                            "main",
                            avail_w,
                            780.0,
                            0.54,
                            280.0,
                            260.0,
                            vis_plan,
                            show_bottom,
                            |ui, w| {
                                draw_plan_card(self, ui, w, body_h);
                            },
                            |ui, w| {
                                draw_right_split(ui, w, body_h + 44.0, &mut qsel_loc);
                            },
                        );
                        if vis_plan || show_bottom {
                            viewer_layout::resize_height_handle(ui, "vehicle", "main", body_h, base_body_h, 220.0, 960.0);
                        }
                        self.qs = qsel_loc;
                    });
            });

        self.cache = Some(c);
    }

    fn dashboard_ui(&self, ui: &mut egui::Ui, panel: Rect, r: &CaseResult, c: &Cache, k: usize, dark: bool) {
        let val = |n: &str| c.val(r, n, k);
        let ctx = ui.ctx().clone();
        let (_, _, wall) = viewkit::theme(dark);
        let d_col = drive_col(dark);
        let b_col = brake_col(dark);

        let v_sel = UnitSel::get(&ctx, "m/s");
        let w_sel = UnitSel::get(&ctx, "rad/s");
        let tq_sel = UnitSel::get(&ctx, "N·m");
        let p_sel = UnitSel::get(&ctx, "W");
        let a_sel = UnitSel::get(&ctx, "m/s²");
        let ang_sel = UnitSel::get(&ctx, "rad");
        let d_sel = UnitSel::get(&ctx, "m");

        ui.scope_builder(
            egui::UiBuilder::new().max_rect(panel).layout(egui::Layout::top_down(egui::Align::Min)),
            |ui| {
                egui::Frame::NONE
                    .fill(theme::scrim_fill(dark))
                    .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_max_height((panel.height() - 12.0).max(24.0));
                        egui::ScrollArea::vertical()
                            .id_salt(("veh_dash_scroll", self.veh))
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;
                                let speed = val("speed").unwrap_or(0.0);
                                ui.label(
                                    RichText::new(fmt_unit(v_sel.v(speed), &v_sel.shown))
                                        .size(19.0)
                                        .strong()
                                        .monospace(),
                                );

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
                                for (n, label) in [
                                    ("longitudinal acceleration", "a long"),
                                    ("lateral acceleration", "a lat"),
                                    ("vertical acceleration", "a vert"),
                                ] {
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
                                for t in &lines {
                                    ui.label(RichText::new(t).small());
                                }

                                ui.add_space(3.0);
                                for (n, label, col) in
                                    [("throttle input", "throttle", d_col), ("braking input", "brake", b_col)]
                                {
                                    let f = val(n).unwrap_or(0.0).clamp(0.0, 1.0) as f32;
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(label).small().weak());
                                        let bar_w = (ui.available_width() - 4.0).max(40.0);
                                        let (r_bar, p_bar) =
                                            ui.allocate_painter(Vec2::new(bar_w, 10.0), Sense::hover());
                                        p_bar.rect_filled(r_bar.rect, CornerRadius::same(3), wall.gamma_multiply(0.25));
                                        p_bar.rect_filled(
                                            Rect::from_min_size(
                                                r_bar.rect.min,
                                                Vec2::new(r_bar.rect.width() * f, r_bar.rect.height()),
                                            ),
                                            CornerRadius::same(3),
                                            col,
                                        );
                                    });
                                }

                                if let Some(st) = val("steering input") {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("Steering").small().weak());
                                        let (r_dial, p_dial) = ui.allocate_painter(Vec2::splat(38.0), Sense::hover());
                                        let cpos = r_dial.rect.center();
                                        let rad = 16.0;
                                        p_dial.circle_stroke(cpos, rad, Stroke::new(2.5, wall));
                                        let a = -(st as f32) * std::f32::consts::FRAC_PI_2;
                                        let dir = Vec2::new(a.sin(), -a.cos());
                                        p_dial.line_segment([cpos, cpos + dir * rad], Stroke::new(2.5, wall));
                                        p_dial.line_segment(
                                            [
                                                cpos - Vec2::new(dir.y, -dir.x) * rad,
                                                cpos + Vec2::new(dir.y, -dir.x) * rad,
                                            ],
                                            Stroke::new(2.5, wall),
                                        );
                                        ui.label(RichText::new(fmt2(st)).small().weak().monospace());
                                    });
                                }

                                if !c.kpis.is_empty() {
                                    ui.add_space(3.0);
                                    ui.label(RichText::new("Metrics").small().weak());
                                    for (name, v, unit) in &c.kpis {
                                        let us = UnitSel::get(&ctx, unit);
                                        let short = name
                                            .replace("longitudinal acceleration", "a_long")
                                            .replace("lateral acceleration", "a_lat")
                                            .replace("RMS vertical acceleration", "RMS a_z")
                                            .replace("deceleration", "decel");
                                        ui.label(
                                            RichText::new(format!("{short}: {}", fmt_unit(us.v(*v), &us.shown)))
                                                .small(),
                                        );
                                    }
                                }
                            });
                    });
            },
        );
    }
}

fn draw_friction_circle(
    ui: &mut egui::Ui,
    case: usize,
    veh: usize,
    w: f32,
    h: f32,
    r: &CaseResult,
    c: &Cache,
    v: &VehicleViz,
    sel: Option<Node>,
    k: usize,
    dark: bool,
) {
    let ctx = ui.ctx().clone();
    let f_sel = UnitSel::get(&ctx, "N");
    let sel_wi = match sel {
        Some(Node::Wheel(wi)) => Some(wi),
        _ => None,
    };
    let resp = viewkit::with_legend(
        ui,
        viewkit::plot(("veh_friction_circle", case, veh, &f_sel.shown)).width(w).height(h).data_aspect(1.0),
    )
    .show(ui, |pu| {
        let mut hv = Hover::begin(pu, None);
        // Reference circle at run peak horizontal force
        let r_disp = f_sel.v(c.f_max);
        if r_disp > 0.0 && r_disp.is_finite() {
            let circ: Vec<[f64; 2]> = (0..=64)
                .map(|i| {
                    let a = std::f64::consts::TAU * i as f64 / 64.0;
                    [r_disp * a.cos(), r_disp * a.sin()]
                })
                .collect();
            pu.line(
                Line::new("", PlotPoints::from(circ))
                    .color(theme::border_strong(dark).gamma_multiply(0.55))
                    .style(LineStyle::dashed_dense())
                    .allow_hover(false),
            );
        }
        for (wi, wh) in v.wheels.iter().enumerate() {
            let (Some(&ix), Some(&iy)) =
                (c.idx.get(&format!("{} tire force Fx", wh.label)), c.idx.get(&format!("{} tire force Fy", wh.label)))
            else {
                continue;
            };
            let fx_cow = r.channel_cow(ix);
            let fy_cow = r.channel_cow(iy);
            let pts: Vec<[f64; 2]> = fx_cow
                .iter()
                .zip(fy_cow.iter())
                .filter(|(a, b)| a.is_finite() && b.is_finite())
                .map(|(fx, fy)| [f_sel.v(*fy), f_sel.v(*fx)])
                .collect();
            if pts.is_empty() {
                continue;
            }
            let base = viewkit::pal_for(wi, dark);
            let is_sel = sel_wi.is_none_or(|s| s == wi);
            let col = if is_sel { base } else { base.gamma_multiply(0.35) };
            let width = if sel_wi == Some(wi) { 2.2 } else { 1.5 };
            hv.line(pu, wh.label.clone(), col, width, LineStyle::Solid, &f_sel.shown, pts);
            if let (Some(fx), Some(fy)) = (fx_cow.get(k), fy_cow.get(k))
                && fx.is_finite()
                && fy.is_finite()
            {
                pu.points(
                    Points::new("", PlotPoints::from(vec![[f_sel.v(*fy), f_sel.v(*fx)]]))
                        .color(col)
                        .radius(4.5)
                        .filled(true)
                        .allow_hover(false),
                );
            }
        }
        hv
    });
    resp.inner.paint(ui, &resp.transform, "Fy", &f_sel.shown);
    viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("lateral Fy", "N")), Some(("longitudinal Fx", "N")));
}

/// Fill color of a wheel by its vertical load (0: no load, 1: the largest load of the run).
fn load_color(f: f32, base: Color32) -> Color32 {
    let [r, g, b] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, f.clamp(0.0, 1.0) as f64);
    mix(base, Color32::from_rgb(r, g, b), 0.25 + 0.75 * f)
}

fn chassis_text(ctx: &egui::Context, r: &CaseResult, c: &Cache, k: usize) -> String {
    let mut s = String::from("chassis");
    for n in [
        "speed",
        "yaw",
        "roll",
        "pitch",
        "yaw rate",
        "longitudinal acceleration",
        "lateral acceleration",
        "vertical acceleration",
        "sideslip angle",
    ] {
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

fn path_inset(
    ctx: &egui::Context,
    painter: &egui::Painter,
    ir: Rect,
    r: &CaseResult,
    c: &Cache,
    k: usize,
    tc: Color32,
    wall: Color32,
    dark: bool,
) {
    let (Some(ix), Some(iy)) = (c.idx.get("position x"), c.idx.get("position y")) else { return };
    let (px, py) = (r.channel_cow(*ix), r.channel_cow(*iy));
    painter.rect_filled(ir, CornerRadius::same(theme::R_MD), theme::scrim_fill(dark));
    painter.rect_stroke(
        ir,
        CornerRadius::same(theme::R_MD),
        Stroke::new(1.0, theme::popover_stroke(dark)),
        StrokeKind::Inside,
    );
    let ip = painter.with_clip_rect(ir);
    let f_min = FontId::proportional(theme::FONT_MIN);
    ip.text(ir.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, "Path", f_min.clone(), tc.gamma_multiply(0.8));
    let pts: Vec<(usize, [f64; 2])> = px
        .iter()
        .zip(py.iter())
        .enumerate()
        .filter(|(_, (x, y))| x.is_finite() && y.is_finite())
        .map(|(i, (x, y))| (i, [*x, *y]))
        .collect();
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
    let inner = ir.shrink(16.0);
    let sc = inner.width() as f64 / span;
    let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
    let m = |p: [f64; 2]| inner.center() + Vec2::new(((p[0] - mid[0]) * sc) as f32, (-(p[1] - mid[1]) * sc) as f32);
    let all: Vec<Pos2> = pts.iter().map(|(_, p)| m(*p)).collect();
    ip.add(Shape::line(all, Stroke::new(1.0, wall.gamma_multiply(0.35))));
    let done: Vec<Pos2> = pts.iter().filter(|(i, _)| *i <= k).map(|(_, p)| m(*p)).collect();
    if done.len() > 1 {
        ip.add(Shape::line(done, Stroke::new(2.0, vel_col(dark))));
    }
    if let Some((_, hp)) = pts.iter().rev().find(|(i, _)| *i <= k).or_else(|| pts.first()) {
        let here = m(*hp);
        let marker_col = theme::iface_active(dark);
        ip.circle_filled(here, 4.0, marker_col);
        if let Some(yaw) = c.val(r, "yaw", k) {
            let d = Vec2::new(yaw.cos() as f32, -(yaw.sin() as f32));
            ip.line_segment([here, here + d * 12.0], Stroke::new(2.0, marker_col));
        }
    }
    let d_sel = UnitSel::get(ctx, "m");
    ip.text(
        ir.right_bottom() - Vec2::new(6.0, 4.0),
        Align2::RIGHT_BOTTOM,
        fmt_unit(d_sel.v(span), &d_sel.shown),
        f_min,
        tc.gamma_multiply(0.8),
    );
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
    n as f32 * 16.0 + 22.0
}

fn legend(
    painter: &egui::Painter,
    rect: Rect,
    font: &FontId,
    tc: Color32,
    dark: bool,
    forces: bool,
    gauges: bool,
    loads: bool,
    tracked: bool,
) {
    let mut entries: Vec<(Color32, &str)> = vec![(vel_col(dark), "chassis velocity (sideslip)")];
    if forces {
        entries.push((force_col(dark), "horizontal tire force"));
    }
    if gauges {
        entries.push((travel_col(dark), "wheel travel (up: jounce)"));
        entries.push((drive_col(dark), "drive torque"));
        entries.push((brake_col(dark), "brake torque"));
    } else if tracked {
        entries.push((drive_col(dark), "sprocket drive torque"));
        entries.push((brake_col(dark), "sprocket brake torque"));
    }
    if loads {
        entries.push((load_color(0.75, Color32::TRANSPARENT), "wheel fill: vertical load"));
    }
    let max_w = entries
        .iter()
        .map(|(_, t)| painter.layout_no_wrap((*t).to_string(), font.clone(), tc).size().x)
        .fold(0.0_f32, f32::max);
    let pad_x = 8.0;
    let pad_y = 6.0;
    let row_h = 16.0;
    let pill_w = (max_w + 22.0 + 2.0 * pad_x).min(rect.width() - 16.0);
    let pill_h = 2.0 * pad_y + row_h * entries.len() as f32;
    let pill = Rect::from_min_size(
        Pos2::new(rect.right() - pill_w - 8.0, rect.bottom() - pill_h - 8.0),
        Vec2::new(pill_w, pill_h),
    );
    painter.rect_filled(pill, CornerRadius::same(theme::R_MD), theme::scrim_fill(dark));
    painter.rect_stroke(
        pill,
        CornerRadius::same(theme::R_MD),
        Stroke::new(1.0, theme::popover_stroke(dark)),
        StrokeKind::Inside,
    );
    let x = pill.right() - pad_x;
    for (i, (col, text)) in entries.iter().rev().enumerate() {
        let y = pill.top() + pad_y + row_h * (i as f32 + 0.5);
        let g = painter.layout_no_wrap((*text).to_string(), font.clone(), tc);
        let w = g.size().x;
        painter.galley(Pos2::new(x - w, y - 0.5 * g.size().y), g, tc);
        painter.rect_filled(
            Rect::from_center_size(Pos2::new(x - w - 11.0, y), Vec2::new(12.0, 4.0)),
            CornerRadius::same(1),
            *col,
        );
    }
}
