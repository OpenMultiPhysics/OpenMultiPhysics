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

use super::viewkit::{self, arrow, mix, theme, tip, StatRow, Trace};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2};
use omp::model::{fmt_num, StudyKind};
use omp::run::CaseResult;
use omp::vehicle::{VehicleViz, DERIVED_CHANNELS, SUBSYSTEMS, VEHICLE_CHANNELS, WHEEL_CHANNELS};
use std::collections::HashMap;

const DRIVE_COL: Color32 = Color32::from_rgb(90, 200, 120);
const BRAKE_COL: Color32 = Color32::from_rgb(235, 80, 70);
const FORCE_COL: Color32 = Color32::from_rgb(255, 150, 50);
const VEL_COL: Color32 = Color32::from_rgb(90, 160, 240);

/// Tree node of the vehicle: a subsystem (index into `SUBSYSTEMS`) or a wheel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Node {
    Sub(usize),
    Wheel(usize),
}

/// Per vehicle and case: channel lookup and the scales of the plan view.
struct Cache {
    key: (usize, usize, usize),
    /// channel name -> data index (channels of the vehicle component)
    idx: HashMap<String, usize>,
    /// largest horizontal tire force [N], vertical load [N], |wheel travel| [m], |brake / drive torque| [N·m]
    f_max: f64,
    fz_max: f64,
    travel_max: f64,
    torque_max: f64,
    /// wheels with a steer angle / drive torque during the run
    steered: Vec<bool>,
    driven: Vec<bool>,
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
    cache: Option<Cache>,
}

impl Default for VehicleView {
    fn default() -> Self {
        VehicleView { veh: 0, on: vec![], defaulted: vec![], sel: None, focus: None, refocus: false, forces: true, loads: true, gauges: true, path: true, panel: true, cache: None }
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

impl Cache {
    fn new(key: (usize, usize, usize), r: &CaseResult, v: &VehicleViz) -> Cache {
        let idx: HashMap<String, usize> = r.channels.iter().enumerate().filter(|(_, c)| c.comp == v.name).map(|(i, c)| (c.name.clone(), i)).collect();
        let data = |n: String| idx.get(&n).and_then(|i| r.data.get(*i)).map(|d| d.as_slice()).unwrap_or(&[]);
        let (mut f_max, mut fz_max, mut travel_max, mut torque_max) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut steered, mut driven) = (vec![], vec![]);
        for w in &v.wheels {
            let (fx, fy) = (data(format!("{} tire force Fx", w.label)), data(format!("{} tire force Fy", w.label)));
            f_max = f_max.max(fx.iter().zip(fy).map(|(a, b)| a.hypot(*b)).filter(|x| x.is_finite()).fold(0.0, f64::max));
            fz_max = fz_max.max(max_abs(data(format!("{} tire force Fz", w.label))));
            travel_max = travel_max.max(max_abs(data(format!("{} wheel travel", w.label))));
            let td = max_abs(data(format!("{} drive torque", w.label)));
            torque_max = torque_max.max(td).max(max_abs(data(format!("{} brake torque", w.label))));
            steered.push(max_abs(data(format!("{} steer angle", w.label))) > 1e-3);
            driven.push(td > 1e-6);
        }
        for s in ["sprocket torque L", "sprocket torque R"] {
            torque_max = torque_max.max(max_abs(data(s.to_string())));
        }
        Cache { key, idx, f_max: f_max.max(1e-9), fz_max: fz_max.max(1e-9), travel_max: travel_max.max(1e-6), torque_max: torque_max.max(1e-9), steered, driven }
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
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult) {
        self.veh = self.veh.min(r.vehicles.len().saturating_sub(1));
        let key = (case, self.veh, r.channels.len());
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let v = &r.vehicles[self.veh];
        let c = Cache::new(key, r, v);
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
            self.node(ui, r, &c, Node::Sub(s), sub, &qs);
        }
        if !v.wheels.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new("Wheels").small().weak());
            for (wi, w) in v.wheels.iter().enumerate() {
                let qs = node_qtys(&v, &c, Node::Wheel(wi));
                let title = format!("{}{}", w.label, if c.steered.get(wi) == Some(&true) { " · steered" } else { "" });
                let title = if c.driven.get(wi) == Some(&true) { format!("{title} · driven") } else { title };
                self.node(ui, r, &c, Node::Wheel(wi), &title, &qs);
            }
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
        let n = qs.iter().filter(|(_, ch)| self.is_on(ch)).count();
        let selected = self.sel == Some(node);
        let id = ui.make_persistent_id(("veh_node", self.veh, format!("{node:?}")));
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
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::new(260.0, 200.0)), Sense::click());
        let rect = resp.rect;
        let painter = painter.with_clip_rect(rect);
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);
        painter.rect_filled(rect, 0.0, bg);
        let pointer = resp.hover_pos();
        let val = |n: &str| c.val(r, n, k);

        // ------------------------------------------------------------ plan view geometry (front up)
        let [hl, hw, xc] = v.chassis;
        let dash_w = 190.0;
        let inset = if self.path { (rect.width() * 0.26).clamp(120.0, 220.0) } else { 0.0 };
        let area = Rect::from_min_max(Pos2::new(rect.left() + dash_w, rect.top() + 30.0), Pos2::new(rect.right() - inset - 10.0, rect.bottom() - 30.0));
        let area = if area.width() < 120.0 { rect.shrink(30.0) } else { area };
        let half = Vec2::new((hw + 1.2) as f32, (hl + 0.8) as f32);
        let s = (area.width() / (2.0 * half.x)).min(area.height() / (2.0 * half.y)).max(1.0);
        let center = area.center();
        // chassis frame (x forward, y left) -> screen
        let to = move |x: f64, y: f64| -> Pos2 { center + Vec2::new(-(y as f32), -((x - xc) as f32)) * s };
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
            tips.push((50.0, chassis_text(r, &c, k)));
        }

        // velocity of the chassis in the chassis frame: direction shows the sideslip
        if let (Some(vx), Some(vy), Some(yaw)) = (val("velocity x"), val("velocity y"), val("yaw")) {
            let (u, w) = (vx * yaw.cos() + vy * yaw.sin(), -vx * yaw.sin() + vy * yaw.cos());
            let sp = u.hypot(w);
            if sp > 0.05 {
                let len = (hl * 0.9).min(0.25 * hl * (1.0 + sp / 10.0));
                let a = to(xc, 0.0);
                let b = to(xc + len * u / sp, len * w / sp);
                arrow(&painter, a, b, VEL_COL, 2.2, 10.0);
                painter.text(b + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, format!("{} km/h", fmt_num(viewkit::sig(sp * 3.6, 3))), small.clone(), VEL_COL);
            }
        }

        // tracks of a tracked vehicle
        if v.tracked {
            for (side, label) in [(1.0, "L"), (-1.0, "R")] {
                let y = side * (hw + 0.25);
                let tr = Rect::from_two_pos(to(xc + hl * 0.95, y + 0.25), to(xc - hl * 0.95, y - 0.25));
                let tq = val(&format!("sprocket torque {label}")).unwrap_or(0.0);
                let a = (tq.abs() / c.torque_max).min(1.0) as f32;
                let col = mix(if dark { Color32::from_rgb(70, 72, 78) } else { Color32::from_rgb(120, 122, 128) }, if tq >= 0.0 { DRIVE_COL } else { BRAKE_COL }, 0.8 * a);
                painter.rect_filled(tr, CornerRadius::same(6), col);
                painter.rect_stroke(tr, CornerRadius::same(6), Stroke::new(1.0, wall), StrokeKind::Inside);
                if tr.contains(pointer.unwrap_or(Pos2::new(-1e5, -1e5))) {
                    let w = val(&format!("sprocket speed {label}")).unwrap_or(f64::NAN);
                    tips.push((0.0, format!("track {label}\nsprocket speed: {} rad/s\nsprocket torque: {} N·m", fmt_num(w), fmt_num(tq))));
                }
            }
        }

        // wheels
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
            let fill = if self.loads { load_color(load, base) } else { base };
            let stroke = if self.sel == Some(Node::Wheel(wi)) { Stroke::new(2.5, Color32::from_rgb(255, 210, 60)) } else { Stroke::new(1.0, wall) };
            painter.add(Shape::convex_polygon(pts.clone(), fill, stroke));
            let wc = to(w.x, w.y);
            let outer = if w.y >= 0.0 { -1.0 } else { 1.0 };
            if self.gauges {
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
            if self.forces
                && let (Some(fx), Some(fy)) = (q("tire force Fx"), q("tire force Fy")) {
                    let f = fx.hypot(fy);
                    if f > 1e-3 * c.f_max {
                        let len = 1.4 * hl.max(1.0) * 0.45 * f / c.f_max;
                        let (gx, gy) = (fx * cs - fy * sn, fx * sn + fy * cs);
                        arrow(&painter, wc, to(w.x + len * gx / f, w.y + len * gy / f), FORCE_COL, 2.4, 9.0);
                    }
                }
            painter.text(wc + Vec2::new(outer * ((w_w / 2.0) as f32 * s + 18.0), 0.0), if outer < 0.0 { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER }, format!("{}\n{} kN", w.label.trim_start_matches("wheel "), fmt_num(viewkit::sig(fz / 1000.0, 3))), small.clone(), tc);
            if let Some(p) = pointer {
                let d = (p - wc).length();
                if d < (r_w as f32 * s).max(14.0) && hit.is_none_or(|h| d < h.1) {
                    hit = Some((wi, d));
                }
            }
        }
        if let Some((wi, _)) = hit {
            tips.push((0.0, wheel_text(r, &c, &v, wi, k)));
            if resp.clicked() {
                self.sel = Some(Node::Wheel(wi));
            }
        } else if resp.clicked() && tips.is_empty() {
            self.sel = None;
        }

        // ------------------------------------------------------------ dashboard
        self.dashboard(&painter, rect, r, &c, k, tc, wall, dark);
        // ------------------------------------------------------------ path inset
        if self.path && inset > 0.0 {
            let ir = Rect::from_min_size(Pos2::new(rect.right() - inset - 8.0, rect.top() + 30.0), Vec2::splat(inset));
            path_inset(&painter, ir, r, &c, k, tc, wall, dark);
        }
        let title = match r.kind {
            StudyKind::Static => format!("{} · {} · {}", r.case_name, v.name, if k == 0 { "initial state" } else { "static equilibrium" }),
            _ => format!("{} · {} · t = {} s", r.case_name, v.name, fmt_num(r.time[k])),
        };
        painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, title, FontId::proportional(13.0), tc);
        legend(&painter, rect, &font, tc, self.forces, self.gauges);
        if let (Some(p), Some((_, t))) = (pointer, tips.iter().min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))) {
            tip(&painter, rect, p, t, dark);
        }

        // ------------------------------------------------------------ checked quantities
        if panel_h > 0.0 {
            ui.add_space(6.0);
            let many = r.vehicles.len() > 1;
            // only the quantities of the selected node (all of them while nothing is selected)
            let shown: Option<Vec<String>> = self.sel.map(|n| node_qtys(&v, &c, n).into_iter().map(|(_, ch)| ch).collect());
            let items: Vec<(usize, String)> = self.on.iter().filter(|(vi, n)| *vi < r.vehicles.len() && shown.as_ref().is_none_or(|s| *vi == self.veh && s.contains(n))).cloned().collect();
            let data = |vi: usize, n: &str| r.channels.iter().position(|ch| ch.comp == r.vehicles[vi].name && ch.name == n);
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
    fn dashboard(&self, painter: &egui::Painter, rect: Rect, r: &CaseResult, c: &Cache, k: usize, tc: Color32, wall: Color32, dark: bool) {
        let val = |n: &str| c.val(r, n, k);
        let x0 = rect.left() + 12.0;
        let mut y = rect.top() + 34.0;
        let big = FontId::proportional(20.0);
        let font = FontId::proportional(11.0);
        let weak = tc.gamma_multiply(0.65);
        let panel = Rect::from_min_size(Pos2::new(rect.left() + 4.0, rect.top() + 28.0), Vec2::new(176.0, (rect.height() - 40.0).min(330.0)));
        painter.rect_filled(panel, CornerRadius::same(6), if dark { Color32::from_rgba_unmultiplied(30, 33, 38, 220) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 230) });
        let speed = val("speed").unwrap_or(0.0);
        painter.text(Pos2::new(x0, y), Align2::LEFT_TOP, format!("{} km/h", fmt_num(viewkit::sig(speed * 3.6, 3))), big, tc);
        y += 26.0;
        let mut line = |t: String| {
            painter.text(Pos2::new(x0, y), Align2::LEFT_TOP, t, font.clone(), tc);
            y += 15.0;
        };
        if let Some(g) = val("gear") {
            line(format!("gear {}", g.round() as i64));
        }
        if let Some(w) = val("engine speed") {
            line(format!("engine {} rpm", fmt_num(viewkit::sig(w * 60.0 / std::f64::consts::TAU, 4))));
        }
        if let Some(tq) = val("engine torque") {
            line(format!("engine torque {} N·m", fmt_num(viewkit::sig(tq, 4))));
        }
        if let Some(p) = val("engine power") {
            line(format!("engine power {} kW", fmt_num(viewkit::sig(p / 1000.0, 3))));
        }
        for (n, label) in [("longitudinal acceleration", "a long"), ("lateral acceleration", "a lat")] {
            if let Some(a) = val(n) {
                line(format!("{label} {} g", fmt_num(viewkit::sig(a / 9.81, 3))));
            }
        }
        if let Some(b) = val("sideslip angle") {
            line(format!("sideslip {}°", fmt_num(viewkit::sig(b.to_degrees(), 3))));
        }
        if let Some(d) = val("distance travelled") {
            line(format!("distance {} m", fmt_num(viewkit::sig(d, 4))));
        }
        // driver inputs: throttle and brake bars, steering dial
        y += 6.0;
        let bar_w = 150.0;
        for (n, label, col) in [("throttle input", "throttle", DRIVE_COL), ("braking input", "brake", BRAKE_COL)] {
            let f = val(n).unwrap_or(0.0).clamp(0.0, 1.0) as f32;
            painter.text(Pos2::new(x0, y), Align2::LEFT_TOP, label, FontId::proportional(10.0), weak);
            let b = Rect::from_min_size(Pos2::new(x0 + 50.0, y + 2.0), Vec2::new(bar_w - 50.0, 9.0));
            painter.rect_filled(b, CornerRadius::same(3), wall.gamma_multiply(0.25));
            painter.rect_filled(Rect::from_min_size(b.min, Vec2::new(b.width() * f, b.height())), CornerRadius::same(3), col);
            y += 15.0;
        }
        if let Some(st) = val("steering input") {
            let cpos = Pos2::new(x0 + 75.0, y + 24.0);
            let rad = 18.0;
            painter.circle_stroke(cpos, rad, Stroke::new(3.0, wall));
            // full lock drawn as a half turn
            let a = -(st as f32) * std::f32::consts::FRAC_PI_2;
            let dir = Vec2::new(a.sin(), -a.cos());
            painter.line_segment([cpos, cpos + dir * rad], Stroke::new(3.0, wall));
            painter.line_segment([cpos - Vec2::new(dir.y, -dir.x) * rad, cpos + Vec2::new(dir.y, -dir.x) * rad], Stroke::new(3.0, wall));
            painter.text(Pos2::new(x0, y + 18.0), Align2::LEFT_TOP, "steering", FontId::proportional(10.0), weak);
            painter.text(Pos2::new(x0 + 100.0, y + 18.0), Align2::LEFT_TOP, fmt_num(viewkit::sig(st, 2)), FontId::proportional(10.0), weak);
        }
    }
}

/// Fill color of a wheel by its vertical load (0: no load, 1: the largest load of the run).
fn load_color(f: f32, base: Color32) -> Color32 {
    let hot = if f < 0.5 { mix(Color32::from_rgb(70, 130, 240), Color32::from_rgb(240, 200, 70), f * 2.0) } else { mix(Color32::from_rgb(240, 200, 70), Color32::from_rgb(235, 80, 60), (f - 0.5) * 2.0) };
    mix(base, hot, 0.25 + 0.75 * f)
}

fn chassis_text(r: &CaseResult, c: &Cache, k: usize) -> String {
    let mut s = String::from("chassis");
    for n in ["speed", "yaw", "roll", "pitch", "yaw rate", "longitudinal acceleration", "lateral acceleration", "sideslip angle"] {
        if let Some(v) = c.val(r, n, k) {
            let u = c.unit(r, n);
            if u == "rad" {
                s += &format!("\n{n}: {}°", fmt_num(viewkit::sig(v.to_degrees(), 4)));
            } else {
                s += &format!("\n{n}: {} {u}", fmt_num(viewkit::sig(v, 4)));
            }
        }
    }
    s
}

fn wheel_text(r: &CaseResult, c: &Cache, v: &VehicleViz, wi: usize, k: usize) -> String {
    let w = &v.wheels[wi];
    let mut s = w.label.clone();
    for (_, n, _) in WHEEL_CHANNELS {
        let name = format!("{} {n}", w.label);
        if let Some(x) = c.val(r, &name, k) {
            let u = c.unit(r, &name);
            if u == "rad" && *n != "angular speed" {
                s += &format!("\n{n}: {}°", fmt_num(viewkit::sig(x.to_degrees(), 4)));
            } else {
                s += &format!("\n{n}: {} {u}", fmt_num(viewkit::sig(x, 4)));
            }
        }
    }
    s + "\n(click to select)"
}

#[allow(clippy::too_many_arguments)]
fn path_inset(painter: &egui::Painter, ir: Rect, r: &CaseResult, c: &Cache, k: usize, tc: Color32, wall: Color32, dark: bool) {
    let (Some(ix), Some(iy)) = (c.idx.get("position x"), c.idx.get("position y")) else { return };
    let (px, py) = (&r.data[*ix], &r.data[*iy]);
    painter.rect_filled(ir, CornerRadius::same(6), if dark { Color32::from_rgba_unmultiplied(30, 33, 38, 220) } else { Color32::from_rgba_unmultiplied(246, 247, 249, 230) });
    painter.rect_stroke(ir, CornerRadius::same(6), Stroke::new(1.0, wall.gamma_multiply(0.5)), StrokeKind::Inside);
    painter.text(ir.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, "path", FontId::proportional(10.0), tc.gamma_multiply(0.7));
    let pts: Vec<[f64; 2]> = px.iter().zip(py).filter(|(x, y)| x.is_finite() && y.is_finite()).map(|(x, y)| [*x, *y]).collect();
    if pts.len() < 2 {
        return;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in &pts {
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
    let all: Vec<Pos2> = pts.iter().map(|p| m(*p)).collect();
    painter.add(Shape::line(all, Stroke::new(1.0, wall.gamma_multiply(0.35))));
    let k = k.min(pts.len() - 1);
    let done: Vec<Pos2> = pts[..=k].iter().map(|p| m(*p)).collect();
    if done.len() > 1 {
        painter.add(Shape::line(done, Stroke::new(2.0, VEL_COL)));
    }
    let here = m(pts[k]);
    painter.circle_filled(here, 4.0, Color32::from_rgb(255, 210, 60));
    if let Some(yaw) = c.val(r, "yaw", k) {
        let d = Vec2::new(yaw.cos() as f32, -(yaw.sin() as f32));
        painter.line_segment([here, here + d * 12.0], Stroke::new(2.0, Color32::from_rgb(255, 210, 60)));
    }
    painter.text(ir.right_bottom() - Vec2::new(6.0, 4.0), Align2::RIGHT_BOTTOM, format!("{} m", fmt_num(viewkit::sig(span, 2))), FontId::proportional(9.0), tc.gamma_multiply(0.6));
}

fn legend(painter: &egui::Painter, rect: Rect, font: &FontId, tc: Color32, forces: bool, gauges: bool) {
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
    }
    item(Color32::from_rgb(235, 80, 60), "wheel fill: vertical load");
}
