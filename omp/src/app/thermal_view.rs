//! Thermal view: the heat transfer network and its coolant loops on the model-map layout.
//! Thermal masses, connection lines and pipes are colored by temperature (one scale for the whole
//! run); coolant flows are pipes (or a pump with a spinning impeller) with dots moving along them at
//! a speed that follows the flow rate and carrying the temperature of the fluid; conduction,
//! convection and radiation paths carry orange arrows for the heat flow (width ∝ √|Q|); heat sources
//! and electrical components with a heat interface show their dissipation as a glow. Below: the
//! temperature profile around the coolant ring at the shown frame (with the peak over the run) and
//! the checked quantities. The tree lists every part as a collapsible node with its quantities
//! (temperatures, heat flow, flow rate, power, node temperatures at its pins, ...) nested under it
//! (opened for the selected part or one with quantities checked). Transient runs plot them as traces
//! (one plot per unit); static (steady-state) runs show the schematic at the initial or steady state with a
//! value table and bars, and the base state of modal / frequency studies the same. Hovering a graph or a
//! part lists the values at the pointer.

use super::icons::{self, ui as ui_icons, views};
use super::theme as app_theme;
use super::viewer_layout;
use super::viewkit::{
    self, Cam, ColorScaleCfg, QSel, Qty, StatRow, Trace, UnitSel, along, arrow, fmt_unit, fmt2, mix, poly_dist,
    poly_len, rot, theme, tip,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Line, LineStyle, PlotPoints, Points};
use omp::run::{CaseResult, Curve, CurveDomain};
use omp::thermviz::{ThermGeo, ThermLayout, ThermViz};
use std::f32::consts::TAU;

const K0: f32 = 273.15;
const DOT_GAP: f32 = 15.0;
const HEAT_CHS: &[&str] = &["heat flow", "heat absorbed", "heat rejected", "back-conduction heat flow"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThermTab {
    #[default]
    Schematic,
    Cycle,
}

struct Cache {
    key: (usize, usize, usize, usize, usize),
    /// temperature scale [°C]
    lo: f32,
    hi: f32,
    /// largest coolant flow rate [L/min], heat flow [W] and dissipation [W]
    q_max: f32,
    h_max: f32,
    p_max: f32,
    /// per thermal node: peak temperature over the run [°C]
    peak: Vec<f32>,
    /// fields of the run that have a place on the geometry (chips of the "in the 3D scene" row)
    scene: Vec<(&'static str, &'static str)>,
    /// Collision-separated fallback layout when source coordinates overlap or collapse.
    resolved_layout: Option<ThermLayout>,
}

pub struct ThermView {
    qs: QSel,
    pub flows: bool,
    pub heat: bool,
    pub labels: bool,
    pub values: bool,
    pub panel: bool,
    pub sel: Option<usize>,
    pub tab: ThermTab,
    ring_idx: usize,
    cycle_idx: usize,
    scale: ColorScaleCfg,
    cam: Cam,
    cache: Option<Cache>,
    /// moving dots of every component: phase [gaps]
    phase: Vec<f32>,
}

impl Default for ThermView {
    fn default() -> Self {
        ThermView {
            qs: QSel::default(),
            flows: true,
            heat: true,
            labels: true,
            values: true,
            panel: true,
            sel: None,
            tab: ThermTab::Schematic,
            ring_idx: 0,
            cycle_idx: 0,
            scale: ColorScaleCfg { global_range: true, ..ColorScaleCfg::default() },
            cam: Cam::default(),
            cache: None,
            phase: vec![],
        }
    }
}

fn has_refrig_curves(r: &CaseResult) -> bool {
    r.curves.iter().any(|c| c.domain == CurveDomain::Refrig)
}

fn has_refrig(r: &CaseResult) -> bool {
    has_refrig_curves(r) || r.therm.as_ref().is_some_and(|t| t.layout.comps.iter().any(|g| g.role.starts_with("ref_")))
}

fn all_rings(l: &ThermLayout) -> Vec<&[usize]> {
    if !l.rings.is_empty() {
        l.rings.iter().map(|v| v.as_slice()).collect()
    } else if !l.ring.is_empty() {
        vec![l.ring.as_slice()]
    } else {
        vec![]
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty()) || has_refrig_curves(r)
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    r.time_cow().into_owned()
}

/// Whether the case has a coolant ring (the Thermal view then opens by default).
pub fn has_loop(r: &CaseResult) -> bool {
    r.therm.as_ref().is_some_and(|t| !t.layout.rings.is_empty() || !t.layout.ring.is_empty())
}

fn ch(r: &CaseResult, g: &ThermGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    r.channel_at(i, k).map(|v| v as f32).filter(|v| v.is_finite())
}

fn ch_max(r: &CaseResult, g: &ThermGeo, name: &str) -> f32 {
    let Some(i) = g.ch.iter().find(|x| x.0 == name).map(|x| x.1) else { return 0.0 };
    if let Some(cs) = r.channel_summary(i)
        && cs.finite_count > 0
    {
        return cs.min.abs().max(cs.max.abs()) as f32;
    }
    let d = r.channel_cow(i);
    d.iter().fold(0.0f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m }) as f32
}

fn ch_temp_c(r: &CaseResult, g: &ThermGeo, name: &str, k: usize) -> Option<f32> {
    let i = g.ch.iter().find(|x| x.0 == name)?.1;
    let v = r.channel_at(i, k)? as f32;
    if !v.is_finite() {
        return None;
    }
    let unit = r.channels.get(i).map(|c| c.unit.as_str()).unwrap_or("");
    Some(if unit.contains("°C") { v } else { v - K0 })
}

fn comp_heat(r: &CaseResult, g: &ThermGeo, k: usize) -> Option<f32> {
    HEAT_CHS.iter().find_map(|n| ch(r, g, n, k))
}

fn comp_heat_max(r: &CaseResult, g: &ThermGeo) -> f32 {
    HEAT_CHS.iter().map(|n| ch_max(r, g, n)).fold(0.0, f32::max)
}

/// Temperature of a thermal node at a frame [°C].
fn net_c(tv: &ThermViz, k: usize, net: Option<usize>) -> Option<f32> {
    net.and_then(|n| tv.temp.get(k).and_then(|r| r.get(n))).map(|t| t - K0)
}

/// Every temperature the schematic shows at frame `k` [°C], with the name of its node or component: the
/// thermal nodes, and the recorded temperatures of pins without one (open, fluid and refrigerant pins).
fn shown_temps<'a>(r: &'a CaseResult, tv: &'a ThermViz, k: usize) -> impl Iterator<Item = (f32, &'a str)> + 'a {
    let nodes = tv.temp.get(k).into_iter().flatten().enumerate().filter_map(|(n, &t)| {
        Some((t - K0, tv.layout.nets.get(n).map_or("", |s| s.as_str()))).filter(|x| x.0.is_finite())
    });
    let pins = tv.layout.comps.iter().flat_map(move |g| {
        g.pins
            .iter()
            .filter(move |p| net_c(tv, k, p.net).is_none_or(|t| !t.is_finite()))
            .filter_map(move |p| pin_c(r, tv, g, &p.name, k).filter(|t| t.is_finite()).map(|t| (t, g.name.as_str())))
    });
    nodes.chain(pins)
}

/// Temperature at a pin [°C]: its node, or via `thermviz::pin_temp_channel` for open/fluid/refrigerant pins.
fn pin_c(r: &CaseResult, tv: &ThermViz, g: &ThermGeo, pin: &str, k: usize) -> Option<f32> {
    let p = g.pins.iter().find(|p| p.name == pin)?;
    net_c(tv, k, p.net).filter(|t| t.is_finite()).or_else(|| {
        let name = omp::thermviz::pin_temp_channel(&g.kind, pin)?;
        ch_temp_c(r, g, name, k)
    })
}

/// Temperature colormap on 0..1 (viridis, like every magnitude).
fn cm(t: f32) -> Color32 {
    let [r, g, b] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, t as f64);
    Color32::from_rgb(r, g, b)
}

fn ink(bg: Color32) -> Color32 {
    app_theme::contrast_ink(bg)
}

fn heat_arrow_col(dark: bool) -> Color32 {
    app_theme::domain_color(omp::library::Domain::Heat, dark)
}

/// Separates overlapping or coincident thermal schematic nodes so labels and boxes remain readable.
/// Also enforces minimum vertical separation between disconnected/parallel sub-networks.
/// Returns `None` when the original layout already has no overlapping bounding boxes or sub-networks.
fn resolve_overlapping_layout(src: &ThermLayout) -> Option<ThermLayout> {
    let n = src.comps.len();
    if n < 2 {
        return None;
    }
    let eff_half = |g: &ThermGeo| -> [f32; 2] {
        let lbl_half_w = (g.name.len() as f32 * 3.4).min(90.0);
        [
            (g.size[0].max(44.0) * 0.5).max(lbl_half_w),
            g.size[1].max(32.0) * 0.5,
        ]
    };
    let pad_x = 24.0_f32;
    let pad_y = 38.0_f32;
    let comp_gap_y = 48.0_f32;

    // Connected components over undirected links (used to separate parallel sub-networks cleanly).
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for l in &src.links {
        if l.a.0 < n && l.b.0 < n && l.a.0 != l.b.0 {
            nbrs[l.a.0].push(l.b.0);
            nbrs[l.b.0].push(l.a.0);
        }
    }
    let mut comp_id = vec![usize::MAX; n];
    let mut subgraphs: Vec<Vec<usize>> = Vec::new();
    let mut q = std::collections::VecDeque::new();
    for start in 0..n {
        if comp_id[start] != usize::MAX {
            continue;
        }
        let cid = subgraphs.len();
        let mut members = Vec::new();
        comp_id[start] = cid;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            members.push(u);
            for &v in &nbrs[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cid;
                    q.push_back(v);
                }
            }
        }
        subgraphs.push(members);
    }

    let mut has_overlap = false;
    let mut coincident_count = 0usize;
    for i in 0..n {
        let hi = eff_half(&src.comps[i]);
        let pi = src.comps[i].pos;
        for j in (i + 1)..n {
            let hj = eff_half(&src.comps[j]);
            let pj = src.comps[j].pos;
            let dx = (pj[0] - pi[0]).abs();
            let dy = (pj[1] - pi[1]).abs();
            if dx < 4.0 && dy < 4.0 {
                coincident_count += 1;
            }
            if dx < (hi[0] + hj[0] + pad_x) && dy < (hi[1] + hj[1] + pad_y) {
                has_overlap = true;
            }
        }
    }
    if !has_overlap && subgraphs.len() >= 2 {
        let mut boxes: Vec<[f32; 4]> = Vec::with_capacity(subgraphs.len());
        for sg in &subgraphs {
            let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &i in sg {
                let h = eff_half(&src.comps[i]);
                let p = src.comps[i].pos;
                x0 = x0.min(p[0] - h[0]);
                y0 = y0.min(p[1] - h[1] - 22.0);
                x1 = x1.max(p[0] + h[0]);
                y1 = y1.max(p[1] + h[1]);
            }
            boxes.push([x0, y0, x1, y1]);
        }
        for a in 0..boxes.len() {
            for b in (a + 1)..boxes.len() {
                let x_hit = boxes[a][0] - pad_x < boxes[b][2] && boxes[b][0] - pad_x < boxes[a][2];
                let y_hit = boxes[a][1] - comp_gap_y < boxes[b][3] && boxes[b][1] - comp_gap_y < boxes[a][3];
                if x_hit && y_hit {
                    has_overlap = true;
                }
            }
        }
    }
    if !has_overlap {
        return None;
    }

    let mut adj = src.clone();
    let orig_pos: Vec<[f32; 2]> = adj.comps.iter().map(|c| c.pos).collect();

    // If multiple nodes collapsed onto identical coordinates, seed a clean BFS/grid spread first.
    if coincident_count > 0 {
        let mut max_w = 80.0_f32;
        let mut max_h = 56.0_f32;
        for g in &adj.comps {
            max_w = max_w.max(g.size[0].max(44.0));
            max_h = max_h.max(g.size[1].max(32.0));
        }
        let mut depth: Vec<Option<usize>> = vec![None; n];
        let mut queue = std::collections::VecDeque::new();
        for start in 0..n {
            if depth[start].is_some() {
                continue;
            }
            // Start each connected component at a source/fixed node when available.
            let root = (start..n)
                .filter(|&i| depth[i].is_none())
                .min_by_key(|&i| {
                    let is_src = matches!(adj.comps[i].role.as_str(), "source" | "fixed" | "device");
                    (!is_src, nbrs[i].len(), i)
                })
                .unwrap_or(start);
            depth[root] = Some(0);
            queue.push_back(root);
            while let Some(u) = queue.pop_front() {
                let d = depth[u].unwrap_or(0);
                for &v in &nbrs[u] {
                    if depth[v].is_none() {
                        depth[v] = Some(d + 1);
                        queue.push_back(v);
                    }
                }
            }
        }
        let max_d = depth.iter().filter_map(|&d| d).max().unwrap_or(0);
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); max_d + 1];
        for (i, d) in depth.into_iter().enumerate() {
            rows[d.unwrap_or(0)].push(i);
        }
        // Sort each column deterministically by original Y then name.
        for col in &mut rows {
            col.sort_by(|&a, &b| {
                orig_pos[a][1]
                    .total_cmp(&orig_pos[b][1])
                    .then_with(|| adj.comps[a].name.cmp(&adj.comps[b].name))
            });
        }
        let step_x = max_w.min(260.0) + 64.0;
        let step_y = max_h + 72.0;
        for (cx_i, col) in rows.iter().enumerate() {
            let col_h = (col.len().saturating_sub(1) as f32) * step_y;
            for (ry_i, &ci) in col.iter().enumerate() {
                let nx = cx_i as f32 * step_x;
                let ny = (ry_i as f32) * step_y - col_h * 0.5;
                adj.comps[ci].pos = [nx, ny];
            }
        }
    }

    // Iterative AABB collision separation within each connected component (preserves row/column
    // layout while clearing wide nodes and labels without pushing across parallel sub-networks).
    for _iter in 0..64 {
        let mut moved = false;
        for i in 0..n {
            for j in (i + 1)..n {
                if comp_id[i] != comp_id[j] {
                    continue;
                }
                let hi = eff_half(&adj.comps[i]);
                let hj = eff_half(&adj.comps[j]);
                let mut dx = adj.comps[j].pos[0] - adj.comps[i].pos[0];
                let mut dy = adj.comps[j].pos[1] - adj.comps[i].pos[1];
                let min_x = hi[0] + hj[0] + pad_x;
                let min_y = hi[1] + hj[1] + pad_y;
                let ox = min_x - dx.abs();
                let oy = min_y - dy.abs();
                if ox > 0.0 && oy > 0.0 {
                    moved = true;
                    // Prefer vertical separation when nodes sit in close columns (or near-same X)
                    // so horizontal left-edge chains remain ordered and uncluttered.
                    if oy <= ox * 1.15 || dx.abs() < min_x * 0.45 {
                        let s = if dy < 0.0 { -1.0 } else { 1.0 };
                        if dy.abs() < 1e-3 {
                            dy = s;
                        }
                        let push = 0.5 * oy + 1.0;
                        adj.comps[i].pos[1] -= s * push;
                        adj.comps[j].pos[1] += s * push;
                    } else {
                        let s = if dx < 0.0 { -1.0 } else { 1.0 };
                        if dx.abs() < 1e-3 {
                            dx = s;
                        }
                        let push = 0.5 * ox + 1.0;
                        adj.comps[i].pos[0] -= s * push;
                        adj.comps[j].pos[0] += s * push;
                    }
                    let _ = (dx, dy);
                }
            }
        }
        if !moved {
            break;
        }
    }

    // Separate disconnected/parallel sub-networks cleanly top-to-bottom with guaranteed gap.
    if subgraphs.len() >= 2 {
        let mut order: Vec<(usize, f32)> = subgraphs
            .iter()
            .enumerate()
            .map(|(cid, sg)| {
                let mean_y = sg.iter().map(|&i| adj.comps[i].pos[1]).sum::<f32>() / sg.len().max(1) as f32;
                (cid, mean_y)
            })
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut prev_bottom = f32::NEG_INFINITY;
        let mut prev_x0 = f32::INFINITY;
        let mut prev_x1 = f32::NEG_INFINITY;
        for (cid, _) in order {
            let sg = &subgraphs[cid];
            let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &i in sg {
                let h = eff_half(&adj.comps[i]);
                let p = adj.comps[i].pos;
                x0 = x0.min(p[0] - h[0]);
                y0 = y0.min(p[1] - h[1] - 24.0);
                x1 = x1.max(p[0] + h[0]);
                y1 = y1.max(p[1] + h[1]);
            }
            let x_overlap = prev_x0 - pad_x < x1 && x0 - pad_x < prev_x1;
            if prev_bottom.is_finite() && x_overlap && y0 < prev_bottom + comp_gap_y {
                let shift_y = (prev_bottom + comp_gap_y) - y0;
                for &i in sg {
                    adj.comps[i].pos[1] += shift_y;
                }
                y1 += shift_y;
            }
            prev_bottom = prev_bottom.max(y1);
            prev_x0 = prev_x0.min(x0);
            prev_x1 = prev_x1.max(x1);
        }
    }

    // Shift component pins by the same displacement and rebuild clean link polylines.
    for i in 0..n {
        let dx = adj.comps[i].pos[0] - orig_pos[i][0];
        let dy = adj.comps[i].pos[1] - orig_pos[i][1];
        for p in &mut adj.comps[i].pins {
            p.pos[0] += dx;
            p.pos[1] += dy;
        }
    }
    for l in &mut adj.links {
        if let (Some(ca), Some(cb)) = (adj.comps.get(l.a.0), adj.comps.get(l.b.0))
            && let (Some(pa), Some(pb)) = (ca.pins.get(l.a.1), cb.pins.get(l.b.1))
        {
            let a = pa.pos;
            let b = pb.pos;
            if (a[0] - b[0]).abs() > 2.0 && (a[1] - b[1]).abs() > 2.0 {
                let mx = 0.5 * (a[0] + b[0]);
                l.pts = vec![a, [mx, a[1]], [mx, b[1]], b];
            } else {
                l.pts = vec![a, b];
            }
        }
    }

    // Recompute layout bounding box so Fit frames every separated node cleanly.
    let mut lo = [f32::INFINITY, f32::INFINITY];
    let mut hi = [f32::NEG_INFINITY, f32::NEG_INFINITY];
    for g in &adj.comps {
        let h = eff_half(g);
        lo[0] = lo[0].min(g.pos[0] - h[0]);
        lo[1] = lo[1].min(g.pos[1] - h[1] - 18.0);
        hi[0] = hi[0].max(g.pos[0] + h[0]);
        hi[1] = hi[1].max(g.pos[1] + h[1]);
        for p in &g.pins {
            lo[0] = lo[0].min(p.pos[0]);
            lo[1] = lo[1].min(p.pos[1]);
            hi[0] = hi[0].max(p.pos[0]);
            hi[1] = hi[1].max(p.pos[1]);
        }
    }
    if lo[0].is_finite() && hi[0].is_finite() {
        lo[0] -= 52.0;
        hi[0] += 48.0;
        lo[1] -= 28.0;
        hi[1] += 36.0;
        adj.lo = lo;
        adj.hi = hi;
    }
    Some(adj)
}

impl ThermView {
    /// Refits the camera and the plots; the selection and the checked quantities stay.
    pub fn reset_views(&mut self) {
        self.cam.fitted = false;
    }

    fn ensure_cache(&mut self, case: usize, r: &CaseResult, tv: &ThermViz) {
        let l = &tv.layout;
        let key = (case, tv.temp.len(), l.comps.len(), tv.temp.as_ptr() as usize, l.comps.as_ptr() as usize);
        if self.cache.as_ref().map(|c| c.key) == Some(key) {
            return;
        }
        let nn = l.nets.len();
        let mut peak = vec![f32::NEG_INFINITY; nn];
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        // only nodes that a pin sits on set the scale (an open fluid pin has no node)
        let mut used = vec![false; nn];
        for g in &l.comps {
            for p in &g.pins {
                if let Some(n) = p.net.filter(|n| *n < nn) {
                    used[n] = true;
                }
            }
        }
        for row in &tv.temp {
            for (n, t) in row.iter().enumerate() {
                if !used.get(n).copied().unwrap_or(false) {
                    continue;
                }
                let c = t - K0;
                lo = lo.min(c);
                hi = hi.max(c);
                if n < nn {
                    peak[n] = peak[n].max(c);
                }
            }
        }
        for k in 0..tv.temp.len() {
            for (t, _) in shown_temps(r, tv, k) {
                lo = lo.min(t);
                hi = hi.max(t);
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (lo, hi) = (20.0, 60.0);
        }
        // round the scale to whole degrees, at least 5 K wide
        let (mut lo, mut hi) = (lo.floor(), hi.ceil());
        if hi - lo < 5.0 {
            hi = lo + 5.0;
        }
        lo = lo.min(hi - 5.0);
        let q_max = l
            .comps
            .iter()
            .filter(|g| matches!(g.kind.as_str(), "th_flow" | "th_pump"))
            .map(|g| ch_max(r, g, "flow rate"))
            .fold(0.0, f32::max);
        let h_max = l
            .comps
            .iter()
            .filter(|g| {
                matches!(
                    g.role.as_str(),
                    "conduction"
                        | "convection"
                        | "radiation"
                        | "heat_pipe"
                        | "peltier"
                        | "ref_cond"
                        | "ref_evap"
                        | "ref_ihx"
                )
            })
            .map(|g| comp_heat_max(r, g))
            .fold(0.0, f32::max)
            .max(1e-9);
        let p_max = l
            .comps
            .iter()
            .map(|g| match g.role.as_str() {
                "device" => ch_max(r, g, "power"),
                "ref_comp" => ch_max(r, g, "shaft power"),
                _ => comp_heat_max(r, g),
            })
            .fold(0.0, f32::max)
            .max(1e-9);
        if self.sel.is_none() {
            // pick an active coolant loop first, otherwise the hottest component
            let rings = all_rings(l);
            let active_ring = rings
                .iter()
                .position(|ring| ring.iter().any(|c| ch_max(r, &l.comps[*c], "flow rate") > 1e-9))
                .or((!rings.is_empty()).then_some(0));
            if let Some(ri) = active_ring {
                self.ring_idx = ri;
                self.sel = rings[ri].first().copied();
            } else {
                let comp_peak = |g: &ThermGeo| -> f32 {
                    let pin_p = g
                        .pins
                        .iter()
                        .filter_map(|p| p.net.and_then(|n| peak.get(n).copied()))
                        .fold(f32::NEG_INFINITY, f32::max);
                    if pin_p.is_finite() {
                        return pin_p;
                    }
                    [
                        "temperature (°C)",
                        "temperature",
                        "hot node temperature",
                        "evaporator temperature",
                        "discharge temperature",
                    ]
                    .iter()
                    .filter_map(|n| g.ch.iter().find(|x| x.0 == *n))
                    .filter_map(|(_, idx)| {
                        let off = if r.channels.get(*idx).is_some_and(|c| c.unit.contains("°C")) { 0.0 } else { -K0 };
                        let d = r.channel_cow(*idx);
                        (!d.is_empty()).then(|| {
                            d.iter().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, |m, v| m.max(*v as f32 + off))
                        })
                    })
                    .fold(f32::NEG_INFINITY, f32::max)
                };
                self.sel = (0..l.comps.len())
                    .max_by(|a, b| {
                        comp_peak(&l.comps[*a])
                            .partial_cmp(&comp_peak(&l.comps[*b]))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .or((!l.comps.is_empty()).then_some(0));
            }
        }
        let scene = super::mech_view::scene_fields(r, &["temperature"]);
        let resolved_layout = resolve_overlapping_layout(l);
        self.cache = Some(Cache { key, lo, hi, q_max, h_max, p_max, peak, scene, resolved_layout });
        if self.phase.len() != l.comps.len() {
            self.phase = vec![0.0; l.comps.len()];
        }
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let has_therm = r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty());
        let refrig = has_refrig(r);
        if refrig && (!has_therm || self.tab == ThermTab::Cycle) {
            let loops = refrig_loop_names(r);
            if !loops.is_empty() {
                viewkit::section_header(ui, "Refrigerant loops", None);
                if self.cycle_idx >= loops.len() {
                    self.cycle_idx = 0;
                }
                for (i, nm) in loops.iter().enumerate() {
                    if ui.selectable_label(self.cycle_idx == i, nm).clicked() {
                        self.cycle_idx = i;
                    }
                }
            }
            if !has_therm {
                ui.label(RichText::new("p–h and T–s thermodynamic cycle diagrams with saturation domes, cycle state points, and loop KPIs.").small().weak());
                return;
            }
        }
        let Some(tv) = &r.therm else { return };
        let l = &tv.layout;
        let rings = all_rings(l);
        if !rings.is_empty() {
            for (ri, ring) in rings.iter().enumerate() {
                let title =
                    if rings.len() == 1 { "Coolant path".to_string() } else { format!("Coolant loop {}", ri + 1) };
                viewkit::section_header(ui, &title, None);
                for (i, c) in ring.iter().enumerate() {
                    let g = &l.comps[*c];
                    let txt = format!("{}. {} — {}", i + 1, g.name, if g.role == "pump" { "pump" } else { "line" });
                    if ui.selectable_label(self.sel == Some(*c), txt).clicked() {
                        self.sel = Some(*c);
                        self.ring_idx = ri;
                    }
                }
            }
        }
        ui.scope(|ui| self.qs.header(ui, "Components", l.comps.len())).response.on_hover_text(
            "Colors show temperature (click the colorbar to change colormap, per-frame/run-wide range, manual bounds or log scale).\nDots move along coolant pipes in the flow direction; arrows show heat flow (width ∝ √|Q|).\nClick a component and tick quantities to plot; drag to pan, scroll to zoom.",
        );
        if let Some(ci) = self.sel.filter(|c| *c < l.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, tv, ci));
        }
        self.qs.track(self.sel);
        self.qs.begin_tree(tv.temp.len().max(r.sample_count()));
        for (i, g) in l.comps.iter().enumerate() {
            if self.qs.node(ui, i, &format!("{} — {}", g.name, g.kind), self.sel == Some(i), &|| qtys(r, tv, i)) {
                self.sel = Some(i);
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = Some(ci);
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let egui_ctx = ui.ctx().clone();
        let has_therm = r.therm.as_ref().is_some_and(|t| !t.layout.comps.is_empty() && !t.temp.is_empty());
        let refrig = has_refrig(r);
        let init_is_cycle = refrig && (!has_therm || self.tab == ThermTab::Cycle);
        egui_ctx.data_mut(|d| d.insert_temp(egui::Id::unique("omp_thermal_is_cycle"), init_is_cycle));
        if !has_therm && !refrig {
            super::mech_view::not_recorded_state(
                ui,
                ui_icons::PHYS_THERMAL,
                "No thermal states recorded",
                "Add thermal masses, heat transfer paths, coolant loops or refrigerant components and run the study to inspect temperatures and heat flows.",
            );
            return;
        }
        let dark = ui.visuals().dark_mode;
        egui::Frame::new()
            .fill(app_theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                if refrig && has_therm {
                    ui.horizontal_wrapped(|ui| {
                        let tabs = [(ThermTab::Schematic, "Schematic"), (ThermTab::Cycle, "Refrigeration cycle")];
                        if viewkit::segmented(ui, &mut self.tab, &tabs) {
                            let is_cyc = self.tab == ThermTab::Cycle;
                            egui_ctx.data_mut(|d| d.insert_temp(egui::Id::unique("omp_thermal_is_cycle"), is_cyc));
                        }
                    });
                    ui.add_space(6.0);
                }
                if refrig && (!has_therm || self.tab == ThermTab::Cycle) {
                    self.refrig_panel(ui, r, k);
                    return;
                }
                self.show_schematic_dashboard(ui, case, r, k);
            });
    }

    fn show_schematic_dashboard(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(tv) = &r.therm else { return };
        self.ensure_cache(case, r, tv);
        let k = k.min(tv.temp.len() - 1);
        if let Some(ci) = self.sel.filter(|c| *c < tv.layout.comps.len()) {
            self.qs.ensure_defaults(ci, &qtys(r, tv, ci));
        }
        let Some(cache) = self.cache.take() else { return };
        let lay = cache.resolved_layout.as_ref().unwrap_or(&tv.layout);
        let rings = all_rings(lay);

        // dots move in real time, at a speed that follows the flow rate of the shown frame
        let dt = ui.ctx().input(|i| i.stable_dt).min(0.1);
        let q_max = cache.q_max.max(1e-9);
        let mut moving = false;
        for (ci, g) in lay.comps.iter().enumerate() {
            if !matches!(g.kind.as_str(), "th_flow" | "th_pump") {
                continue;
            }
            let q = ch(r, g, "flow rate", k).unwrap_or(0.0).max(0.0);
            if q > 1e-9 {
                moving = true;
                self.phase[ci] += dt * (0.25 + 2.2 * (q / q_max).powf(0.7));
                if self.phase[ci] > 1e4 {
                    self.phase[ci] = 0.0;
                }
            }
        }
        if moving && self.flows {
            ui.ctx().request_repaint();
        }
        let phase = self.phase.clone();
        let dark = ui.visuals().dark_mode;

        let ts = UnitSel::get(ui.ctx(), "°C");
        let qs_u = UnitSel::get(ui.ctx(), "L/min");
        let ws = UnitSel::get(ui.ctx(), "W");
        let ps = UnitSel::get(ui.ctx(), "Pa");

        // Precompute KPIs & heat breakdown at frame k
        let (mut t_min_c, mut t_max_c) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut hot_name = String::new();
        for (tc_v, name) in shown_temps(r, tv, k) {
            t_min_c = t_min_c.min(tc_v);
            if tc_v > t_max_c {
                t_max_c = tc_v;
                hot_name = name.to_string();
            }
        }
        let heat_gen: f32 = lay
            .comps
            .iter()
            .map(|g| {
                if g.role == "device" {
                    ch(r, g, "power", k).unwrap_or(0.0)
                } else if g.role == "source" {
                    ch(r, g, "heat flow", k).unwrap_or(0.0)
                } else {
                    0.0
                }
            })
            .sum();
        let coolant_q = rings.first().and_then(|rg| rg.first()).and_then(|c| ch(r, &lay.comps[*c], "flow rate", k));

        // Heat flow breakdown rows: (label, W, is_source)
        let mut heat_rows: Vec<(String, f64, bool)> = Vec::new();
        for g in &lay.comps {
            let (q_opt, is_src) = if g.role == "device" {
                (ch(r, g, "power", k), true)
            } else if g.role == "source" {
                (ch(r, g, "heat flow", k), true)
            } else if matches!(
                g.role.as_str(),
                "conduction" | "convection" | "radiation" | "heat_pipe" | "peltier" | "ref_cond" | "ref_evap" | "ref_ihx"
            ) {
                (comp_heat(r, g, k).or_else(|| ch(r, g, "heat transferred", k)), false)
            } else {
                (None, false)
            };
            if let Some(qv) = q_opt
                && qv.is_finite()
                && qv.abs() > 1e-6
            {
                heat_rows.push((g.name.clone(), qv as f64, is_src));
            }
        }
        heat_rows.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
        let peak_path_q = heat_rows.iter().filter(|r| !r.2).map(|r| r.1.abs()).fold(0.0_f64, f64::max);

        let dt_span = if t_min_c.is_finite() && t_max_c.is_finite() { (t_max_c - t_min_c) as f64 } else { f64::NAN };
        let dt_note = if dt_span.is_finite() {
            let (dv, du) = if ts.shown == "°F" { (dt_span * 1.8, "°F") } else { (dt_span, "K") };
            format!("ΔT {} {du}", fmt2(dv))
        } else {
            String::new()
        };
        let refrig_kpis = if has_refrig(r) { collect_refrig_kpis(r, "", k, &ts, &ps, &ws) } else { vec![] };

        let timed = r.kind == omp::model::StudyKind::Transient;
        let now = |a: &'static str, b: &'static str| if timed { a } else { b };
        let mut kpis: Vec<viewkit::KpiItem<'_>> = vec![
            {
                let v = if t_max_c.is_finite() { fmt2(ts.v(t_max_c as f64)) } else { "–".into() };
                let item = viewkit::KpiItem::new(now("Max temperature now", "Max temperature"), v, &ts.shown);
                if !hot_name.is_empty() { item.with_note(&hot_name, None) } else { item }
            },
            {
                let v = if t_min_c.is_finite() { fmt2(ts.v(t_min_c as f64)) } else { "–".into() };
                let item = viewkit::KpiItem::new(now("Min temperature now", "Min temperature"), v, &ts.shown);
                if !dt_note.is_empty() { item.with_note(&dt_note, None) } else { item }
            },
            viewkit::KpiItem::new(now("Heat load now", "Heat load"), fmt2(ws.v(heat_gen as f64)), &ws.shown),
        ];
        if let Some(q) = coolant_q {
            kpis.push(viewkit::KpiItem::new(now("Coolant flow now", "Coolant flow"), fmt2(qs_u.v(q as f64)), &qs_u.shown));
        } else if peak_path_q > 1e-6 {
            kpis.push(viewkit::KpiItem::new(now("Largest heat flow now", "Largest heat flow"), fmt2(ws.v(peak_path_q)), &ws.shown));
        }
        for (lbl, val) in refrig_kpis.iter().take(2) {
            kpis.push(viewkit::KpiItem::new(lbl.as_str(), val.clone(), ""));
        }

        // Color scale range in displayed temperature units (global, per-frame, or manual)
        let (frame_lo_c, frame_hi_c) = if !self.scale.global_range && !self.scale.manual {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for (t, _) in shown_temps(r, tv, k) {
                lo = lo.min(t);
                hi = hi.max(t);
            }
            if lo.is_finite() && hi.is_finite() {
                let lo = lo.floor();
                let hi = hi.ceil().max(lo + 5.0);
                (lo, hi)
            } else {
                (cache.lo, cache.hi)
            }
        } else {
            (cache.lo, cache.hi)
        };
        let (auto_lo_u, auto_hi_u) = (ts.v(frame_lo_c as f64) as f32, ts.v(frame_hi_c as f64) as f32);
        let (lo_u, hi_u) = if self.scale.manual
            && self.scale.min.is_finite()
            && self.scale.max.is_finite()
            && self.scale.min < self.scale.max
        {
            (self.scale.min as f32, self.scale.max as f32)
        } else {
            (auto_lo_u, auto_hi_u)
        };
        let log_scale = self.scale.log_scale && lo_u > 0.0 && hi_u > 0.0;
        let scale_cfg = self.scale;
        let eval_color_u = move |vu: f32| -> Color32 {
            let t01 = if log_scale {
                let l0 = lo_u.max(1e-30).log10();
                let l1 = hi_u.max(lo_u * 1.01).max(1e-30).log10();
                ((vu.max(1e-30).log10() - l0) / (l1 - l0).max(1e-9)).clamp(0.0, 1.0)
            } else {
                ((vu - lo_u) / (hi_u - lo_u).max(1e-9)).clamp(0.0, 1.0)
            };
            if scale_cfg.auto_cmap {
                cm(t01)
            } else {
                let c = scale_cfg.cmap.eval(t01 as f64);
                Color32::from_rgb(c[0], c[1], c[2])
            }
        };

        let title_str = state_title(r, k);
        let sum_str = summary(r, tv, k, &ts, &qs_u, &ws);
        let well_r = CornerRadius::same(app_theme::r_sm());
        let well_border = app_theme::border_subtle(dark);
        let egui_ctx = ui.ctx().clone();
        let show_schematic = viewer_layout::is_visible(&egui_ctx, "thermal", "schematic", true);
        let show_breakdown = viewer_layout::is_visible(&egui_ctx, "thermal", "breakdown", true);
        let show_coolant = viewer_layout::is_visible(&egui_ctx, "thermal", "coolant", true);
        let show_plots = viewer_layout::is_visible(&egui_ctx, "thermal", "plots", true);
        self.panel = show_plots;

        let draw_schematic = |this: &mut Self, ui: &mut egui::Ui, card_w: f32, canvas_h: f32| {
            ui.vertical(|ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                viewkit::viz_card_with(
                    ui,
                    "Thermal network",
                    Some(&title_str),
                    this,
                    |ui, this| {
                        if viewkit::fit_button(ui).on_hover_text("Fit the schematic to the view (or double-click)").clicked() {
                            this.cam.fitted = false;
                        }
                        viewkit::toggle_chip(ui, &mut this.labels, "Labels", "Names of the parts");
                        ui.add_enabled_ui(this.labels, |ui| {
                            viewkit::toggle_chip(ui, &mut this.values, "Values", "Temperature, flow rate and heat flow next to the parts");
                        });
                        viewkit::toggle_chip(ui, &mut this.heat, "Heat", "Arrows on heat transfer paths, width ∝ √|Q|");
                        viewkit::toggle_chip(ui, &mut this.flows, "Flows", "Dots moving along the pipes at a speed that follows the flow rate; pump impellers spin");
                        if viewkit::toggle_chip(ui, &mut this.panel, "Plots", "Temperature profile around the coolant ring and the plots of the checked quantities").changed() {
                            viewer_layout::set_visible(&egui_ctx, "thermal", "plots", this.panel);
                        }
                    },
                    |ui, this| {
                        let inner_w = ui.available_width().max(200.0);
                        let (resp, painter) =
                            ui.allocate_painter(Vec2::new(inner_w, canvas_h.max(220.0)), Sense::click_and_drag());
                        let rect = resp.rect;
                        let (bg, tc, wall) = theme(dark);
                        painter.rect_filled(rect, well_r, bg);
                        painter.rect_stroke(rect, well_r, Stroke::new(1.0, well_border), StrokeKind::Inside);

                        // Measure bottom-left flow/heat legend pill and right colorbar zone before fitting and label placement.
                        let g_heat = painter.layout_no_wrap(
                            "heat flow (width ∝ √|Q|)".into(),
                            FontId::proportional(app_theme::FONT_MIN),
                            tc,
                        );
                        let g_cool = (!rings.is_empty()).then(|| {
                            painter.layout_no_wrap(
                                "coolant flow (speed ∝ flow rate)".into(),
                                FontId::proportional(app_theme::FONT_MIN),
                                tc,
                            )
                        });
                        let leg_w = g_heat.size().x.max(g_cool.as_ref().map_or(0.0, |g| g.size().x)) + 34.0;
                        let leg_h = if g_cool.is_some() { 38.0 } else { 22.0 };
                        let leg_pill = Rect::from_min_size(
                            Pos2::new(rect.left() + 8.0, rect.bottom() - leg_h - 8.0),
                            Vec2::new(leg_w, leg_h),
                        );
                        let cbar_rect = Rect::from_min_max(
                            Pos2::new(rect.right() - 102.0, rect.top() + 8.0),
                            Pos2::new(rect.right() - 4.0, rect.bottom() - 8.0),
                        );

                        this.cam.handle_padded(ui, &resp, lay.lo, lay.hi, 18.0, 108.0, 22.0, leg_h + 22.0);
                        let (zoom, pan, origin) = (this.cam.zoom, this.cam.pan, rect.min);
                        let to = move |p: [f32; 2]| -> Pos2 { origin + pan + Vec2::new(p[0], p[1]) * zoom };
                        let painter = painter.with_clip_rect(rect);
                        let pointer = resp.hover_pos();
                        let zs = zoom.sqrt();
                        let small = FontId::proportional((10.5 * zs).clamp(app_theme::FONT_MIN, 13.0));
                        let font = FontId::proportional((11.5 * zs).clamp(11.0, 15.0));
                        let col_of = |t_c: Option<f32>| {
                            t_c.map(|tc_val| eval_color_u(ts.v(tc_val as f64) as f32))
                                .unwrap_or(wall.gamma_multiply(0.6))
                        };
                        let flow_q = |ci: usize| ch(r, &lay.comps[ci], "flow rate", k).unwrap_or(0.0).max(0.0);
                        let mut tips: Vec<(f32, String)> = vec![];

                        // Heat-interface connections
                        for l in &lay.links {
                            let pts: Vec<Pos2> = l.pts.iter().map(|p| to(*p)).collect();
                            let t = net_c(tv, k, l.net);
                            let base = col_of(t);
                            let stream = l.stream.map(|(c, out)| (c, out, flow_q(c)));
                            let flowing = stream.is_some_and(|s| s.2 > 1e-9);
                            let w = if flowing {
                                (3.0 + 4.5 * (stream.unwrap().2 / q_max).sqrt()) * zs.min(1.6)
                            } else {
                                (2.0 * zs).max(1.2)
                            };
                            if flowing {
                                painter.add(Shape::line(pts.clone(), Stroke::new(w + 2.5, wall.gamma_multiply(0.55))));
                            }
                            painter.add(Shape::line(pts.clone(), Stroke::new(w, base)));
                            if let (true, Some((c, is_out, _))) = (this.flows && flowing, stream) {
                                let flow_at_start = l.a.0 == c;
                                let rev = flow_at_start != is_out;
                                dots(
                                    &painter,
                                    &pts,
                                    phase[c],
                                    (DOT_GAP * zoom).max(11.0),
                                    rev,
                                    (1.4 + 1.2 * (stream.unwrap().2 / q_max).sqrt()) * zs,
                                    ink(base),
                                );
                            }
                            let d = poly_dist(pointer.unwrap_or(Pos2::new(-1e5, -1e5)), &pts);
                            if d < 6.0 {
                                let nm = l.net.and_then(|n| lay.nets.get(n)).cloned().unwrap_or_default();
                                let t_str = t.map(|v| format!("{} {}", fmt2(ts.v(v as f64)), ts.shown)).unwrap_or_default();
                                let mut s = format!(
                                    "{}.{} – {}.{}\nnode {nm}: {t_str}",
                                    lay.comps[l.a.0].name,
                                    lay.comps[l.a.0].pins[l.a.1].name,
                                    lay.comps[l.b.0].name,
                                    lay.comps[l.b.0].pins[l.b.1].name
                                );
                                if let Some((c, _, q)) = stream {
                                    s += &format!(
                                        "\ncoolant flow {} {} ({})",
                                        fmt2(qs_u.v(q as f64)),
                                        qs_u.shown,
                                        lay.comps[c].name
                                    );
                                }
                                tips.push((d + 4.0, s));
                            }
                        }

                        // Components
                        let ctx = Ctx {
                            p: &painter,
                            zoom,
                            dark,
                            tc,
                            wall,
                            font: font.clone(),
                            small: small.clone(),
                            ts: &ts,
                            qs: &qs_u,
                            ws: &ws,
                            ps: &ps,
                        };
                        let mut hit: Option<(usize, f32)> = None;
                        let mut pending_labels: Vec<(Rect, String)> = Vec::new();
                        let mut occupied_boxes: Vec<Rect> = Vec::with_capacity(lay.comps.len() * 2 + 2);
                        occupied_boxes.push(leg_pill.expand(4.0));
                        occupied_boxes.push(cbar_rect);
                        for (ci, g) in lay.comps.iter().enumerate() {
                            draw_comp(&ctx, r, tv, &cache, ci, g, k, &to, phase[ci], this.flows, this.heat, &col_of);
                            let c = to(g.pos);
                            let box_ = Rect::from_center_size(c, Vec2::new(g.size[0], g.size[1]) * zoom);
                            occupied_boxes.push(box_.expand(1.5));
                            if this.sel == Some(ci) {
                                painter.rect_stroke(
                                    box_.expand(2.0),
                                    CornerRadius::same(6),
                                    Stroke::new(1.8, app_theme::iface_active(dark)),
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
                            if this.labels {
                                let path = matches!(
                                    g.role.as_str(),
                                    "conduction" | "convection" | "radiation" | "heat_pipe" | "peltier" | "ref_valve" | "ref_ihx"
                                );
                                let mut t = if path && this.values { String::new() } else { g.name.clone() };
                                if this.values {
                                    t += &value_text(r, tv, g, k, &ts, &qs_u, &ws, &ps);
                                    if path {
                                        t = t.trim_start().to_string();
                                    }
                                }
                                if !t.is_empty() {
                                    pending_labels.push((box_, t));
                                }
                            }
                        }
                        // Second pass: place labels with collision avoidance against node boxes, colorbar, legend pill, and earlier labels.
                        let label_bounds = Rect::from_min_max(
                            Pos2::new(rect.left() + 4.0, rect.top() + 4.0),
                            Pos2::new(
                                (rect.right() - 106.0).max(rect.left() + 60.0),
                                (rect.bottom() - 4.0).max(rect.top() + 24.0),
                            ),
                        );
                        for (box_, t) in pending_labels {
                            let gl = painter.layout_no_wrap(t, small.clone(), tc);
                            let sz = gl.size();
                            let row_h = sz.y + 5.0;
                            let cx = box_.center().x;
                            let candidates = [
                                Align2::CENTER_BOTTOM.anchor_size(Pos2::new(cx, box_.top() - 3.0), sz),
                                Align2::CENTER_TOP.anchor_size(Pos2::new(cx, box_.bottom() + 3.0), sz),
                                Align2::CENTER_BOTTOM.anchor_size(Pos2::new(cx, box_.top() - 3.0 - row_h), sz),
                                Align2::CENTER_TOP.anchor_size(Pos2::new(cx, box_.bottom() + 3.0 + row_h), sz),
                                Align2::CENTER_BOTTOM.anchor_size(Pos2::new(cx, box_.top() - 3.0 - 2.0 * row_h), sz),
                                Align2::CENTER_TOP.anchor_size(Pos2::new(cx, box_.bottom() + 3.0 + 2.0 * row_h), sz),
                                Align2::RIGHT_CENTER.anchor_size(Pos2::new(box_.left() - 4.0, box_.center().y), sz),
                                Align2::LEFT_CENTER.anchor_size(Pos2::new(box_.right() + 4.0, box_.center().y), sz),
                            ];
                            let overlap_area = |r: Rect| -> f32 {
                                occupied_boxes
                                    .iter()
                                    .map(|o| {
                                        let i = r.intersect(*o);
                                        if i.width() > 0.0 && i.height() > 0.0 {
                                            i.width() * i.height()
                                        } else {
                                            0.0
                                        }
                                    })
                                    .sum()
                            };
                            let oob_penalty = |r: Rect| -> f32 {
                                let dl = (label_bounds.left() - r.left()).max(0.0);
                                let dr = (r.right() - label_bounds.right()).max(0.0);
                                let dt = (label_bounds.top() - r.top()).max(0.0);
                                let db = (r.bottom() - label_bounds.bottom()).max(0.0);
                                (dl + dr + dt + db) * 200.0
                            };
                            let mut best = candidates[0];
                            let mut best_ov = f32::INFINITY;
                            for cand in candidates {
                                let padded = cand.expand(2.0);
                                let ov = overlap_area(padded) + oob_penalty(padded);
                                if ov < best_ov {
                                    best_ov = ov;
                                    best = cand;
                                    if ov == 0.0 {
                                        break;
                                    }
                                }
                            }
                            let max_x = (label_bounds.right() - sz.x).max(label_bounds.left());
                            let max_y = (label_bounds.bottom() - sz.y).max(label_bounds.top());
                            best = Rect::from_min_size(
                                Pos2::new(
                                    best.left().clamp(label_bounds.left(), max_x),
                                    best.top().clamp(label_bounds.top(), max_y),
                                ),
                                sz,
                            );
                            occupied_boxes.push(best.expand(2.0));
                            painter.rect_filled(best.expand(2.0), CornerRadius::same(3), app_theme::scrim_fill(dark));
                            painter.galley(best.min, gl, tc);
                        }
                        if let Some((ci, _)) = hit {
                            let g = &lay.comps[ci];
                            let mut s = format!("{}  ({})", g.name, g.kind);
                            for pin in &g.pins {
                                if let Some(t) = pin_c(r, tv, g, &pin.name, k) {
                                    s += &format!("\n{} temperature: {} {}", pin.name, fmt2(ts.v(t as f64)), ts.shown);
                                }
                            }
                            let mut ch_lines: Vec<String> = vec![];
                            for (n, i) in &g.ch {
                                if n.contains("temperature") && !n.contains("(°C)") && r.channels[*i].unit == "K" {
                                    continue;
                                }
                                if let Some(v) = r.channel_at(*i, k) {
                                    let u = &r.channels[*i].unit;
                                    if u == "K" && n.contains("temperature") {
                                        ch_lines.push(format!("{n}: {} {}", fmt2(ts.v(v - K0 as f64)), ts.shown));
                                    } else if u == "°C" {
                                        ch_lines.push(format!("{n}: {} {}", fmt2(ts.v(v)), ts.shown));
                                    } else {
                                        let us = UnitSel::get(ui.ctx(), u);
                                        ch_lines.push(format!("{n}: {} {}", fmt2(us.v(v)), us.shown));
                                    }
                                }
                            }
                            let total_ch = ch_lines.len();
                            for line in ch_lines.into_iter().take(14) {
                                s += &format!("\n{line}");
                            }
                            if total_ch > 14 {
                                s += &format!("\n… +{} more", total_ch - 14);
                            }
                            tips.push((0.0, s));
                            if resp.clicked() {
                                this.sel = Some(ci);
                                if let Some(ri) = rings.iter().position(|ring| ring.contains(&ci)) {
                                    this.ring_idx = ri;
                                }
                            }
                        } else if resp.clicked() && tips.is_empty() {
                            this.sel = None;
                        }

                        // Interactive temperature colorbar legend
                        let leg_title = if log_scale { format!("{} (log)", ts.shown) } else { ts.shown.clone() };
                        viewkit::legend_interactive(
                            ui,
                            &painter,
                            rect,
                            ui.scope_id().with("therm_temp_legend"),
                            &leg_title,
                            lo_u,
                            hi_u,
                            &mut this.scale,
                            &eval_color_u,
                        );

                        // Paint compact flow/heat legend pill at bottom-left (measured before label placement)
                        painter.rect_filled(leg_pill, CornerRadius::same(app_theme::R_SM), app_theme::scrim_fill(dark));
                        painter.rect_stroke(
                            leg_pill,
                            CornerRadius::same(app_theme::R_SM),
                            Stroke::new(1.0, app_theme::popover_stroke(dark)),
                            StrokeKind::Inside,
                        );
                        if let Some(gc) = g_cool {
                            let ly = leg_pill.top() + 10.0;
                            painter.circle_filled(Pos2::new(leg_pill.left() + 14.0, ly), 3.0, tc);
                            painter.galley(Pos2::new(leg_pill.left() + 26.0, ly - gc.size().y * 0.5), gc, tc);
                        }
                        let hy = leg_pill.bottom() - 10.0;
                        arrow(
                            &painter,
                            Pos2::new(leg_pill.left() + 7.0, hy),
                            Pos2::new(leg_pill.left() + 21.0, hy),
                            heat_arrow_col(dark),
                            2.0,
                            7.0,
                        );
                        painter.galley(Pos2::new(leg_pill.left() + 26.0, hy - g_heat.size().y * 0.5), g_heat, tc);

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

        let draw_heat_breakdown = |ui: &mut egui::Ui, card_w: f32, body_h: f32| {
            ui.vertical(|ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                viewkit::viz_card(
                    ui,
                    "Heat flow breakdown",
                    Some(&ws.shown),
                    |ui| {
                        ui.label(RichText::new("Current frame").small().weak()).on_hover_text(&sum_str);
                    },
                    |ui| {
                        let inner_w = ui.available_width().max(160.0);
                        let (resp, p) = ui.allocate_painter(Vec2::new(inner_w, body_h.max(180.0)), Sense::hover());
                        let rect = resp.rect;
                        p.rect_filled(rect, well_r, app_theme::canvas_fill(dark));
                        p.rect_stroke(rect, well_r, Stroke::new(1.0, well_border), StrokeKind::Inside);
                        let p = p.with_clip_rect(rect);
                        let tc = app_theme::ink_primary(dark);
                        let muted = app_theme::ink_muted(dark);
                        let f_min = FontId::proportional(app_theme::FONT_MIN);
                        let f_mono = FontId::monospace(app_theme::FONT_MIN);

                        if heat_rows.is_empty() {
                            p.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                "No active heat flows at this frame",
                                f_min,
                                muted,
                            );
                            return;
                        }
                        let max_rows = (((rect.height() - 16.0) / 26.0).floor() as usize).clamp(3, 12);
                        let shown = &heat_rows[..heat_rows.len().min(max_rows)];
                        let q_scale = shown.iter().map(|r| r.1.abs()).fold(1e-9_f64, f64::max);
                        let label_w = (rect.width() * 0.36).clamp(76.0, 148.0);
                        let val_w = 68.0;
                        let bar_x0 = rect.left() + 8.0 + label_w + 6.0;
                        let bar_max_w = (rect.right() - 8.0 - val_w - bar_x0).max(28.0);
                        let pitch = ((rect.height() - 14.0) / shown.len() as f32).clamp(20.0, 32.0);
                        let bar_h = (pitch * 0.48).clamp(8.0, 14.0);
                        let pointer = resp.hover_pos();
                        let mut hover_txt: Option<String> = None;

                        for (idx, (name, q_w, is_src)) in shown.iter().enumerate() {
                            let row_y = rect.top() + 8.0 + idx as f32 * pitch;
                            let cy = row_y + pitch * 0.5;
                            let row_rect = Rect::from_min_size(Pos2::new(rect.left() + 4.0, row_y), Vec2::new(rect.width() - 8.0, pitch));
                            if let Some(pos) = pointer
                                && row_rect.contains(pos)
                            {
                                p.rect_filled(row_rect, CornerRadius::same(app_theme::r_sm()), app_theme::hover_fill(dark));
                                hover_txt = Some(format!(
                                    "{name}\n{} ({})",
                                    fmt_unit(ws.v(*q_w), &ws.shown),
                                    if *is_src { "heat source / dissipation" } else { "heat transfer path" }
                                ));
                            }
                            let short_name = if name.chars().count() > 18 {
                                format!("{}…", name.chars().take(17).collect::<String>())
                            } else {
                                name.clone()
                            };
                            p.text(Pos2::new(rect.left() + 8.0, cy), Align2::LEFT_CENTER, short_name, f_min.clone(), tc);
                            let track = Rect::from_min_size(Pos2::new(bar_x0, cy - bar_h * 0.5), Vec2::new(bar_max_w, bar_h));
                            p.rect_filled(track, CornerRadius::same(2), app_theme::well_fill(dark));
                            let frac = (q_w.abs() / q_scale).clamp(0.0, 1.0) as f32;
                            let col = if *is_src {
                                heat_arrow_col(dark)
                            } else if *q_w >= 0.0 {
                                viewkit::pal_for(0, dark)
                            } else {
                                viewkit::pal_for(2, dark)
                            };
                            let fill_w = (bar_max_w * frac).max(2.0);
                            p.rect_filled(
                                Rect::from_min_size(track.min, Vec2::new(fill_w, bar_h)),
                                CornerRadius::same(2),
                                col,
                            );
                            p.text(
                                Pos2::new(rect.right() - 8.0, cy),
                                Align2::RIGHT_CENTER,
                                fmt2(ws.v(*q_w)),
                                f_mono.clone(),
                                tc,
                            );
                        }
                        if let (Some(pos), Some(txt)) = (pointer, hover_txt) {
                            tip(&p, rect, pos, &txt, dark);
                        }
                    },
                );
            });
        };

        egui::ScrollArea::vertical()
            .id_salt("therm_dash_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let avail_w = (ui.available_width() - 2.0).max(240.0);
                let avail_h = ui.available_height().max(480.0);

                // Top KPI strip
                viewkit::kpi_strip(ui, &kpis);
                if !cache.scene.is_empty() {
                    ui.add_space(4.0);
                    viewkit::in_3d_row(ui, &cache.scene);
                }
                ui.add_space(4.0);

                // Row 1: Thermal network schematic | Heat flow breakdown
                let gap = 10.0;
                let base_r1 = if avail_w >= 760.0 { (avail_h * 0.46).clamp(260.0, 400.0) } else { 290.0 };
                let row1_h = viewer_layout::scaled_height(&egui_ctx, "thermal", "row1", base_r1, 200.0, 720.0);

                viewer_layout::split_horizontal(
                    ui,
                    "thermal",
                    "row1",
                    avail_w,
                    760.0,
                    0.62,
                    260.0,
                    220.0,
                    show_schematic,
                    show_breakdown,
                    |ui, wl| draw_schematic(self, ui, wl, row1_h),
                    |ui, wr| draw_heat_breakdown(ui, wr, row1_h),
                );
                if show_schematic || show_breakdown {
                    viewer_layout::resize_height_handle(ui, "thermal", "row1", row1_h, base_r1, 200.0, 720.0);
                }

                // Row 2: Coolant loop profile | Checked temperatures/quantities
                if show_plots || (show_coolant && !rings.is_empty()) {
                    ui.add_space(gap);
                    let base_bot = (avail_h * 0.34).clamp(210.0, 290.0);
                    let bot_h = viewer_layout::scaled_height(&egui_ctx, "thermal", "row2", base_bot, 180.0, 640.0);
                    self.graph_panel(ui, r, tv, &cache, k, avail_w, bot_h, show_coolant, show_plots);
                    viewer_layout::resize_height_handle(ui, "thermal", "row2", bot_h, base_bot, 180.0, 640.0);
                }
            });

        self.cache = Some(cache);
    }

    /// Temperature profile around the coolant ring and the plots of the selected component.
    #[allow(clippy::too_many_arguments)]
    fn graph_panel(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        tv: &ThermViz,
        cache: &Cache,
        k: usize,
        avail_w: f32,
        h: f32,
        show_coolant: bool,
        show_plots: bool,
    ) {
        let lay = &tv.layout;
        let dark = ui.visuals().dark_mode;
        let rings = all_rings(lay);
        if !rings.is_empty() && self.ring_idx >= rings.len() {
            self.ring_idx = 0;
        }
        let cur_ring = rings.get(self.ring_idx).copied().unwrap_or(&[]);
        let ring_nets = ring_nets_for(tv, cur_ring);
        let has_prof = ring_nets.len() > 1;
        let t_cow = r.time_cow();
        let t: &[f64] = &t_cow;

        let draw_prof = |ui: &mut egui::Ui, ring_idx: &mut usize, card_w: f32, body_h: f32| {
            ui.vertical(|ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                let q = cur_ring.first().and_then(|c| ch(r, &lay.comps[*c], "flow rate", k)).unwrap_or(0.0);
                let temps: Vec<f32> = ring_nets.iter().map(|n| net_c(tv, k, Some(*n)).unwrap_or(0.0)).collect();
                let dtl = temps.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
                    - temps.iter().cloned().fold(f32::INFINITY, f32::min);
                let ys = viewkit::UnitSel::get(ui.ctx(), "°C");
                let qs_u = viewkit::UnitSel::get(ui.ctx(), "L/min");
                let (dt_val, dt_unit) = if ys.shown == "°F" { (dtl as f64 * 1.8, "°F") } else { (dtl as f64, "K") };
                let loop_meta = format!("{} {} · ΔT {} {dt_unit}", fmt2(qs_u.v(q as f64)), qs_u.shown, fmt2(dt_val));
                viewkit::chart_card_with(
                    ui,
                    "Coolant loop profile",
                    Some(&ys.shown),
                    ring_idx,
                    |ui, ring_idx| {
                        ui.label(RichText::new(&loop_meta).small().weak());
                        if rings.len() > 1 {
                            for ri in (0..rings.len()).rev() {
                                if ui.selectable_label(*ring_idx == ri, format!("L{}", ri + 1)).clicked() {
                                    *ring_idx = ri;
                                }
                            }
                        }
                    },
                    |ui, ring_idx| {
                        let inner_w = ui.available_width().max(180.0);
                        let names: Vec<String> =
                            ring_nets.iter().map(|n| lay.nets.get(*n).cloned().unwrap_or_default()).collect();
                        let nm: Vec<String> = names
                            .iter()
                            .map(|n| {
                                if n.chars().count() > 9 {
                                    format!("{}…", n.chars().take(8).collect::<String>())
                                } else {
                                    n.clone()
                                }
                            })
                            .collect();
                        let now: Vec<[f64; 2]> =
                            temps.iter().enumerate().map(|(i, v)| [i as f64, ys.v(*v as f64)]).collect();
                        let peak: Vec<[f64; 2]> = ring_nets
                            .iter()
                            .enumerate()
                            .map(|(i, n)| [i as f64, ys.v(cache.peak.get(*n).copied().unwrap_or(0.0) as f64)])
                            .collect();
                        let t0: Vec<[f64; 2]> = ring_nets
                            .iter()
                            .enumerate()
                            .map(|(i, n)| [i as f64, ys.v(net_c(tv, 0, Some(*n)).unwrap_or(0.0) as f64)])
                            .collect();
                        let n_pts = names.len() as f64;
                        let n_nodes = names.len();
                        let start_col = app_theme::ink_muted(dark);
                        let peak_col = viewkit::pal_for(1, dark);
                        let now_col = viewkit::pal_for(0, dark);
                        let resp = viewkit::with_legend(
                            ui,
                            viewkit::plot(("therm_profile", *ring_idx, &ys.shown)).width(inner_w).height(body_h),
                        )
                        .default_x_bounds(-0.5, n_pts - 0.5)
                        .x_axis_formatter(|_, _| String::new())
                        .x_grid_spacer(move |_| {
                            (0..n_nodes).map(|i| egui_plot::GridMark { value: i as f64, step_size: 1.0 }).collect()
                        })
                        .show(ui, |pu| {
                            pu.line(
                                Line::new("start of the run", PlotPoints::from(t0))
                                    .color(start_col)
                                    .style(LineStyle::dashed_dense())
                                    .allow_hover(false),
                            );
                            pu.line(
                                Line::new("peak over the run", PlotPoints::from(peak.clone()))
                                    .color(peak_col)
                                    .style(LineStyle::dashed_loose())
                                    .allow_hover(false),
                            );
                            let tf_ring = viewkit::TimeFormat::for_span(
                                t.first().copied().unwrap_or(0.0),
                                t.last().copied().unwrap_or(0.0),
                                t.len(),
                            );
                            pu.line(
                                Line::new(
                                    format!("t = {}", tf_ring.fmt_with_unit(t.get(k).copied().unwrap_or(0.0))),
                                    PlotPoints::from(now.clone()),
                                )
                                .color(now_col)
                                .width(2.2)
                                .allow_hover(false),
                            );
                            pu.points(
                                Points::new("", PlotPoints::from(now.clone()))
                                    .color(now_col)
                                    .radius(3.5)
                                    .filled(true)
                                    .allow_hover(false),
                            );
                            for (i, nme) in nm.iter().enumerate() {
                                pu.text(
                                    egui_plot::Text::new(
                                        "",
                                        egui_plot::PlotPoint::new(i as f64, now[i][1]),
                                        RichText::new(nme.clone()).small(),
                                    )
                                    .anchor(Align2::CENTER_BOTTOM)
                                    .allow_hover(false),
                                );
                            }
                        });
                        let frame = *resp.transform.frame();
                        if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p)) {
                            let x = resp.transform.value_from_position(p).x;
                            let i = (x.round().max(0.0) as usize).min(names.len() - 1);
                            let painter = ui.painter_at(frame);
                            let px = resp.transform.position_from_point_x(i as f64);
                            let xhair = app_theme::border_strong(dark);
                            painter.line_segment(
                                [Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())],
                                Stroke::new(1.0, xhair),
                            );
                            let un = &ys.shown;
                            let s = format!(
                                "{}\nnow {} {un}\npeak {} {un}\nstart {} {un}",
                                names[i],
                                fmt2(now[i][1]),
                                fmt2(peak[i][1]),
                                fmt2(ys.v(tv.temp[0].get(ring_nets[i]).map(|t| (t - K0) as f64).unwrap_or(0.0)))
                            );
                            tip(&painter, frame, p, &s, dark);
                        }
                        viewkit::axis_chips(ui, &resp.response, &resp.transform, None, Some(("", "°C")));
                    },
                );
            });
        };

        let nc = lay.comps.len();
        let items: Vec<(usize, String)> = self.qs.plotted(self.sel).into_iter().filter(|(c, _)| *c < nc).collect();
        let sel_name = self.sel.and_then(|c| lay.comps.get(c)).map(|g| g.name.clone());
        let info = |ci: usize, key: &str| -> (String, Qty) {
            let q = qtys(r, tv, ci).into_iter().find(|q| q.key == key).unwrap_or_else(|| Qty::new(key, key, ""));
            (format!("{}: {}", lay.comps[ci].name, q.name), q)
        };
        let sel = self.sel;
        let draw_traces = |ui: &mut egui::Ui, qs: &mut QSel, card_w: f32, body_h: f32| {
            ui.vertical(|ui| {
                ui.set_width(card_w);
                ui.set_max_width(card_w);
                let title = if r.kind != omp::model::StudyKind::Transient || tv.temp.len() < 2 {
                    "Thermal state values"
                } else {
                    "Temperature and heat traces"
                };
                viewkit::chart_card_with(ui, title, None, qs, |ui, qs| qs.plot_controls(ui, sel_name.as_deref()), |ui, qs| {
                    if items.is_empty() {
                        super::mech_view::no_quantities_state(ui, qs, || {
                            let n = lay.comps.len();
                            sel.into_iter().chain(0..n).filter(|c| *c < n).map(|c| (c, qtys(r, tv, c))).collect()
                        });
                    } else if r.kind != omp::model::StudyKind::Transient || tv.temp.len() < 2 {
                        let cols: &[&str] = match r.kind {
                            omp::model::StudyKind::Static => &["Initial", "Equilibrium"],
                            _ => &["base state"],
                        };
                        let rows: Vec<StatRow> = items
                            .iter()
                            .map(|(ci, key)| {
                                let (l, q) = info(*ci, key);
                                StatRow {
                                    label: l,
                                    unit: q.unit,
                                    vals: series(r, tv, *ci, key).iter().map(|p| p[1]).collect(),
                                    color: qs.color(*ci, key, dark),
                                }
                            })
                            .collect();
                        viewkit::static_panel(ui, "therm_static", cols, &rows, body_h);
                    } else {
                        let traces: Vec<Trace> = items
                            .iter()
                            .map(|(ci, key)| {
                                let (l, q) = info(*ci, key);
                                Trace {
                                    label: l,
                                    unit: q.unit,
                                    pts: series(r, tv, *ci, key),
                                    color: qs.color(*ci, key, dark),
                                }
                            })
                            .collect();
                        viewkit::trace_plots_by(ui, "therm_trace", &traces, ("time", "s"), t.get(k).copied(), body_h, qs.each);
                    }
                });
            });
        };

        let mut ridx = self.ring_idx;
        viewer_layout::split_horizontal(
            ui,
            "thermal",
            "row2",
            avail_w,
            760.0,
            0.42,
            240.0,
            240.0,
            has_prof && show_coolant,
            show_plots,
            |ui, wl| draw_prof(ui, &mut ridx, wl, h),
            |ui, wr| draw_traces(ui, &mut self.qs, wr, h),
        );
        self.ring_idx = ridx;
    }

    fn refrig_panel(&mut self, ui: &mut egui::Ui, r: &CaseResult, k: usize) {
        let dark = ui.visuals().dark_mode;
        let loops = refrig_loop_names(r);
        if self.cycle_idx >= loops.len() {
            self.cycle_idx = 0;
        }
        let sel_label = loops.get(self.cycle_idx).cloned().unwrap_or_default();
        let comp_name = sel_label.split(" (").next().unwrap_or(&sel_label);
        ui.horizontal_wrapped(|ui| {
            if loops.len() > 1 {
                ui.label(RichText::new("Loop:").strong());
                for (i, nm) in loops.iter().enumerate() {
                    if ui.selectable_label(self.cycle_idx == i, nm).clicked() {
                        self.cycle_idx = i;
                    }
                }
                ui.separator();
            }
            let n_samples = r.sample_count();
            if n_samples > 1 {
                let t0 = r.time_at(0).unwrap_or(0.0);
                let tf = r.time_at(n_samples - 1).unwrap_or(0.0);
                let tk = r.time_at(k).unwrap_or(tf);
                let tfmt = viewkit::TimeFormat::for_span(t0, tf, n_samples);
                ui.label(
                    RichText::new(format!(
                        "KPIs at playback t = {} · p–h / T–s cycle curve recorded at final state t = {}",
                        tfmt.fmt_with_unit(tk),
                        tfmt.fmt_with_unit(tf),
                    ))
                    .monospace()
                    .small()
                    .color(app_theme::info(dark)),
                );
            }
        });
        ui.add_space(4.0);

        let ts = UnitSel::get(ui.ctx(), "°C");
        let ps = UnitSel::get(ui.ctx(), "Pa");
        let hs = UnitSel::get(ui.ctx(), "kJ/kg");
        let ws = UnitSel::get(ui.ctx(), "W");
        let ss = UnitSel::get(ui.ctx(), "kJ/(kg·K)");

        // ------------------------------------------------------------ KPI summary strip
        let kpis = collect_refrig_kpis(r, comp_name, k, &ts, &ps, &ws);
        if !kpis.is_empty() {
            let kpi_items: Vec<viewkit::KpiItem<'_>> =
                kpis.iter().map(|(lbl, val)| viewkit::KpiItem::new(lbl.as_str(), val.clone(), "")).collect();
            viewkit::kpi_strip(ui, &kpi_items);
            ui.add_space(4.0);
        }

        // ------------------------------------------------------------ p-h and T-s curves
        let curves: Vec<&Curve> = r
            .curves
            .iter()
            .filter(|c| c.domain == CurveDomain::Refrig && (sel_label.is_empty() || c.comp == sel_label))
            .collect();
        if curves.is_empty() {
            viewkit::empty_state(
                ui,
                ui_icons::CHART,
                "No p–h / T–s cycle curves",
                "No refrigeration cycle curves were recorded for this run.",
            );
            return;
        }
        let find_c = |pat: &str| curves.iter().copied().find(|c| c.name.contains(pat));
        let ph_cyc = find_c("p–h cycle");
        let ph_dome = find_c("p–h saturation");
        let ts_cyc = find_c("T–s cycle");
        let ts_dome = find_c("T–s saturation");
        let has_ph = ph_cyc.is_some() || ph_dome.is_some();
        let has_ts = ts_cyc.is_some() || ts_dome.is_some();

        let egui_ctx = ui.ctx().clone();
        let show_ph = viewer_layout::is_visible(&egui_ctx, "thermal_cycle", "ph", true);
        let show_ts = viewer_layout::is_visible(&egui_ctx, "thermal_cycle", "ts", true);
        let avail_w = (ui.available_width() - 2.0).max(240.0);
        let base_h = (ui.available_height() - 16.0).clamp(260.0, 520.0);
        let plot_h = viewer_layout::scaled_height(&egui_ctx, "thermal_cycle", "cycle", base_h, 200.0, 720.0);

        let draw_ph = |ui: &mut egui::Ui, w: f32, h: f32| {
            ui.vertical(|ui| {
                ui.set_width(w);
                let title = format!("p–h diagram ({})", sel_label);
                viewkit::chart_card(ui, &title, None, |_| {}, |ui| {
                    let dark = ui.visuals().dark_mode;
                    let dome_col = app_theme::ink_muted(dark);
                    let cyc_col = viewkit::pal_for(0, dark);
                    let to_y = |p: f64| ps.v(p).max(1e-6).log10();
                    let mut pts_raw: Vec<(usize, f64, f64)> = vec![];
                    let resp = viewkit::with_legend(
                        ui,
                        viewkit::plot(("refrig_ph", self.cycle_idx, &hs.shown, &ps.shown))
                            .width((w - 22.0).max(160.0))
                            .height((h - 46.0).max(120.0)),
                    )
                .y_axis_formatter(|gm, _| viewkit::log_tick(gm.value))
                .show(ui, |pu| {
                    if let Some(d) = ph_dome {
                        let pts: Vec<[f64; 2]> =
                            d.x.iter()
                                .zip(&d.y)
                                .filter(|(x, y)| x.is_finite() && **y > 0.0)
                                .map(|(x, y)| [hs.v(*x), to_y(*y)])
                                .collect();
                        pu.line(
                            Line::new("saturation dome", PlotPoints::from(pts))
                                .color(dome_col)
                                .style(LineStyle::dashed_dense())
                                .allow_hover(false),
                        );
                    }
                    if let Some(c) = ph_cyc {
                        let pts: Vec<[f64; 2]> =
                            c.x.iter()
                                .zip(&c.y)
                                .filter(|(x, y)| x.is_finite() && **y > 0.0)
                                .map(|(x, y)| [hs.v(*x), to_y(*y)])
                                .collect();
                        pu.line(
                            Line::new("cycle", PlotPoints::from(pts.clone()))
                                .color(cyc_col)
                                .width(2.2)
                                .allow_hover(false),
                        );
                        let markers = unique_cycle_pts(&pts);
                        let mpts: Vec<[f64; 2]> = markers.iter().map(|(_, p)| *p).collect();
                        pu.points(
                            Points::new("state points", PlotPoints::from(mpts))
                                .color(cyc_col)
                                .radius(4.5)
                                .filled(true)
                                .allow_hover(false),
                        );
                        for (idx, pt) in markers {
                            pts_raw.push((idx, pt[0], pt[1]));
                            pu.text(
                                egui_plot::Text::new(
                                    "",
                                    egui_plot::PlotPoint::new(pt[0], pt[1]),
                                    RichText::new(format!(" {idx}")).small().strong(),
                                )
                                .anchor(Align2::LEFT_BOTTOM)
                                .allow_hover(false),
                            );
                        }
                    }
                });
                let frame = *resp.transform.frame();
                if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p))
                    && !pts_raw.is_empty()
                {
                    let near = pts_raw.iter().min_by(|a, b| {
                        let pa = resp.transform.position_from_point(&egui_plot::PlotPoint::new(a.1, a.2));
                        let pb = resp.transform.position_from_point(&egui_plot::PlotPoint::new(b.1, b.2));
                        (pa - p).length_sq().partial_cmp(&(pb - p).length_sq()).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    if let Some((idx, hx, py_log)) = near {
                        let sp = resp.transform.position_from_point(&egui_plot::PlotPoint::new(*hx, *py_log));
                        if (sp - p).length() < 32.0 {
                            let painter = ui.painter_at(frame);
                            let xhair = app_theme::border_strong(dark);
                            painter.circle_stroke(sp, 6.0, Stroke::new(1.5, xhair));
                            let pv = 10f64.powf(*py_log);
                            let s =
                                format!("State {idx}\nh = {} {}\np = {} {}", fmt2(*hx), hs.shown, fmt2(pv), ps.shown);
                            tip(&painter, frame, p, &s, dark);
                        }
                    }
                }
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("", "kJ/kg")), Some(("", "Pa")));
                });
            });
        };

        let draw_ts = |ui: &mut egui::Ui, w: f32, h: f32| {
            ui.vertical(|ui| {
                ui.set_width(w);
                let title = format!("T–s diagram ({})", sel_label);
                viewkit::chart_card(ui, &title, None, |_| {}, |ui| {
                    let dark = ui.visuals().dark_mode;
                    let dome_col = app_theme::ink_muted(dark);
                    let cyc_col = viewkit::pal_for(1, dark);
                    let to_t = |tk: f64| ts.v(tk - K0 as f64);
                    let mut pts_raw: Vec<(usize, f64, f64)> = vec![];
                    let resp = viewkit::with_legend(
                        ui,
                        viewkit::plot(("refrig_ts", self.cycle_idx, &ss.shown, &ts.shown))
                            .width((w - 22.0).max(160.0))
                            .height((h - 46.0).max(120.0)),
                    )
                .show(ui, |pu| {
                    if let Some(d) = ts_dome {
                        let pts: Vec<[f64; 2]> =
                            d.x.iter()
                                .zip(&d.y)
                                .filter(|(x, y)| x.is_finite() && y.is_finite())
                                .map(|(x, y)| [ss.v(*x), to_t(*y)])
                                .collect();
                        pu.line(
                            Line::new("saturation dome", PlotPoints::from(pts))
                                .color(dome_col)
                                .style(LineStyle::dashed_dense())
                                .allow_hover(false),
                        );
                    }
                    if let Some(c) = ts_cyc {
                        let pts: Vec<[f64; 2]> =
                            c.x.iter()
                                .zip(&c.y)
                                .filter(|(x, y)| x.is_finite() && y.is_finite())
                                .map(|(x, y)| [ss.v(*x), to_t(*y)])
                                .collect();
                        pu.line(
                            Line::new("cycle", PlotPoints::from(pts.clone()))
                                .color(cyc_col)
                                .width(2.2)
                                .allow_hover(false),
                        );
                        let markers = unique_cycle_pts(&pts);
                        let mpts: Vec<[f64; 2]> = markers.iter().map(|(_, p)| *p).collect();
                        pu.points(
                            Points::new("state points", PlotPoints::from(mpts))
                                .color(cyc_col)
                                .radius(4.5)
                                .filled(true)
                                .allow_hover(false),
                        );
                        for (idx, pt) in markers {
                            pts_raw.push((idx, pt[0], pt[1]));
                            pu.text(
                                egui_plot::Text::new(
                                    "",
                                    egui_plot::PlotPoint::new(pt[0], pt[1]),
                                    RichText::new(format!(" {idx}")).small().strong(),
                                )
                                .anchor(Align2::LEFT_BOTTOM)
                                .allow_hover(false),
                            );
                        }
                    }
                });
                let frame = *resp.transform.frame();
                if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p))
                    && !pts_raw.is_empty()
                {
                    let near = pts_raw.iter().min_by(|a, b| {
                        let pa = resp.transform.position_from_point(&egui_plot::PlotPoint::new(a.1, a.2));
                        let pb = resp.transform.position_from_point(&egui_plot::PlotPoint::new(b.1, b.2));
                        (pa - p).length_sq().partial_cmp(&(pb - p).length_sq()).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    if let Some((idx, sx, ty)) = near {
                        let sp = resp.transform.position_from_point(&egui_plot::PlotPoint::new(*sx, *ty));
                        if (sp - p).length() < 32.0 {
                            let painter = ui.painter_at(frame);
                            let xhair = app_theme::border_strong(dark);
                            painter.circle_stroke(sp, 6.0, Stroke::new(1.5, xhair));
                            let s =
                                format!("State {idx}\ns = {} {}\nT = {} {}", fmt2(*sx), ss.shown, fmt2(*ty), ts.shown);
                            tip(&painter, frame, p, &s, dark);
                        }
                    }
                }
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("", "kJ/(kg·K)")), Some(("", "°C")));
                });
            });
        };

        egui::ScrollArea::vertical().id_salt("refrig_dash_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewer_layout::split_horizontal(
                ui,
                "thermal_cycle",
                "cycle",
                avail_w,
                740.0,
                0.50,
                260.0,
                260.0,
                has_ph && show_ph,
                has_ts && show_ts,
                |ui, wl| draw_ph(ui, wl, plot_h),
                |ui, wr| draw_ts(ui, wr, plot_h),
            );
            if (has_ph && show_ph) || (has_ts && show_ts) {
                viewer_layout::resize_height_handle(ui, "thermal_cycle", "cycle", plot_h, base_h, 200.0, 720.0);
            }
        });
    }
}

fn unique_cycle_pts(pts: &[[f64; 2]]) -> Vec<(usize, [f64; 2])> {
    let mut out: Vec<(usize, [f64; 2])> = vec![];
    for p in pts {
        if let Some(first) = out.first()
            && (p[0] - first.1[0]).abs() < 1e-6
            && (p[1] - first.1[1]).abs() < 1e-6
        {
            continue;
        }
        out.push((out.len() + 1, *p));
    }
    out
}

fn refrig_loop_names(r: &CaseResult) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for c in r.curves.iter().filter(|c| c.domain == CurveDomain::Refrig) {
        if !c.comp.is_empty() && !out.contains(&c.comp) {
            out.push(c.comp.clone());
        }
    }
    if out.is_empty()
        && let Some(tv) = &r.therm
    {
        for g in &tv.layout.comps {
            if g.role == "ref_comp" && !out.contains(&g.name) {
                out.push(g.name.clone());
            }
        }
    }
    out
}

fn collect_refrig_kpis(
    r: &CaseResult,
    comp_name: &str,
    k: usize,
    ts: &UnitSel,
    ps: &UnitSel,
    ws: &UnitSel,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = vec![];
    let ch_val = |comp_match: Option<&str>, names: &[&str]| -> Option<f64> {
        for name in names {
            for (i, meta) in r.channels.iter().enumerate() {
                let comp_ok = match comp_match {
                    Some(c) if !c.is_empty() => meta.comp == c,
                    _ => true,
                };
                if comp_ok && meta.name == *name {
                    let len = r.channel_len(i);
                    if len == 0 {
                        continue;
                    }
                    let v = r.channel_at(i, k.min(len - 1))?;
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
        }
        None
    };
    let met_val = |names: &[&str]| -> Option<f64> {
        for name in names {
            if let Some(m) = r.metrics.iter().find(|m| {
                (comp_name.is_empty() || m.0 == comp_name || m.0 == "refrigerant") && m.1 == *name && m.2.is_finite()
            }) {
                return Some(m.2);
            }
        }
        None
    };
    let pick = |comp_match: Option<&str>, ch_names: &[&str], met_names: &[&str]| {
        ch_val(comp_match, ch_names).or_else(|| met_val(met_names))
    };
    let comp_opt = (!comp_name.is_empty()).then_some(comp_name);

    if let Some(v) = pick(comp_opt, &["COP cooling"], &["mean COP cooling", "COP cooling"]) {
        out.push(("COP cooling".into(), fmt2(v)));
    }
    if let Some(v) = pick(comp_opt, &["COP heating"], &["mean COP heating", "COP heating"]) {
        out.push(("COP heating".into(), fmt2(v)));
    }
    if let Some(v) = pick(comp_opt, &["cooling capacity"], &["cooling capacity"]) {
        out.push(("Cooling capacity".into(), fmt_unit(ws.v(v), &ws.shown)));
    }
    if let Some(v) = pick(comp_opt, &["heating capacity"], &["heating capacity"]) {
        out.push(("Heating capacity".into(), fmt_unit(ws.v(v), &ws.shown)));
    }
    if let Some(v) = pick(comp_opt, &["electrical power", "power input (shaft)", "shaft power"], &["power input"]) {
        out.push(("Power input".into(), fmt_unit(ws.v(v), &ws.shown)));
    }
    if let Some(v) = pick(comp_opt, &["pressure ratio"], &["pressure ratio"]) {
        let p_lo = pick(comp_opt, &["suction pressure"], &["suction pressure"]);
        let p_hi = pick(comp_opt, &["discharge pressure"], &["discharge pressure"]);
        let txt = match (p_lo, p_hi) {
            (Some(lo), Some(hi)) => format!("{} ({} / {})", fmt2(v), fmt2(ps.v(lo)), fmt_unit(ps.v(hi), &ps.shown)),
            _ => fmt2(v),
        };
        out.push(("Pressure ratio".into(), txt));
    }
    let dt_fmt = |dv: f64| {
        if ts.shown == "°F" { fmt_unit(dv * 1.8, "°F") } else { fmt_unit(dv, "K") }
    };
    if let Some(v) = ch_val(comp_opt, &["suction superheat"]).or_else(|| ch_val(None, &["outlet superheat"])) {
        out.push(("Superheat".into(), dt_fmt(v)));
    }
    if let Some(v) = ch_val(None, &["outlet subcooling", "inlet subcooling"]) {
        out.push(("Subcooling".into(), dt_fmt(v)));
    }
    if let Some(v) = ch_val(None, &["outlet quality"]) {
        out.push(("Vapor quality".into(), fmt2(v)));
    }
    if let Some(v) = ch_val(comp_opt, &["refrigerant charge", "refrigerant in heat exchangers"]) {
        out.push(("Charge".into(), fmt_unit(v, "kg")));
    }
    out
}

/// Thermal nodes around one coolant ring in flow order (the inlet of the pump first, then the outlet of every stream).
fn ring_nets_for(tv: &ThermViz, ring: &[usize]) -> Vec<usize> {
    let l = &tv.layout;
    let pin = |c: usize, n: &str| l.comps[c].pins.iter().find(|p| p.name == n).and_then(|p| p.net);
    let mut v: Vec<usize> = vec![];
    if let Some(n) = ring.first().and_then(|c| pin(*c, "in")) {
        v.push(n);
    }
    for c in ring {
        if let Some(n) = pin(*c, "out") {
            v.push(n);
        }
    }
    v
}

/// One-line summary of the shown frame: heat generated, coolant flow, hottest part.
fn summary(r: &CaseResult, tv: &ThermViz, k: usize, ts: &UnitSel, qs: &UnitSel, ws: &UnitSel) -> String {
    let l = &tv.layout;
    let heat: f32 = l
        .comps
        .iter()
        .map(|g| {
            if g.role == "device" {
                ch(r, g, "power", k).unwrap_or(0.0)
            } else if g.role == "source" {
                ch(r, g, "heat flow", k).unwrap_or(0.0)
            } else {
                0.0
            }
        })
        .sum();
    let mut s = format!("heat generated {} {}", fmt2(ws.v(heat as f64)), ws.shown);
    let rings = all_rings(l);
    if let Some(q) = rings.first().and_then(|rg| rg.first()).and_then(|c| ch(r, &l.comps[*c], "flow rate", k)) {
        s += &format!(" · coolant flow {} {}", fmt2(qs.v(q as f64)), qs.shown);
    }
    let hot = tv.temp[k].iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));
    if let Some((n, t)) = hot {
        s += &format!(
            " · hottest node {} {} {}",
            l.nets.get(n).cloned().unwrap_or_default(),
            fmt2(ts.v((*t - K0) as f64)),
            ts.shown
        );
    }
    s
}

/// Short value text under a part's name.
fn value_text(
    r: &CaseResult,
    tv: &ThermViz,
    g: &ThermGeo,
    k: usize,
    ts: &UnitSel,
    qs: &UnitSel,
    ws: &UnitSel,
    ps: &UnitSel,
) -> String {
    let ft = |v: f32| fmt2(ts.v(v as f64));
    let fw = |v: f32| fmt2(ws.v(v as f64));
    let fq = |v: f32| fmt2(qs.v(v as f64));
    let fp = |v: f32| fmt2(ps.v(v as f64));
    match g.role.as_str() {
        "pump" | "pipe" => ch(r, g, "flow rate", k).map(|q| format!("\n{} {}", fq(q), qs.shown)).unwrap_or_default(),
        "conduction" | "convection" | "radiation" | "heat_pipe" | "ref_ihx" => {
            comp_heat(r, g, k).map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default()
        }
        "peltier" => {
            let q = comp_heat(r, g, k).or_else(|| ch(r, g, "heat transferred", k));
            q.map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default()
        }
        "ref_comp" => {
            let pr = ch(r, g, "pressure ratio", k);
            let pw = ch(r, g, "shaft power", k).or_else(|| ch(r, g, "electrical power", k));
            match (pr, pw) {
                (Some(r0), Some(w)) => format!("\nπ {} · {} {}", fmt2(r0 as f64), fw(w), ws.shown),
                (_, Some(w)) => format!("\n{} {}", fw(w), ws.shown),
                (Some(r0), None) => format!("\nπ {}", fmt2(r0 as f64)),
                _ => String::new(),
            }
        }
        "ref_cond" | "ref_evap" => comp_heat(r, g, k).map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default(),
        "ref_valve" => ch(r, g, "pressure drop", k)
            .map(|dp| format!("\nΔp {} {}", fp(dp), ps.shown))
            .or_else(|| ch(r, g, "mass flow", k).map(|m| format!("\n{} kg/s", fmt2(m as f64))))
            .unwrap_or_default(),
        "ref_vessel" => ch(r, g, "liquid level", k)
            .map(|lvl| format!("\n{}%", fmt2((lvl * 100.0) as f64)))
            .or_else(|| ch_temp_c(r, g, "temperature", k).map(|t| format!("\n{} {}", ft(t), ts.shown)))
            .unwrap_or_default(),
        "fe_solid" => g
            .pins
            .first()
            .and_then(|p| net_c(tv, k, p.net))
            .map(|t| format!("\n{} {}", ft(t), ts.shown))
            .unwrap_or_default(),
        "device" => {
            let t = g.pins.first().and_then(|p| net_c(tv, k, p.net));
            format!(
                "\n{} {} · {} {}",
                ch(r, g, "power", k).map(fw).unwrap_or_default(),
                ws.shown,
                t.map(ft).unwrap_or_default(),
                ts.shown
            )
        }
        "source" => ch(r, g, "heat flow", k).map(|q| format!("\n{} {}", fw(q), ws.shown)).unwrap_or_default(),
        "fixed" => g
            .pins
            .first()
            .and_then(|p| net_c(tv, k, p.net))
            .map(|t| format!("\n{} {}", ft(t), ts.shown))
            .unwrap_or_default(),
        _ => String::new(),
    }
}

/// Dots moving along a polyline (`phase` in gaps, `rev`: from the end to the start).
fn dots(p: &egui::Painter, pts: &[Pos2], phase: f32, gap: f32, rev: bool, rad: f32, col: Color32) {
    if pts.len() < 2 {
        return;
    }
    let len = poly_len(pts);
    let n = (len / gap).floor() as i32;
    let off = phase.rem_euclid(1.0);
    for j in -1..=n {
        let s = (j as f32 + off) * gap;
        if (0.0..=len).contains(&s) {
            let (q, _) = along(pts, if rev { len - s } else { s });
            p.circle_filled(q, rad.max(1.2), col);
        }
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
    ts: &'a UnitSel,
    qs: &'a UnitSel,
    ws: &'a UnitSel,
    ps: &'a UnitSel,
}

fn draw_comp(
    ctx: &Ctx,
    r: &CaseResult,
    tv: &ThermViz,
    cache: &Cache,
    ci: usize,
    g: &ThermGeo,
    k: usize,
    to: &dyn Fn([f32; 2]) -> Pos2,
    phase: f32,
    flows: bool,
    heat: bool,
    col_of: &dyn Fn(Option<f32>) -> Color32,
) {
    let _ = (ci, ctx.qs, ctx.ws, ctx.ps);
    let p = ctx.p;
    let z = ctx.zoom;
    let zs = z.sqrt();
    let c = to(g.pos);
    let stroke = Stroke::new((1.8 * zs).clamp(1.2, 3.4), ctx.tc);
    let fill = app_theme::panel_alt_fill(ctx.dark);
    let half = Vec2::new(g.size[0], g.size[1]) * 0.5 * z;
    let pin_pos = |name: &str| g.pins.iter().find(|x| x.name == name).map(|x| to(x.pos));
    let pc = |n: &str| pin_c(r, tv, g, n, k);
    let ft = |t: f32| format!("{} {}", fmt2(ctx.ts.v(t as f64)), ctx.ts.shown);
    match g.role.as_str() {
        "mass" | "fe_solid" => {
            let temps: Vec<f32> = g.pins.iter().filter_map(|pn| net_c(tv, k, pn.net)).collect();
            let t = (!temps.is_empty()).then(|| temps.iter().sum::<f32>() / temps.len() as f32);
            let col = col_of(t);
            let rr = Rect::from_center_size(c, half * 1.75);
            if g.role == "fe_solid" {
                for pn in &g.pins {
                    p.line_segment([c, to(pn.pos)], Stroke::new(1.2 * zs.max(1.0), ctx.wall.gamma_multiply(0.7)));
                }
                p.rect(rr, CornerRadius::same(3), col, stroke, StrokeKind::Inside);
                // subtle FEM mesh cross lines inside the solid block
                let mc = ink(col).gamma_multiply(0.28);
                p.line_segment([rr.left_center(), rr.right_center()], Stroke::new(1.0, mc));
                p.line_segment([rr.center_top(), rr.center_bottom()], Stroke::new(1.0, mc));
            } else {
                p.rect(rr, CornerRadius::same(7), col, stroke, StrokeKind::Inside);
            }
            let tcol = ink(col);
            if let Some(t) = t {
                p.text(c, Align2::CENTER_CENTER, ft(t), ctx.font.clone(), tcol);
            }
            for pn in &g.pins {
                p.circle_filled(to(pn.pos), 2.2 * zs, ctx.wall);
            }
        }
        "pipe" | "pump" => {
            let (Some(a), Some(b)) = (pin_pos("in"), pin_pos("out")) else { return };
            let q = ch(r, g, "flow rate", k).unwrap_or(0.0).max(0.0);
            let qa = (q / cache.q_max.max(1e-9)).sqrt().min(1.0);
            let (ti, to_) = (pc("in"), pc("out"));
            let wd = (6.0 + 8.0 * qa) * zs.min(1.6);
            let n = 14;
            let seg = |i: usize| -> (Pos2, Pos2, Color32) {
                let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
                let mixc = |u: f32| match (ti, to_) {
                    (Some(x), Some(y)) => Some(x + (y - x) * u),
                    (x, None) => x,
                    (None, y) => y,
                };
                (a + (b - a) * u0, a + (b - a) * u1, col_of(mixc(0.5 * (u0 + u1))))
            };
            // outline, then the gradient pipe
            p.line_segment([a, b], Stroke::new(wd + 3.0, ctx.wall.gamma_multiply(0.7)));
            for i in 0..n {
                let (s0, s1, col) = seg(i);
                p.line_segment([s0, s1], Stroke::new(wd, col));
            }
            let u = (b - a) / (b - a).length().max(1.0);
            if g.role == "pump" {
                // pump: a casing at the middle with a spinning impeller
                let rad = 17.0 * z.min(2.2);
                let col = col_of(to_.or(ti));
                p.circle(c, rad, col, stroke);
                let th = phase * 1.6;
                for j in 0..4 {
                    let ang = th + TAU * j as f32 / 4.0;
                    let d = Vec2::new(ang.cos(), ang.sin());
                    p.line_segment([c, c + d * rad * 0.85], Stroke::new(2.2 * zs.min(1.5), ink(col)));
                }
                p.circle_filled(c, rad * 0.16, ink(col));
                // discharge nozzle marker toward the outlet
                arrow(p, c + u * rad * 0.9, c + u * rad * 1.9, ctx.tc, 1.8, 8.0 * zs.min(1.4));
            } else if q > 1e-9 {
                let m = a + (b - a) * 0.5;
                arrow(p, m - u * 6.0 * zs, m + u * 6.0 * zs, ink(col_of(to_.or(ti))), 1.8, 8.0 * zs.min(1.4));
            }
            if flows && q > 1e-9 {
                let pts = [a, b];
                dots(p, &pts, phase, (DOT_GAP * z).max(11.0), false, (1.4 + 1.2 * qa) * zs, ink(col_of(ti.or(to_))));
            }
        }
        "heat_pipe" => {
            let Some(a) = pin_pos("evap").or_else(|| g.pins.first().map(|pn| to(pn.pos))) else { return };
            let Some(b) = pin_pos("cond").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))) else { return };
            let (te, tc_) = (pc("evap"), pc("cond"));
            let wd = (9.0 * zs).clamp(6.0, 14.0);
            let n = 10;
            p.line_segment([a, b], Stroke::new(wd + 3.0, ctx.tc));
            for i in 0..n {
                let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
                let tm = match (te, tc_) {
                    (Some(x), Some(y)) => Some(x + (y - x) * 0.5 * (u0 + u1)),
                    (x, None) => x,
                    (None, y) => y,
                };
                p.line_segment([a + (b - a) * u0, a + (b - a) * u1], Stroke::new(wd, col_of(tm)));
            }
            p.circle(a, 5.0 * zs.min(1.6), col_of(te), stroke);
            p.circle(b, 5.0 * zs.min(1.6), col_of(tc_), stroke);
            let q = comp_heat(r, g, k).unwrap_or(0.0);
            let qa = (q.abs() / cache.h_max).sqrt().min(1.0);
            if heat && qa > 0.02 {
                let u = (b - a) / (b - a).length().max(1.0);
                let nvec = rot(u) * 9.0 * zs;
                let (s, e) = if q >= 0.0 { (a, b) } else { (b, a) };
                arrow(
                    p,
                    s + nvec + (e - s) * 0.14,
                    e + nvec - (e - s) * 0.14,
                    heat_arrow_col(ctx.dark),
                    1.5 + 4.0 * qa,
                    8.5 * zs.min(1.5) + 3.5 * qa,
                );
            }
        }
        "peltier" => {
            let Some(a) = pin_pos("hot").or_else(|| g.pins.first().map(|pn| to(pn.pos))) else { return };
            let Some(b) = pin_pos("cold").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))) else { return };
            p.line_segment([a, b], Stroke::new(1.5 * zs.max(1.0), ctx.wall));
            let (th, tc_) = (pc("hot"), pc("cold"));
            let rr = Rect::from_center_size(c, Vec2::new(30.0, 22.0) * z.clamp(0.75, 2.0));
            // top half colored by cold/hot side, bottom half opposite
            let top = Rect::from_min_max(rr.min, Pos2::new(rr.right(), rr.center().y));
            let bot = Rect::from_min_max(Pos2::new(rr.left(), rr.center().y), rr.max);
            let ch_col = col_of(th);
            let cc_col = col_of(tc_);
            p.rect_filled(top, CornerRadius::same(2), ch_col);
            p.rect_filled(bot, CornerRadius::same(2), cc_col);
            p.rect_stroke(rr, CornerRadius::same(4), stroke, StrokeKind::Inside);
            let tec_ink = app_theme::contrast_ink(mix(ch_col, cc_col, 0.5));
            // semiconductor leg bars
            for dx in [-6.0, 6.0] {
                let x = c.x + dx * z.clamp(0.75, 2.0);
                p.line_segment(
                    [Pos2::new(x, rr.top() + 3.0), Pos2::new(x, rr.bottom() - 3.0)],
                    Stroke::new(2.0 * zs, tec_ink),
                );
            }
            p.text(c, Align2::CENTER_CENTER, "TEC", ctx.small.clone(), tec_ink);
        }
        "ref_comp" => {
            let (Some(a), Some(b)) = (
                pin_pos("in").or_else(|| g.pins.first().map(|pn| to(pn.pos))),
                pin_pos("out").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))),
            ) else {
                return;
            };
            p.line_segment([a, b], Stroke::new(2.2 * zs, ctx.wall.gamma_multiply(0.85)));
            let rad = 16.0 * z.clamp(0.8, 2.0);
            let td = pc("out").or_else(|| ch_temp_c(r, g, "discharge temperature", k));
            let col = col_of(td);
            p.circle(c, rad, col, stroke);
            // standard compressor converging triangle lines toward discharge pin
            let u = (b - a) / (b - a).length().max(1.0);
            let nvec = rot(u);
            let ic = ink(col);
            p.line_segment([c - u * rad * 0.55 + nvec * rad * 0.72, c + u * rad * 0.85], Stroke::new(1.8 * zs, ic));
            p.line_segment([c - u * rad * 0.55 - nvec * rad * 0.72, c + u * rad * 0.85], Stroke::new(1.8 * zs, ic));
        }
        "ref_cond" | "ref_evap" => {
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.6 * zs.max(1.0), ctx.wall.gamma_multiply(0.8)));
            }
            let t = pc("out")
                .or_else(|| ch_temp_c(r, g, "saturation temperature", k))
                .or_else(|| ch_temp_c(r, g, "refrigerant outlet temperature", k));
            let col = col_of(t);
            let rr = Rect::from_center_size(c, Vec2::new(40.0, 26.0) * z.clamp(0.75, 2.0));
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            // serpentine coil inside heat exchanger box
            let ic = ink(col);
            let x0 = rr.left() + rr.width() * 0.16;
            let x1 = rr.right() - rr.width() * 0.16;
            let y0 = rr.top() + rr.height() * 0.25;
            let ym = rr.center().y;
            let y1 = rr.bottom() - rr.height() * 0.25;
            p.add(Shape::line(
                vec![
                    Pos2::new(x0, y0),
                    Pos2::new(x1, y0),
                    Pos2::new(x0, ym),
                    Pos2::new(x1, ym),
                    Pos2::new(x0, y1),
                    Pos2::new(x1, y1),
                ],
                Stroke::new(1.5 * zs, ic),
            ));
            let q = comp_heat(r, g, k).unwrap_or(0.0);
            let qa = (q.abs() / cache.h_max).sqrt().min(1.0);
            if heat
                && qa > 0.02
                && let Some(hp) = pin_pos("heat")
            {
                let (s, e) = if g.role == "ref_cond" { (c, hp) } else { (hp, c) };
                arrow(
                    p,
                    s + (e - s) * 0.18,
                    e - (e - s) * 0.18,
                    heat_arrow_col(ctx.dark),
                    1.5 + 3.5 * qa,
                    8.0 * zs.min(1.5),
                );
            }
        }
        "ref_valve" => {
            let (Some(a), Some(b)) = (
                pin_pos("in").or_else(|| g.pins.first().map(|pn| to(pn.pos))),
                pin_pos("out").or_else(|| g.pins.get(1).map(|pn| to(pn.pos))),
            ) else {
                return;
            };
            p.line_segment([a, b], Stroke::new(2.0 * zs, ctx.wall.gamma_multiply(0.85)));
            let u = (b - a) / (b - a).length().max(1.0);
            let nvec = rot(u);
            let s = 11.0 * z.clamp(0.75, 2.0);
            let h = 8.0 * z.clamp(0.75, 2.0);
            let col = col_of(ch_temp_c(r, g, "inlet temperature", k));
            p.add(Shape::convex_polygon(vec![c - u * s + nvec * h, c - u * s - nvec * h, c], col, stroke));
            p.add(Shape::convex_polygon(vec![c + u * s + nvec * h, c + u * s - nvec * h, c], col, stroke));
        }
        "ref_vessel" => {
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.5 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, Vec2::new(22.0, 34.0) * z.clamp(0.75, 2.0));
            let t = ch_temp_c(r, g, "temperature", k);
            let col = col_of(t);
            p.rect(rr, CornerRadius::same(8), fill, stroke, StrokeKind::Inside);
            if let Some(lvl) = ch(r, g, "liquid level", k) {
                let f = lvl.clamp(0.05, 0.95);
                let liq = Rect::from_min_max(
                    Pos2::new(rr.left() + 2.0, rr.bottom() - (rr.height() - 4.0) * f),
                    rr.max - Vec2::splat(2.0),
                );
                p.rect_filled(liq, CornerRadius::same(5), col);
            }
            p.rect_stroke(rr, CornerRadius::same(8), stroke, StrokeKind::Inside);
        }
        "ref_ihx" => {
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.5 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, Vec2::new(34.0, 22.0) * z.clamp(0.75, 2.0));
            p.rect(rr, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            p.line_segment([rr.left_center(), rr.right_center()], Stroke::new(1.3 * zs, ctx.tc));
            arrow(
                p,
                Pos2::new(rr.left() + 5.0, rr.top() + rr.height() * 0.25),
                Pos2::new(rr.right() - 5.0, rr.top() + rr.height() * 0.25),
                ctx.tc,
                1.3,
                5.0 * zs,
            );
            arrow(
                p,
                Pos2::new(rr.right() - 5.0, rr.bottom() - rr.height() * 0.25),
                Pos2::new(rr.left() + 5.0, rr.bottom() - rr.height() * 0.25),
                ctx.tc,
                1.3,
                5.0 * zs,
            );
        }
        "conduction" | "convection" | "radiation" => {
            let (pa, pb) = match g.role.as_str() {
                "conduction" => ("a", "b"),
                "convection" => ("surface", "fluid"),
                _ => ("surface", "env"),
            };
            let (Some(a), Some(b)) = (pin_pos(pa), pin_pos(pb)) else { return };
            p.line_segment([a, b], Stroke::new(1.3 * zs.max(1.0), ctx.wall.gamma_multiply(0.8)));
            let rr = Rect::from_center_size(c, Vec2::new(30.0, 18.0) * z.clamp(0.7, 2.0));
            p.rect(rr, CornerRadius::same(4), fill, stroke, StrokeKind::Inside);
            let sym = match g.role.as_str() {
                "conduction" => views::CONDUCTION,
                "convection" => views::CONVECTION,
                _ => views::RADIATION,
            };
            icons::paint(p, Rect::from_center_size(c, Vec2::splat(14.0 * z.clamp(0.7, 2.0))), sym, ctx.tc);
            let q = ch(r, g, "heat flow", k).unwrap_or(0.0);
            let qa = (q.abs() / cache.h_max).sqrt().min(1.0);
            if heat && qa > 0.02 {
                let u = (b - a) / (b - a).length().max(1.0);
                let n = rot(u) * 9.0 * zs;
                let (s, e) = if q >= 0.0 { (a, b) } else { (b, a) };
                arrow(
                    p,
                    s + n + (e - s) * 0.12,
                    e + n - (e - s) * 0.12,
                    heat_arrow_col(ctx.dark),
                    1.5 + 4.5 * qa,
                    9.0 * zs.min(1.5) + 4.0 * qa,
                );
            }
            // open pins: fluid / environment temperature as a tag
            for pn in &g.pins {
                if pn.net.is_none()
                    && let Some(t) = pc(&pn.name)
                {
                    let q = to(pn.pos) + Vec2::new(pn.dir[0], pn.dir[1]) * 12.0 * zs;
                    let col = col_of(Some(t));
                    let al = if pn.dir[0] > 0.5 {
                        Align2::LEFT_CENTER
                    } else if pn.dir[0] < -0.5 {
                        Align2::RIGHT_CENTER
                    } else {
                        Align2::CENTER_CENTER
                    };
                    let tx = format!("{} {}", if g.role == "radiation" { "env" } else { "air" }, ft(t));
                    let gl = p.layout_no_wrap(tx, ctx.small.clone(), ink(col));
                    let rr = al.anchor_size(q, gl.size());
                    p.rect_filled(rr.expand(3.0), CornerRadius::same(4), col);
                    p.galley(rr.min, gl, ink(col));
                }
            }
        }
        "fixed" => {
            let t = g.pins.first().and_then(|pn| net_c(tv, k, pn.net));
            let col = col_of(t);
            let rr = Rect::from_center_size(c, half * 1.2);
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.3 * zs.max(1.0), ctx.wall));
            }
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            p.text(c, Align2::CENTER_CENTER, "T", ctx.font.clone(), ink(col));
        }
        _ => {
            // heat source or electrical component with a heat interface: colored by its temperature, glow ∝ dissipation
            let t = g.pins.first().and_then(|pn| net_c(tv, k, pn.net));
            let hcol = heat_arrow_col(ctx.dark);
            let col = if g.role == "device" { col_of(t) } else { mix(fill, hcol, 0.4) };
            let pw = if g.role == "device" { ch(r, g, "power", k) } else { ch(r, g, "heat flow", k) }.unwrap_or(0.0);
            let a = (pw.max(0.0) / cache.p_max).sqrt().min(1.0);
            for pn in &g.pins {
                p.line_segment([c, to(pn.pos)], Stroke::new(1.3 * zs.max(1.0), ctx.wall));
            }
            let rr = Rect::from_center_size(c, half * 1.3);
            if a > 0.02 {
                let glow_a = if ctx.dark { (40.0 + 90.0 * a) as u8 } else { (55.0 + 100.0 * a) as u8 };
                p.rect_filled(
                    rr.expand((3.0 + 8.0 * a) * zs),
                    CornerRadius::same(8),
                    Color32::from_rgba_unmultiplied(hcol.r(), hcol.g(), hcol.b(), glow_a),
                );
            }
            p.rect(rr, CornerRadius::same(4), col, stroke, StrokeKind::Inside);
            if g.role == "device" {
                p.text(c, Align2::CENTER_CENTER, "Ω", ctx.font.clone(), ink(col));
            } else {
                icons::paint(
                    p,
                    Rect::from_center_size(c, Vec2::splat(rr.width().min(rr.height()) * 0.8)),
                    views::HEAT_SOURCE,
                    ink(col),
                );
            }
        }
    }
}

/// Title of the shown state.
fn state_title(r: &CaseResult, k: usize) -> String {
    match r.kind {
        omp::model::StudyKind::Static => {
            format!("{} · {}", r.case_name, if k == 0 { "initial state" } else { "equilibrium" })
        }
        omp::model::StudyKind::Transient => {
            let n = r.sample_count();
            let t0 = r.time_at(0).unwrap_or(0.0);
            let t1 = r.time_at(n.saturating_sub(1)).unwrap_or(0.0);
            let tf = viewkit::TimeFormat::for_span(t0, t1, n);
            format!("{} · t = {}", r.case_name, tf.fmt_with_unit(r.time_at(k).unwrap_or(0.0)))
        }
        _ => format!("{} · base state", r.case_name),
    }
}

/// Channels worth a graph per glyph class, in the order they are listed (the others follow).
fn preferred(g: &ThermGeo) -> &'static [&'static str] {
    match g.role.as_str() {
        "mass" | "fe_solid" => &["temperature (°C)", "temperature", "heat flow"],
        "pump" => {
            &["flow rate", "speed", "shaft power", "temperature in", "temperature out", "enthalpy flow (rel. 0 °C)"]
        }
        "pipe" => &["flow rate", "temperature in", "temperature out", "enthalpy flow (rel. 0 °C)"],
        "heat_pipe" => &["heat flow", "evaporator temperature", "condenser temperature"],
        "peltier" => {
            &["heat transferred", "back-conduction heat flow", "hot node temperature", "cold node temperature"]
        }
        "ref_comp" => &[
            "COP cooling",
            "cooling capacity",
            "heating capacity",
            "shaft power",
            "electrical power",
            "suction pressure",
            "discharge pressure",
            "mass flow",
        ],
        "ref_cond" => &[
            "heat rejected",
            "saturation temperature",
            "refrigerant outlet temperature",
            "outlet subcooling",
            "secondary inlet temperature",
        ],
        "ref_evap" => &[
            "heat absorbed",
            "saturation temperature",
            "refrigerant outlet temperature",
            "outlet superheat",
            "secondary inlet temperature",
        ],
        "ref_valve" => &["mass flow", "pressure drop", "outlet quality", "opening", "inlet subcooling"],
        "ref_vessel" => &["pressure", "temperature", "liquid level", "refrigerant mass"],
        "ref_ihx" => &["heat flow"],
        "conduction" => &["heat flow", "temperature a", "temperature b"],
        "convection" | "radiation" => {
            &["heat flow", "surface temperature", "fluid temperature", "environment temperature"]
        }
        "source" => &["heat flow", "temperature"],
        "fixed" => &["heat flow out"],
        _ => &["power", "temperature", "current", "resistance"],
    }
}

/// Quantities of part `ci`: its recorded channels (temperatures in °C) and the temperature of the thermal
/// node at each of its pins; the first two of the preferred list are the defaults.
fn qtys(r: &CaseResult, tv: &ThermViz, ci: usize) -> Vec<Qty> {
    let g = &tv.layout.comps[ci];
    let unit = |n: &str| -> String {
        let u =
            g.ch.iter()
                .find(|x| x.0 == n)
                .and_then(|x| r.channels.get(x.1))
                .map(|c| c.unit.clone())
                .unwrap_or_default();
        if (u == "K" && n.contains("temperature")) || u.contains("°C") { "°C".to_string() } else { u }
    };
    let mut names: Vec<&str> = preferred(g).iter().copied().filter(|n| g.ch.iter().any(|c| c.0 == *n)).collect();
    let rest: Vec<&str> = g.ch.iter().map(|c| c.0.as_str()).filter(|n| !names.contains(n)).collect();
    names.extend(rest);
    // a kelvin channel with a °C twin is listed once
    let all: Vec<&str> = names.clone();
    names.retain(|n| {
        !(unit(n) == "°C" && r.channels.iter().any(|c| c.comp == g.name && c.name == format!("{n} (°C)")))
            || all.is_empty()
    });
    let mut out: Vec<Qty> = names.into_iter().map(|n| Qty::new(n, n, unit(n))).collect();
    for p in g.pins.iter().filter(|p| p.net.is_some()) {
        out.push(Qty::new(format!("@net:{}", p.name), format!("node temperature at {}", p.name), "°C"));
    }
    for q in out.iter_mut().take(2) {
        q.primary = true;
    }
    for q in &mut out {
        let meta = g.ch.iter().find(|x| x.0 == q.key).and_then(|x| r.channels.get(x.1));
        q.channel = meta.map(|c| (c.comp.clone(), c.name.clone()));
        let pts = series(r, tv, ci, &q.key);
        q.near_zero = viewkit::is_near_zero_iter(pts.iter().map(|p| p[1]));
    }
    out
}

/// Samples `[t, value]` of quantity `key` of part `ci` (temperatures in °C).
fn series(r: &CaseResult, tv: &ThermViz, ci: usize, key: &str) -> Vec<[f64; 2]> {
    let g = &tv.layout.comps[ci];
    let time = r.time_cow();
    if let Some(pin) = key.strip_prefix("@net:") {
        let net = g.pins.iter().find(|p| p.name == pin).and_then(|p| p.net);
        return tv
            .temp
            .iter()
            .zip(time.iter())
            .filter_map(|(row, t)| net.and_then(|n| row.get(n)).map(|v| [*t, (*v - K0) as f64]))
            .collect();
    }
    let Some(i) = g.ch.iter().find(|x| x.0 == key).map(|x| x.1) else { return vec![] };
    let off = if r.channels[i].unit == "K" && r.channels[i].name.contains("temperature") { -273.15 } else { 0.0 };
    let vals = r.channel_cow(i);
    time.iter().zip(vals.iter()).map(|(t, y)| [*t, *y + off]).collect()
}
