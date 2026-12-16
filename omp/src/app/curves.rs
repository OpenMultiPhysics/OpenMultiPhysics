//! Curves tab of the results view: multi-domain x–y curves over an arbitrary axis (chemistry sweeps,
//! circuit DC sweeps, refrigerant cycles, nozzle axial profiles, valvetrain kinematics, ...),
//! grouped in one plot per (x quantity, x unit, y unit), cases overlaid, with logarithmic axes per plot.

use super::theme;
use super::viewkit::{self, Hover, UnitSel};
use eframe::egui::{self, RichText};
use egui_plot::{LineStyle, Points};
use omp::model::StudyKind;
use omp::run::{CaseResult, Curve};
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};

type SnmResult = (f64, f64, [f64; 2], f64, [f64; 2]);

#[derive(Default)]
pub struct CurveView {
    /// plotted curves: (component, name)
    pub sel: BTreeSet<(String, String)>,
    pub filter: String,
    /// logarithmic axes per plot "x name|x unit|unit": (x, y); initialized from the hints of the curves
    log: HashMap<String, (bool, bool)>,
    /// reset plot bounds on next frame
    reset: bool,
    /// optional Butterfly / SNM overlay for VTC curves
    pub butterfly: bool,
    pub snm_curve_a: Option<(String, String)>,
    pub snm_curve_b: Option<(String, String)>,
    /// cached SNM calculation keyed by curve content fingerprint
    snm_cache: Option<(u64, Option<SnmResult>)>,
}

/// Splits a DC-sweep family name `"Ids (Vgs=1.2 V)"` into `("Ids", Some("Vgs=1.2 V"))`.
fn family_base(name: &str) -> (&str, Option<&str>) {
    if let Some(rest) = name.strip_suffix(')')
        && let Some(idx) = rest.rfind(" (")
    {
        let tag = &rest[idx + 2..];
        if tag.contains('=') {
            return (&name[..idx], Some(tag));
        }
    }
    (name, None)
}

/// Evaluates `y(x)` on a curve by linear interpolation (clamped to endpoints).
fn interp_curve(c: &Curve, xq: f64) -> Option<f64> {
    if c.x.is_empty() || c.x.len() != c.y.len() {
        return None;
    }
    let mut pairs: Vec<(f64, f64)> =
        c.x.iter().copied().zip(c.y.iter().copied()).filter(|(x, y)| x.is_finite() && y.is_finite()).collect();
    if pairs.is_empty() {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    if xq <= pairs[0].0 {
        return Some(pairs[0].1);
    }
    let last = pairs.len() - 1;
    if xq >= pairs[last].0 {
        return Some(pairs[last].1);
    }
    let i = pairs.partition_point(|p| p.0 < xq);
    let (x0, y0) = pairs[i - 1];
    let (x1, y1) = pairs[i];
    let dx = x1 - x0;
    let t = if dx > 1e-18 { ((xq - x0) / dx).clamp(0.0, 1.0) } else { 0.5 };
    Some(y0 + t * (y1 - y0))
}

/// Computes Static Noise Margin (largest inscribed square side in the eye of two VTCs)
/// using the rotated 45° coordinate method: `u = (x - y)/sqrt(2)`, `v = (x + y)/sqrt(2)`.
/// Returns `(snm, best_l, sq_l, best_r, sq_r)` with each lobe's own inscribed square.
fn compute_snm(c_a: &Curve, c_b: &Curve) -> Option<(f64, f64, [f64; 2], f64, [f64; 2])> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in c_a.x.iter().chain(&c_b.x) {
        if x.is_finite() {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    if !lo.is_finite() || hi <= lo {
        return None;
    }
    let n = 400usize;
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut u_a = Vec::with_capacity(n);
    let mut v_a = Vec::with_capacity(n);
    let mut u_b = Vec::with_capacity(n);
    let mut v_b = Vec::with_capacity(n);
    for i in 0..n {
        let x = lo + (hi - lo) * (i as f64) / ((n - 1) as f64);
        let ya = interp_curve(c_a, x)?;
        let yb = interp_curve(c_b, x)?;
        u_a.push((x - ya) * inv_s2);
        v_a.push((x + ya) * inv_s2);
        u_b.push((yb - x) * inv_s2);
        v_b.push((yb + x) * inv_s2);
    }
    // Sample vertical distance |v_a(u) - v_b(u)| across overlapping u range
    let sample_rot = |us: &[f64], vs: &[f64], uq: f64| -> Option<f64> {
        let mut pts: Vec<(f64, f64)> = us.iter().copied().zip(vs.iter().copied()).collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        if uq < pts.first()?.0 || uq > pts.last()?.0 {
            return None;
        }
        let i = pts.partition_point(|p| p.0 < uq).max(1).min(pts.len() - 1);
        let dx = pts[i].0 - pts[i - 1].0;
        let t = if dx > 1e-18 { ((uq - pts[i - 1].0) / dx).clamp(0.0, 1.0) } else { 0.5 };
        Some(pts[i - 1].1 + t * (pts[i].1 - pts[i - 1].1))
    };
    let u_lo = u_a.iter().copied().fold(f64::INFINITY, f64::min).max(u_b.iter().copied().fold(f64::INFINITY, f64::min));
    let u_hi = u_a
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .min(u_b.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    if u_hi <= u_lo {
        return None;
    }
    let samples: Vec<(f64, f64, f64)> = (0..300)
        .filter_map(|i| {
            let uq = u_lo + (u_hi - u_lo) * (i as f64) / 299.0;
            Some((uq, sample_rot(&u_a, &v_a, uq)?, sample_rot(&u_b, &v_b, uq)?))
        })
        .collect();
    let u_mid = 0.5 * (u_lo + u_hi);
    let margin = 0.05 * (u_hi - u_lo);
    let find_crossing = |inner_only: bool| -> Option<f64> {
        samples
            .windows(2)
            .filter_map(|w| {
                let (u0, va0, vb0) = w[0];
                let (u1, va1, vb1) = w[1];
                if inner_only && (u0 < u_lo + margin || u1 > u_hi - margin) {
                    return None;
                }
                let d0 = va0 - vb0;
                let d1 = va1 - vb1;
                if d0 * d1 <= 0.0 && d0.abs() + d1.abs() > 1e-12 {
                    let frac = if (d1 - d0).abs() > 1e-18 { (-d0 / (d1 - d0)).clamp(0.0, 1.0) } else { 0.5 };
                    Some(u0 + frac * (u1 - u0))
                } else {
                    None
                }
            })
            .min_by(|a, b| (*a - u_mid).abs().total_cmp(&(*b - u_mid).abs()))
    };
    let u_cross = find_crossing(true).or_else(|| find_crossing(false)).unwrap_or(0.0);
    let mut best_l = 0.0f64;
    let mut best_r = 0.0f64;
    let mut best_l_sq = [0.0f64; 2];
    let mut best_r_sq = [0.0f64; 2];
    for &(uq, va, vb) in &samples {
        let side = (va - vb).abs() * inv_s2;
        let vm = 0.5 * (va + vb);
        let x_c = (vm + uq) * inv_s2;
        let y_c = (vm - uq) * inv_s2;
        if uq < u_cross && side > best_l {
            best_l = side;
            best_l_sq = [x_c - 0.5 * side, y_c - 0.5 * side];
        } else if uq >= u_cross && side > best_r {
            best_r = side;
            best_r_sq = [x_c - 0.5 * side, y_c - 0.5 * side];
        }
    }
    let snm = if best_l > 0.0 && best_r > 0.0 { best_l.min(best_r) } else { best_l.max(best_r) };
    (snm > 0.0).then_some((snm, best_l, best_l_sq, best_r, best_r_sq))
}

fn snm_fingerprint(ca: &Curve, cb: &Curve) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for c in [ca, cb] {
        c.comp.hash(&mut h);
        c.name.hash(&mut h);
        c.x.len().hash(&mut h);
        c.y.len().hash(&mut h);
        if let Some(&v) = c.x.first() {
            v.to_bits().hash(&mut h);
        }
        if let Some(&v) = c.x.last() {
            v.to_bits().hash(&mut h);
        }
        if let Some(&v) = c.x.get(c.x.len() / 2) {
            v.to_bits().hash(&mut h);
        }
        if let Some(&v) = c.y.first() {
            v.to_bits().hash(&mut h);
        }
        if let Some(&v) = c.y.last() {
            v.to_bits().hash(&mut h);
        }
        if let Some(&v) = c.y.get(c.y.len() / 2) {
            v.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

pub fn has_curves(results: &[CaseResult]) -> bool {
    results.iter().any(|r| !r.curves.is_empty())
}

fn key(c: &Curve) -> (String, String) {
    (c.comp.clone(), c.name.clone())
}

fn log_label(v: f64) -> String {
    viewkit::log_tick(v)
}

impl CurveView {
    /// Resets the bounds of every plot in the Curves tab back to its data.
    pub fn reset_views(&mut self) {
        self.reset = true;
    }

    /// Called when a new set of results arrives: keeps the selection that is still there, otherwise selects the curves.
    pub fn reset(&mut self, results: &[CaseResult]) {
        self.sel.retain(|k| results.iter().any(|r| r.curves.iter().any(|c| &key(c) == k)));
        if self.sel.is_empty() {
            let mut families: Vec<(String, String)> = Vec::new();
            for c in results.iter().flat_map(|r| r.curves.iter()) {
                let fam = (c.comp.clone(), family_base(&c.name).0.to_string());
                if !families.contains(&fam) {
                    if families.len() >= 2 && self.sel.len() >= 8 {
                        break;
                    }
                    families.push(fam.clone());
                }
                if self.sel.len() < 24 {
                    self.sel.insert(key(c));
                }
            }
        }
        let v_curves: Vec<(String, String)> = results
            .iter()
            .flat_map(|r| r.curves.iter())
            .filter(|c| c.x_unit == "V" && c.unit == "V")
            .map(key)
            .collect();
        self.snm_curve_a = v_curves.first().cloned();
        self.snm_curve_b = v_curves.get(1).cloned().or_else(|| self.snm_curve_a.clone());
        self.snm_cache = None;
    }

    fn render_curve_groups(
        ui: &mut egui::Ui,
        sel: &mut BTreeSet<(String, String)>,
        comps: &[&str],
        items_all: &[(&str, &str, &str)],
        id_prefix: &str,
    ) {
        for &c in comps {
            let items: Vec<_> = items_all.iter().filter(|a| a.0 == c).copied().collect();
            if items.is_empty() {
                continue;
            }
            let nsel = items.iter().filter(|a| sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
            let title = if nsel > 0 { format!("{c}  ({nsel})") } else { c.to_string() };
            egui::CollapsingHeader::new(title).id_salt(format!("{id_prefix}{c}")).default_open(true).show(ui, |ui| {
                // Group by family base name when multiple DC sweep family curves exist
                let mut bases: Vec<(&str, &str)> = vec![];
                for a in &items {
                    let b = (family_base(a.1).0, a.2);
                    if !bases.contains(&b) {
                        bases.push(b);
                    }
                }
                for (base, unit) in bases {
                    let members: Vec<_> =
                        items.iter().filter(|a| family_base(a.1).0 == base && a.2 == unit).copied().collect();
                    if members.len() == 1 && family_base(members[0].1).1.is_none() {
                        let a = members[0];
                        let k = (a.0.to_string(), a.1.to_string());
                        let mut on = sel.contains(&k);
                        let lbl =
                            if a.2.is_empty() || a.2 == "-" { a.1.to_string() } else { format!("{} [{}]", a.1, a.2) };
                        if ui.checkbox(&mut on, lbl).changed() {
                            if on {
                                sel.insert(k);
                            } else {
                                sel.remove(&k);
                            }
                        }
                    } else {
                        let m_sel =
                            members.iter().filter(|a| sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                        let mut fam_on = m_sel == members.len();
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut fam_on, "").changed() {
                                for a in &members {
                                    let k = (a.0.to_string(), a.1.to_string());
                                    if fam_on {
                                        sel.insert(k);
                                    } else {
                                        sel.remove(&k);
                                    }
                                }
                            }
                            let hdr = if unit.is_empty() || unit == "-" {
                                format!("{base} ({m_sel}/{})", members.len())
                            } else {
                                format!("{base} [{unit}] ({m_sel}/{})", members.len())
                            };
                            egui::CollapsingHeader::new(hdr)
                                .id_salt(format!("{id_prefix}fam_{c}_{base}_{unit}"))
                                .default_open(false)
                                .show(ui, |ui| {
                                    for a in &members {
                                        let k = (a.0.to_string(), a.1.to_string());
                                        let mut on = sel.contains(&k);
                                        let lbl = family_base(a.1).1.unwrap_or(a.1);
                                        if ui.checkbox(&mut on, lbl).changed() {
                                            if on {
                                                sel.insert(k);
                                            } else {
                                                sel.remove(&k);
                                            }
                                        }
                                    }
                                });
                        });
                    }
                }
            });
        }
    }

    /// Curves of all cases grouped by component (and DC-sweep family), with check boxes choosing the plotted ones.
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut all: Vec<(&str, &str, &str)> = vec![];
        // (any_finite, any_nonzero) across all cases
        let mut curve_stats: HashMap<(&str, &str), (bool, bool)> = HashMap::new();
        for c in results.iter().flat_map(|r| r.curves.iter()) {
            if !all.iter().any(|a| a.0 == c.comp && a.1 == c.name) {
                all.push((&c.comp, &c.name, &c.unit));
            }
            let entry = curve_stats.entry((c.comp.as_str(), c.name.as_str())).or_insert((false, false));
            if !entry.1 {
                for &v in &c.y {
                    if v.is_finite() {
                        entry.0 = true;
                        if v.abs() > viewkit::NEAR_ZERO_TOL {
                            entry.1 = true;
                            break;
                        }
                    }
                }
            }
        }
        let f = self.filter.to_lowercase();
        let hit =
            |a: &(&str, &str, &str)| f.is_empty() || a.0.to_lowercase().contains(&f) || a.1.to_lowercase().contains(&f);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Curves").strong());
            if ui.small_button("all").on_hover_text("Select every curve matching the filter").clicked() {
                self.sel.extend(all.iter().filter(|a| hit(a)).map(|a| (a.0.to_string(), a.1.to_string())));
            }
            if ui.small_button("clear").clicked() {
                self.sel.clear();
            }
        });
        viewkit::search_box(ui, ui.scope_id().with("curve_filter"), &mut self.filter, "Filter curves…", None);
        let mut comps: Vec<&str> = vec![];
        for a in &all {
            if !comps.contains(&a.0) {
                comps.push(a.0);
            }
        }
        comps.sort_unstable();
        let mut nz: Vec<(&str, &str, &str)> = vec![];
        let mut zr: Vec<(&str, &str, &str)> = vec![];
        for &a in all.iter().filter(|a| hit(a)) {
            if curve_stats.get(&(a.0, a.1)).is_some_and(|&(any_finite, any_nonzero)| any_finite && !any_nonzero) {
                zr.push(a);
            } else {
                nz.push(a);
            }
        }
        egui::ScrollArea::vertical().id_salt("curve_tree").show(ui, |ui| {
            Self::render_curve_groups(ui, &mut self.sel, &comps, &nz, "curve_");
            if !zr.is_empty() {
                let z_nsel = zr.iter().filter(|a| self.sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let z_title = if z_nsel > 0 {
                    format!("Zero value  ({z_nsel}/{})", zr.len())
                } else {
                    format!("Zero value  ({})", zr.len())
                };
                ui.add_space(4.0);
                let resp = egui::CollapsingHeader::new(RichText::new(z_title).strong().weak())
                    .id_salt("curve_zero_value")
                    .default_open(z_nsel > 0 || !f.is_empty())
                    .show(ui, |ui| {
                        Self::render_curve_groups(ui, &mut self.sel, &comps, &zr, "curve_zero_");
                    });
                resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
            }
        });
    }

    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case_on: &[bool]) {
        let reset = std::mem::take(&mut self.reset);
        let enabled = |ci: usize| case_on.get(ci).copied().unwrap_or(true);
        if !results.iter().enumerate().any(|(ci, _)| enabled(ci)) {
            ui.label(RichText::new("No case is enabled in the Cases list on the left.").weak());
            return;
        }
        let has_vtc = results.first().is_some_and(|r| r.kind == StudyKind::DcSweep)
            && results
                .iter()
                .enumerate()
                .filter(|(ci, _)| enabled(*ci))
                .any(|(_, r)| r.curves.iter().any(|c| c.x_unit == "V" && c.unit == "V"));
        if has_vtc {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.butterfly, "Butterfly / SNM overlay").on_hover_text(
                    "Plot VTC alongside its mirrored curve V_1(V_2) & V_2(V_1) and compute Static Noise Margin",
                );
            });
        }
        if has_vtc && self.butterfly {
            self.show_butterfly(ui, results, case_on, reset);
        }
        let on = |c: &Curve| self.sel.contains(&key(c));
        if !results.iter().enumerate().filter(|(ci, _)| enabled(*ci)).flat_map(|(_, r)| r.curves.iter()).any(on) {
            ui.label(RichText::new("Select curves in the tree on the left.").weak());
            return;
        }
        // plots: (x name, x unit, unit) in order of appearance
        let mut groups: Vec<(String, String, String)> = vec![];
        for c in results
            .iter()
            .enumerate()
            .filter(|(ci, _)| enabled(*ci))
            .flat_map(|(_, r)| r.curves.iter())
            .filter(|c| on(c))
        {
            let g = (c.x_name.clone(), c.x_unit.clone(), c.unit.clone());
            if !groups.contains(&g) {
                groups.push(g);
            }
        }
        // default log axes from the hints of the curves in a plot
        for g in &groups {
            let k = format!("{}|{}|{}", g.0, g.1, g.2);
            self.log.entry(k).or_insert_with(|| {
                let cs: Vec<&Curve> = results
                    .iter()
                    .enumerate()
                    .filter(|(ci, _)| enabled(*ci))
                    .flat_map(|(_, r)| r.curves.iter())
                    .filter(|c| c.x_name == g.0 && c.x_unit == g.1 && c.unit == g.2 && on(c))
                    .collect();
                (cs.iter().any(|c| c.log_x), cs.iter().any(|c| c.log_y))
            });
        }
        let ncases = case_on.iter().filter(|b| **b).count();
        let on = |c: &Curve| self.sel.contains(&key(c));
        let ctx = ui.ctx().clone();
        let dark = ui.visuals().dark_mode;
        let h = ((ui.available_height() - 40.0 * groups.len() as f32) / groups.len().max(1) as f32).max(170.0);
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (xn, xu, unit) in &groups {
                let gk = format!("{xn}|{xu}|{unit}");
                // units shown on the axes (click the axis chip to change; "-" = dimensionless)
                let (xnat, ynat) =
                    (if xu == "-" { "" } else { xu.as_str() }, if unit == "-" { "" } else { unit.as_str() });
                let (xs, ys) = (UnitSel::get(&ctx, xnat), UnitSel::get(&ctx, ynat));
                let (mut lx, mut ly) = self.log.get(&gk).copied().unwrap_or((false, false));
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(if unit == "-" { "dimensionless".to_string() } else { ys.shown.clone() })
                            .strong(),
                    );
                    ui.checkbox(&mut lx, "log x");
                    ui.checkbox(&mut ly, "log y");
                });
                self.log.insert(gk.clone(), (lx, ly));
                let mut plot =
                    viewkit::with_legend(ui, viewkit::plot(("curve", &gk, xu, &xs.shown, &ys.shown, lx, ly)).height(h));
                if reset {
                    plot = plot.reset();
                }
                let spacer = |i: egui_plot::GridInput| {
                    if i.bounds.1 - i.bounds.0 < 3.0 { [0.1, 0.5, 1.0] } else { [1.0, 2.0, 10.0] }
                };
                if lx {
                    plot = plot
                        .x_grid_spacer(egui_plot::uniform_grid_spacer(spacer))
                        .x_axis_formatter(|m, _| log_label(m.value));
                }
                if ly {
                    plot = plot
                        .y_grid_spacer(egui_plot::uniform_grid_spacer(spacer))
                        .y_axis_formatter(|m, _| log_label(m.value));
                }
                let resp = plot.show(ui, |pu| {
                    let mut hv = Hover::begin_scaled(pu, None, [!lx, !ly]);
                    let mut seen: Vec<(String, String)> = vec![];
                    for (ci, r) in results.iter().enumerate() {
                        if !enabled(ci) {
                            continue;
                        }
                        for c in
                            r.curves.iter().filter(|c| &c.x_name == xn && &c.x_unit == xu && &c.unit == unit && on(c))
                        {
                            let k = key(c);
                            if !seen.contains(&k) {
                                seen.push(k.clone());
                            }
                            let idx = seen.iter().position(|s| *s == k).unwrap_or(0);
                            let tx = |v: f64| if lx { v.log10() } else { v };
                            let ty = |v: f64| if ly { v.log10() } else { v };
                            let pts: Vec<[f64; 2]> =
                                c.x.iter()
                                    .zip(&c.y)
                                    .filter_map(|(x, y)| {
                                        let (xv, yv) = (xs.v(*x), ys.v(*y));
                                        (xv.is_finite() && yv.is_finite() && (!lx || xv > 0.0) && (!ly || yv > 0.0))
                                            .then(|| [tx(xv), ty(yv)])
                                    })
                                    .collect();
                            let label = if ncases > 1 {
                                format!("{}: {} — {}", c.comp, c.name, r.case_name)
                            } else {
                                format!("{}: {}", c.comp, c.name)
                            };
                            let col =
                                if ncases > 1 { theme::series_line(ci, dark) } else { theme::series_line(idx, dark) };
                            if pts.len() == 1 {
                                pu.points(Points::new(label, pts).radius(4.0).color(col));
                            } else {
                                let style = if ncases > 1 {
                                    match idx % 3 {
                                        0 => LineStyle::Solid,
                                        1 => LineStyle::dashed_dense(),
                                        _ => LineStyle::dotted_dense(),
                                    }
                                } else {
                                    LineStyle::Solid
                                };
                                hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
                            }
                        }
                    }
                    hv
                });
                let (ux, uy) = (lx, ly);
                resp.inner.paint_with(
                    ui,
                    &resp.transform,
                    xn,
                    &xs.shown,
                    &move |x| if ux { 10f64.powf(x) } else { x },
                    &move |y| if uy { 10f64.powf(y) } else { y },
                );
                let (xname, yname) = (
                    if lx { format!("{xn} (log scale)") } else { xn.clone() },
                    if ly { "log scale".to_string() } else { String::new() },
                );
                viewkit::axis_chips(
                    ui,
                    &resp.response,
                    &resp.transform,
                    Some((xname.as_str(), xnat)),
                    Some((yname.as_str(), ynat)),
                );
                ui.add_space(10.0);
            }
        });
    }

    fn show_butterfly(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case_on: &[bool], reset: bool) {
        let mut v_curves: Vec<&Curve> = vec![];
        let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
        for (ci, r) in results.iter().enumerate() {
            if !case_on.get(ci).copied().unwrap_or(true) {
                continue;
            }
            for c in r.curves.iter().filter(|c| c.x_unit == "V" && c.unit == "V") {
                if seen.insert(key(c)) {
                    v_curves.push(c);
                }
            }
        }
        if v_curves.is_empty() {
            return;
        }
        if self.snm_curve_a.as_ref().is_none_or(|k| !seen.contains(k)) {
            self.snm_curve_a = v_curves.first().map(|c| key(c));
        }
        if self.snm_curve_b.as_ref().is_none_or(|k| !seen.contains(k)) {
            self.snm_curve_b = v_curves.get(1).or_else(|| v_curves.first()).map(|c| key(c));
        }
        let label_of = |k: &Option<(String, String)>| {
            k.as_ref().map(|(c, n)| format!("{c}: {n}")).unwrap_or_else(|| "(none)".into())
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("VTC A:");
            egui::ComboBox::from_id_salt("snm_a").selected_text(label_of(&self.snm_curve_a)).width(160.0).show_ui(
                ui,
                |ui| {
                    for c in &v_curves {
                        let k = key(c);
                        ui.selectable_value(&mut self.snm_curve_a, Some(k), format!("{}: {}", c.comp, c.name));
                    }
                },
            );
            ui.label("VTC B (mirrored):");
            egui::ComboBox::from_id_salt("snm_b").selected_text(label_of(&self.snm_curve_b)).width(160.0).show_ui(
                ui,
                |ui| {
                    for c in &v_curves {
                        let k = key(c);
                        ui.selectable_value(&mut self.snm_curve_b, Some(k), format!("{}: {}", c.comp, c.name));
                    }
                },
            );
        });
        let find =
            |k: &Option<(String, String)>| k.as_ref().and_then(|k| v_curves.iter().find(|c| key(c) == *k).copied());
        if let (Some(ca), Some(cb)) = (find(&self.snm_curve_a), find(&self.snm_curve_b)) {
            let dark = ui.visuals().dark_mode;
            let fp = snm_fingerprint(ca, cb);
            let snm = match self.snm_cache {
                Some((k, res)) if k == fp => res,
                _ => {
                    let res = compute_snm(ca, cb);
                    self.snm_cache = Some((fp, res));
                    res
                }
            };
            if let Some((val, best_l, _, best_r, _)) = snm {
                ui.label(
                    RichText::new(format!(
                        "Static Noise Margin (SNM) = {} V ({} mV)  [left {} mV, right {} mV]",
                        viewkit::fmt2(val),
                        viewkit::fmt2(val * 1e3),
                        viewkit::fmt2(best_l * 1e3),
                        viewkit::fmt2(best_r * 1e3),
                    ))
                    .strong()
                    .color(theme::success(dark)),
                );
            }
            let vs = UnitSel::get(ui.ctx(), "V");
            let mut plot = viewkit::with_legend(
                ui,
                viewkit::plot(("butterfly", &ca.comp, &ca.name, &cb.comp, &cb.name, &vs.shown))
                    .height(240.0)
                    .data_aspect(1.0),
            );
            if reset {
                plot = plot.reset();
            }
            let resp = plot.show(ui, |pu| {
                let mut hv = Hover::begin(pu, None);
                let pts_a: Vec<[f64; 2]> =
                    ca.x.iter()
                        .copied()
                        .zip(ca.y.iter().copied())
                        .filter(|(x, y)| x.is_finite() && y.is_finite())
                        .map(|(x, y)| [vs.v(x), vs.v(y)])
                        .collect();
                let pts_b: Vec<[f64; 2]> =
                    cb.y.iter()
                        .copied()
                        .zip(cb.x.iter().copied())
                        .filter(|(x, y)| x.is_finite() && y.is_finite())
                        .map(|(x, y)| [vs.v(x), vs.v(y)])
                        .collect();
                hv.line(
                    pu,
                    format!("{}: {}", ca.comp, ca.name),
                    theme::series_line(0, dark),
                    2.0,
                    LineStyle::Solid,
                    &vs.shown,
                    pts_a,
                );
                hv.line(
                    pu,
                    format!("{}: {} (mirrored)", cb.comp, cb.name),
                    theme::series_line(1, dark),
                    2.0,
                    LineStyle::Solid,
                    &vs.shown,
                    pts_b,
                );
                if let Some((_, best_l, sq_l, best_r, sq_r)) = snm {
                    for (idx, (side, sq)) in [(best_l, sq_l), (best_r, sq_r)].into_iter().enumerate() {
                        if side <= 0.0 {
                            continue;
                        }
                        let x0 = vs.v(sq[0]);
                        let y0 = vs.v(sq[1]);
                        let s = vs.a * side;
                        let poly = vec![[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]];
                        pu.line(
                            egui_plot::Line::new(
                                if idx == 0 { "SNM square" } else { "" },
                                egui_plot::PlotPoints::from(poly),
                            )
                            .color(theme::success(dark))
                            .style(LineStyle::dashed_dense())
                            .width(1.6)
                            .allow_hover(false),
                        );
                    }
                }
                hv
            });
            resp.inner.paint(ui, &resp.transform, "V_1", &vs.shown);
            viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("V_1", "V")), Some(("V_2", "V")));
        }
    }
}
