//! Magnetics post-processing sub-panels: traces, quantities breakdown, B-H / psi-i, and profiles.

use super::paint::{paint_bh_plot, paint_demag_status, paint_l_diff_plot, paint_psi_i_plot, paint_stacked_bar};
use super::state::*;
use crate::app::theme as app_theme;
use crate::app::viewkit::{self, Hover, Qty, StatRow, Trace, UnitSel, fmt2};
use eframe::egui::{self, Color32, RichText};
use egui_plot::{Bar, BarChart, LineStyle};
use omp::mag::viz::{MagFrame, MagViz, ReluctanceBranchViz};
use omp::model::StudyKind;
use omp::run::CaseResult;
use std::collections::BTreeSet;
use std::f64::consts::TAU;

impl MagView {
    // =============================================================================================
    // Sub-Panel 4A: Traces (All Study Types)
    // =============================================================================================

    pub(super) fn show_traces(
        &self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        mag: &MagViz,
        cur_t: f64,
        cur_freq: Option<f64>,
        h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let comp_groups = mag_comp_groups(r);
        let sel_idx = self.selected_comp.as_deref().and_then(|sc| comp_groups.iter().position(|(name, _)| name == sc));
        let items = self.qs.plotted(sel_idx);

        let lookup_qty = |ci: usize, key: &str| -> Option<(&str, &Qty)> {
            let (cname, qs) = comp_groups.get(ci)?;
            let q = qs.iter().find(|q| q.key == key)?;
            Some((cname.as_str(), q))
        };

        if r.kind == StudyKind::Frequency && !r.spectra.is_empty() {
            let traces: Vec<Trace> = items
                .iter()
                .filter_map(|(ci, key)| {
                    let (cname, q) = lookup_qty(*ci, key)?;
                    let idx: usize = key.strip_prefix("sp:")?.parse().ok()?;
                    let sp = r.spectra.get(idx)?;
                    let pts: Vec<[f64; 2]> = sp.freq.iter().zip(&sp.data).map(|(&f, &y)| [f, y]).collect();
                    Some(Trace {
                        label: format!("{cname}: {}", q.name),
                        unit: q.unit.clone(),
                        pts,
                        color: self.qs.color(*ci, key, dark),
                    })
                })
                .collect();
            viewkit::trace_plots_by(ui, "mag_freq_trace", &traces, ("frequency", "Hz"), cur_freq, h, self.qs.each);
            return;
        }

        if let Some((sname, sunit)) = sweep_axis(r) {
            let traces: Vec<Trace> = items
                .iter()
                .filter_map(|(ci, key)| {
                    let (cname, q) = lookup_qty(*ci, key)?;
                    let pts = if let Some(s) = key.strip_prefix("cv:") {
                        let idx: usize = s.parse().ok()?;
                        let cv = r.curves.get(idx)?;
                        cv.x.iter().zip(&cv.y).map(|(&x, &y)| [x, y]).collect()
                    } else if let Some(s) = key.strip_prefix("ch:") {
                        let idx: usize = s.parse().ok()?;
                        let time = r.time_cow();
                        let vals = r.channel_cow(idx);
                        if vals.is_empty() {
                            return None;
                        }
                        time.iter().zip(vals.iter()).map(|(&x, &y)| [x, y]).collect()
                    } else if let Some(rest) = key.strip_prefix("dev:") {
                        let (di_s, tag) = rest.split_once(':')?;
                        let di: usize = di_s.parse().ok()?;
                        let dev = mag.devices.get(di)?;
                        eval_dev_series(dev, tag)
                    } else {
                        return None;
                    };
                    Some(Trace {
                        label: format!("{cname}: {}", q.name),
                        unit: q.unit.clone(),
                        pts,
                        color: self.qs.color(*ci, key, dark),
                    })
                })
                .collect();
            viewkit::trace_plots_by(ui, "mag_dc_trace", &traces, (&sname, &sunit), Some(cur_t), h, self.qs.each);
            return;
        }

        let is_single_state = r.kind == StudyKind::Static || (r.kind == StudyKind::Modal && r.sample_count() <= 2);
        if is_single_state {
            let rows: Vec<StatRow> = items
                .iter()
                .filter_map(|(ci, key)| {
                    let (cname, q) = lookup_qty(*ci, key)?;
                    let vals = if let Some(s) = key.strip_prefix("ch:") {
                        let idx: usize = s.parse().ok()?;
                        let v = r.channel_cow(idx);
                        if v.is_empty() {
                            return None;
                        }
                        v.into_owned()
                    } else if let Some(rest) = key.strip_prefix("dev:") {
                        let (di_s, tag) = rest.split_once(':')?;
                        let di: usize = di_s.parse().ok()?;
                        let dev = mag.devices.get(di)?;
                        eval_dev_series(dev, tag).into_iter().map(|p| p[1]).collect()
                    } else {
                        return None;
                    };
                    Some(StatRow {
                        label: format!("{cname}: {}", q.name),
                        unit: q.unit.clone(),
                        vals,
                        color: self.qs.color(*ci, key, dark),
                    })
                })
                .collect();
            let n_cols = rows.iter().map(|row| row.vals.len()).max().unwrap_or(1);
            let cols: Vec<&str> = if n_cols == 2 { vec!["initial", "equilibrium"] } else { vec!["value"] };
            viewkit::static_panel(ui, "mag_static", &cols, &rows, h);
            return;
        }

        let traces: Vec<Trace> = items
            .iter()
                .filter_map(|(ci, key)| {
                let (cname, q) = lookup_qty(*ci, key)?;
                let pts = if let Some(s) = key.strip_prefix("ch:") {
                    let idx: usize = s.parse().ok()?;
                    let time = r.time_cow();
                    let vals = r.channel_cow(idx);
                    if vals.is_empty() {
                        return None;
                    }
                    time.iter().zip(vals.iter()).map(|(&t, &y)| [t, y]).collect()
                } else if let Some(rest) = key.strip_prefix("dev:") {
                    let (di_s, tag) = rest.split_once(':')?;
                    let di: usize = di_s.parse().ok()?;
                    let dev = mag.devices.get(di)?;
                    eval_dev_series(dev, tag)
                } else {
                    return None;
                };
                Some(Trace {
                    label: format!("{cname}: {}", q.name),
                    unit: q.unit.clone(),
                    pts,
                    color: self.qs.color(*ci, key, dark),
                })
            })
            .collect();
        viewkit::trace_plots_by(ui, "mag_trace", &traces, ("time", "s"), Some(cur_t), h, self.qs.each);
    }

    // =============================================================================================
    // Sub-Panel 4B: Dedicated Magnetic Quantities Breakdown
    // =============================================================================================

    pub(super) fn show_quantities(&self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, h: f32) {
        egui::ScrollArea::both().id_salt("mag_quantities_scroll").max_height(h).show(ui, |ui| {
            self.show_quantities_contents(ui, r, mag, k, "tab");
        });
    }

    pub(super) fn show_quantities_contents(
        &self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        mag: &MagViz,
        k: usize,
        salt: &str,
    ) {
        let summary = self.summary_cache.as_ref().and_then(|c| c.summary.as_ref());
        let dark = ui.visuals().dark_mode;

        // 1. Energy & Loss Horizontal Bar Breakdown (natural height, stacks below 420 px)
        let mut tot_e = summary.map_or(0.0, |s| s.total_stored_energy_j);
        let tot_co = summary.map_or(0.0, |s| s.total_coenergy_j);
        let mut p_core = summary.map_or(0.0, |s| s.total_core_loss_w);
        let p_eddy = summary.map_or(0.0, |s| s.total_eddy_loss_w);
        let mut p_cu = summary.map_or(0.0, |s| s.total_copper_loss_w);
        if summary.is_none_or(|s| s.domains.is_empty()) {
            for d in &mag.devices {
                if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last()) {
                    tot_e += fr.energy_j.max(0.0);
                    p_core += fr.core_loss_w.max(0.0);
                    p_cu += fr.copper_loss_w.max(0.0);
                }
            }
        }
        let tot_loss = p_core + p_eddy + p_cu;
        if tot_e > 0.0 || tot_loss > 0.0 {
            let avail_w = ui.available_width();
            let side_by_side = tot_e > 0.0 && tot_loss > 0.0 && avail_w >= 420.0;
            let col_w = if side_by_side { (avail_w * 0.5 - 8.0).max(180.0) } else { avail_w.max(180.0) };
            let paint_energy = |ui: &mut egui::Ui| {
                ui.vertical(|ui| {
                    ui.set_max_width(col_w);
                    ui.label(RichText::new("Magnetic Energy Balance").strong().small());
                    let mut segs: Vec<(String, f64, Color32, Color32)> = Vec::new();
                    if let Some(s) = summary {
                        for (di, dom) in s.domains.iter().enumerate() {
                            if dom.stored_energy_j > 0.0 {
                                segs.push((
                                    dom.comp.clone(),
                                    dom.stored_energy_j,
                                    viewkit::pal_for(di, dark),
                                    viewkit::pal_text(di, dark),
                                ));
                            }
                        }
                    }
                    if segs.is_empty() {
                        for (di, d) in mag.devices.iter().enumerate() {
                            if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last())
                                && fr.energy_j > 0.0
                            {
                                segs.push((
                                    d.comp.clone(),
                                    fr.energy_j,
                                    viewkit::pal_for(di, dark),
                                    viewkit::pal_text(di, dark),
                                ));
                            }
                        }
                    }
                    paint_stacked_bar(ui, &segs, "J", dark);
                    if (tot_co - tot_e).abs() > 1e-9 * tot_e.max(1e-12) {
                        ui.label(
                            RichText::new(format!(
                                "Stored W_m = {} · Co-energy W'_m = {}",
                                viewkit::fmt_unit(tot_e, "J"),
                                viewkit::fmt_unit(tot_co, "J")
                            ))
                            .small()
                            .weak(),
                        );
                    }
                });
            };
            let paint_loss = |ui: &mut egui::Ui| {
                ui.vertical(|ui| {
                    ui.set_max_width(col_w);
                    ui.label(
                        RichText::new(format!("Loss Breakdown ({})", viewkit::fmt_unit(tot_loss, "W")))
                            .strong()
                            .small(),
                    );
                    let mut segs = Vec::new();
                    if p_core > 0.0 {
                        let c = app_theme::warn(dark);
                        segs.push(("Core".into(), p_core, c, c));
                    }
                    if p_eddy > 0.0 {
                        let c = app_theme::error(dark);
                        segs.push(("Eddy".into(), p_eddy, c, c));
                    }
                    if p_cu > 0.0 {
                        let c = app_theme::info(dark);
                        segs.push(("Copper".into(), p_cu, c, c));
                    }
                    paint_stacked_bar(ui, &segs, "W", dark);
                });
            };
            if side_by_side {
                ui.horizontal_top(|ui| {
                    paint_energy(ui);
                    paint_loss(ui);
                });
            } else {
                if tot_e > 0.0 {
                    paint_energy(ui);
                }
                if tot_loss > 0.0 {
                    paint_loss(ui);
                }
            }
            ui.add_space(4.0);
        }

        // 2. Windings
        if let Some(s) = summary
            && !s.windings.is_empty()
        {
            viewkit::section_header(ui, "Windings", None);
            clean_grid(
                ui,
                ("mag_qty_windings", salt),
                &["Winding", "I [A]", "V [V]", "Ψ [Wb]", "L [H]", "Back-EMF [V]", "P_cu [W]", "P_eddy [W]"],
                dark,
                |ui, row_ys| {
                    for (ri, w) in s.windings.iter().enumerate() {
                        if ri > 0 {
                            row_ys.push(ui.cursor().top() - 2.0);
                        }
                        ui.label(&w.comp);
                        ui.label(fmt2(w.current_a));
                        ui.label(fmt2(w.voltage_v));
                        ui.label(fmt2(w.flux_linkage_wb));
                        ui.label(fmt2(w.inductance_h));
                        ui.label(fmt2(w.back_emf_v));
                        ui.label(fmt2(w.copper_loss_w));
                        ui.label(fmt2(w.eddy_loss_w));
                        ui.end_row();
                    }
                },
            );
            ui.add_space(6.0);
        }

        // 3. Per-Region FE Stats & 0D Branches
        if let Some(s) = summary
            && !s.domains.is_empty()
        {
            let has_regions = s.domains.iter().any(|d| !d.regions.is_empty());
            if has_regions {
                viewkit::section_header(ui, "FE region field statistics", None);
                clean_grid(
                    ui,
                    ("mag_qty_regions", salt),
                    &[
                        "Domain / Region",
                        "Elems",
                        "Mean |B| [T]",
                        "Peak |B| [T]",
                        "Mean |H| [A/m]",
                        "Peak |J| [A/m²]",
                        "Energy [J]",
                        "Loss [W]",
                    ],
                    dark,
                    |ui, row_ys| {
                        let mut ri = 0usize;
                        for dom in &s.domains {
                            for reg in &dom.regions {
                                if ri > 0 {
                                    row_ys.push(ui.cursor().top() - 2.0);
                                }
                                ui.label(format!("{} · {}", dom.comp, reg.region));
                                ui.label(reg.elem_count.to_string());
                                ui.label(fmt2(reg.mean_b_t));
                                ui.label(fmt2(reg.peak_b_t));
                                ui.label(reg.mean_h_am.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.label(reg.peak_j_am2.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.label(reg.stored_energy_j.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.label(reg.loss_w.map(fmt2).unwrap_or_else(|| "–".into()));
                                ui.end_row();
                                ri += 1;
                            }
                        }
                    },
                );
                ui.add_space(6.0);
            }

            let has_branches = s.domains.iter().any(|d| !d.branches.is_empty());
            if has_branches {
                viewkit::section_header(ui, "0D reluctance network branches", None);
                clean_grid(
                    ui,
                    ("mag_qty_branches", salt),
                    &["Branch", "Kind", "Flux Φ", "|B| [T]", "|H| [A/m]", "Force [N]", "Energy [J]"],
                    dark,
                    |ui, row_ys| {
                        let mut ri = 0usize;
                        for dom in &s.domains {
                            for br in &dom.branches {
                                if ri > 0 {
                                    row_ys.push(ui.cursor().top() - 2.0);
                                }
                                ui.label(&br.comp);
                                ui.label(&br.kind);
                                let flux_txt = if br.flux_im_wb.abs() > 1e-18 {
                                    viewkit::phasor_text([br.flux_wb as f32, br.flux_im_wb as f32], "Wb")
                                } else {
                                    viewkit::fmt_unit(br.flux_wb, "Wb")
                                };
                                ui.label(flux_txt);
                                ui.label(fmt2(br.b_t));
                                ui.label(fmt2(br.h_am));
                                ui.label(fmt2(br.force_n));
                                ui.label(fmt2(br.energy_j));
                                ui.end_row();
                                ri += 1;
                            }
                        }
                    },
                );
                ui.add_space(6.0);
            }

            // Inductance matrix entries if present
            let ind_rows: Vec<_> = s
                .domains
                .iter()
                .flat_map(|d| d.inductances_h.iter().map(move |(k, v)| (d.comp.as_str(), k.as_str(), *v)))
                .collect();
            if !ind_rows.is_empty() {
                viewkit::section_header(ui, "Inductance matrix", None);
                clean_grid(ui, ("mag_qty_ind", salt), &["Domain", "Entry", "Value"], dark, |ui, row_ys| {
                    for (ri, (dc, kname, val)) in ind_rows.into_iter().enumerate() {
                        if ri > 0 {
                            row_ys.push(ui.cursor().top() - 2.0);
                        }
                        ui.label(dc);
                        ui.label(kname);
                        ui.label(viewkit::fmt_unit(val, "H"));
                        ui.end_row();
                    }
                });
                ui.add_space(6.0);
            }
        }

        // 4. Electromagnetic Forces & Torques
        let has_motions = summary.is_some_and(|s| !s.motions.is_empty());
        if has_motions && let Some(s) = summary {
            viewkit::section_header(ui, "Electromagnetic forces & torques", None);
            clean_grid(
                ui,
                ("mag_qty_motions", salt),
                &["Component", "F (x, y, z) [N]", "|F| [N]", "T (x, y, z) [N·m]", "|T| [N·m]", "Disp", "Vel"],
                dark,
                |ui, row_ys| {
                    for (ri, m) in s.motions.iter().enumerate() {
                        if ri > 0 {
                            row_ys.push(ui.cursor().top() - 2.0);
                        }
                        ui.label(&m.comp);
                        ui.label(format!("({}, {}, {})", fmt2(m.force_n[0]), fmt2(m.force_n[1]), fmt2(m.force_n[2])));
                        ui.label(fmt2(m.force_mag_n));
                        ui.label(format!("({}, {}, {})", fmt2(m.torque_nm[0]), fmt2(m.torque_nm[1]), fmt2(m.torque_nm[2])));
                        ui.label(fmt2(m.torque_mag_nm));
                        ui.label(m.displacement.map(fmt2).unwrap_or_else(|| "–".into()));
                        ui.label(m.velocity.map(fmt2).unwrap_or_else(|| "–".into()));
                        ui.end_row();
                    }
                },
            );
            ui.add_space(6.0);
        }

        // 5. Permanent Magnets & Demag Status
        let pm_branches: Vec<&ReluctanceBranchViz> = summary
            .map(|s| s.domains.iter().flat_map(|d| d.branches.iter()).filter(|b| b.kind == "mag_pm").collect())
            .unwrap_or_default();
        let has_fe_mags = summary.is_some_and(|s| !s.magnets.is_empty());
        if has_fe_mags || !pm_branches.is_empty() {
            viewkit::section_header(ui, "Permanent magnets & demagnetization", None);
            clean_grid(
                ui,
                ("mag_qty_magnets", salt),
                &["Magnet", "Mean |B| [T]", "Min H_∥ [A/m]", "Demag margin", "Status"],
                dark,
                |ui, row_ys| {
                    let mut ri = 0usize;
                    if let Some(s) = summary {
                        for m in &s.magnets {
                            if ri > 0 {
                                row_ys.push(ui.cursor().top() - 2.0);
                            }
                            ui.label(&m.comp);
                            ui.label(fmt2(m.mean_b_t));
                            ui.label(fmt2(m.min_h_parallel_am));
                            ui.label(viewkit::fmt_pct(m.demag_margin_pct));
                            paint_demag_status(ui, m.demagnetized, m.demag_margin_pct, dark);
                            ui.end_row();
                            ri += 1;
                        }
                    }
                    for b in pm_branches {
                        if ri > 0 {
                            row_ys.push(ui.cursor().top() - 2.0);
                        }
                        ui.label(&b.comp);
                        ui.label(fmt2(b.b_t.abs()));
                        ui.label(fmt2(b.h_am));
                        ui.label(viewkit::fmt_pct(b.demag_margin_pct));
                        paint_demag_status(ui, b.demagnetized, b.demag_margin_pct, dark);
                        ui.end_row();
                        ri += 1;
                    }
                },
            );
            ui.add_space(6.0);
        }

        // 6. Spatial Probes (2D + 3D + channel probes)
        let groups = build_groups(mag);
        let has_2d_probes = groups.iter().any(|g| g.members.first().is_some_and(|d| !d.probes.is_empty()));
        let has_3d_probes = r.mag_3d.as_ref().is_some_and(|m3| m3.domains.iter().any(|d| !d.probes.is_empty()));
        let has_ch_probes = summary.is_some_and(|s| !s.probes.is_empty());
        if has_2d_probes || has_3d_probes || has_ch_probes {
            viewkit::section_header(ui, "Spatial field probes", None);
            clean_grid(
                ui,
                ("mag_qty_probes", salt),
                &["Probe", "Position [m]", "|B| [T]", "B components [T]", "|H| [A/m]", "|J| [A/m²]"],
                dark,
                |ui, row_ys| {
                    let mut ri = 0usize;
                    let mut shown_names: BTreeSet<String> = BTreeSet::new();
                    for g in &groups {
                        let frames: Vec<&MagFrame> =
                            g.members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
                        if frames.len() == g.members.len()
                            && let Some(d0) = g.members.first()
                        {
                            for pr in &d0.probes {
                                if ri > 0 {
                                    row_ys.push(ui.cursor().top() - 2.0);
                                }
                                shown_names.insert(pr.name.clone());
                                ui.label(&pr.name);
                                ui.label(format!("({}, {})", fmt2(pr.pos[0]), fmt2(pr.pos[1])));
                                if let Some(hit) =
                                    sample_at_point(&g.members, &frames, [pr.pos[0] as f32, pr.pos[1] as f32], None)
                                {
                                    let bmag = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by));
                                    ui.label(fmt2(bmag as f64));
                                    ui.label(format!("({}, {})", fmt2(hit.bx as f64), fmt2(hit.by as f64)));
                                    ui.label(fmt2(hit.hx.hypot(hit.hy) as f64));
                                    ui.label(fmt2(hit.jz as f64));
                                } else {
                                    for _ in 0..4 {
                                        ui.label("–");
                                    }
                                }
                                ui.end_row();
                                ri += 1;
                            }
                        }
                    }
                    if let Some(m3d) = &r.mag_3d {
                        for dom in &m3d.domains {
                            let Some(fr) = dom.frames.get(k).or_else(|| dom.frames.last()) else { continue };
                            for pr in &dom.probes {
                                if ri > 0 {
                                    row_ys.push(ui.cursor().top() - 2.0);
                                }
                                shown_names.insert(pr.name.clone());
                                ui.label(&pr.name);
                                ui.label(format!("({}, {}, {})", fmt2(pr.pos[0]), fmt2(pr.pos[1]), fmt2(pr.pos[2])));
                                if let Some((b3, bm, hm, jm)) = sample_3d_point(dom, fr, pr.pos) {
                                    ui.label(fmt2(bm));
                                    ui.label(format!("({}, {}, {})", fmt2(b3[0]), fmt2(b3[1]), fmt2(b3[2])));
                                    ui.label(if hm > 0.0 { fmt2(hm) } else { "–".into() });
                                    ui.label(if jm > 0.0 { fmt2(jm) } else { "–".into() });
                                } else {
                                    for _ in 0..4 {
                                        ui.label("–");
                                    }
                                }
                                ui.end_row();
                                ri += 1;
                            }
                        }
                    }
                    if let Some(s) = summary {
                        for pr in &s.probes {
                            if shown_names.contains(&pr.comp) {
                                continue;
                            }
                            if ri > 0 {
                                row_ys.push(ui.cursor().top() - 2.0);
                            }
                            ui.label(&pr.comp);
                            ui.label("–");
                            ui.label(fmt2(pr.b_mag_t));
                            ui.label(format!("({}, {}, {})", fmt2(pr.b_t[0]), fmt2(pr.b_t[1]), fmt2(pr.b_t[2])));
                            ui.label(fmt2(pr.h_mag_am));
                            ui.label(fmt2(pr.jz_am2));
                            ui.end_row();
                            ri += 1;
                        }
                    }
                },
            );
            ui.add_space(6.0);
        }

        // 7. Circuit-Native Magnetic Devices
        if !mag.devices.is_empty() {
            viewkit::section_header(ui, "Magnetic devices", None);
            clean_grid(
                ui,
                ("mag_qty_devices", salt),
                &["Device", "Kind", "I [A]", "V [V]", "ψ [Wb]", "|B| [T]", "L [H]", "F [N]", "T [N·m]", "W_m [J]"],
                dark,
                |ui, row_ys| {
                    let mut ri = 0usize;
                    for d in &mag.devices {
                        let Some(f) = d.frames.get(k).or_else(|| d.frames.last()) else { continue };
                        if ri > 0 {
                            row_ys.push(ui.cursor().top() - 2.0);
                        }
                        ui.label(&d.comp);
                        ui.label(d.kind.trim_start_matches("el_"));
                        ui.label(fmt2(f.current_a));
                        ui.label(fmt2(f.voltage_v));
                        ui.label(fmt2(f.flux_wb));
                        ui.label(fmt2(f.b_t));
                        ui.label(fmt2(f.inductance_h));
                        ui.label(fmt2(f.force_n));
                        ui.label(fmt2(f.torque_nm));
                        ui.label(fmt2(f.energy_j));
                        ui.end_row();
                        ri += 1;
                    }
                },
            );
            ui.add_space(6.0);
        }

        // 8. Harmonic Spectra Peaks & Summary Metrics
        if let Some(s) = summary
            && !s.spectra_peaks.is_empty()
        {
            viewkit::section_header(ui, "Harmonic spectra peaks", None);
            clean_grid(
                ui,
                ("mag_qty_spec_peaks", salt),
                &["Component", "Quantity", "Peak value", "At frequency"],
                dark,
                |ui, row_ys| {
                    for (ri, sp) in s.spectra_peaks.iter().enumerate() {
                        if ri > 0 {
                            row_ys.push(ui.cursor().top() - 2.0);
                        }
                        ui.label(&sp.comp);
                        ui.label(&sp.name);
                        ui.label(viewkit::fmt_unit(sp.peak_value, &sp.unit));
                        ui.label(viewkit::fmt_unit(sp.peak_freq_hz, "Hz"));
                        ui.end_row();
                    }
                },
            );
            ui.add_space(6.0);
        }

        let comps = known_mag_comps(r);
        let mag_metrics: Vec<_> =
            r.metrics.iter().filter(|(c, n, _, _)| comps.contains(c) || is_mag_channel(c, n)).collect();
        if !mag_metrics.is_empty() {
            viewkit::section_header(ui, "Summary metrics", None);
            clean_grid(ui, ("mag_qty_metrics", salt), &["Component", "Metric", "Value"], dark, |ui, row_ys| {
                for (ri, (c, n, v, u)) in mag_metrics.into_iter().enumerate() {
                    if ri > 0 {
                        row_ys.push(ui.cursor().top() - 2.0);
                    }
                    ui.label(c);
                    ui.label(n);
                    ui.label(viewkit::fmt_unit(*v, u));
                    ui.end_row();
                }
            });
        }
    }

    // =============================================================================================
    // Sub-Panel 4C: B-H Hysteresis Loop & ψ(i) / L_diff(i)
    // =============================================================================================

    pub(super) fn show_bh_psi(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        mag: &MagViz,
        k: usize,
        cur_t: f64,
        h: f32,
    ) {
        let cores = collect_bh_cores(mag);
        let psi_list = collect_psi_i_series(r, mag);
        let has_bh = !cores.is_empty();
        let has_psi = !psi_list.is_empty();
        if !has_bh && !has_psi {
            ui.label(RichText::new("No core B-H or winding ψ(i) data available in this case.").weak());
            return;
        }
        if has_bh && !has_psi {
            self.bh_view_mode = BhViewMode::BhCurve;
        } else if !has_bh && has_psi {
            self.bh_view_mode = BhViewMode::PsiI;
        }

        // Controls header
        ui.horizontal_wrapped(|ui| {
            if has_bh && has_psi {
                ui.selectable_value(&mut self.bh_view_mode, BhViewMode::Both, "B-H & ψ-i");
                ui.selectable_value(&mut self.bh_view_mode, BhViewMode::BhCurve, "B-H Loop");
                ui.selectable_value(&mut self.bh_view_mode, BhViewMode::PsiI, "ψ(i) & L_diff(i)");
                ui.separator();
            }
            if has_bh && self.bh_view_mode != BhViewMode::PsiI && cores.len() > 1 {
                self.core_idx = self.core_idx.min(cores.len() - 1);
                egui::ComboBox::from_id_salt("mag_bh_core_sel").selected_text(&cores[self.core_idx].comp).show_ui(
                    ui,
                    |ui| {
                        for (i, c) in cores.iter().enumerate() {
                            ui.selectable_value(&mut self.core_idx, i, &c.comp);
                        }
                    },
                );
            }
            if has_psi && self.bh_view_mode != BhViewMode::BhCurve && psi_list.len() > 1 {
                self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                egui::ComboBox::from_id_salt("mag_psi_sel").selected_text(&psi_list[self.psi_idx].comp).show_ui(
                    ui,
                    |ui| {
                        for (i, s) in psi_list.iter().enumerate() {
                            ui.selectable_value(&mut self.psi_idx, i, &s.comp);
                        }
                    },
                );
            }
        });

        let ph = (h - 32.0).max(120.0);
        let avail_w = ui.available_width();
        let stack = avail_w < 360.0;
        match self.bh_view_mode {
            BhViewMode::BhCurve if has_bh => {
                self.core_idx = self.core_idx.min(cores.len() - 1);
                paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, avail_w, ph);
            }
            BhViewMode::PsiI if has_psi => {
                self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                let s = &psi_list[self.psi_idx];
                if stack {
                    egui::ScrollArea::vertical().id_salt("mag_psi_stack").max_height(ph).show(ui, |ui| {
                        let w = ui.available_width().max(150.0);
                        paint_psi_i_plot(ui, s, k, cur_t, w, ph.max(140.0));
                        ui.add_space(6.0);
                        paint_l_diff_plot(ui, s, k, cur_t, w, ph.max(140.0));
                    });
                } else {
                    let half_w = (avail_w * 0.5 - 6.0).max(150.0);
                    ui.horizontal_top(|ui| {
                        paint_psi_i_plot(ui, s, k, cur_t, half_w, ph);
                        paint_l_diff_plot(ui, s, k, cur_t, half_w, ph);
                    });
                }
            }
            _ => {
                if stack && has_bh && has_psi {
                    egui::ScrollArea::vertical().id_salt("mag_bh_stack").max_height(ph).show(ui, |ui| {
                        let w = ui.available_width().max(150.0);
                        self.core_idx = self.core_idx.min(cores.len() - 1);
                        paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, w, ph.max(140.0));
                        ui.add_space(6.0);
                        self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                        paint_psi_i_plot(ui, &psi_list[self.psi_idx], k, cur_t, w, ph.max(140.0));
                    });
                } else {
                    let half_w = if has_bh && has_psi { (avail_w * 0.5 - 6.0).max(150.0) } else { avail_w.max(150.0) };
                    ui.horizontal_top(|ui| {
                        if has_bh {
                            self.core_idx = self.core_idx.min(cores.len() - 1);
                            paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, half_w, ph);
                        }
                        if has_psi {
                            self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                            paint_psi_i_plot(ui, &psi_list[self.psi_idx], k, cur_t, half_w, ph);
                        }
                    });
                }
            }
        }
    }

    // =============================================================================================
    // Sub-Panel 4D: Spatial Line Profile Cut & Air-Gap Br/Bθ + FFT (with THD)
    // =============================================================================================

    pub(super) fn show_profile_airgap(&mut self, ui: &mut egui::Ui, r: &CaseResult, mag: &MagViz, k: usize, h: f32) {
        let groups = build_groups(mag);
        let is_3d = self.mode == CanvasMode::Slice3d && omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let is_2d_planar = !is_3d && groups.get(self.domain).is_some_and(|g| !g.axisymmetric);

        if is_3d {
            self.show_3d_line_profile(ui, r, k, h);
            return;
        }
        if !is_2d_planar {
            self.profile_mode = ProfileSubMode::LineCut;
        }

        ui.horizontal_wrapped(|ui| {
            if is_2d_planar {
                ui.selectable_value(&mut self.profile_mode, ProfileSubMode::AirGap, "Air-Gap Br/Bθ & FFT");
                ui.selectable_value(&mut self.profile_mode, ProfileSubMode::LineCut, "Line Profile Cut");
                ui.separator();
            }
            if self.profile_mode == ProfileSubMode::LineCut {
                let axi = groups.get(self.domain).is_some_and(|g| g.axisymmetric);
                ui.selectable_value(
                    &mut self.cut_orient,
                    CutOrientation::Horizontal,
                    if axi { "Radial (r)" } else { "Horizontal" },
                );
                ui.selectable_value(
                    &mut self.cut_orient,
                    CutOrientation::Vertical,
                    if axi { "Axial (z)" } else { "Vertical" },
                );
                if !axi {
                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Radial, "Radial");
                }
                ui.selectable_value(&mut self.cut_orient, CutOrientation::Custom, "Custom");
                if self.cut_orient != CutOrientation::Custom {
                    ui.add(egui::Slider::new(&mut self.cut_frac, 0.02..=0.98).max_decimals(2).show_value(false));
                } else {
                    let (wlo, whi) = self
                        .geom_cache
                        .as_ref()
                        .map(|gc| (gc.lo, gc.hi))
                        .unwrap_or(([-0.05, -0.05], [0.05, 0.05]));
                    let spd = ((whi[0] - wlo[0]).abs().max((whi[1] - wlo[1]).abs()) * 0.005).max(1e-5) as f64;
                    ui.label("A [m]");
                    ui.add(egui::DragValue::new(&mut self.cut_start[0]).speed(spd));
                    ui.add(egui::DragValue::new(&mut self.cut_start[1]).speed(spd));
                    ui.label("B [m]");
                    ui.add(egui::DragValue::new(&mut self.cut_end[0]).speed(spd));
                    ui.add(egui::DragValue::new(&mut self.cut_end[1]).speed(spd));
                }
                ui.separator();
                ui.selectable_value(&mut self.profile_qty, ProfileQty::BComp, "B components");
                ui.selectable_value(&mut self.profile_qty, ProfileQty::BMag, "|B|");
                ui.selectable_value(&mut self.profile_qty, ProfileQty::HMag, "|H|");
                ui.selectable_value(&mut self.profile_qty, ProfileQty::JMag, "|J|");
            }
        });

        let ph = (h - 32.0).max(120.0);
        match self.profile_mode {
            ProfileSubMode::AirGap if is_2d_planar => self.show_air_gap_plot(ui, &groups, k, ph),
            _ => self.show_2d_line_profile(ui, &groups, k, ph),
        }
    }

    pub(super) fn show_2d_line_profile(&self, ui: &mut egui::Ui, groups: &[DomainGroup<'_>], k: usize, h: f32) {
        let Some(g) = groups.get(self.domain) else { return };
        let frames: Vec<&MagFrame> =
            g.members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
        if frames.len() != g.members.len() {
            return;
        }
        let (wlo, whi) = self.geom_cache.as_ref().map(|gc| (gc.lo, gc.hi)).unwrap_or(([-0.05, -0.05], [0.05, 0.05]));
        let (ca, cb) = self.active_cut_endpoints(wlo, whi, g.axisymmetric);
        let total_len = ((cb[0] - ca[0]) as f64).hypot((cb[1] - ca[1]) as f64);
        if total_len < 1e-12 {
            ui.label(RichText::new("Zero-length cut line.").weak());
            return;
        }

        let n = 160usize;
        let mut s_bmag = Vec::with_capacity(n);
        let mut s_bx = Vec::with_capacity(n);
        let mut s_by = Vec::with_capacity(n);
        let mut s_hmag = Vec::with_capacity(n);
        let mut s_jmag = Vec::with_capacity(n);

        // Use actual coordinate on X-axis when aligned with horizontal/vertical cut
        let (x_lbl, coord_mode) = match self.cut_orient {
            CutOrientation::Horizontal => (if g.axisymmetric { "r" } else { "x" }, 1u8),
            CutOrientation::Vertical => (if g.axisymmetric { "z" } else { "y" }, 2u8),
            CutOrientation::Radial if g.axisymmetric => ("r", 1u8),
            _ => ("distance s", 0u8),
        };

        for i in 0..n {
            let f = i as f32 / (n - 1) as f32;
            let wp = [ca[0] + f * (cb[0] - ca[0]), ca[1] + f * (cb[1] - ca[1])];
            let xval = match coord_mode {
                1 => wp[0] as f64,
                2 => wp[1] as f64,
                _ => f as f64 * total_len,
            };
            if let Some(hit) = sample_at_point(&g.members, &frames, wp, None) {
                let bm = hit.b_mag_override.unwrap_or_else(|| hit.bx.hypot(hit.by)) as f64;
                s_bmag.push((xval, bm));
                s_bx.push((xval, hit.bx as f64));
                s_by.push((xval, hit.by as f64));
                s_hmag.push((xval, hit.hx.hypot(hit.hy) as f64));
                s_jmag.push((xval, hit.jz as f64));
            }
        }

        let ctx = ui.ctx().clone();
        let xs = UnitSel::get(&ctx, "m");
        let y_native = match self.profile_qty {
            ProfileQty::BComp | ProfileQty::BMag => "T",
            ProfileQty::HMag => "A/m",
            ProfileQty::JMag => "A/m²",
        };
        let ys = UnitSel::get(&ctx, y_native);

        let dark = ui.visuals().dark_mode;
        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_2d_profile", &xs.shown, &ys.shown, self.profile_qty as u8)).height(h),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            match self.profile_qty {
                ProfileQty::BComp => {
                    let (la, lb) = if g.axisymmetric { ("B_r", "B_z") } else { ("B_x", "B_y") };
                    hv.line(
                        pu,
                        "|B|",
                        viewkit::pal_for(0, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bmag.iter().copied()),
                    );
                    hv.line(
                        pu,
                        la,
                        viewkit::pal_for(1, dark),
                        1.5,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bx.iter().copied()),
                    );
                    hv.line(
                        pu,
                        lb,
                        viewkit::pal_for(2, dark),
                        1.5,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_by.iter().copied()),
                    );
                }
                ProfileQty::BMag => {
                    hv.line(
                        pu,
                        "|B|",
                        viewkit::pal_for(0, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bmag.iter().copied()),
                    );
                }
                ProfileQty::HMag => {
                    hv.line(
                        pu,
                        "|H|",
                        viewkit::pal_for(5, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_hmag.iter().copied()),
                    );
                }
                ProfileQty::JMag => {
                    hv.line(
                        pu,
                        "|J|",
                        viewkit::pal_for(1, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_jmag.iter().copied()),
                    );
                }
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, x_lbl, &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((x_lbl, "m")), Some(("", y_native)));
    }

    pub(super) fn show_3d_line_profile(&mut self, ui: &mut egui::Ui, r: &CaseResult, k: usize, h: f32) {
        let dark = ui.visuals().dark_mode;
        // Plane the line is cut from: axis and position (the field itself is shown in the 3D scene)
        ui.horizontal_wrapped(|ui| {
            ui.label("Cut plane");
            for (ax, lbl) in [(0usize, "X"), (1, "Y"), (2, "Z")] {
                if ui.selectable_label(self.slice_axis == ax, lbl).clicked() {
                    self.slice_axis = ax;
                    self.slice3d_cache = None;
                    self.cut3d_custom = false;
                }
            }
            if ui
                .add(egui::Slider::new(&mut self.slice_pos, 0.02..=0.98).max_decimals(2).show_value(false))
                .on_hover_text("Position of the cut plane across the domain")
                .changed()
            {
                self.slice3d_cache = None;
            }
        });
        if let Some(m3d) = &r.mag_3d
            && !m3d.domains.is_empty()
        {
            let di = self.domain_3d.min(m3d.domains.len() - 1);
            if let Some(fr0) = m3d.domains[di].frames.first() {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Field");
                    egui::ComboBox::from_id_salt("mag_profile_field_3d")
                        .selected_text(self.slice_field.name())
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            for f in Mag3dSliceField::ALL {
                                if f.available(fr0)
                                    && ui.selectable_label(self.slice_field == f, f.name()).clicked()
                                {
                                    self.slice_field = f;
                                    self.slice3d_cache = None;
                                }
                            }
                        });
                });
            }
            self.ensure_slice3d_cache(r.case, di, &m3d.domains[di], k);
        }
        let (ua, va) = slice_plane_axes(self.slice_axis);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("3D Line Profile:").strong());
            if ui
                .selectable_label(
                    !self.cut3d_custom && self.cut3d_horiz,
                    format!("Along {}", axis_name(ua).to_uppercase()),
                )
                .clicked()
            {
                self.cut3d_custom = false;
                self.cut3d_horiz = true;
            }
            if ui
                .selectable_label(
                    !self.cut3d_custom && !self.cut3d_horiz,
                    format!("Along {}", axis_name(va).to_uppercase()),
                )
                .clicked()
            {
                self.cut3d_custom = false;
                self.cut3d_horiz = false;
            }
            if ui.selectable_label(self.cut3d_custom, "Custom").clicked() {
                if !self.cut3d_custom
                    && let Some(sc) = &self.slice3d_cache
                {
                    let (a, b) = self.active_3d_cut_endpoints(sc.lo_2d, sc.hi_2d);
                    self.cut3d_start = a;
                    self.cut3d_end = b;
                }
                self.cut3d_custom = true;
            }
            if !self.cut3d_custom {
                ui.add(egui::Slider::new(&mut self.cut3d_frac, 0.05..=0.95).max_decimals(2).text("offset"));
            }
            ui.separator();
            ui.selectable_value(&mut self.profile_qty, ProfileQty::BComp, "Bx/By/Bz");
            ui.selectable_value(&mut self.profile_qty, ProfileQty::BMag, "|B|");
            ui.selectable_value(&mut self.profile_qty, ProfileQty::HMag, "|H|");
            ui.selectable_value(&mut self.profile_qty, ProfileQty::JMag, "|J|");
        });

        let Some(sc) = &self.slice3d_cache else {
            ui.label(RichText::new("No 3D slice available for profiling.").weak());
            return;
        };
        let (ca, cb) = self.active_3d_cut_endpoints(sc.lo_2d, sc.hi_2d);
        let total_len = ((cb[0] - ca[0]) as f64).hypot((cb[1] - ca[1]) as f64);
        let x_lbl = if self.cut3d_custom {
            "distance s"
        } else if self.cut3d_horiz {
            axis_name(ua)
        } else {
            axis_name(va)
        };

        let n = 140usize;
        let mut s_bm = Vec::with_capacity(n);
        let mut s_bx = Vec::with_capacity(n);
        let mut s_by = Vec::with_capacity(n);
        let mut s_bz = Vec::with_capacity(n);
        let mut s_hm = Vec::with_capacity(n);
        let mut s_jm = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f32 / (n - 1) as f32;
            let pt = [ca[0] + t * (cb[0] - ca[0]), ca[1] + t * (cb[1] - ca[1])];
            let xval = if self.cut3d_custom {
                t as f64 * total_len
            } else if self.cut3d_horiz {
                pt[0] as f64
            } else {
                pt[1] as f64
            };
            if let Some((st, _)) = sample_slice3d(sc, pt) {
                s_bm.push((xval, st.b_mag as f64));
                s_bx.push((xval, st.b3[0] as f64));
                s_by.push((xval, st.b3[1] as f64));
                s_bz.push((xval, st.b3[2] as f64));
                s_hm.push((xval, st.h_mag as f64));
                s_jm.push((xval, st.j_mag as f64));
            }
        }

        let ctx = ui.ctx().clone();
        let xs = UnitSel::get(&ctx, "m");
        let y_native = match self.profile_qty {
            ProfileQty::BComp | ProfileQty::BMag => "T",
            ProfileQty::HMag => "A/m",
            ProfileQty::JMag => "A/m²",
        };
        let ys = UnitSel::get(&ctx, y_native);
        let ph = (h - 32.0).max(120.0);

        let resp = viewkit::with_legend(
            ui,
            viewkit::plot(("mag_3d_profile", &xs.shown, &ys.shown, self.profile_qty as u8)).height(ph),
        )
        .show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);
            match self.profile_qty {
                ProfileQty::BComp => {
                    hv.line(
                        pu,
                        "|B|",
                        viewkit::pal_for(0, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bm.iter().copied()),
                    );
                    hv.line(
                        pu,
                        "B_x",
                        viewkit::pal_for(1, dark),
                        1.4,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bx.iter().copied()),
                    );
                    hv.line(
                        pu,
                        "B_y",
                        viewkit::pal_for(2, dark),
                        1.4,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_by.iter().copied()),
                    );
                    hv.line(
                        pu,
                        "B_z",
                        viewkit::pal_for(3, dark),
                        1.6,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bz.iter().copied()),
                    );
                }
                ProfileQty::BMag => {
                    hv.line(
                        pu,
                        "|B|",
                        viewkit::pal_for(0, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_bm.iter().copied()),
                    );
                }
                ProfileQty::HMag => {
                    hv.line(
                        pu,
                        "|H|",
                        viewkit::pal_for(5, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_hm.iter().copied()),
                    );
                }
                ProfileQty::JMag => {
                    hv.line(
                        pu,
                        "|J|",
                        viewkit::pal_for(1, dark),
                        2.0,
                        LineStyle::Solid,
                        &ys.shown,
                        ys.xy(&xs, s_jm.iter().copied()),
                    );
                }
            }
            hv
        });
        resp.inner.paint(ui, &resp.transform, x_lbl, &xs.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((x_lbl, "m")), Some(("", y_native)));
    }

    pub(super) fn show_air_gap_plot(&mut self, ui: &mut egui::Ui, groups: &[DomainGroup<'_>], k: usize, h: f32) {
        let Some(g) = groups.get(self.domain) else { return };
        let members = &g.members;
        let frames: Vec<&MagFrame> =
            members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
        if frames.len() != members.len() {
            return;
        }
        let max_r = self
            .geom_cache
            .as_ref()
            .map(|gc| (gc.hi[0].abs().max(gc.lo[0].abs())).hypot(gc.hi[1].abs().max(gc.lo[1].abs())) as f64)
            .unwrap_or(0.2)
            .max(1e-3);

        let n = self.gap_n_pts.max(36);
        let mut br_pts = Vec::with_capacity(n);
        let mut bt_pts = Vec::with_capacity(n);
        let mut br_vals = Vec::with_capacity(n);
        for i in 0..n {
            let th = (i as f64) * TAU / (n as f64);
            let (s, c) = th.sin_cos();
            let wp = [(self.gap_radius * c) as f32, (self.gap_radius * s) as f32];
            let (bx, by) = sample_at_point(members, &frames, wp, None)
                .map(|hit| (hit.bx as f64, hit.by as f64))
                .unwrap_or((0.0, 0.0));
            let br = bx * c + by * s;
            let bt = -bx * s + by * c;
            let deg = th.to_degrees();
            br_pts.push([deg, br]);
            bt_pts.push([deg, bt]);
            br_vals.push(br);
        }

        // Spatial harmonic spectrum of B_r(θ) up to harmonic 24 + THD computation
        let nh = 24usize.min(n / 2);
        let mut amps = Vec::with_capacity(nh + 1);
        for m in 0..=nh {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &val) in br_vals.iter().enumerate() {
                let ang = (m as f64) * (i as f64) * TAU / (n as f64);
                re += val * ang.cos();
                im -= val * ang.sin();
            }
            let scale = if m == 0 { 1.0 } else { 2.0 } / (n as f64);
            amps.push((re * re + im * im).sqrt() * scale);
        }
        let mut fund_m = 1usize;
        let mut fund_a = 0.0f64;
        for (m, &a) in amps.iter().enumerate().skip(1) {
            if a > fund_a {
                fund_a = a;
                fund_m = m;
            }
        }
        let thd_pct = if fund_a > 1e-12 {
            let harm_sq: f64 = amps.iter().enumerate().skip(1).filter(|(m, _)| *m != fund_m).map(|(_, &a)| a * a).sum();
            Some(100.0 * harm_sq.sqrt() / fund_a)
        } else {
            None
        };

        ui.horizontal_wrapped(|ui| {
            ui.label("r_gap [m]");
            crate::app::numfield::bounded_drag(ui, &mut self.gap_radius, (1e-5) as f64, (max_r) as f64, |dv| {
                dv.speed(max_r * 0.005)
            });
            if let Some(gc) = &self.geom_cache
                && ui.small_button("auto").clicked()
            {
                self.gap_radius = gc.default_gap_r;
            }
            if let Some(thd) = thd_pct {
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "Fundamental: order {fund_m} ({}) · Spatial THD = {}",
                        viewkit::fmt_unit(fund_a, "T"),
                        viewkit::fmt_pct(thd)
                    ))
                    .small()
                    .strong(),
                );
            }
        });

        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let xs_deg = UnitSel::get(&ctx, "deg");
        let ys_b = UnitSel::get(&ctx, "T");
        let bar_pts: Vec<[f64; 2]> = amps.iter().enumerate().map(|(m, &a)| [m as f64, ys_b.v(a)]).collect();
        let bars: Vec<Bar> = bar_pts.iter().map(|&[x, y]| Bar::new(x, y).width(0.65)).collect();
        let bar_col = viewkit::pal_for(5, dark);

        let ph = (h - 26.0).max(110.0);
        let avail_w = ui.available_width();
        let stack = avail_w < 360.0;
        let paint_wave = |ui: &mut egui::Ui, w: f32, height: f32| {
            let w_resp = viewkit::with_legend(
                ui,
                viewkit::plot(("mag_gap_wave", &xs_deg.shown, &ys_b.shown)).width(w).height(height),
            )
            .show(ui, |pu| {
                let mut hv = Hover::begin(pu, None);
                hv.line(
                    pu,
                    "B_r(θ)",
                    viewkit::pal_for(0, dark),
                    1.8,
                    LineStyle::Solid,
                    &ys_b.shown,
                    ys_b.xy(&xs_deg, br_pts.iter().map(|p| (p[0], p[1]))),
                );
                hv.line(
                    pu,
                    "B_θ(θ)",
                    viewkit::pal_for(1, dark),
                    1.5,
                    LineStyle::Solid,
                    &ys_b.shown,
                    ys_b.xy(&xs_deg, bt_pts.iter().map(|p| (p[0], p[1]))),
                );
                hv
            });
            w_resp.inner.paint(ui, &w_resp.transform, "θ", &xs_deg.shown);
            viewkit::axis_chips(ui, &w_resp.response, &w_resp.transform, Some(("θ", "deg")), Some(("B", "T")));
        };
        let paint_fft = |ui: &mut egui::Ui, w: f32, height: f32| {
            let f_resp = viewkit::with_legend(ui, viewkit::plot(("mag_gap_fft", &ys_b.shown)).width(w).height(height))
                .show(ui, |pu| {
                    let mut hv = Hover::begin(pu, None);
                    hv.track(pu, "Spatial FFT |B_r|", bar_col, &ys_b.shown, &bar_pts);
                    pu.bar_chart(BarChart::new("Spatial FFT |B_r|", bars.clone()).color(bar_col));
                    hv
                });
            f_resp.inner.paint(ui, &f_resp.transform, "order n", "");
            viewkit::axis_chips(
                ui,
                &f_resp.response,
                &f_resp.transform,
                Some(("harmonic order n", "")),
                Some(("|B_r,n|", "T")),
            );
        };
        if stack {
            egui::ScrollArea::vertical().id_salt("mag_gap_stack").max_height(ph).show(ui, |ui| {
                let w = ui.available_width().max(150.0);
                paint_wave(ui, w, ph.max(130.0));
                ui.add_space(6.0);
                paint_fft(ui, w, ph.max(130.0));
            });
        } else {
            let half_w = (avail_w * 0.5 - 8.0).max(150.0);
            ui.horizontal_top(|ui| {
                paint_wave(ui, half_w, ph);
                paint_fft(ui, half_w, ph);
            });
        }
    }

    // =============================================================================================
    // Dashboard Right Column: Stacked Air-Gap / Profile, Torque & Traces, Harmonics / Loss Cards
    // =============================================================================================

    #[allow(clippy::too_many_arguments)]
    pub(super) fn show_dashboard_right(
        &mut self,
        ui: &mut egui::Ui,
        r: &CaseResult,
        mag: &MagViz,
        groups: &[DomainGroup<'_>],
        k: usize,
        cur_t: f64,
        cur_freq: Option<f64>,
        total_h: f32,
    ) {
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let gap = 10.0;
        let card_h = ((total_h - 2.0 * gap) / 3.0).clamp(145.0, 220.0);
        let plot_h = (card_h - 42.0).max(105.0);

        let is_2d_planar = self.mode == CanvasMode::Field2d && groups.get(self.domain).is_some_and(|g| !g.axisymmetric);

        // Precompute air-gap Br/Btheta + harmonic FFT once when in 2D planar mode
        struct AirGapData {
            br_pts: Vec<[f64; 2]>,
            bt_pts: Vec<[f64; 2]>,
            amps: Vec<f64>,
            fund_m: usize,
            fund_a: f64,
            thd_pct: Option<f64>,
            max_r: f64,
            default_r: Option<f64>,
        }
        let air_gap: Option<AirGapData> = if is_2d_planar
            && let Some(g) = groups.get(self.domain)
        {
            let frames: Vec<&MagFrame> =
                g.members.iter().filter_map(|d| d.frames.get(k).or_else(|| d.frames.last())).collect();
            if frames.len() == g.members.len() {
                let max_r = self
                    .geom_cache
                    .as_ref()
                    .map(|gc| (gc.hi[0].abs().max(gc.lo[0].abs())).hypot(gc.hi[1].abs().max(gc.lo[1].abs())) as f64)
                    .unwrap_or(0.2)
                    .max(1e-3);
                let default_r = self.geom_cache.as_ref().map(|gc| gc.default_gap_r);
                let n = self.gap_n_pts.max(36);
                let mut br_pts = Vec::with_capacity(n);
                let mut bt_pts = Vec::with_capacity(n);
                let mut br_vals = Vec::with_capacity(n);
                for i in 0..n {
                    let th = (i as f64) * TAU / (n as f64);
                    let (s, c) = th.sin_cos();
                    let wp = [(self.gap_radius * c) as f32, (self.gap_radius * s) as f32];
                    let (bx, by) = sample_at_point(&g.members, &frames, wp, None)
                        .map(|hit| (hit.bx as f64, hit.by as f64))
                        .unwrap_or((0.0, 0.0));
                    let br = bx * c + by * s;
                    let bt = -bx * s + by * c;
                    let deg = th.to_degrees();
                    br_pts.push([deg, br]);
                    bt_pts.push([deg, bt]);
                    br_vals.push(br);
                }
                let nh = 24usize.min(n / 2);
                let mut amps = Vec::with_capacity(nh + 1);
                for m in 0..=nh {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (i, &val) in br_vals.iter().enumerate() {
                        let ang = (m as f64) * (i as f64) * TAU / (n as f64);
                        re += val * ang.cos();
                        im -= val * ang.sin();
                    }
                    let scale = if m == 0 { 1.0 } else { 2.0 } / (n as f64);
                    amps.push((re * re + im * im).sqrt() * scale);
                }
                let mut fund_m = 1usize;
                let mut fund_a = 0.0f64;
                for (m, &a) in amps.iter().enumerate().skip(1) {
                    if a > fund_a {
                        fund_a = a;
                        fund_m = m;
                    }
                }
                let thd_pct = if fund_a > 1e-12 {
                    let harm_sq: f64 =
                        amps.iter().enumerate().skip(1).filter(|(m, _)| *m != fund_m).map(|(_, &a)| a * a).sum();
                    Some(100.0 * harm_sq.sqrt() / fund_a)
                } else {
                    None
                };
                Some(AirGapData { br_pts, bt_pts, amps, fund_m, fund_a, thd_pct, max_r, default_r })
            } else {
                None
            }
        } else {
            None
        };

        // ------------------------------------------------------------------------- Card 1: Air-gap / Profile / B-H
        if let Some(ref ag) = air_gap {
            let xs_deg = UnitSel::get(&ctx, "deg");
            let ys_b = UnitSel::get(&ctx, "T");
            let mut next_gap_r = self.gap_radius;
            let max_r = ag.max_r;
            let default_r = ag.default_r;
            viewkit::chart_card(
                ui,
                "Air-gap flux density",
                Some(&ys_b.shown),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if let Some(dr) = default_r
                        && ui.small_button("auto").clicked()
                    {
                        next_gap_r = dr;
                    }
                    crate::app::numfield::bounded_drag(ui, &mut next_gap_r, 1e-5, max_r, |dv| dv.speed(max_r * 0.005));
                    ui.label(RichText::new("r_gap [m]").small().color(app_theme::ink_muted(dark)));
                },
                |ui| {
                    let w = ui.available_width().max(160.0);
                    let w_resp = viewkit::with_legend(
                        ui,
                        viewkit::plot(("mag_dash_gap_wave", &xs_deg.shown, &ys_b.shown)).width(w).height(plot_h),
                    )
                    .show(ui, |pu| {
                        let mut hv = Hover::begin(pu, None);
                        hv.line(
                            pu,
                            "B_r(θ)",
                            viewkit::pal_for(0, dark),
                            1.8,
                            LineStyle::Solid,
                            &ys_b.shown,
                            ys_b.xy(&xs_deg, ag.br_pts.iter().map(|p| (p[0], p[1]))),
                        );
                        hv.line(
                            pu,
                            "B_θ(θ)",
                            viewkit::pal_for(1, dark),
                            1.5,
                            LineStyle::Solid,
                            &ys_b.shown,
                            ys_b.xy(&xs_deg, ag.bt_pts.iter().map(|p| (p[0], p[1]))),
                        );
                        hv
                    });
                    w_resp.inner.paint(ui, &w_resp.transform, "θ", &xs_deg.shown);
                    viewkit::axis_chips(ui, &w_resp.response, &w_resp.transform, Some(("θ", "deg")), Some(("B", "T")));
                },
            );
            self.gap_radius = next_gap_r;
        } else if self.mode == CanvasMode::Field2d && !groups.is_empty() {
            let ys_b = UnitSel::get(&ctx, "T");
            viewkit::chart_card(ui, "Field line profile", Some(&ys_b.shown), |_| {}, |ui| {
                self.show_2d_line_profile(ui, groups, k, plot_h);
            });
        } else if self.mode == CanvasMode::Slice3d && self.slice3d_cache.is_some() {
            let ys_b = UnitSel::get(&ctx, "T");
            viewkit::chart_card(ui, "3D slice line profile", Some(&ys_b.shown), |_| {}, |ui| {
                self.show_3d_line_profile(ui, r, k, plot_h + 24.0);
            });
        } else if has_bh_or_psi(r, mag) {
            let cores = collect_bh_cores(mag);
            let psi_list = collect_psi_i_series(r, mag);
            viewkit::viz_card(ui, "Core B–H & flux linkage", None, |_| {}, |ui| {
                let w = ui.available_width().max(160.0);
                if !cores.is_empty() {
                    self.core_idx = self.core_idx.min(cores.len() - 1);
                    paint_bh_plot(ui, &cores[self.core_idx], k, cur_t, w, plot_h + 16.0);
                } else if !psi_list.is_empty() {
                    self.psi_idx = self.psi_idx.min(psi_list.len() - 1);
                    paint_psi_i_plot(ui, &psi_list[self.psi_idx], k, cur_t, w, plot_h + 16.0);
                }
            });
        }

        ui.add_space(gap);

        // ------------------------------------------------------------------------- Card 2: Torque / Force or Traces
        let mut mech_traces: Vec<Trace> = Vec::new();
        let mut mech_unit: Option<String> = None;
        if r.kind != StudyKind::Static && r.kind != StudyKind::Frequency && r.sample_count() > 1 {
            let time = r.time_cow();
            for (ci, ch) in r.channels.iter().enumerate() {
                if !matches!(ch.unit.as_str(), "N·m" | "N") {
                    continue;
                }
                let lname = ch.name.to_ascii_lowercase();
                if !(lname.contains("torque") || lname.contains("force") || lname.starts_with('t') || lname.starts_with('f')) {
                    continue;
                }
                let vals = r.channel_cow(ci);
                if vals.is_empty() || viewkit::is_near_zero_slice(&vals) {
                    continue;
                }
                if mech_unit.is_none() {
                    mech_unit = Some(ch.unit.clone());
                }
                if mech_unit.as_deref() == Some(ch.unit.as_str()) {
                    let pts: Vec<[f64; 2]> = time.iter().zip(vals.iter()).map(|(&t, &y)| [t, y]).collect();
                    let col = viewkit::pal_for(mech_traces.len(), dark);
                    mech_traces.push(Trace {
                        label: format!("{}: {}", ch.comp, ch.name),
                        unit: ch.unit.clone(),
                        pts,
                        color: col,
                    });
                }
            }
        }
        if !mech_traces.is_empty()
            && let Some(ref mu) = mech_unit
        {
            let title = if mu == "N·m" { "Torque trace" } else { "Force trace" };
            let xs = UnitSel::get(&ctx, "s");
            let ys = UnitSel::get(&ctx, mu);
            viewkit::chart_card(ui, title, Some(&ys.shown), |_| {}, |ui| {
                let w = ui.available_width().max(160.0);
                let resp = viewkit::with_legend(
                    ui,
                    viewkit::plot(("mag_dash_mech", &xs.shown, &ys.shown)).width(w).height(plot_h),
                )
                .show(ui, |pu| {
                    let mut hv = Hover::begin(pu, None);
                    for t in &mech_traces {
                        let col = app_theme::adapt_for_theme(t.color, dark);
                        hv.line(
                            pu,
                            t.label.clone(),
                            col,
                            1.8,
                            LineStyle::Solid,
                            &ys.shown,
                            ys.xy(&xs, t.pts.iter().filter(|p| p[1].is_finite()).map(|p| (p[0], p[1]))),
                        );
                    }
                    hv
                });
                viewkit::now_line(ui, &resp.transform, xs.v(cur_t), app_theme::cursor_now(dark));
                resp.inner.paint(ui, &resp.transform, "time", &xs.shown);
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("time", "s")), Some(("", mu.as_str())));
            });
        } else {
            viewkit::chart_card(ui, "Traces", None, |_| {}, |ui| {
                self.show_traces(ui, r, mag, cur_t, cur_freq, plot_h);
            });
        }

        ui.add_space(gap);

        // ------------------------------------------------------------------------- Card 3: Air-gap harmonics / Loss breakdown
        if let Some(ref ag) = air_gap {
            let ys_b = UnitSel::get(&ctx, "T");
            let bar_pts: Vec<[f64; 2]> = ag.amps.iter().enumerate().map(|(m, &a)| [m as f64, ys_b.v(a)]).collect();
            let bars: Vec<Bar> = bar_pts.iter().map(|&[x, y]| Bar::new(x, y).width(0.65)).collect();
            let bar_col = viewkit::pal_for(5, dark);
            let harm_note = ag.thd_pct.map(|thd| {
                format!("order {} ({}) · THD {}", ag.fund_m, viewkit::fmt_unit(ag.fund_a, "T"), viewkit::fmt_pct(thd))
            });
            viewkit::chart_card(
                ui,
                "Air-gap harmonics",
                Some(&ys_b.shown),
                |ui| {
                    if let Some(ref note) = harm_note {
                        ui.label(RichText::new(note).small().color(app_theme::ink_muted(dark)));
                    }
                },
                |ui| {
                    let w = ui.available_width().max(160.0);
                    let f_resp = viewkit::with_legend(
                        ui,
                        viewkit::plot(("mag_dash_gap_fft", &ys_b.shown)).width(w).height(plot_h),
                    )
                    .show(ui, |pu| {
                        let mut hv = Hover::begin(pu, None);
                        hv.track(pu, "Spatial FFT |B_r|", bar_col, &ys_b.shown, &bar_pts);
                        pu.bar_chart(BarChart::new("Spatial FFT |B_r|", bars.clone()).color(bar_col));
                        hv
                    });
                    f_resp.inner.paint(ui, &f_resp.transform, "order n", "");
                    viewkit::axis_chips(
                        ui,
                        &f_resp.response,
                        &f_resp.transform,
                        Some(("harmonic order n", "")),
                        Some(("|B_r,n|", "T")),
                    );
                },
            );
        } else {
            let summary = self.summary_cache.as_ref().and_then(|c| c.summary.as_ref());
            let mut tot_e = summary.map_or(0.0, |s| s.total_stored_energy_j);
            let mut p_core = summary.map_or(0.0, |s| s.total_core_loss_w);
            let p_eddy = summary.map_or(0.0, |s| s.total_eddy_loss_w);
            let mut p_cu = summary.map_or(0.0, |s| s.total_copper_loss_w);
            if summary.is_none_or(|s| s.domains.is_empty()) {
                for d in &mag.devices {
                    if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last()) {
                        tot_e += fr.energy_j.max(0.0);
                        p_core += fr.core_loss_w.max(0.0);
                        p_cu += fr.copper_loss_w.max(0.0);
                    }
                }
            }
            let tot_loss = p_core + p_eddy + p_cu;
            viewkit::viz_card(ui, "Energy & loss breakdown", None, |_| {}, |ui| {
                if tot_loss > 0.0 {
                    ui.label(
                        app_theme::semibold(format!("Losses ({})", viewkit::fmt_unit(tot_loss, "W")))
                            .size(11.5)
                            .color(app_theme::ink_secondary(dark)),
                    );
                    let mut segs = Vec::new();
                    if p_core > 0.0 {
                        let c = app_theme::warn(dark);
                        segs.push(("Core".into(), p_core, c, c));
                    }
                    if p_eddy > 0.0 {
                        let c = app_theme::error(dark);
                        segs.push(("Eddy".into(), p_eddy, c, c));
                    }
                    if p_cu > 0.0 {
                        let c = app_theme::info(dark);
                        segs.push(("Copper".into(), p_cu, c, c));
                    }
                    paint_stacked_bar(ui, &segs, "W", dark);
                    ui.add_space(6.0);
                }
                if tot_e > 0.0 {
                    ui.label(
                        app_theme::semibold(format!("Stored energy ({})", viewkit::fmt_unit(tot_e, "J")))
                            .size(11.5)
                            .color(app_theme::ink_secondary(dark)),
                    );
                    let mut segs: Vec<(String, f64, Color32, Color32)> = Vec::new();
                    if let Some(s) = summary {
                        for (di, dom) in s.domains.iter().enumerate() {
                            if dom.stored_energy_j > 0.0 {
                                segs.push((
                                    dom.comp.clone(),
                                    dom.stored_energy_j,
                                    viewkit::pal_for(di, dark),
                                    viewkit::pal_text(di, dark),
                                ));
                            }
                        }
                    }
                    if segs.is_empty() {
                        for (di, d) in mag.devices.iter().enumerate() {
                            if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last())
                                && fr.energy_j > 0.0
                            {
                                segs.push((
                                    d.comp.clone(),
                                    fr.energy_j,
                                    viewkit::pal_for(di, dark),
                                    viewkit::pal_text(di, dark),
                                ));
                            }
                        }
                    }
                    paint_stacked_bar(ui, &segs, "J", dark);
                }
                if tot_loss <= 0.0 && tot_e <= 0.0 {
                    ui.label(
                        RichText::new("Switch to Quantities or Pop out… to inspect detailed winding, region, and probe tables.")
                            .small()
                            .color(app_theme::ink_muted(dark)),
                    );
                }
            });
        }
    }
}
