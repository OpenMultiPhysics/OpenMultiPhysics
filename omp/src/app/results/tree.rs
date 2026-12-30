//! Results sidebar trees (channels, spectra, 3D parts, animation controls, modes, contour Z) and structural post-processing window.

use super::anim::{contact_text_col, force_text_col, moment_text_col};
use super::state::*;
use crate::app::icons::{self, ui, views};
use crate::app::view3d::Field;
use crate::app::viewkit::{self, UnitSel};
use eframe::egui::{self, Color32, RichText};
use omp::model::StudyKind;
use omp::opt::schema::{MonteCarloResult, OptimizationResult};
use omp::post::{CombinationRule, combine_load_cases, extract_mode_vectors, linearize_stress_path, mac_matrix};
use omp::run::CaseResult;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

impl ResultsView {
    pub(super) fn tree(
        &mut self,
        ui: &mut egui::Ui,
        results: &[CaseResult],
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt_result: Option<&omp::topopt::TopOptStudyResult>,
    ) {
        if self.tab == RTab::DesignSpace {
            egui::ScrollArea::vertical().id_salt("ds_tree_scroll").show(ui, |ui| {
                self.opt_view.tree_summary(ui, opt_results, mc_results, topopt_result);
            });
            return;
        }
        let dark = ui.visuals().dark_mode;
        let single_case_view = matches!(
            self.tab,
            RTab::Animation
                | RTab::Modes
                | RTab::Fields
                | RTab::Flow
                | RTab::Engine
                | RTab::Cfd
                | RTab::Nozzle
                | RTab::PdeField
                | RTab::Rf
                | RTab::Magnetics
                | RTab::Circuit
                | RTab::Timing
                | RTab::Plc
                | RTab::Motor
                | RTab::Mechanics
                | RTab::Thermal
                | RTab::Vehicle
                | RTab::Sensors
                | RTab::Audio
        );
        ui.horizontal(|ui| {
            ui.label(RichText::new("Cases").strong());
            if results.len() > 1 {
                ui.label(RichText::new(format!("({})", results.len())).small().weak());
            }
        });
        egui::ScrollArea::vertical().id_salt("res_cases").max_height(180.0).auto_shrink([false, true]).show(ui, |ui| {
            for (i, r) in results.iter().enumerate() {
                ui.horizontal(|ui| {
                    if single_case_view {
                        let picked = if results.len() > 1 {
                            ui.radio(self.anim_case == i, &r.case_name)
                                .on_hover_text("Case shown in this single-case viewer")
                                .clicked()
                        } else {
                            ui.label(&r.case_name);
                            false
                        };
                        if picked {
                            self.select_anim_case(i, results);
                        }
                    } else {
                        ui.checkbox(&mut self.case_on[i], &r.case_name);
                    }
                    if let Some(e) = &r.error {
                        icons::show(ui, ui::WARNING, 14.0, crate::app::theme::error(dark)).on_hover_text(e);
                    } else {
                        ui.label(RichText::new(viewkit::fmt_time(r.wall_time)).small().weak());
                    }
                });
            }
        });
        ui.separator();
        // the selector follows the open view
        match self.tab {
            RTab::Spectra => self.spec_tree(ui, results),
            RTab::Curves => Self::ensure_curves(&mut self.curves, results).tree(ui, results),
            RTab::Chemistry => Self::ensure_chem(&mut self.chem, results).tree(ui, results, &self.case_on),
            RTab::Fields => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("fields_tree")
                    .show(ui, |ui| self.fields.get_or_insert_with(Default::default).tree(ui, results, c));
            }
            RTab::Flow => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("flow_tree")
                    .show(ui, |ui| self.flow_for_mut(&results[c]).tree(ui, &results[c]));
            }
            RTab::Engine => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("engine_tree")
                    .show(ui, |ui| self.engine_for_mut(&results[c]).tree(ui, &results[c]));
            }
            RTab::Cfd => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("cfd_tree").show(ui, |ui| self.cfd_mut().tree(ui, &results[c]));
            }
            RTab::Nozzle => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("nozzle_tree")
                    .show(ui, |ui| self.nozzle_mut().tree(ui, &results[c]));
            }
            RTab::PdeField => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("pde_tree").show(ui, |ui| self.pde_mut().tree(ui, &results[c]));
            }
            RTab::Rf => {
                let c = self.anim_case.min(results.len() - 1);
                self.rf_mut().tree(ui, c, &results[c]);
            }
            RTab::Magnetics => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("mag_tree").show(ui, |ui| self.mag_mut().tree(ui, &results[c]));
            }
            RTab::Timing => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("timing_tree")
                    .show(ui, |ui| self.timing_for_mut(results).tree(ui, &results[c]));
            }
            RTab::Plc => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical().id_salt("plc_tree").show(ui, |ui| self.plc_mut().tree(ui, &results[c]));
            }
            RTab::Circuit => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("circuit_tree")
                    .show(ui, |ui| self.circuit_mut().tree(ui, &results[c]));
            }
            RTab::Motor => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("motor_tree")
                    .show(ui, |ui| self.motor_mut().tree(ui, &results[c]));
            }
            RTab::Mechanics => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("mech_tree")
                    .show(ui, |ui| self.mechanics_mut().tree(ui, &results[c]));
            }
            RTab::Thermal => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("therm_tree")
                    .show(ui, |ui| self.thermal_mut().tree(ui, &results[c]));
            }
            RTab::Vehicle => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("veh_tree")
                    .show(ui, |ui| self.vehicle_mut().tree(ui, c, &results[c]));
            }
            RTab::Sensors => {
                let c = self.anim_case.min(results.len() - 1);
                egui::ScrollArea::vertical()
                    .id_salt("sensor_tree")
                    .show(ui, |ui| self.sensor_mut().tree(ui, &results[c]));
            }
            RTab::Audio => {
                let c = self.anim_case.min(results.len() - 1);
                self.audio.tree(ui, results, c);
            }
            RTab::Plots if self.plot_mode == PlotMode::Contour2d => self.contour_tree(ui, results),
            _ => {
                let before = self.selected.clone();
                self.channel_tree(ui, results);
                self.record_selection(&before);
            }
        }
    }

    /// Detachable Structural Post-Processing utility (ASME Sec. VIII Div. 2 stress linearization,
    /// multi-case load combination, and full-size Modal Assurance Criterion matrix with CSV export).
    pub(super) fn structural_post_window(
        sp: &mut StructPostState,
        anim_case: usize,
        ui: &mut egui::Ui,
        results: &[CaseResult],
    ) {
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        let len_u = UnitSel::get(&ctx, "m");
        let str_u = UnitSel::get(&ctx, "MPa");
        let freq_u = UnitSel::get(&ctx, "Hz");
        let unit_inv = |u: &UnitSel, shown: f64| -> f64 { if u.a.abs() > 1e-30 { (shown - u.b) / u.a } else { shown } };

        if let Some((ok, msg)) = sp.export_status.clone() {
            ui.horizontal(|ui| {
                let sev = if ok { viewkit::Severity::Success } else { viewkit::Severity::Error };
                viewkit::status_banner(ui, sev, &msg);
                if viewkit::row_action(ui, crate::app::icons::ui::CLOSE, "Dismiss").clicked() {
                    sp.export_status = None;
                }
            });
            ui.add_space(4.0);
        }

        let save_or_copy =
            |ui: &mut egui::Ui, sp_status: &mut Option<(bool, String)>, default_name: &str, csv: String| {
                if ui.small_button("Copy CSV").clicked() {
                    ui.ctx().copy_text(csv);
                    *sp_status = Some((true, format!("Copied {default_name} to clipboard.")));
                } else if ui.small_button("Export CSV…").clicked() {
                    if let Some(path) =
                        viewkit::save_dialog("CSV", &["csv"], default_name)
                    {
                        match std::fs::write(&path, csv) {
                            Ok(()) => *sp_status = Some((true, format!("Saved {}", path.display()))),
                            Err(e) => *sp_status = Some((false, format!("Failed to save CSV: {e}"))),
                        }
                    }
                }
            };

        egui::ScrollArea::vertical().id_salt("struct_post_win_scroll").auto_shrink([false, false]).show(ui, |ui| {
            if results.is_empty() {
                if viewkit::empty_state_cta(
                    ui,
                    ui::CHART,
                    "No simulation results yet",
                    "Run a structural or multiphysics study to inspect ASME stress linearization, load combinations, and MAC correlation. Manual stress input remains available below.",
                    Some("Run study"),
                ) {
                    viewkit::request_run(ui.ctx());
                }
                ui.add_space(6.0);
            }

            let scl_case_id = egui::Id::unique("struct_post_scl_case_ix");
            let mut active_case: usize = ui
                .data(|d| d.get_temp::<usize>(scl_case_id))
                .unwrap_or(anim_case)
                .min(results.len().saturating_sub(1));
            let sm_id = egui::Id::unique("struct_post_scl_sm_mpa");
            let mut sm_mpa: f64 = ui.data(|d| d.get_temp::<f64>(sm_id)).unwrap_or(0.0);

            // 1. ASME Sec. VIII Div. 2 Stress Linearization
            egui::CollapsingHeader::new(RichText::new("ASME Sec. VIII Div. 2 stress linearization").strong())
                .id_salt("g1_asme_scl")
                .default_open(true)
                .show(ui, |ui| {
                    if results.len() > 1 {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Case");
                            egui::ComboBox::from_id_salt("g1_scl_case")
                                .selected_text(&results[active_case].case_name)
                                .width(200.0)
                                .show_ui(ui, |ui| {
                                    for (ci, r) in results.iter().enumerate() {
                                        ui.selectable_value(&mut active_case, ci, &r.case_name);
                                    }
                                });
                        });
                    }
                    let case_peak_mpa = results
                        .get(active_case)
                        .and_then(|r| r.frame_count().checked_sub(1).and_then(|i| r.frame_at(i)))
                        .map(|f| {
                            f.stress
                                .iter()
                                .flat_map(|v| v.iter())
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(0.0f32, f32::max) as f64
                                * 1e-6
                        })
                        .unwrap_or(0.0);
                    let has_3d_tensors = !results
                        .get(active_case)
                        .is_none_or(|cr| cr.stress_tensors.is_empty());
                    if has_3d_tensors {
                        ui.horizontal_wrapped(|ui| {
                            ui.radio_value(&mut sp.scl_manual_mode, false, "Sample 3D FEA stress tensors")
                                .on_hover_text("Sample 6-component Cauchy stress tensors stored in r.stress_tensors / r.fe_volumes along A → B");
                            ui.radio_value(&mut sp.scl_manual_mode, true, "Manual stress input");
                        });
                    } else {
                        ui.label(
                            RichText::new("No 3D FEA stress tensors stored in this case — using manual stress input.")
                                .small()
                                .weak(),
                        );
                    }
                    let use_manual = sp.scl_manual_mode || !has_3d_tensors;
                    if use_manual && case_peak_mpa > 0.0 {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Active FE peak: {}",
                                    viewkit::fmt_unit(str_u.v(case_peak_mpa), &str_u.shown)
                                ))
                                .weak(),
                            );
                            if ui
                                .small_button("Seed from Peak")
                                .on_hover_text("Seed membrane, bending and peak stress from active case peak FE von Mises stress")
                                .clicked()
                            {
                                sp.scl_mem_mpa = case_peak_mpa * 0.65;
                                sp.scl_bend_mpa = case_peak_mpa * 0.25;
                                sp.scl_peak_mpa = case_peak_mpa * 0.10;
                            }
                        });
                    }
                    egui::Grid::new("g1_scl_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label(format!("Start [{}]", len_u.shown));
                        ui.horizontal_wrapped(|ui| {
                            for (axis, c) in ["x ", "y ", "z "].into_iter().zip(&mut sp.scl_start) {
                                let mut disp = len_u.v(*c);
                                if crate::app::numfield::bounded_drag(ui, &mut disp, -1e6, 1e6, |dv| dv.speed(0.001).prefix(axis).max_decimals(4)).changed() {
                                    *c = unit_inv(&len_u, disp);
                                }
                            }
                        });
                        ui.end_row();
                        ui.label(format!("End [{}]", len_u.shown));
                        ui.horizontal_wrapped(|ui| {
                            for (axis, c) in ["x ", "y ", "z "].into_iter().zip(&mut sp.scl_end) {
                                let mut disp = len_u.v(*c);
                                if crate::app::numfield::bounded_drag(ui, &mut disp, -1e6, 1e6, |dv| dv.speed(0.001).prefix(axis).max_decimals(4)).changed() {
                                    *c = unit_inv(&len_u, disp);
                                }
                            }
                        });
                        ui.end_row();
                        ui.label("Samples");
                        crate::app::numfield::bounded_drag(ui, &mut sp.scl_samples, 3.0, 201.0, |dv| dv);
                        ui.end_row();
                        ui.label(format!("Allowable S_m [{}]", str_u.shown))
                            .on_hover_text("Optional allowable stress intensity (0 = unset); computes P_m / S_m and (P_m + P_b) / (1.5 S_m)");
                        {
                            let mut sm_d = str_u.v(sm_mpa);
                            if crate::app::numfield::bounded_drag(ui, &mut sm_d, 0.0, 1e9, |dv| dv.speed(1.0)).changed() {
                                sm_mpa = unit_inv(&str_u, sm_d).max(0.0);
                            }
                        }
                        ui.end_row();
                        if use_manual {
                            ui.label(format!("σ_m / σ_b / σ_F [{}]", str_u.shown))
                                .on_hover_text("Manual membrane, bending, and quadratic peak stress profile along the Stress Classification Line");
                            ui.horizontal_wrapped(|ui| {
                                let mut sm_d = str_u.v(sp.scl_mem_mpa);
                                if crate::app::numfield::bounded_drag(ui, &mut sm_d, -1e9, 1e9, |dv| dv.speed(1.0).prefix("σ_m ")).changed() {
                                    sp.scl_mem_mpa = unit_inv(&str_u, sm_d);
                                }
                                let mut sb_d = str_u.v(sp.scl_bend_mpa);
                                if crate::app::numfield::bounded_drag(ui, &mut sb_d, -1e9, 1e9, |dv| dv.speed(1.0).prefix("σ_b ")).changed() {
                                    sp.scl_bend_mpa = unit_inv(&str_u, sb_d);
                                }
                                let mut sf_d = str_u.v(sp.scl_peak_mpa);
                                if crate::app::numfield::bounded_drag(ui, &mut sf_d, -1e9, 1e9, |dv| dv.speed(1.0).prefix("σ_F ")).changed() {
                                    sp.scl_peak_mpa = unit_inv(&str_u, sf_d);
                                }
                            });
                            ui.end_row();
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Linearize SCL").clicked() {
                            let p0 = sp.scl_start;
                            let p1 = sp.scl_end;
                            if !use_manual
                                && let Some(cr) = results.get(active_case)
                                && let Some(snap_last) = cr.frame_at(cr.frame_count().saturating_sub(1))
                            {
                                // Build elemental centroid -> Voigt [f64; 6] samples from r.fe_volumes & r.stress_tensors
                                let mut elem_pts: Vec<([f64; 3], [f64; 6])> = Vec::new();
                                for vol in &cr.fe_volumes {
                                    let Some(tf) = cr
                                        .stress_tensors
                                        .iter()
                                        .rev()
                                        .find(|tf| tf.part == vol.name)
                                        .or_else(|| cr.stress_tensors.last())
                                    else {
                                        continue;
                                    };
                                    for ci in 0..vol.cell_count() {
                                        let Some(lnodes) = vol.cell_nodes(ci) else { continue };
                                        if lnodes.is_empty() {
                                            continue;
                                        }
                                        let mut cen = [0.0; 3];
                                        let mut cnt = 0usize;
                                        for &ln in lnodes {
                                            let pt = omp::render::scene::mesh_node(&snap_last, vol.src, &vol.nodes, ln);
                                            if pt.iter().all(|x| x.is_finite()) {
                                                cen[0] += pt[0];
                                                cen[1] += pt[1];
                                                cen[2] += pt[2];
                                                cnt += 1;
                                            }
                                        }
                                        if cnt == 0 {
                                            continue;
                                        }
                                        let inv = 1.0 / cnt as f64;
                                        cen = [cen[0] * inv, cen[1] * inv, cen[2] * inv];
                                        let eid = vol.elem_ids.get(ci).copied().unwrap_or(ci as u32) as usize;
                                        if let Some(sig) = tf.tensor_f64(eid).or_else(|| tf.tensor_f64(ci)) {
                                            elem_pts.push((cen, sig));
                                        }
                                    }
                                }
                                if elem_pts.is_empty() {
                                    sp.scl_result = Some(Err(
                                        "No matching 3D FE volume cells found for stress tensor sampling.".into(),
                                    ));
                                } else {
                                    sp.scl_result = Some(linearize_stress_path(p0, p1, sp.scl_samples, |pt| {
                                        // Inverse-distance weighting over nearest sampled FE element centroids
                                        let mut wsum = 0.0;
                                        let mut acc = [0.0; 6];
                                        let mut best_d2 = f64::INFINITY;
                                        let mut best_s = [0.0; 6];
                                        for &(cen, sig) in &elem_pts {
                                            let d2 = (cen[0] - pt[0]).powi(2)
                                                + (cen[1] - pt[1]).powi(2)
                                                + (cen[2] - pt[2]).powi(2);
                                            if d2 < best_d2 {
                                                best_d2 = d2;
                                                best_s = sig;
                                            }
                                            if d2 < 1e-18 {
                                                return sig;
                                            }
                                            let w = 1.0 / d2;
                                            wsum += w;
                                            for k in 0..6 {
                                                acc[k] += w * sig[k];
                                            }
                                        }
                                        if wsum > 0.0 && best_d2 < 1.0 {
                                            acc.map(|v| v / wsum)
                                        } else {
                                            best_s
                                        }
                                    }));
                                }
                            } else {
                                let dx = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                                let len2 = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).max(1e-24);
                                let sm = sp.scl_mem_mpa * 1e6;
                                let sb = sp.scl_bend_mpa * 1e6;
                                let sf = sp.scl_peak_mpa * 1e6;
                                sp.scl_result = Some(linearize_stress_path(p0, p1, sp.scl_samples, |pt| {
                                    let t_frac = ((pt[0] - p0[0]) * dx[0]
                                        + (pt[1] - p0[1]) * dx[1]
                                        + (pt[2] - p0[2]) * dx[2])
                                        / len2;
                                    let xi = 2.0 * t_frac - 1.0;
                                    // Quadratic Legendre peak (3*xi^2 - 1)/2 has zero membrane & bending integral
                                    let sxx = sm + sb * xi + sf * 0.5 * (3.0 * xi * xi - 1.0);
                                    [sxx, 0.0, 0.0, 0.0, 0.0, 0.0]
                                }));
                            }
                        }
                        if let Some(Ok(r)) = &sp.scl_result {
                            let mut csv = format!("category,von_mises [{}],stress_intensity [{}]\n", str_u.shown, str_u.shown);
                            csv.push_str(&format!("P_m,{},{}\n", str_u.v(r.membrane.von_mises * 1e-6), str_u.v(r.membrane.stress_intensity * 1e-6)));
                            csv.push_str(&format!("P_b,{},{}\n", str_u.v(r.bending.von_mises * 1e-6), str_u.v(r.bending.stress_intensity * 1e-6)));
                            csv.push_str(&format!("P_m+P_b (end),{},{}\n", str_u.v(r.membrane_plus_bending_end.von_mises * 1e-6), str_u.v(r.membrane_plus_bending_end.stress_intensity * 1e-6)));
                            csv.push_str(&format!("F (end),{},{}\n", str_u.v(r.peak_end.von_mises * 1e-6), str_u.v(r.peak_end.stress_intensity * 1e-6)));
                            save_or_copy(ui, &mut sp.export_status, "scl_linearization.csv", csv);
                        }
                    });
                    if let Some(res) = &sp.scl_result {
                        match res {
                            Ok(r) => {
                                ui.label(
                                    RichText::new(format!(
                                        "Thickness t = {} ({} pts)",
                                        viewkit::fmt_unit(len_u.v(r.thickness), &len_u.shown),
                                        r.samples.len()
                                    ))
                                    .weak(),
                                );
                                ui.horizontal_wrapped(|ui| {
                                    viewkit::kpi_card(ui, "P_m (vM)", &viewkit::fmt2(str_u.v(r.membrane.von_mises * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "P_m (S_int)", &viewkit::fmt2(str_u.v(r.membrane.stress_intensity * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "P_b (vM)", &viewkit::fmt2(str_u.v(r.bending.von_mises * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "P_m + P_b", &viewkit::fmt2(str_u.v(r.membrane_plus_bending_end.von_mises * 1e-6)), &str_u.shown, None);
                                    viewkit::kpi_card(ui, "Peak F", &viewkit::fmt2(str_u.v(r.peak_end.von_mises * 1e-6)), &str_u.shown, None);
                                });
                                if sm_mpa > 0.0 {
                                    let pm_ratio = (r.membrane.stress_intensity * 1e-6) / sm_mpa;
                                    let pmpb_ratio = (r.membrane_plus_bending_end.stress_intensity * 1e-6) / (1.5 * sm_mpa);
                                    let pm_ok = pm_ratio <= 1.0;
                                    let pmpb_ok = pmpb_ratio <= 1.0;
                                    ui.add_space(4.0);
                                    ui.horizontal_wrapped(|ui| {
                                        viewkit::kpi_card(
                                            ui,
                                            "P_m / S_m",
                                            &format!("{pm_ratio:.3}"),
                                            if pm_ok { "meets criterion" } else { "exceeds 1.0" },
                                            Some(if pm_ok { crate::app::theme::success(dark) } else { crate::app::theme::error(dark) }),
                                        );
                                        viewkit::kpi_card(
                                            ui,
                                            "(P_m + P_b) / (1.5 S_m)",
                                            &format!("{pmpb_ratio:.3}"),
                                            if pmpb_ok { "meets criterion" } else { "exceeds 1.0" },
                                            Some(if pmpb_ok { crate::app::theme::success(dark) } else { crate::app::theme::error(dark) }),
                                        );
                                    });
                                }
                            }
                            Err(e) => {
                                viewkit::status_banner(ui, viewkit::Severity::Error, e);
                            }
                        }
                    }
                });
            ui.data_mut(|d| {
                d.insert_temp(scl_case_id, active_case);
                d.insert_temp(sm_id, sm_mpa);
            });

            ui.separator();

            // 2. Multi-case Load Combination
            if !results.is_empty() {
                if sp.comb_factors.len() != results.len() {
                    sp.comb_factors = vec![1.0; results.len()];
                }
                egui::CollapsingHeader::new(RichText::new("Load combination").strong())
                    .id_salt("g1_load_comb")
                    .default_open(results.len() >= 2)
                    .show(ui, |ui| {
                        let rule_name = |r: CombinationRule| match r {
                            CombinationRule::Linear => "Linear (Σ α·v)",
                            CombinationRule::Srss => "SRSS (√Σ (α·v)²)",
                            CombinationRule::Abs => "Abs (Σ |α·v|)",
                            CombinationRule::Min => "Min envelope",
                            CombinationRule::Max => "Max envelope",
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Rule");
                            egui::ComboBox::from_id_salt("g1_comb_rule")
                                .selected_text(rule_name(sp.comb_rule))
                                .width(180.0)
                                .show_ui(ui, |ui| {
                                    for r in [
                                        CombinationRule::Linear,
                                        CombinationRule::Srss,
                                        CombinationRule::Abs,
                                        CombinationRule::Min,
                                        CombinationRule::Max,
                                    ] {
                                        ui.selectable_value(&mut sp.comb_rule, r, rule_name(r));
                                    }
                                });
                            if ui.button("Combine load cases").clicked() {
                                let weighted: Vec<(f64, &CaseResult)> = results
                                    .iter()
                                    .enumerate()
                                    .map(|(i, r)| (sp.comb_factors[i], r))
                                    .collect();
                                sp.comb_result = Some(combine_load_cases(&weighted, sp.comb_rule));
                            }
                            if let Some(Ok(c)) = &sp.comb_result {
                                let mut csv = String::from("kind,component,name,value,unit\n");
                                for (comp, name, val, unit) in &c.metrics {
                                    let us = UnitSel::get(&ctx, unit);
                                    csv.push_str(&format!("metric,{comp},{name},{},{}\n", us.v(*val), us.shown));
                                }
                                for (ch, series) in c.channels.iter().zip(&c.data) {
                                    let us = UnitSel::get(&ctx, &ch.unit);
                                    let peak = series.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
                                    csv.push_str(&format!("channel_peak,{},{},{},{}\n", ch.comp, ch.name, us.v(peak), us.shown));
                                }
                                save_or_copy(ui, &mut sp.export_status, "load_combination.csv", csv);
                            }
                        });
                        egui::ScrollArea::vertical().id_salt("g1_comb_factors").max_height(130.0).show(ui, |ui| {
                            egui::Grid::new("g1_comb_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                for (i, r) in results.iter().enumerate() {
                                    crate::app::numfield::bounded_drag(ui, &mut sp.comb_factors[i], -1e4, 1e4, |dv| dv.speed(0.05).prefix("α = "));
                                    ui.label(&r.case_name);
                                    ui.end_row();
                                }
                            });
                        });
                        if let Some(res) = &sp.comb_result {
                            match res {
                                Ok(c) => {
                                    let max_u = c
                                        .nodal_displacements
                                        .iter()
                                        .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                                        .fold(0.0f64, f64::max);
                                    ui.label(
                                        RichText::new(format!(
                                            "{} channels · {} metrics · max |u| = {}",
                                            c.channels.len(),
                                            c.metrics.len(),
                                            viewkit::fmt_unit(len_u.v(max_u), &len_u.shown)
                                        ))
                                        .weak(),
                                    );
                                    for (comp, name, val, unit) in c.metrics.iter().take(12) {
                                        let us = UnitSel::get(&ctx, unit);
                                        ui.label(format!("{comp}.{name}: {}", viewkit::fmt_unit(us.v(*val), &us.shown)));
                                    }
                                    if c.metrics.is_empty() {
                                        for (ch, series) in c.channels.iter().zip(&c.data).take(12) {
                                            let us = UnitSel::get(&ctx, &ch.unit);
                                            let peak = series.iter().copied().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
                                            ui.label(format!("{}.{}: peak {}", ch.comp, ch.name, viewkit::fmt_unit(us.v(peak), &us.shown)));
                                        }
                                    }
                                }
                                Err(e) => {
                                    viewkit::status_banner(ui, viewkit::Severity::Error, e);
                                }
                            }
                        }
                    });
            }

            // 3. Modal Assurance Criterion (MAC) matrix when 2+ modal cases exist (no 8x8 cap!)
            let modal_cases: Vec<usize> = results
                .iter()
                .enumerate()
                .filter(|(_, r)| !r.modes.is_empty())
                .map(|(i, _)| i)
                .collect();
            if modal_cases.len() >= 2 {
                ui.separator();
                if !modal_cases.contains(&sp.mac_case_a) {
                    sp.mac_case_a = modal_cases[0];
                }
                if !modal_cases.contains(&sp.mac_case_b) {
                    sp.mac_case_b = modal_cases[1];
                }
                egui::CollapsingHeader::new(RichText::new("MAC Matrix (Modal Correlation)").strong())
                    .id_salt("g1_mac_matrix")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            egui::ComboBox::from_id_salt("g1_mac_a")
                                .selected_text(&results[sp.mac_case_a].case_name)
                                .width(140.0)
                                .show_ui(ui, |ui| {
                                    for &ci in &modal_cases {
                                        ui.selectable_value(&mut sp.mac_case_a, ci, &results[ci].case_name);
                                    }
                                });
                            ui.label("vs");
                            egui::ComboBox::from_id_salt("g1_mac_b")
                                .selected_text(&results[sp.mac_case_b].case_name)
                                .width(140.0)
                                .show_ui(ui, |ui| {
                                    for &ci in &modal_cases {
                                        ui.selectable_value(&mut sp.mac_case_b, ci, &results[ci].case_name);
                                    }
                                });
                            if ui.button("Compute MAC").clicked() {
                                let ra = &results[sp.mac_case_a];
                                let rb = &results[sp.mac_case_b];
                                let va = extract_mode_vectors(&ra.modes);
                                let vb = extract_mode_vectors(&rb.modes);
                                let mat = mac_matrix(&va, &vb);
                                let fa: Vec<f64> = ra.modes.iter().map(|m| m.freq).collect();
                                let fb: Vec<f64> = rb.modes.iter().map(|m| m.freq).collect();
                                sp.mac_matrix = Some((ra.case_name.clone(), rb.case_name.clone(), fa, fb, mat));
                            }
                            if let Some((_, _, fa, fb, mat)) = &sp.mac_matrix {
                                let mut csv = String::from("Mode_A\\Mode_B");
                                for (j, f) in fb.iter().enumerate() {
                                    csv.push_str(&format!(",M{} ({} {})", j + 1, viewkit::fmt2(freq_u.v(*f)), freq_u.shown));
                                }
                                csv.push('\n');
                                for (i, row) in mat.iter().enumerate() {
                                    let f = fa.get(i).copied().unwrap_or(0.0);
                                    csv.push_str(&format!("M{} ({} {})", i + 1, viewkit::fmt2(freq_u.v(f)), freq_u.shown));
                                    for &v in row {
                                        csv.push_str(&format!(",{v:.6}"));
                                    }
                                    csv.push('\n');
                                }
                                save_or_copy(ui, &mut sp.export_status, "mac_matrix.csv", csv);
                            }
                        });
                        if let Some((na, nb, fa, fb, mat)) = &sp.mac_matrix {
                            ui.label(RichText::new(format!("{na} ({} modes) × {nb} ({} modes)", fa.len(), fb.len())).weak());
                            egui::ScrollArea::both().id_salt("g1_mac_scroll").max_height(320.0).show(ui, |ui| {
                                egui::Grid::new("g1_mac_grid").spacing([6.0, 3.0]).show(ui, |ui| {
                                    ui.label(RichText::new("A \\ B").strong().weak());
                                    for (j, f) in fb.iter().enumerate() {
                                        ui.label(RichText::new(format!("M{}", j + 1)).strong().weak())
                                            .on_hover_text(viewkit::fmt_unit(freq_u.v(*f), &freq_u.shown));
                                    }
                                    ui.end_row();
                                    for (i, row) in mat.iter().enumerate() {
                                        let fi = fa.get(i).copied().unwrap_or(0.0);
                                        ui.label(RichText::new(format!("M{}", i + 1)).strong().weak())
                                            .on_hover_text(viewkit::fmt_unit(freq_u.v(fi), &freq_u.shown));
                                        for &v in row {
                                            let col = if v >= 0.85 {
                                                crate::app::theme::success(dark)
                                            } else if v >= 0.4 {
                                                crate::app::theme::warn(dark)
                                            } else {
                                                ui.visuals().weak_text_color()
                                            };
                                            ui.label(RichText::new(format!("{v:.2}")).monospace().color(col));
                                        }
                                        ui.end_row();
                                    }
                                });
                            });
                        }
                    });
            }
        });
    }

    /// Channel selector of the Plots tab (and the other tabs without a tree of their own). Quantities are
    /// grouped by type (position, velocity, force, voltage, temperature, ...): the check box of a group
    /// shows or hides all of its quantities, its arrow opens the list of single quantities. "by component"
    /// lists the quantities of each component instead. Everything starts hidden.
    pub(super) fn channel_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut all_ch: Vec<(&str, &str, &str)> = vec![];
        let mut seen_ch: BTreeSet<(String, String)> = BTreeSet::new();
        // (any_finite, any_nonzero) across all enabled cases
        let mut ch_stats: HashMap<(&str, &str), (bool, bool)> = HashMap::new();
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] {
                continue;
            }
            for (k, ch) in r.channels.iter().enumerate() {
                if seen_ch.insert((ch.comp.clone(), ch.name.clone())) {
                    all_ch.push((ch.comp.as_str(), ch.name.as_str(), ch.unit.as_str()));
                }
                let entry = ch_stats.entry((ch.comp.as_str(), ch.name.as_str())).or_insert((false, false));
                if !entry.1
                    && let Some(cs) = r.channel_summary(k)
                    && cs.finite_count > 0
                {
                    entry.0 = true;
                    if cs.min.abs().max(cs.max.abs()) > viewkit::NEAR_ZERO_TOL {
                        entry.1 = true;
                    }
                }
            }
        }
        let n_all_ch = all_ch.len();
        let f_now = self.filter.clone();
        let matching_keys: Vec<(String, String)> = all_ch
            .iter()
            .filter(|(comp, name, unit)| matches_filter(&f_now, &[comp, name, unit, quantity_group(name, unit)]))
            .map(|(comp, name, _)| (comp.to_string(), name.to_string()))
            .collect();
        let was_non_empty = !self.selected.is_empty();
        ui.horizontal(|ui| {
            ui.label(crate::app::theme::semibold("Quantities"));
            ui.label(RichText::new(n_all_ch.to_string()).small().weak());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let more = egui::Button::new(icons::atom_sized(ui::MORE, 13.0))
                    .frame_when_inactive(false)
                    .min_size(egui::vec2(20.0, 18.0));
                egui::containers::menu::MenuButton::from_button(more).ui(ui, |ui| {
                    if ui
                        .button("Select all matching")
                        .on_hover_text("Show every quantity matching the current filter")
                        .clicked()
                    {
                        self.selected.extend(matching_keys.iter().cloned());
                        self.user_cleared_selected = false;
                        ui.close();
                    }
                    if ui
                        .button("Key quantities")
                        .on_hover_text("Select key varying primary channels across distinct units")
                        .clicked()
                    {
                        self.selected.clear();
                        self.user_cleared_selected = false;
                        self.auto_select_channels(results);
                        ui.close();
                    }
                });
                if !self.selected.is_empty()
                    && ui.small_button("Clear").on_hover_text("Uncheck every plotted quantity").clicked()
                {
                    self.selected.clear();
                    self.user_cleared_selected = true;
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Group by").weak());
            ui.selectable_value(&mut self.by_type, true, "Type");
            ui.selectable_value(&mut self.by_type, false, "Component");
        });
        viewkit::search_box(ui, ui.make_persistent_id("plots_ch_filter"), &mut self.filter, "Filter quantities…", None);
        let f = self.filter.clone();
        // (group title, hover text, members as (component, name, unit)), groups in a fixed order of quantity types
        type ChGroup<'a> = (String, String, Vec<(&'a str, &'a str, &'a str)>);
        let mut nonzero_groups: Vec<ChGroup<'_>> = vec![];
        let mut zero_groups: Vec<ChGroup<'_>> = vec![];
        for (comp, name, unit) in all_ch
            .into_iter()
            .filter(|(comp, name, unit)| matches_filter(&f, &[comp, name, unit, quantity_group(name, unit)]))
        {
            let is_zero =
                ch_stats.get(&(comp, name)).is_some_and(|&(any_finite, any_nonzero)| any_finite && !any_nonzero);
            let target = if is_zero { &mut zero_groups } else { &mut nonzero_groups };
            let title = if self.by_type { quantity_group(name, unit).to_string() } else { comp.to_string() };
            match target.iter_mut().find(|g| g.0 == title) {
                Some(g) => g.2.push((comp, name, unit)),
                None => target.push((title, String::new(), vec![(comp, name, unit)])),
            }
        }
        let sort_groups = |groups: &mut Vec<ChGroup<'_>>, by_type: bool| {
            if by_type {
                groups.sort_by_key(|g| {
                    (QUANTITY_GROUPS.iter().position(|q| *q == g.0).unwrap_or(QUANTITY_GROUPS.len()), g.0.clone())
                });
                for g in groups.iter_mut() {
                    g.2.sort();
                }
            } else {
                groups.sort_by(|a, b| a.0.cmp(&b.0));
            }
        };
        sort_groups(&mut nonzero_groups, self.by_type);
        sort_groups(&mut zero_groups, self.by_type);
        let zero_total: usize = zero_groups.iter().map(|g| g.2.len()).sum();
        let total: usize = nonzero_groups.iter().map(|g| g.2.len()).sum::<usize>() + zero_total;
        let nsel_all = self.selected.len();
        let ch_count_label = if f.is_empty() {
            format!("{nsel_all} of {n_all_ch} selected")
        } else {
            format!("{nsel_all} selected · {total} of {n_all_ch} matching")
        };
        ui.label(RichText::new(ch_count_label).small().weak());
        let by_type = self.by_type;
        let shared = self.shared.clone();
        let render_group = |ui: &mut egui::Ui,
                            selected: &mut BTreeSet<(String, String)>,
                            id_tag: &'static str,
                            title: &str,
                            members: &[(&str, &str, &str)]| {
            let keys: Vec<(String, String)> = members.iter().map(|m| (m.0.to_string(), m.1.to_string())).collect();
            let nsel = keys.iter().filter(|k| selected.contains(*k)).count();
            let all = nsel == keys.len();
            let id = ui.make_persistent_id((id_tag, by_type, title));
            let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                !f.is_empty() || nsel > 0,
            );
            let head = state.show_header(ui, |ui| {
                let mut on = all;
                let text = if nsel > 0 {
                    format!("{title}  ({nsel}/{})", keys.len())
                } else {
                    format!("{title}  ({})", keys.len())
                };
                let resp = ui
                    .add(egui::Checkbox::new(&mut on, RichText::new(text).strong()).indeterminate(nsel > 0 && !all))
                    .on_hover_text(if by_type {
                        "Show / hide every quantity of this type; the arrow lists them one by one"
                    } else {
                        "Show / hide every quantity of this component; the arrow lists them one by one"
                    });
                if resp.changed() {
                    if on {
                        selected.extend(keys.iter().cloned());
                    } else {
                        for k in &keys {
                            selected.remove(k);
                        }
                    }
                }
            });
            head.body(|ui| {
                for (comp, name, unit) in members {
                    let key = (comp.to_string(), name.to_string());
                    let mut on = selected.contains(&key);
                    let label = if by_type { format!("{comp}: {name} [{unit}]") } else { format!("{name} [{unit}]") };
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut on, label).changed() {
                            if on {
                                selected.insert(key.clone());
                            } else {
                                selected.remove(&key);
                            }
                        }
                        if on {
                            // the color of its trace
                            let slot = shared.borrow_mut().slot(&key);
                            let color = viewkit::pal_for(slot, ui.visuals().dark_mode);
                            let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 4.0), egui::Sense::hover());
                            ui.painter().rect_filled(r, 2.0, color);
                        }
                    });
                }
            });
        };
        egui::ScrollArea::vertical().id_salt("plots_ch_tree").show(ui, |ui| {
            if total == 0 {
                ui.label(RichText::new("No quantity matches the filter.").weak());
            }
            for (title, _, members) in &nonzero_groups {
                render_group(ui, &mut self.selected, "tree_group", title, members);
            }
            if !zero_groups.is_empty() {
                let zero_keys: Vec<(String, String)> =
                    zero_groups.iter().flat_map(|g| g.2.iter().map(|m| (m.0.to_string(), m.1.to_string()))).collect();
                let zero_nsel = zero_keys.iter().filter(|k| self.selected.contains(*k)).count();
                let zero_all = zero_nsel == zero_keys.len();
                let id = ui.make_persistent_id(("tree_zero_group", by_type));
                let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    id,
                    !f.is_empty() || zero_nsel > 0,
                );
                let head = state.show_header(ui, |ui| {
                    let mut on = zero_all;
                    let text = if zero_nsel > 0 {
                        format!("Zero value  ({zero_nsel}/{zero_total})")
                    } else {
                        format!("Zero value  ({zero_total})")
                    };
                    let resp = ui
                        .add(
                            egui::Checkbox::new(&mut on, RichText::new(text).strong().weak())
                                .indeterminate(zero_nsel > 0 && !zero_all),
                        )
                        .on_hover_text(viewkit::ZERO_VALUE_HOVER);
                    if resp.changed() {
                        if on {
                            self.selected.extend(zero_keys.iter().cloned());
                        } else {
                            for k in &zero_keys {
                                self.selected.remove(k);
                            }
                        }
                    }
                });
                head.body(|ui| {
                    for (title, _, members) in &zero_groups {
                        render_group(ui, &mut self.selected, "tree_zero_sub", title, members);
                    }
                });
            }
            if !self.selected.is_empty() {
                self.user_cleared_selected = false;
            } else if was_non_empty {
                self.user_cleared_selected = true;
            }
        });
    }

    /// Spectra of all cases grouped by component, with check boxes choosing the plotted ones.
    pub(super) fn spec_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut all: Vec<(&str, &str, &str)> = vec![];
        for s in results.iter().flat_map(|r| r.spectra.iter()) {
            if !all.iter().any(|a| a.0 == s.comp && a.1 == s.name) {
                all.push((&s.comp, &s.name, &s.unit));
            }
        }
        // (any_finite, any_nonzero) across all enabled cases
        let mut spec_stats: HashMap<(&str, &str), (bool, bool)> = HashMap::new();
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on.get(ci).copied().unwrap_or(true) {
                continue;
            }
            for s in &r.spectra {
                let entry = spec_stats.entry((s.comp.as_str(), s.name.as_str())).or_insert((false, false));
                if !entry.1 {
                    for &v in &s.data {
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
        }
        let f_snap = self.filter_spectra.clone();
        let hit_snap = |a: &(&str, &str, &str)| matches_filter(&f_snap, &[a.0, a.1, a.2]);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Spectra").strong());
            if ui.small_button("All matching").on_hover_text("Select every spectrum matching the filter").clicked() {
                self.spec_sel.extend(all.iter().filter(|a| hit_snap(a)).map(|a| (a.0.to_string(), a.1.to_string())));
            }
            if ui.small_button("Clear").clicked() {
                self.spec_sel.clear();
            }
        });
        viewkit::search_box(
            ui,
            ui.make_persistent_id("spec_tree_filter"),
            &mut self.filter_spectra,
            "Filter spectra…",
            None,
        );
        let f = self.filter_spectra.clone();
        let hit = |a: &(&str, &str, &str)| matches_filter(&f, &[a.0, a.1, a.2]);
        let mut comps: Vec<&str> = vec![];
        for a in &all {
            if !comps.contains(&a.0) {
                comps.push(a.0);
            }
        }
        let mut nz: Vec<(&str, &str, &str)> = vec![];
        let mut zr: Vec<(&str, &str, &str)> = vec![];
        for &a in all.iter().filter(|a| hit(a)) {
            if spec_stats.get(&(a.0, a.1)).is_some_and(|&(any_finite, any_nonzero)| any_finite && !any_nonzero) {
                zr.push(a);
            } else {
                nz.push(a);
            }
        }
        let render_spec_comps = |ui: &mut egui::Ui,
                                 spec_sel: &mut BTreeSet<(String, String)>,
                                 items_all: &[(&str, &str, &str)],
                                 id_prefix: &str| {
            for &c in &comps {
                let items: Vec<_> = items_all.iter().filter(|a| a.0 == c).copied().collect();
                if items.is_empty() {
                    continue;
                }
                let nsel = items.iter().filter(|a| spec_sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let title = if nsel > 0 { format!("{c}  ({nsel})") } else { c.to_string() };
                egui::CollapsingHeader::new(title)
                    .id_salt(format!("{id_prefix}{c}"))
                    .default_open(nsel > 0 || !f.is_empty())
                    .show(ui, |ui| {
                        for a in items {
                            let key = (a.0.to_string(), a.1.to_string());
                            let mut on = spec_sel.contains(&key);
                            if ui.checkbox(&mut on, format!("{} [{}]", a.1, a.2)).changed() {
                                if on {
                                    spec_sel.insert(key);
                                } else {
                                    spec_sel.remove(&key);
                                }
                            }
                        }
                    });
            }
        };
        egui::ScrollArea::vertical().id_salt("spec_tree").show(ui, |ui| {
            render_spec_comps(ui, &mut self.spec_sel, &nz, "spec_");
            if !zr.is_empty() {
                let z_nsel = zr.iter().filter(|a| self.spec_sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let z_title = if z_nsel > 0 {
                    format!("Zero value  ({z_nsel}/{})", zr.len())
                } else {
                    format!("Zero value  ({})", zr.len())
                };
                ui.add_space(4.0);
                let resp = egui::CollapsingHeader::new(RichText::new(z_title).strong().weak())
                    .id_salt("spec_zero_value")
                    .default_open(z_nsel > 0 || !f.is_empty())
                    .show(ui, |ui| {
                        render_spec_comps(ui, &mut self.spec_sel, &zr, "spec_zero_");
                    });
                resp.header_response.on_hover_text(viewkit::ZERO_VALUE_HOVER);
            }
        });
    }

    pub(super) fn parts_tree(&mut self, ui: &mut egui::Ui, r: &CaseResult, anim_case: usize) {
        use crate::app::view3d::{PartKey, part_key};
        use omp::assemble::{LinkStyle, Visual};

        if crate::app::cfd3d::has_data(r) {
            self.cfd3_mut().prepare(anim_case, r);
        }
        let visuals: &[Visual] = self.cfd3.as_deref().map_or(r.visuals.as_slice(), |c| c.visuals(r));
        if visuals.is_empty() {
            return;
        }

        const CAT_NAMES: [&str; 8] = [
            "Bodies",
            "Flexible / Meshes",
            "Particles",
            "Valvetrains",
            "Joints & Drives",
            "Links & Springs",
            "Markers & Probes",
            "Environment",
        ];

        struct PartEntry {
            key: PartKey,
            comp: Option<u32>,
            label: String,
            cat: usize,
            color: Option<Color32>,
            body_instances: usize,
            can_follow: bool,
        }

        let arrow_name_for = |comp: u32| -> Option<&str> {
            r.arrows.iter().find(|a| a.comp == comp && !a.name.is_empty()).map(|a| a.name.as_str())
        };

        let mut entries: Vec<PartEntry> = Vec::new();
        let mut idx_by_key: HashMap<PartKey, usize> = HashMap::new();
        for v in visuals {
            let key = part_key(v);
            let (comp, label, cat, rgb, is_body, can_follow) = match v {
                Visual::Body { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Body #{comp}") } else { name.clone() },
                    0,
                    Some(*color),
                    true,
                    true,
                ),
                Visual::GearMesh { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Gear #{comp}") } else { name.clone() },
                    0,
                    Some(*color),
                    true,
                    true,
                ),
                Visual::Mesh { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Mesh #{comp}") } else { name.clone() },
                    1,
                    Some(*color),
                    false,
                    true,
                ),
                Visual::Particles { comp, color, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Particles #{comp}") } else { name.clone() },
                    2,
                    Some(*color),
                    false,
                    true,
                ),
                Visual::Valvetrain { comp, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Valvetrain #{comp}") } else { name.clone() },
                    3,
                    None,
                    false,
                    false,
                ),
                Visual::Joint { comp, name, .. } | Visual::Glyph { comp, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Joint #{comp}") } else { name.clone() },
                    4,
                    None,
                    false,
                    false,
                ),
                Visual::Link { comp, style, .. } => {
                    let kind = match style {
                        LinkStyle::Spring => "Spring",
                        LinkStyle::Rod => "Rod",
                        LinkStyle::Actuator => "Actuator",
                    };
                    let lbl = arrow_name_for(*comp).map(|n| n.to_string()).unwrap_or_else(|| format!("{kind} #{comp}"));
                    (Some(*comp), lbl, 5, None, false, false)
                }
                Visual::Marker { comp, name, .. } => (
                    Some(*comp),
                    if name.is_empty() { format!("Marker #{comp}") } else { name.clone() },
                    6,
                    None,
                    false,
                    false,
                ),
                Visual::Terrain { comp, deformable, .. } => (
                    Some(*comp),
                    if *deformable { "Deformable soil".to_string() } else { "Terrain".to_string() },
                    7,
                    None,
                    false,
                    false,
                ),
                Visual::Floor { .. } => (None, "Floor".to_string(), 7, None, false, false),
            };
            let swatch = comp
                .and_then(|c| self.view.comp_appearances.get(&c))
                .map(|a| Color32::from_rgb(a.color[0], a.color[1], a.color[2]))
                .or_else(|| rgb.map(|c| Color32::from_rgb(c[0], c[1], c[2])));
            if let Some(&idx) = idx_by_key.get(&key) {
                let e = &mut entries[idx];
                if is_body {
                    e.body_instances += 1;
                }
                if cat < e.cat {
                    e.cat = cat;
                }
                if e.color.is_none() {
                    e.color = swatch;
                }
                e.can_follow |= can_follow;
            } else {
                let idx = entries.len();
                idx_by_key.insert(key.clone(), idx);
                entries.push(PartEntry {
                    key,
                    comp,
                    label,
                    cat,
                    color: swatch,
                    body_instances: usize::from(is_body),
                    can_follow,
                });
            }
        }
        if entries.is_empty() {
            return;
        }

        let n_total = entries.len();
        let n_vis = entries.iter().filter(|e| !self.view.hidden_parts.contains(&e.key)).count();
        let header_title =
            if n_vis < n_total { format!("Parts ({n_vis}/{n_total})") } else { format!("Parts ({n_total})") };

        let all_keys: Vec<PartKey> = entries.iter().map(|e| e.key.clone()).collect();
        let draw_leaf = |ui: &mut egui::Ui,
                         e: &PartEntry,
                         view: &mut crate::app::view3d::View3D,
                         hover_comp: &mut Option<u32>,
                         pending_focus: &mut Option<PartKey>| {
            let mut vis = !view.hidden_parts.contains(&e.key);
            let display =
                if e.body_instances > 1 { format!("{} ({})", e.label, e.body_instances) } else { e.label.clone() };
            let text = if vis { RichText::new(display) } else { RichText::new(display).weak() };
            let resp = ui
                .horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let cb = ui.checkbox(&mut vis, "");
                    if cb.changed() {
                        if vis {
                            view.hidden_parts.remove(&e.key);
                        } else {
                            view.hidden_parts.insert(e.key.clone());
                        }
                    }
                    if let Some(col) = e.color {
                        let (sr, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                        let fill = if vis { col } else { col.gamma_multiply(0.35) };
                        ui.painter().rect_filled(sr, 2.0, fill);
                        ui.painter().rect_stroke(
                            sr,
                            2.0,
                            egui::Stroke::new(0.75, ui.visuals().widgets.noninteractive.bg_stroke.color),
                            egui::StrokeKind::Inside,
                        );
                    }
                    let lbl = ui.add(egui::Label::new(text).sense(egui::Sense::click()).truncate());
                    if lbl.clicked() {
                        vis = !vis;
                        if vis {
                            view.hidden_parts.remove(&e.key);
                        } else {
                            view.hidden_parts.insert(e.key.clone());
                        }
                    }
                    cb.union(lbl)
                })
                .inner;
            if resp.hovered() {
                *hover_comp = e.comp;
            }
            resp.on_hover_text("Toggle part visibility · right-click for Isolate / Focus").context_menu(|ui| {
                if ui.button("Isolate (show only this)").clicked() {
                    view.hidden_parts.clear();
                    for k in &all_keys {
                        if *k != e.key {
                            view.hidden_parts.insert(k.clone());
                        }
                    }
                    ui.close();
                }
                if ui.button("Show all parts").clicked() {
                    view.hidden_parts.clear();
                    ui.close();
                }
                ui.separator();
                if ui.button("Focus camera here").clicked() {
                    *pending_focus = Some(e.key.clone());
                    ui.close();
                }
                if e.can_follow
                    && let Some(c) = e.comp
                    && ui.button("Follow with camera").clicked()
                {
                    view.follow = true;
                    view.track = Some(c);
                    ui.close();
                }
            });
        };

        let mut parts_on = n_vis > 0;
        let parts_toggled = viewkit::filter_card(
            ui,
            "r3d_card_parts",
            ui::CUBE,
            &header_title,
            &mut parts_on,
            false,
            |ui| {
                ui.horizontal(|ui| {
                    if ui.add_enabled(n_vis < n_total, egui::Button::new("Show all").small()).clicked() {
                        for k in &all_keys {
                            self.view.hidden_parts.remove(k);
                        }
                    }
                    if ui.add_enabled(n_vis > 0, egui::Button::new("Hide all").small()).clicked() {
                        for k in &all_keys {
                            self.view.hidden_parts.insert(k.clone());
                        }
                    }
                });
                if n_total > 6 {
                    viewkit::search_box(
                        ui,
                        ui.make_persistent_id("anim_parts_filter"),
                        &mut self.filter_parts,
                        "Filter parts…",
                        None,
                    );
                }
                let q = self.filter_parts.clone();
                let mut by_cat: [Vec<usize>; 8] = Default::default();
                for (i, e) in entries.iter().enumerate() {
                    if !q.trim().is_empty() && !matches_filter(&q, &[&e.label, CAT_NAMES[e.cat]]) {
                        continue;
                    }
                    by_cat[e.cat].push(i);
                }
                let active_cats: Vec<usize> = (0..8).filter(|&c| !by_cat[c].is_empty()).collect();
                if active_cats.is_empty() {
                    ui.label(RichText::new("No part matches the filter.").weak());
                    return;
                }

                // Helper to render items inside one category, grouping multi-part sub-assemblies
                // (multiple distinct named visuals sharing one component id, e.g. a vehicle).
                let draw_cat_items = |ui: &mut egui::Ui,
                                      cat: usize,
                                      idxs: &[usize],
                                      view: &mut crate::app::view3d::View3D,
                                      hover_comp: &mut Option<u32>,
                                      pending_focus: &mut Option<PartKey>| {
                    let mut groups: Vec<(Option<u32>, Vec<usize>)> = Vec::new();
                    for &idx in idxs {
                        let c = entries[idx].comp;
                        if let Some(comp_id) = c
                            && let Some(g) = groups.iter_mut().find(|g| g.0 == Some(comp_id))
                        {
                            g.1.push(idx);
                        } else {
                            groups.push((c, vec![idx]));
                        }
                    }
                    for (comp_opt, members) in groups {
                        if members.len() == 1 {
                            draw_leaf(ui, &entries[members[0]], view, hover_comp, pending_focus);
                        } else {
                            let n_sub = members.len();
                            let n_sub_vis =
                                members.iter().filter(|&&i| !view.hidden_parts.contains(&entries[i].key)).count();
                            let all_on = n_sub_vis == n_sub;
                            let first_lbl = &entries[members[0]].label;
                            let sub_title = if n_sub_vis < n_sub {
                                format!("{first_lbl} ({n_sub_vis}/{n_sub})")
                            } else {
                                format!("{first_lbl} ({n_sub})")
                            };
                            let id = ui.make_persistent_id(("anim_parts_sub", cat, comp_opt.unwrap_or(0)));
                            let state = egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                id,
                                !q.trim().is_empty(),
                            );
                            let head = state.show_header(ui, |ui| {
                                let mut on = all_on;
                                let resp = ui.add(
                                    egui::Checkbox::new(&mut on, RichText::new(sub_title))
                                        .indeterminate(n_sub_vis > 0 && !all_on),
                                );
                                if resp.changed() {
                                    for &i in &members {
                                        if on {
                                            view.hidden_parts.remove(&entries[i].key);
                                        } else {
                                            view.hidden_parts.insert(entries[i].key.clone());
                                        }
                                    }
                                }
                                if resp.hovered() {
                                    *hover_comp = comp_opt;
                                }
                            });
                            head.body(|ui| {
                                for &i in &members {
                                    draw_leaf(ui, &entries[i], view, hover_comp, pending_focus);
                                }
                            });
                        }
                    }
                };

                egui::ScrollArea::vertical().id_salt("anim_parts_scroll").max_height(260.0).show(ui, |ui| {
                    if active_cats.len() == 1 {
                        let cat = active_cats[0];
                        draw_cat_items(
                            ui,
                            cat,
                            &by_cat[cat],
                            &mut self.view,
                            &mut self.hover_part_comp,
                            &mut self.pending_focus_part,
                        );
                    } else {
                        for &cat in &active_cats {
                            let idxs = &by_cat[cat];
                            let n_cat = idxs.len();
                            let n_cat_vis =
                                idxs.iter().filter(|&&i| !self.view.hidden_parts.contains(&entries[i].key)).count();
                            let all_on = n_cat_vis == n_cat;
                            let title = if n_cat_vis < n_cat {
                                format!("{} ({n_cat_vis}/{n_cat})", CAT_NAMES[cat])
                            } else {
                                format!("{} ({n_cat})", CAT_NAMES[cat])
                            };
                            let id = ui.make_persistent_id(("anim_parts_cat", cat));
                            let state =
                                egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, true);
                            let head = state.show_header(ui, |ui| {
                                let mut on = all_on;
                                let resp = ui
                                    .add(
                                        egui::Checkbox::new(&mut on, RichText::new(title).strong())
                                            .indeterminate(n_cat_vis > 0 && !all_on),
                                    )
                                    .on_hover_text("Toggle visibility of all parts in this category");
                                if resp.changed() {
                                    for &i in idxs {
                                        if on {
                                            self.view.hidden_parts.remove(&entries[i].key);
                                        } else {
                                            self.view.hidden_parts.insert(entries[i].key.clone());
                                        }
                                    }
                                }
                            });
                            head.body(|ui| {
                                draw_cat_items(
                                    ui,
                                    cat,
                                    idxs,
                                    &mut self.view,
                                    &mut self.hover_part_comp,
                                    &mut self.pending_focus_part,
                                );
                            });
                        }
                    }
                });
            },
        );
        if parts_toggled {
            if parts_on {
                for k in &all_keys {
                    self.view.hidden_parts.remove(k);
                }
            } else {
                for k in &all_keys {
                    self.view.hidden_parts.insert(k.clone());
                }
            }
        }
    }

    /// The colormap picker of the 3D scene: the scientific colormaps, plus "Auto (match field)"
    /// for harmonic and flow results.
    fn colormap_combo(&mut self, ui: &mut egui::Ui, is_harm: bool, has_cfd3: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Colormap");
            let eff = self.view.effective_colormap();
            let auto_cmap = (is_harm && self.harm.as_ref().map_or(true, |h| h.auto_cmap))
                || (!is_harm && has_cfd3 && !self.view.colormap_manual);
            let cur = if auto_cmap {
                format!("Auto ({})", eff.label())
            } else {
                eff.label().to_string()
            };
            egui::ComboBox::from_id_salt("anim_cmap").selected_text(cur).width(134.0).show_ui(ui, |ui| {
                if (is_harm || has_cfd3)
                    && ui.selectable_label(auto_cmap, "Auto (match field)").clicked()
                {
                    self.view.colormap_manual = false;
                    if is_harm {
                        let h = self.harm.get_or_insert_with(Default::default);
                        h.auto_cmap = true;
                        h.sync_cmap(&mut self.view);
                    }
                }
                for c in omp::colormap::Colormap::ALL {
                    if ui.selectable_label(!auto_cmap && eff == c, c.label()).clicked() {
                        self.view.set_colormap(c);
                        self.view.colormap_manual = true;
                        if is_harm {
                            self.harm.get_or_insert_with(Default::default).auto_cmap = false;
                        }
                    }
                }
            });
        });
    }

    /// Results 3D scene panel, in four sections: **Result** (modes, color by, colormap and
    /// range), **Filters** (slices, particles, iso-surface and volume, streamlines, vectors,
    /// section cut, deformation and the domain overlays), **Parts** (scene toggles and part
    /// visibility) and **Probes** (point read-out and sensors), then the offline render.
    pub(super) fn anim_inspector(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use crate::app::harmonic::{self, HField};

        let dark = ui.visuals().dark_mode;
        let card_gap = crate::app::theme::SP_SM;

        if !results.is_empty() {
            let cur_case = self.anim_case.min(results.len() - 1);
            let badge = (results.len() > 1).then(|| format!("{}", results.len()));
            viewkit::card(ui, "Cases", badge.as_deref(), |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("res_3d_cases")
                    .max_height(160.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (i, cr) in results.iter().enumerate() {
                            ui.horizontal(|ui| {
                                let picked = if results.len() > 1 {
                                    ui.radio(cur_case == i, &cr.case_name)
                                        .on_hover_text("Select active simulation case in 3D view")
                                        .clicked()
                                } else {
                                    ui.label(&cr.case_name);
                                    false
                                };
                                if picked {
                                    self.select_anim_case(i, results);
                                    ui.ctx().request_repaint();
                                }
                                if let Some(e) = &cr.error {
                                    icons::show(ui, ui::WARNING, 14.0, crate::app::theme::error(dark))
                                        .on_hover_text(e);
                                } else {
                                    ui.label(RichText::new(viewkit::fmt_time(cr.wall_time)).small().weak());
                                }
                            });
                        }
                    });
            });
            ui.add_space(card_gap);
        }

        let anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[anim_case];
        self.hover_part_comp = None;

        let focus = self.pending_filter_focus.take();
        let focus_is = |k: &str| focus.as_deref() == Some(k);
        let has_cfd3 = crate::app::cfd3d::has_data(r);
        let is_harm = self.harmonic_mode(r);
        let has_m3d = omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let has_mag_ov = crate::app::mag3d::MagOverlay3d::has_data(r.mag.as_ref(), r.mag_3d.as_ref());
        let avail = r_fields(r);
        if self.view.field != Field::None && !avail.iter().any(|(f, _)| *f == self.view.field) {
            self.view.field = avail.first().map(|x| x.0).unwrap_or(Field::None);
        }

        // Result: modes, color by, colormap and range
        viewkit::section_header(ui, "Result", None);
        if self.tab == RTab::Modes {
            viewkit::card(ui, "Modes", None, |ui| self.mode_tree(ui, results));
            ui.add_space(card_gap);
        }

        let field_card_salt = "r3d_card_field";
        let has_color_by = is_harm || has_cfd3 || !avail.is_empty();
        if !has_color_by {
            viewkit::card(ui, "Colors", None, |ui| self.colormap_combo(ui, false, false));
            ui.add_space(card_gap);
        }
        // a flow scene with no structural field: the switch shows or hides the flow planes
        let cfd_only = !is_harm && has_cfd3 && avail.is_empty();
        let mut field_on = if is_harm {
            self.harm.as_ref().is_none_or(|h| h.field != HField::None)
        } else if cfd_only {
            self.cfd3.as_deref().is_none_or(|c| c.cfg.vis.primary)
        } else {
            self.view.field != Field::None
        };
        let field_toggled = has_color_by
            && viewkit::filter_card(
            ui,
            field_card_salt,
            views::FIELD,
            "Color by",
            &mut field_on,
            true,
            |ui| {
                if is_harm {
                    let h = self.harm.get_or_insert_with(Default::default);
                    for (f, n) in harmonic::fields(r) {
                        ui.radio_value(&mut h.field, f, n);
                    }
                    ui.radio_value(&mut h.field, HField::None, "None");
                    if h.field == HField::Displacement {
                        ui.horizontal(|ui| {
                            ui.label("Component");
                            for (i, n) in harmonic::COMPONENTS.iter().enumerate() {
                                ui.radio_value(&mut h.comp, i, *n);
                            }
                        });
                    }
                    if h.field != HField::None {
                        let u = harmonic::unit(h.field, r);
                        let before = h.quantity;
                        for q in harmonic::QUANTITIES {
                            ui.radio_value(&mut h.quantity, q, q.name(&u));
                        }
                        if before != h.quantity {
                            h.sync_cmap(&mut self.view);
                        }
                        if h.quantity == crate::app::fields::Quantity::Magnitude {
                            ui.checkbox(&mut h.hold_amp, "Hold peak |X|").on_hover_text(
                                "Keep the peak amplitude contour |X| fixed while animating the deformed shape",
                            );
                        }
                    }
                    ui.separator();
                    let freq_u = UnitSel::get(ui.ctx(), "Hz");
                    egui::CollapsingHeader::new(RichText::new(format!("Frequencies ({})", r.harmonics.len())).strong())
                        .id_salt("harm_freqs")
                        .default_open(false)
                        .show(ui, |ui| {
                            viewkit::search_box(
                                ui,
                                ui.make_persistent_id("harm_freq_search"),
                                &mut h.freq_search,
                                "Filter frequency…",
                                None,
                            );
                            let fq = h.freq_search.clone();
                            egui::ScrollArea::vertical().id_salt("harm_freq_list").max_height(200.0).show(ui, |ui| {
                                let mut shown_any = false;
                                for (k, hk) in r.harmonics.iter().enumerate() {
                                    let lbl = viewkit::fmt_unit(freq_u.v(hk.freq), &freq_u.shown);
                                    if !fq.trim().is_empty()
                                        && !matches_filter(&fq, &[&lbl, &format!("{} Hz", viewkit::fmt2(hk.freq))])
                                    {
                                        continue;
                                    }
                                    shown_any = true;
                                    ui.selectable_value(&mut h.freq, k, lbl);
                                }
                                if !shown_any {
                                    ui.label(RichText::new("No frequency matches the filter.").weak());
                                }
                            });
                        });
                } else if !avail.is_empty() {
                    for (f, n) in &avail {
                        ui.radio_value(&mut self.view.field, *f, n);
                    }
                    ui.radio_value(&mut self.view.field, Field::None, "None");
                    ui.separator();
                }

                self.colormap_combo(ui, is_harm, has_cfd3);
                if is_harm {
                    let h = self.harm.get_or_insert_with(Default::default);
                    ui.checkbox(&mut h.auto_range, "Auto range")
                        .on_hover_text("Color range from this frequency's values (fixed over the cycle while animating)");
                    if !h.auto_range {
                        let step = 0.01 * (h.range.1 - h.range.0).abs().max(1e-6);
                        crate::app::numfield::bounded_range_pair(
                            ui,
                            &mut h.range.0,
                            &mut h.range.1,
                            f64::NEG_INFINITY,
                            f64::INFINITY,
                            step,
                        );
                    }
                }
                if !is_harm && has_cfd3 {
                    ui.separator();
                    self.cfd3_mut().shared_display_ui(ui, r);
                }
            },
        );
        if field_toggled {
            if is_harm {
                let h = self.harm.get_or_insert_with(Default::default);
                if field_on {
                    if h.field == HField::None {
                        h.field = harmonic::fields(r).first().map(|x| x.0).unwrap_or(HField::Displacement);
                    }
                } else {
                    h.field = HField::None;
                }
            } else if cfd_only {
                self.cfd3_mut().cfg.vis.primary = field_on;
            } else if field_on {
                if self.view.field == Field::None {
                    self.view.field = avail.first().map(|x| x.0).unwrap_or(Field::None);
                }
            } else {
                self.view.field = Field::None;
            }
        }
        if has_color_by {
            ui.add_space(card_gap);
        }

        // Filters: what is drawn on or through the geometry
        viewkit::section_header(ui, "Filters", None);
        // CFD filter cards (slices, particles, iso-surface and volume, streamlines)
        if !is_harm && has_cfd3 {
            self.cfd3_mut().prepare(anim_case, r);
            self.cfd3_mut().slices_card_ui(ui, r, focus_is("slices"));
            ui.add_space(card_gap);

            self.cfd3_mut().particles_card_ui(ui, r, focus_is("particles"));
            ui.add_space(card_gap);

            self.cfd3_mut().volume_card_ui(ui, r, focus_is("iso"));
            ui.add_space(card_gap);

            if self.cfd3_mut().has_volume_data(r) {
                self.cfd3_mut().streamlines_card_ui(ui, r, focus_is("streamlines"));
                ui.add_space(card_gap);
            }
        }

        // Unified Vectors filter card (CFD 3D velocity arrows + mechanical forces / moments / contacts)
        let has_cfd_vec = !is_harm && has_cfd3 && self.cfd3_mut().has_volume_data(r);
        let has_mech_vec = !r.arrows.is_empty() || r.has_contacts();
        if has_cfd_vec || has_mech_vec {
            let vec_salt = "r3d_card_vectors";
            if focus_is("vectors") {
                let oid = ui.make_persistent_id(vec_salt).with("open");
                ui.ctx().data_mut(|d| d.insert_temp(oid, true));
            }
            let cfd_arrows_on = has_cfd_vec && self.cfd3.as_deref().is_some_and(|c| c.cfg.arrows);
            let mech_vec_on = has_mech_vec && (self.forces.forces || self.forces.moments || self.forces.contacts);
            let mut vec_on = cfd_arrows_on || mech_vec_on;
            let vec_toggled = viewkit::filter_card(
                ui,
                vec_salt,
                views::VECTOR,
                "Vectors",
                &mut vec_on,
                false,
                |ui| {
                    if has_cfd_vec {
                        self.cfd3_mut().vectors_inline_ui(ui, r);
                        if has_mech_vec {
                            ui.separator();
                        }
                    }
                    if has_mech_vec {
                        let fc = force_text_col(dark);
                        let mc = moment_text_col(dark);
                        let cc = contact_text_col(dark);
                        let f = &mut self.forces;
                        ui.checkbox(&mut f.forces, (icons::atom_colored(views::VECTOR, 14.0, fc), RichText::new("Forces").color(fc)))
                            .on_hover_text("Joint, motor and spring reaction forces as arrows");
                        ui.checkbox(&mut f.moments, (icons::atom_colored(views::MOMENT, 14.0, mc), RichText::new("Moments").color(mc)))
                            .on_hover_text("Joint reaction moments as double-headed arrows");
                        ui.checkbox(&mut f.contacts, (icons::atom_colored(views::DOT, 14.0, cc), RichText::new("Contacts").color(cc)))
                            .on_hover_text("Contact forces at contact points, scaled independently");
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Component");
                            for (i, n) in ["Vector", "X", "Y", "Z"].iter().enumerate() {
                                ui.selectable_value(&mut f.component, i, *n);
                            }
                        });
                        ui.checkbox(&mut f.auto, "Automatic scale")
                            .on_hover_text("Largest vector over the run scales to a quarter of the model size");
                        if f.auto {
                            ui.add(egui::Slider::new(&mut f.factor, 0.05..=20.0).logarithmic(true).text("Scale ×").max_decimals(2));
                        } else {
                            ui.horizontal(|ui| {
                                crate::app::numfield::bounded_drag(ui, &mut f.manual, 1e-12, 1e6, |dv| {
                                    dv.speed(1e-5).custom_formatter(|v, _| viewkit::fmt2(v))
                                });
                                ui.label("m per N (N·m)");
                            });
                        }
                        if !r.arrows.is_empty() {
                            egui::CollapsingHeader::new(format!("Individual vectors ({})", r.arrows.len()))
                                .id_salt("vec_list")
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        if ui.small_button("All").clicked() {
                                            f.hidden.clear();
                                        }
                                        if ui.small_button("None").clicked() {
                                            f.hidden.extend(r.arrows.iter().map(|a| a.name.clone()));
                                        }
                                    });
                                    for a in &r.arrows {
                                        let mut on = !f.hidden.contains(&a.name);
                                        if ui.checkbox(&mut on, &a.name).changed() {
                                            if on {
                                                f.hidden.remove(&a.name);
                                            } else {
                                                f.hidden.insert(a.name.clone());
                                            }
                                        }
                                    }
                                });
                        }
                    }
                },
            );
            if vec_toggled {
                if has_cfd_vec {
                    self.cfd3_mut().cfg.arrows = vec_on;
                }
                if has_mech_vec {
                    // switching off remembers which kinds were shown, switching on brings them back
                    let prev_id = egui::Id::unique("r3d_vectors_prev");
                    let f = &mut self.forces;
                    if vec_on {
                        let (a, b, c) =
                            ui.ctx().data(|d| d.get_temp::<(bool, bool, bool)>(prev_id)).unwrap_or((true, false, false));
                        (f.forces, f.moments, f.contacts) = if a || b || c { (a, b, c) } else { (true, false, false) };
                    } else {
                        ui.ctx().data_mut(|d| d.insert_temp(prev_id, (f.forces, f.moments, f.contacts)));
                        (f.forces, f.moments, f.contacts) = (false, false, false);
                    }
                }
            }
            ui.add_space(card_gap);
        }

        // Section cut card (when 3D magnetics cut slice is available)
        if !is_harm && has_m3d {
            self.mag3.get_or_insert_with(Default::default).section_card_ui(
                ui,
                r.mag.as_ref(),
                r.mag_3d.as_ref(),
                &mut self.view.mag3d,
                focus_is("section"),
            );
            ui.add_space(card_gap);
        }

        // Deformation scale card (harmonic response & FEA displacement / modal views)
        let has_deform = is_harm || self.tab == RTab::Modes || avail.iter().any(|(f, _)| *f == Field::Displacement);
        if has_deform {
            let def_salt = "r3d_card_deform";
            if focus_is("deform") {
                let oid = ui.make_persistent_id(def_salt).with("open");
                ui.ctx().data_mut(|d| d.insert_temp(oid, true));
            }
            let mut def_on = if is_harm {
                self.harm.as_ref().is_none_or(|h| h.auto_scale || h.manual > 0.0)
            } else {
                self.view.field == Field::Displacement
            };
            let def_toggled = viewkit::filter_card(
                ui,
                def_salt,
                views::DEFORM,
                "Deformation",
                &mut def_on,
                is_harm,
                |ui| {
                    if is_harm {
                        let h = self.harm.get_or_insert_with(Default::default);
                        ui.checkbox(&mut h.auto_scale, "Auto deformation scale").on_hover_text(
                            "Scales the largest displacement amplitude at this frequency to 8 % of the model size × factor",
                        );
                        if h.auto_scale {
                            ui.add(egui::Slider::new(&mut h.factor, 0.0..=10.0).text("Scale ×").max_decimals(2));
                        } else {
                            crate::app::numfield::bounded_drag(ui, &mut h.manual, 0.0, 1e9, |dv| {
                                dv.speed(0.1).prefix("Scale × ").custom_formatter(|v, _| viewkit::fmt2(v))
                            })
                            .on_hover_text("Multiplier on true displacement amplitude (1 = true scale)");
                        }
                    } else if self.tab == RTab::Modes {
                        ui.label(
                            RichText::new("Mode shape displacements are normalized per eigenmode. Pick a mode in the Modes card above.")
                                .size(crate::app::theme::FONT_MIN)
                                .color(crate::app::theme::ink_muted(dark)),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.deform_scale, 0.1..=10.0)
                                .logarithmic(true)
                                .text("Scale ×")
                                .max_decimals(2),
                        )
                        .on_hover_text("Mode shape displacement amplification factor");
                        let mut color_u = self.view.field == Field::Displacement;
                        if ui.checkbox(&mut color_u, "Color by displacement magnitude").changed() {
                            self.view.field = if color_u { Field::Displacement } else { Field::None };
                        }
                    } else {
                        let mut color_u = self.view.field == Field::Displacement;
                        if ui.checkbox(&mut color_u, "Color by FEA displacement").changed() {
                            self.view.field = if color_u { Field::Displacement } else { Field::None };
                        }
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.deform_auto, "Auto").on_hover_text(
                                "Auto-scale maximum FEA displacement to 10% of the model size",
                            );
                            if ui.small_button("1×").on_hover_text("True physical deformation scale").clicked() {
                                self.deform_auto = false;
                                self.deform_scale = 1.0;
                            }
                        });
                        if !self.deform_auto {
                            ui.add(
                                egui::Slider::new(&mut self.deform_scale, 0.1..=1000.0)
                                    .logarithmic(true)
                                    .text("Amplification ×")
                                    .max_decimals(2),
                            )
                            .on_hover_text("Amplify static/transient FEA nodal displacements relative to initial frame");
                        }
                    }
                },
            );
            if def_toggled {
                if is_harm {
                    let h = self.harm.get_or_insert_with(Default::default);
                    if def_on {
                        h.auto_scale = true;
                        if h.factor <= 0.0 {
                            h.factor = 1.0;
                        }
                    } else {
                        h.auto_scale = false;
                        h.manual = 0.0;
                    }
                } else {
                    self.view.field = if def_on { Field::Displacement } else { Field::None };
                }
            }
            ui.add_space(card_gap);
        }

        if !is_harm && crate::app::fields3d::has_data(r) {
            self.fields3.get_or_insert_with(|| crate::app::fields3d::Fields3d::boxed(!has_mag_ov)).card_ui(
                ui,
                r,
                anim_case,
                focus_is(crate::app::fields3d::FOCUS_KEY),
            );
            ui.add_space(card_gap);
        }
        // Domain overlays (nozzle, magnetics, robotics)
        if !is_harm {
            if !r.nozzle_fields.is_empty() {
                self.nozzle_mut().card_ui(ui, r, focus_is("nozzle"));
                ui.add_space(card_gap);
            }
            if has_mag_ov {
                let mag3 = self.mag3.get_or_insert_with(Default::default);
                mag3.field_card_ui(
                    ui,
                    r.mag.as_ref(),
                    r.mag_3d.as_ref(),
                    &mut self.view.mag3d,
                    "r3d_card_magnetics",
                    focus_is("magnetics"),
                );
                ui.add_space(card_gap);
                mag3.filters_cards_ui(ui, r.mag.as_ref(), r.mag_3d.as_ref(), &mut self.view.mag3d, card_gap);
            }
            crate::app::robotics_viz::anim_controls(&mut self.robotics_ov, ui, r);
        }

        // Parts: scene toggles, then the visibility of each part
        viewkit::section_header(ui, "Parts", None);
        ui.horizontal_wrapped(|ui| {
            ui.toggle_value(&mut self.view.show_names, "Labels").on_hover_text("Show part names in the scene");
            ui.toggle_value(&mut self.view.show_ground, "Ground")
                .on_hover_text("Show floors and vehicle terrains (including deformable soil)");
            ui.toggle_value(&mut self.view.show_axes, "Joint axes").on_hover_text("Show each joint's axis direction");
            ui.toggle_value(&mut self.view.show_glyphs, "Glyphs")
                .on_hover_text("Show revolute, prismatic and spherical joints, motors, gears and belts");
        });
        ui.add_space(card_gap);
        self.parts_tree(ui, r, anim_case);
        ui.add_space(card_gap);

        // Probes: read-out under the pointer and the model's sensors
        viewkit::section_header(ui, "Probes", None);
        if focus_is("probe") {
            viewkit::status_banner(
                ui,
                viewkit::Severity::Info,
                "Hover over any surface or flow slice in the viewport to read local field values.",
            );
        } else {
            ui.label(
                RichText::new("Hover over a surface or slice to read its value.")
                    .size(crate::app::theme::FONT_MIN)
                    .color(crate::app::theme::ink_muted(dark)),
            );
        }
        ui.add_space(card_gap);
        if !is_harm && crate::app::sensor_view::has_data(r) {
            viewkit::card(ui, "Sensors", None, |ui| self.sensor_mut().anim_controls(ui, r));
            ui.add_space(card_gap);
        }
    }

    /// Sidebar single-select Z quantity / metric picker shown when `RTab::Plots` is in 2D Contour mode.
    pub(super) fn contour_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let z_opts = self.contour_z_options(results);
        self.ensure_contour_z(&z_opts);
        ui.label(RichText::new("Contour Z Quantity").strong());
        viewkit::search_box(
            ui,
            ui.make_persistent_id("contour_z_filter"),
            &mut self.filter_contour,
            "Filter Z quantities…",
            None,
        );
        let f = self.filter_contour.clone();
        egui::ScrollArea::vertical().id_salt("contour_z_tree").show(ui, |ui| {
            let metrics: Vec<&(ContourZ, String, bool)> = z_opts
                .iter()
                .filter(|(z, u, _)| z.is_metric() && matches_filter(&f, &[z.comp(), z.name(), u, "metric"]))
                .collect();
            let channels: Vec<&(ContourZ, String, bool)> = z_opts
                .iter()
                .filter(|(z, u, _)| {
                    !z.is_metric() && matches_filter(&f, &[z.comp(), z.name(), u, quantity_group(z.name(), u)])
                })
                .collect();
            if !metrics.is_empty() {
                egui::CollapsingHeader::new(RichText::new(format!("Metrics ({})", metrics.len())).strong())
                    .id_salt("contour_metrics_hdr")
                    .default_open(true)
                    .show(ui, |ui| {
                        for (z, u, _) in metrics {
                            let sel = self.contour.z_sel.as_ref() == Some(z);
                            let lbl = if u.trim().is_empty() || u.trim() == "-" {
                                format!("{}: {}", z.comp(), z.name())
                            } else {
                                format!("{}: {} [{u}]", z.comp(), z.name())
                            };
                            if ui.selectable_label(sel, lbl).clicked() {
                                self.contour.z_sel = Some(z.clone());
                            }
                        }
                    });
            }
            if !channels.is_empty() {
                // Group channels by component (alphabetical, already sorted)
                let mut comps: Vec<&str> = Vec::new();
                for (z, _, _) in &channels {
                    if comps.last().copied() != Some(z.comp()) {
                        comps.push(z.comp());
                    }
                }
                for comp in comps {
                    let members: Vec<&(ContourZ, String, bool)> =
                        channels.iter().copied().filter(|(z, _, _)| z.comp() == comp).collect();
                    let has_sel = members.iter().any(|(z, _, _)| self.contour.z_sel.as_ref() == Some(z));
                    egui::CollapsingHeader::new(RichText::new(format!("{comp} ({})", members.len())).strong())
                        .id_salt(("contour_comp", comp))
                        .default_open(has_sel || !f.is_empty())
                        .show(ui, |ui| {
                            for (z, u, _) in members {
                                let sel = self.contour.z_sel.as_ref() == Some(z);
                                let lbl = if u.trim().is_empty() || u.trim() == "-" {
                                    z.name().to_string()
                                } else {
                                    format!("{} [{u}]", z.name())
                                };
                                if ui.selectable_label(sel, lbl).clicked() {
                                    self.contour.z_sel = Some(z.clone());
                                }
                            }
                        });
                }
            }
            if z_opts.is_empty() {
                ui.label(RichText::new("No channels or metrics available.").weak());
            }
        });
    }

    /// 2D Operating-Point Contour / Carpet Map rendered cleanly with `egui::Painter`:
    /// bilinear interpolation on regular tensor-product grids or normalized Shepard IDW on scattered

    /// Mode table of every shown case; clicking any cell in a row animates that mode.
    pub(super) fn mode_tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let hz = viewkit::UnitSel::get(ui.ctx(), "Hz");
        for (ci, r) in results.iter().enumerate() {
            if !self.case_on[ci] && ci != self.anim_case {
                continue;
            }
            ui.label(RichText::new(&r.case_name).strong());
            if r.modes.is_empty() {
                ui.label(RichText::new(r.error.clone().unwrap_or_else(|| "no modes".into())).weak());
                continue;
            }
            // buckling: Mode::freq holds the load factor λ (dimensionless); no damping or effective mass
            let buck = r.kind == StudyKind::Buckling;
            let has_eff = !buck && r.modes.iter().any(|m| m.eff_mass.iter().any(|&v| v.abs() > 0.0));
            let tot_eff = [
                r.modes.iter().map(|m| m.eff_mass[0].max(0.0)).sum::<f64>().max(1e-30),
                r.modes.iter().map(|m| m.eff_mass[1].max(0.0)).sum::<f64>().max(1e-30),
                r.modes.iter().map(|m| m.eff_mass[2].max(0.0)).sum::<f64>().max(1e-30),
            ];
            let ncols = if buck {
                2
            } else if has_eff {
                5
            } else {
                3
            };
            let mut cum = [0.0f64; 3];
            egui::Grid::new(format!("modes_{ci}")).num_columns(ncols).spacing([10.0, 4.0]).show(ui, |ui| {
                ui.label(RichText::new("Mode").strong());
                ui.label(
                    RichText::new(if buck { "Load factor λ".into() } else { format!("Freq [{}]", hz.shown) }).strong(),
                );
                if !buck {
                    ui.label(RichText::new("ζ").strong());
                }
                if has_eff {
                    ui.label(RichText::new("Eff. mass %").strong());
                    ui.label(RichText::new("Cum. %").strong());
                }
                ui.end_row();
                for (i, m) in r.modes.iter().enumerate() {
                    let sel = self.anim_case == ci && self.mode == i;
                    let mut clicked = false;
                    if ui.selectable_label(sel, format!("{}", i + 1)).clicked() {
                        clicked = true;
                    }
                    let f_txt = if buck { viewkit::fmt2(m.freq) } else { viewkit::fmt2(hz.v(m.freq)) };
                    if ui.selectable_label(sel, f_txt).clicked() {
                        clicked = true;
                    }
                    if !buck {
                        if ui.selectable_label(sel, viewkit::fmt2(m.damping)).clicked() {
                            clicked = true;
                        }
                    }
                    if has_eff {
                        let pct = [
                            100.0 * m.eff_mass[0].max(0.0) / tot_eff[0],
                            100.0 * m.eff_mass[1].max(0.0) / tot_eff[1],
                            100.0 * m.eff_mass[2].max(0.0) / tot_eff[2],
                        ];
                        for ax in 0..3 {
                            cum[ax] += pct[ax];
                        }
                        if ui
                            .selectable_label(sel, format!("{:.0}/{:.0}/{:.0}", pct[0], pct[1], pct[2]))
                            .on_hover_text(format!(
                                "Effective mass [kg]: x={}, y={}, z={}",
                                viewkit::fmt2(m.eff_mass[0]),
                                viewkit::fmt2(m.eff_mass[1]),
                                viewkit::fmt2(m.eff_mass[2])
                            ))
                            .clicked()
                        {
                            clicked = true;
                        }
                        if ui
                            .selectable_label(sel, format!("{:.0}/{:.0}/{:.0}", cum[0], cum[1], cum[2]))
                            .clicked()
                        {
                            clicked = true;
                        }
                    }
                    if clicked {
                        self.anim_case = ci;
                        self.mode = i;
                    }
                    ui.end_row();
                }
            });
            // Show 6-DOF participation factors & per-part modal strain energy bars when stored as metrics/channels
            let active_m = self.mode.min(r.modes.len().saturating_sub(1));
            let prefix = format!("mode {} participation factor ", active_m + 1);
            let pfactors: Vec<(String, f64)> = r
                .metrics
                .iter()
                .filter(|(_, n, v, _)| n.starts_with(&prefix) && v.is_finite())
                .map(|(_, n, v, _)| (n.trim_start_matches(&prefix).to_string(), *v))
                .collect();
            if !pfactors.is_empty() {
                ui.add_space(4.0);
                ui.label(RichText::new(format!("Mode {} participation factors (6-DOF)", active_m + 1)).small().strong());
                ui.horizontal_wrapped(|ui| {
                    for (dof, val) in pfactors {
                        ui.label(RichText::new(format!("{dof}: {}", viewkit::fmt2(val))).small().monospace());
                    }
                });
            }
            let mse_prefix = format!("mode {} strain energy", active_m + 1);
            let mse_parts: Vec<(&str, f64)> = r
                .metrics
                .iter()
                .filter(|(_, n, v, _)| n.to_ascii_lowercase().contains(&mse_prefix) && v.is_finite() && *v > 0.0)
                .map(|(c, _, v, _)| (c.as_str(), *v))
                .collect();
            if !mse_parts.is_empty() {
                let sum_mse: f64 = mse_parts.iter().map(|x| x.1).sum::<f64>().max(1e-30);
                ui.add_space(4.0);
                ui.label(RichText::new("Modal strain energy % by part").small().strong());
                for (part, val) in mse_parts {
                    let frac = (val / sum_mse).clamp(0.0, 1.0) as f32;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(part).small());
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .desired_width(110.0)
                                .text(format!("{:.1}%", frac * 100.0)),
                        );
                    });
                }
            }
            ui.add_space(8.0);
        }
        ui.label(
            RichText::new("Computed by Chrono::Modal (Krylov-Schur shift-and-invert on the constrained assembly).")
                .small()
                .weak(),
        );
    }
}
