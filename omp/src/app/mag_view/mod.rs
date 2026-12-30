//! Dedicated Magnetics Viewer (`RTab::Magnetics`). The field of 2D planar, axisymmetric and 3D FE
//! domains is drawn on the geometry in the Results 3D scene (see `mag3d`); this viewer keeps what
//! has no place on the geometry and links to the scene with the "In the 3D scene" row.
//!
//! * **Tier 0 (0D Reluctance Networks):** Interactive pan/zoom schematic on `MagNetLayout` with
//!   flux-colored routed wires, animated flux dots, recognizable magnetic symbols (`mag_mmf`,
//!   `mag_core`, `mag_reluctance`, `mag_pm`, `mag_flux_probe`, `mag_ground`), live readouts, hover
//!   tooltips, click-to-select, and island branch tables.
//! * **FE domains (2D and 3D):** line profiles cut from the field (position set in the Profile
//!   panel), air-gap B_r(θ)/B_θ(θ) with the spatial harmonic spectrum and THD, probe and region
//!   tables.
//! * **Circuit-Native Magnetic Devices:** Animated cross-sections and live callouts for
//!   `el_solenoid`, `el_saturable_inductor`, `el_transformer`, `el_coupled_inductors`,
//!   `el_inductor`, `el_voice_coil`, and electric machines, plus multi-device summary table.
//! * **Post-Processing Sub-Panels:** Top KPI strip, study-aware `Traces` (Transient / Realtime /
//!   Frequency / DC Sweep / Static / Modal), structured `Quantities` (energy & loss bar breakdown,
//!   windings, regions/branches, forces & torques, magnets, 2D & 3D probes, devices, spectra peaks,
//!   metrics), `B-H & ψ-i` (core hysteresis loop with area + `ψ(i)` and `L_diff(i)`), and
//!   `Profile / Air-Gap`.

mod canvas;
mod paint;
mod panels;
mod state;

pub use state::{MagView, has_data, times};

use crate::app::icons;
use crate::app::viewer_layout;
use crate::app::theme as app_theme;
use crate::app::viewkit::{self, UnitSel, fmt2};
use eframe::egui::{self, Margin, RichText, Vec2};
use omp::mag::viz::MagViz;
use omp::run::CaseResult;
use state::*;

fn paint_kpi_strip(ui: &mut egui::Ui, kpi: &KpiData, dark: bool) {
    let ctx = ui.ctx().clone();
    let u_b = UnitSel::get(&ctx, "T");
    let u_e = UnitSel::get(&ctx, "J");
    let u_w = UnitSel::get(&ctx, "W");
    let u_f = UnitSel::get(&ctx, "N");
    let u_t = UnitSel::get(&ctx, "N·m");

    let b_note = kpi.stamp.clone();
    let loss_note: String;
    let demag_note: String;
    let mut items: Vec<viewkit::KpiItem<'_>> = Vec::new();
    if kpi.peak_b_t.is_finite() {
        items.push(
            viewkit::KpiItem::new("Peak |B|", fmt2(u_b.v(kpi.peak_b_t)), &u_b.shown).with_note(&b_note, None),
        );
    }
    if kpi.stored_energy_j > 0.0 {
        items.push(viewkit::KpiItem::new("Stored energy", fmt2(u_e.v(kpi.stored_energy_j)), &u_e.shown));
    }
    if kpi.peak_torque_nm > 1e-12 {
        items.push(viewkit::KpiItem::new("Torque |T|", fmt2(u_t.v(kpi.peak_torque_nm)), &u_t.shown));
    } else if kpi.peak_force_n > 1e-12 {
        items.push(viewkit::KpiItem::new("Force |F|", fmt2(u_f.v(kpi.peak_force_n)), &u_f.shown));
    }
    let tot_loss = kpi.core_loss_w + kpi.eddy_loss_w + kpi.copper_loss_w;
    if tot_loss > 0.0 {
        let mut parts = Vec::new();
        if kpi.core_loss_w > 0.0 {
            parts.push(format!("core {}", viewkit::fmt_unit(u_w.v(kpi.core_loss_w), &u_w.shown)));
        }
        if kpi.eddy_loss_w > 0.0 {
            parts.push(format!("eddy {}", viewkit::fmt_unit(u_w.v(kpi.eddy_loss_w), &u_w.shown)));
        }
        if kpi.copper_loss_w > 0.0 {
            parts.push(format!("Cu {}", viewkit::fmt_unit(u_w.v(kpi.copper_loss_w), &u_w.shown)));
        }
        loss_note = parts.join(" · ");
        items.push(
            viewkit::KpiItem::new("Total loss", fmt2(u_w.v(tot_loss)), &u_w.shown).with_note(&loss_note, None),
        );
    }
    if kpi.demagnetized {
        demag_note = "Demagnetized".to_string();
        let val = kpi.min_demag_margin_pct.filter(|m| m.is_finite()).map(fmt2).unwrap_or_else(|| "0".into());
        items.push(
            viewkit::KpiItem::new("Demag margin", val, "%").with_note(&demag_note, Some(app_theme::error(dark))),
        );
    } else if let Some(m) = kpi.min_demag_margin_pct
        && m.is_finite()
        && m < 1000.0
    {
        let (note, col) = if m < 20.0 {
            ("Low margin", app_theme::warn(dark))
        } else {
            ("Meets criterion", app_theme::success(dark))
        };
        demag_note = note.to_string();
        items.push(viewkit::KpiItem::new("Demag margin", fmt2(m), "%").with_note(&demag_note, Some(col)));
    }
    if items.is_empty() {
        items.push(viewkit::KpiItem::new("Active state", kpi.stamp.clone(), ""));
    }
    viewkit::kpi_strip(ui, &items);
}

impl MagView {
    // =============================================================================================
    // Left Sidebar Tree
    // =============================================================================================

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        self.ensure_init(r.case, r);
        if !has_data(r) {
            ui.label(RichText::new("No magnetics data in this case.").weak());
            return;
        }
        self.validate_mode_and_panel(r);

        // Domain the profile plots read (the field itself is drawn in the 3D scene)
        match self.mode {
            CanvasMode::Field2d => {
                if let Some(mag) = &r.mag {
                    let groups = build_groups(mag);
                    if groups.len() > 1 {
                        viewkit::section_header(ui, "2D magnetic domain", None);
                        for (i, g) in groups.iter().enumerate() {
                            if ui.radio(self.domain == i, &g.label).clicked() {
                                self.domain = i;
                                self.geom_cache = None;
                                self.cut_init = None;
                                self.validate_mode_and_panel(r);
                            }
                        }
                    } else {
                        self.domain = 0;
                    }
                }
            }
            CanvasMode::Slice3d => {
                if let Some(m3d) = &r.mag_3d
                    && !m3d.domains.is_empty()
                {
                    if m3d.domains.len() > 1 {
                        viewkit::section_header(ui, "3D magnetic domain", None);
                        for (i, d) in m3d.domains.iter().enumerate() {
                            if ui.radio(self.domain_3d == i, format!("{} ({} tets)", d.comp, d.tets.len())).clicked() {
                                self.domain_3d = i;
                                self.slice3d_cache = None;
                                self.cut3d_custom = false;
                            }
                        }
                    } else {
                        self.domain_3d = 0;
                    }
                }
            }
            CanvasMode::Net0d | CanvasMode::Devices => {}
        }

        if self.sch_mode(r) == Some(CanvasMode::Devices)
            && let Some(mag) = &r.mag
            && !mag.devices.is_empty()
        {
            viewkit::section_header(ui, "Magnetic devices", None);
            for (i, d) in mag.devices.iter().enumerate() {
                let lbl = format!("{} ({})", d.comp, d.kind.trim_start_matches("el_"));
                if ui.radio(self.device_idx == i, lbl).clicked() {
                    self.device_idx = i;
                    self.selected_comp = Some(d.comp.clone());
                }
            }
        }

        if let Some(mag) = &r.mag
            && mag.cores.len() > 1
        {
            viewkit::section_header(ui, "Cores (B–H)", None);
            for (i, c) in mag.cores.iter().enumerate() {
                ui.radio_value(&mut self.core_idx, i, &c.comp);
            }
        }

        // Component-grouped collapsible quantity tree
        let comp_groups = mag_comp_groups(r);
        if !comp_groups.is_empty() {
            ui.add_space(4.0);
            self.qs.header(ui, "Components", comp_groups.len());
            let n_samples = r
                .time
                .len()
                .max(r.spectra.first().map_or(0, |s| s.data.len()))
                .max(r.curves.first().map_or(0, |c| c.y.len()))
                .max(r.mag.as_ref().and_then(|m| m.devices.first()).map_or(0, |d| d.frames.len()));
            let sel_idx =
                self.selected_comp.as_deref().and_then(|sc| comp_groups.iter().position(|(name, _)| name == sc));
            self.qs.begin_tree(n_samples);
            self.qs.track(sel_idx);
            let mut newly_selected: Option<(usize, String)> = None;
            for (ci, (comp_name, qs)) in comp_groups.iter().enumerate() {
                let is_sel = sel_idx == Some(ci);
                if self.qs.node(ui, ci, comp_name, is_sel, &|| qs.clone()) {
                    newly_selected = Some((ci, comp_name.clone()));
                }
            }
            if let Some(zci) = self.qs.zero_section(ui)
                && let Some((cname, _)) = comp_groups.get(zci)
            {
                newly_selected = Some((zci, cname.clone()));
            }
            if let Some((ci, cname)) = newly_selected {
                self.selected_comp = Some(cname.clone());
                if let Some((_, qs)) = comp_groups.get(ci) {
                    self.qs.ensure_defaults(ci, qs);
                }
                if let Some(mag) = &r.mag
                    && let Some(di) = mag.devices.iter().position(|d| d.comp == cname)
                {
                    self.device_idx = di;
                }
            }
        }
    }

    // =============================================================================================
    // Main View (`show`)
    // =============================================================================================

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        if !has_data(r) {
            crate::app::mech_view::not_recorded_state(
                ui,
                icons::ui::PHYS_MAGNETIC,
                "No magnetics data",
                "Run a case with 0D reluctance, 2D/3D FE magnetics, or circuit-native magnetic devices.",
            );
            return;
        }
        self.ensure_init(r.case, r);
        self.validate_mode_and_panel(r);
        self.ensure_summary_cache(r, k);
        let _ = case;

        let empty_mag = MagViz::default();
        let mag = r.mag.as_ref().unwrap_or(&empty_mag);
        let groups = build_groups(mag);
        let (has_2d, has_3d, has_0d, has_dev) = Self::available_modes(r);
        let dark = ui.visuals().dark_mode;

        // Caches the profile plots read: bounds of the active 2D domain and the 3D cut plane
        if has_2d && !groups.is_empty() {
            self.domain = self.domain.min(groups.len() - 1);
            self.ensure_geom_cache(r.case, self.domain, &groups[self.domain].members);
        }
        if self.mode == CanvasMode::Slice3d
            && let Some(m3d) = &r.mag_3d
            && !m3d.domains.is_empty()
        {
            let di = self.domain_3d.min(m3d.domains.len() - 1);
            self.ensure_slice3d_cache(r.case, di, &m3d.domains[di], k);
        }

        // Resolve active timestamp / frequency / sweep value
        let (cur_t, cur_freq) = self.resolve_stamp(r, mag, &groups, k);
        let kpi = compute_kpi(r, self.summary_cache.as_ref().and_then(|c| c.summary.as_ref()), mag, k, cur_t, cur_freq);
        let has_bh_tab = has_bh_or_psi(r, mag);
        let sch = self.sch_mode(r);
        let has_scene_field = crate::app::mag3d::MagOverlay3d::has_data(r.mag.as_ref(), r.mag_3d.as_ref());
        let ctx = ui.ctx().clone();
        let vis_net = viewer_layout::is_visible(&ctx, "magnetics", "network", true);
        let vis_ov = viewer_layout::is_visible(&ctx, "magnetics", "overview", true);
        let vis_traces = viewer_layout::is_visible(&ctx, "magnetics", "traces", true);
        let vis_bh = viewer_layout::is_visible(&ctx, "magnetics", "bh", true);
        let vis_prof = viewer_layout::is_visible(&ctx, "magnetics", "profile", true);
        let vis_table = viewer_layout::is_visible(&ctx, "magnetics", "table", true);
        let page_h = ui.available_height();

        egui::Frame::new()
            .fill(app_theme::page_fill(dark))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().id_salt("mag_dash_scroll").show(ui, |ui| {
                    let avail_w = ui.available_width().max(260.0);
                    let gap = 10.0;

                    // 1. Top KPI strip, then the link to the field in the 3D scene
                    paint_kpi_strip(ui, &kpi, dark);
                    if has_scene_field {
                        ui.add_space(4.0);
                        viewkit::in_3d_row(ui, &[("Flux density |B|", "magnetic")]);
                    }
                    ui.add_space(4.0);

                    let base_tall_h = (page_h - 140.0).clamp(420.0, 660.0);
                    let tall_h = viewer_layout::scaled_height(&ctx, "magnetics", "row1", base_tall_h, 240.0, 960.0);

                    // 2. Row 1: schematic card (0D reluctance network or devices) + Overview cards
                    let paint_left = |this: &mut Self, ui: &mut egui::Ui, w: f32| {
                        let Some(cur_sch) = sch else { return };
                        let (card_title, card_sub) = match cur_sch {
                            CanvasMode::Devices => ("Magnetic devices", kpi.stamp.clone()),
                            _ => ("Reluctance network", kpi.stamp.clone()),
                        };
                        let mut next_sch = this.sch;
                        let mut fit_req = false;

                        ui.allocate_ui(Vec2::new(w, 0.0), |ui| {
                            viewkit::viz_card_with(
                                ui,
                                card_title,
                                Some(&card_sub),
                                this,
                                |ui, _this| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    if cur_sch == CanvasMode::Net0d
                                        && viewkit::fit_button(ui)
                                            .on_hover_text("Fit the canvas to the view (or double-click it)")
                                            .clicked()
                                    {
                                        fit_req = true;
                                    }
                                    if has_0d && has_dev {
                                        ui.separator();
                                        viewkit::segmented(
                                            ui,
                                            &mut next_sch,
                                            &[(CanvasMode::Devices, "Devices"), (CanvasMode::Net0d, "0D")],
                                        );
                                    }
                                },
                                |ui, this| {
                                    // Compact inline overlay strip inside the card
                                    let mut strip_h = 0.0f32;
                                    if cur_sch == CanvasMode::Net0d {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.spacing_mut().item_spacing.x = 6.0;
                                            viewkit::segmented(
                                                ui,
                                                &mut this.net_color_by,
                                                &[(NetColorBy::BField, "|B|"), (NetColorBy::Flux, "|Φ|")],
                                            );
                                            ui.separator();
                                            viewkit::toggle_chip(ui, &mut this.net_dots, "Dots", "Dots moving with the flux");
                                            viewkit::toggle_chip(ui, &mut this.net_labels, "Labels", "Names of the elements");
                                            viewkit::toggle_chip(ui, &mut this.net_values, "Values", "Values next to the elements");
                                            viewkit::toggle_chip(
                                                ui,
                                                &mut this.animate_harmonic,
                                                "AC phase",
                                                "Animate the phase of the AC flux (islands with a frequency)",
                                            );
                                        });
                                        ui.add_space(4.0);
                                        strip_h = 30.0;
                                    }

                                    let canvas_h = (tall_h - strip_h - 46.0).max(260.0);
                                    match cur_sch {
                                        CanvasMode::Net0d => this.show_0d_canvas(ui, r, mag, k, canvas_h, &kpi.stamp),
                                        CanvasMode::Devices => this.show_devices_canvas(ui, mag, k, canvas_h, &kpi.stamp),
                                        _ => {}
                                    }
                                },
                            );
                        });

                        this.sch = next_sch;
                        if fit_req {
                            this.cam_0d.fitted = false;
                        }
                    };

                    let has_overview = self.has_overview_content(r, mag, k);
                    let show_left = vis_net && sch.is_some();
                    let show_right = vis_ov && has_overview;
                    if show_left || show_right {
                        let (energy_loss, summary_energies) = self.snapshot_dashboard_right(mag, k);
                        viewer_layout::split_horizontal(
                            ui,
                            "magnetics",
                            "row1",
                            avail_w,
                            780.0,
                            0.54,
                            280.0,
                            260.0,
                            show_left,
                            show_right,
                            |ui, w| {
                                paint_left(self, ui, w);
                            },
                            |ui, w| {
                                ui.vertical(|ui| {
                                    ui.set_min_width(w);
                                    Self::render_dashboard_right(
                                        ui,
                                        r,
                                        mag,
                                        k,
                                        cur_t,
                                        tall_h,
                                        energy_loss,
                                        &summary_energies,
                                    );
                                });
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "magnetics", "row1", tall_h, base_tall_h, 240.0, 960.0);
                        ui.add_space(gap);
                    }

                    // 3. Traces area
                    if vis_traces {
                        let traces_h = viewer_layout::scaled_height(&ctx, "magnetics", "traces", 260.0, 140.0, 720.0);
                        let sel_name = self.selected_comp.clone();
                        viewkit::viz_card_with(
                            ui,
                            "Traces",
                            None,
                            self,
                            |ui, this| this.qs.plot_controls(ui, sel_name.as_deref()),
                            |ui, this| {
                                this.show_traces(ui, r, mag, cur_t, cur_freq, traces_h);
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "magnetics", "traces", traces_h, 260.0, 140.0, 720.0);
                        ui.add_space(gap);
                    }

                    // 4. Core B–H & winding ψ–i area
                    if vis_bh && has_bh_tab {
                        let bh_h = viewer_layout::scaled_height(&ctx, "magnetics", "bh", 280.0, 140.0, 720.0);
                        viewkit::viz_card(ui, "Core B–H & winding ψ–i", None, |_| {}, |ui| {
                            self.show_bh_psi(ui, r, mag, k, cur_t, bh_h);
                        });
                        viewer_layout::resize_height_handle(ui, "magnetics", "bh", bh_h, 280.0, 140.0, 720.0);
                        ui.add_space(gap);
                    }

                    // 5. Air-gap & line profile area
                    if vis_prof && (has_2d || has_3d) {
                        let prof_h = viewer_layout::scaled_height(&ctx, "magnetics", "profile", 300.0, 140.0, 720.0);
                        viewkit::viz_card(ui, "Air-gap & line profile", None, |_| {}, |ui| {
                            self.show_profile_airgap(ui, r, mag, k, prof_h);
                        });
                        viewer_layout::resize_height_handle(ui, "magnetics", "profile", prof_h, 300.0, 140.0, 720.0);
                        ui.add_space(gap);
                    }

                    // 6. Quantities breakdown area (horizontal scroll only; vertical scroll flows with page)
                    if vis_table {
                        viewkit::viz_card(ui, "Quantities breakdown", None, |_| {}, |ui| {
                            egui::ScrollArea::horizontal().id_salt("mag_quantities_hscroll").show(ui, |ui| {
                                self.show_quantities_contents(ui, r, mag, k, "inline");
                            });
                        });
                    } else if !show_left && !show_right && !vis_traces && !(vis_bh && has_bh_tab) && !(vis_prof && (has_2d || has_3d)) {
                        ui.label(egui::RichText::new("All magnetics panels are hidden — use Layout ▾ to restore.").small().weak());
                    }
                });
            });
    }
}
