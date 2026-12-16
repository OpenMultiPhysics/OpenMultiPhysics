//! Dedicated Magnetics Viewer (`RTab::Magnetics`) covering all magnetics tiers and study types:
//!
//! * **Tier 0 (0D Reluctance Networks):** Interactive pan/zoom schematic on `MagNetLayout` with
//!   flux-colored routed wires, animated flux dots, recognizable magnetic symbols (`mag_mmf`,
//!   `mag_core`, `mag_reluctance`, `mag_pm`, `mag_flux_probe`, `mag_ground`), live readouts, hover
//!   tooltips, click-to-select, and island branch tables.
//! * **Tier 1 (2D Planar & Axisymmetric FE):** Triangle colormap (linear or log scale), exact
//!   marching-triangles iso-A / iso-(r·A_φ) flux lines, B/H vector arrows, sliding-band rotor /
//!   mover motion, harmonic AC phase animation, probes, hover readout, interactive line profile
//!   cut, and air-gap B_r(θ)/B_θ(θ) + spatial harmonic FFT with THD.
//! * **Tier 2 (3D FE Domains):** Interactive X/Y/Z cross-section cut-plane slicer with exact
//!   tet-plane intersection triangles, in-plane B/H vectors, projected 3D coils and 3D probes,
//!   hover field readout, and 3D spatial line profiles.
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

pub use state::{MagField, MagView, has_data, times};

use crate::app::icons;
use crate::app::theme as app_theme;
use crate::app::viewkit::{self, UnitSel, fmt2, theme};
use eframe::egui::{self, Color32, Margin, RichText, Stroke, Vec2};
use omp::mag::viz::MagViz;
use omp::model::StudyKind;
use omp::run::CaseResult;
use state::*;

fn kpi_chip(ui: &mut egui::Ui, label: &str, value: &str, accent: Option<Color32>, dark: bool) {
    let (_, tc, _) = theme(dark);
    let (bg, border, val_col) = if let Some(c) = accent {
        (c.gamma_multiply(if dark { 0.20 } else { 0.12 }), c.gamma_multiply(if dark { 0.72 } else { 0.60 }), c)
    } else {
        (app_theme::card_fill(dark, false), app_theme::card_stroke(dark), tc)
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(app_theme::R_SM)
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if !label.is_empty() {
                    ui.label(RichText::new(label).small().weak());
                }
                ui.label(RichText::new(value).small().strong().color(val_col));
            });
        });
}

fn paint_kpi_strip(ui: &mut egui::Ui, kpi: &KpiData, dark: bool) {
    let ctx = ui.ctx().clone();
    let u_b = UnitSel::get(&ctx, "T");
    let u_e = UnitSel::get(&ctx, "J");
    let u_w = UnitSel::get(&ctx, "W");
    let u_f = UnitSel::get(&ctx, "N");
    let u_t = UnitSel::get(&ctx, "N·m");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        kpi_chip(ui, "", &kpi.stamp, Some(app_theme::accent(dark)), dark);
        if kpi.peak_b_t > 0.0 || kpi.peak_b_t.is_finite() {
            kpi_chip(ui, "Peak |B|", &viewkit::fmt_unit(u_b.v(kpi.peak_b_t), &u_b.shown), None, dark);
        }
        if kpi.stored_energy_j > 0.0 {
            kpi_chip(ui, "W_m", &viewkit::fmt_unit(u_e.v(kpi.stored_energy_j), &u_e.shown), None, dark);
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
            kpi_chip(ui, "Loss", &parts.join(" · "), None, dark);
        }
        if kpi.peak_force_n > 1e-12 {
            kpi_chip(ui, "|F|", &viewkit::fmt_unit(u_f.v(kpi.peak_force_n), &u_f.shown), None, dark);
        }
        if kpi.peak_torque_nm > 1e-12 {
            kpi_chip(ui, "|T|", &viewkit::fmt_unit(u_t.v(kpi.peak_torque_nm), &u_t.shown), None, dark);
        }
        if kpi.demagnetized {
            let txt = match kpi.min_demag_margin_pct {
                Some(m) if m.is_finite() => format!("DEMAGNETIZED ({}%)", fmt2(m)),
                _ => "DEMAGNETIZED".into(),
            };
            kpi_chip(ui, "", &txt, Some(app_theme::error(dark)), dark);
        } else if let Some(m) = kpi.min_demag_margin_pct
            && m.is_finite()
            && m < 1000.0
        {
            let col = if m < 20.0 { app_theme::warn(dark) } else { app_theme::success(dark) };
            kpi_chip(ui, "Demag", &viewkit::fmt_pct(m), Some(col), dark);
        }
    });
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

        // Active-mode display controls (Tier switcher & 3D Slice axis/pos live in the canvas toolbar;
        // colormap/range/log live in the interactive colorbar legend; cut & density params live in
        // the "Overlays & Cut…" toolbar popover.)
        match self.mode {
            CanvasMode::Field2d => {
                if let Some(mag) = &r.mag {
                    let groups = build_groups(mag);
                    if groups.len() > 1 {
                        ui.label(RichText::new("2D Magnetic Domain").strong());
                        for (i, g) in groups.iter().enumerate() {
                            if ui.radio(self.domain == i, &g.label).clicked() {
                                self.domain = i;
                                self.fitted = false;
                                self.range_cache = None;
                                self.contour_cache = None;
                                self.geom_cache = None;
                                self.cut_init = None;
                                self.validate_mode_and_panel(r);
                            }
                        }
                        ui.separator();
                    } else {
                        self.domain = 0;
                    }

                    if let Some(g) = groups.get(self.domain)
                        && let Some(fr0) = g.members.first().and_then(|d| d.frames.first())
                    {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Field").strong());
                            egui::ComboBox::from_id_salt("mag_field_2d")
                                .selected_text(self.field.name(g.axisymmetric))
                                .width(150.0)
                                .show_ui(ui, |ui| {
                                    for f in MagField::ALL {
                                        if f.available(fr0) {
                                            if ui.selectable_value(&mut self.field, f, f.name(g.axisymmetric)).changed()
                                            {
                                                self.range_cache = None;
                                            }
                                        }
                                    }
                                });
                        });
                        ui.separator();

                        ui.label(RichText::new("Overlays").strong());
                        if fr0.freq.is_some()
                            && (!fr0.potential_im.is_empty() || !fr0.bx_im.is_empty() || !fr0.by_im.is_empty())
                        {
                            ui.checkbox(&mut self.animate_harmonic, "animate harmonic phase (AC)");
                        }
                        ui.checkbox(&mut self.contours, "iso-potential flux lines");
                        ui.checkbox(&mut self.vectors, "field vector arrows");
                        ui.checkbox(&mut self.boundaries, "region outlines");
                        ui.checkbox(&mut self.wireframe, "triangle mesh");
                        ui.checkbox(&mut self.probes, "field probes");
                    }
                }
            }
            CanvasMode::Slice3d => {
                if let Some(m3d) = &r.mag_3d
                    && !m3d.domains.is_empty()
                {
                    if m3d.domains.len() > 1 {
                        ui.label(RichText::new("3D Magnetic Domain").strong());
                        for (i, d) in m3d.domains.iter().enumerate() {
                            if ui.radio(self.domain_3d == i, format!("{} ({} tets)", d.comp, d.tets.len())).clicked() {
                                self.domain_3d = i;
                                self.fitted_3d = false;
                                self.slice3d_cache = None;
                                self.range3d_cache = None;
                                self.cut3d_custom = false;
                            }
                        }
                        ui.separator();
                    } else {
                        self.domain_3d = 0;
                    }
                    self.domain_3d = self.domain_3d.min(m3d.domains.len() - 1);
                    let dom = &m3d.domains[self.domain_3d];
                    if let Some(fr0) = dom.frames.first() {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("3D Field").strong());
                            egui::ComboBox::from_id_salt("mag_field_3d")
                                .selected_text(self.slice_field.name())
                                .width(150.0)
                                .show_ui(ui, |ui| {
                                    for f in Mag3dSliceField::ALL {
                                        if f.available(fr0)
                                            && ui.selectable_label(self.slice_field == f, f.name()).clicked()
                                        {
                                            self.slice_field = f;
                                            self.slice3d_cache = None;
                                            self.range3d_cache = None;
                                        }
                                    }
                                });
                        });
                        ui.separator();
                    }
                    ui.label(RichText::new("Overlays").strong());
                    ui.checkbox(&mut self.slice_vectors, "in-plane vector arrows");
                    if !dom.coils.is_empty() {
                        ui.checkbox(&mut self.slice_coils, "3D coils projection");
                    }
                    if !dom.probes.is_empty() {
                        ui.checkbox(&mut self.slice_probes, "3D probes projection");
                    }
                }
            }
            CanvasMode::Net0d => {
                ui.label(RichText::new("0D Schematic Display").strong());
                ui.horizontal_wrapped(|ui| {
                    ui.label("Color by");
                    ui.selectable_value(&mut self.net_color_by, NetColorBy::BField, "|B|");
                    ui.selectable_value(&mut self.net_color_by, NetColorBy::Flux, "|Φ|");
                });
                ui.checkbox(&mut self.net_dots, "animate flux dots");
                ui.checkbox(&mut self.net_labels, "component names");
                ui.checkbox(&mut self.net_values, "live value readouts");
            }
            CanvasMode::Devices => {
                if let Some(mag) = &r.mag
                    && !mag.devices.is_empty()
                {
                    ui.label(RichText::new("Magnetic Devices").strong());
                    for (i, d) in mag.devices.iter().enumerate() {
                        let lbl = format!("{} ({})", d.comp, d.kind.trim_start_matches("el_"));
                        if ui.radio(self.device_idx == i, lbl).clicked() {
                            self.device_idx = i;
                            self.selected_comp = Some(d.comp.clone());
                        }
                    }
                }
            }
        }

        if let Some(mag) = &r.mag
            && mag.cores.len() > 1
        {
            ui.separator();
            ui.label(RichText::new("Cores (B-H)").strong());
            for (i, c) in mag.cores.iter().enumerate() {
                ui.radio_value(&mut self.core_idx, i, &c.comp);
            }
        }

        // Component-grouped collapsible quantity tree
        let comp_groups = mag_comp_groups(r);
        if !comp_groups.is_empty() {
            ui.separator();
            let hdr = if r.kind == StudyKind::Frequency && !r.spectra.is_empty() {
                "Spectra by Component"
            } else if sweep_axis(r).is_some() {
                "Sweep Curves by Component"
            } else {
                "Quantities by Component"
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(hdr).strong());
                if !self.qs.items().is_empty()
                    && ui.small_button("Clear").on_hover_text("Clear all selected traces").clicked()
                {
                    self.qs.clear_all();
                }
            });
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
            viewkit::empty_state(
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
        let n_modes = (has_2d as usize) + (has_3d as usize) + (has_0d as usize) + (has_dev as usize);
        let dark = ui.visuals().dark_mode;

        // Resolve active timestamp / frequency / sweep value
        let (cur_t, cur_freq) = self.resolve_stamp(r, mag, &groups, k);

        // 1. Top KPI Summary Strip
        let kpi = compute_kpi(r, self.summary_cache.as_ref().and_then(|c| c.summary.as_ref()), mag, k, cur_t, cur_freq);
        paint_kpi_strip(ui, &kpi, dark);
        ui.add_space(3.0);

        // 2. Top Toolbar (Tier switcher + Fit + Slice controls + Overlays & Cut popover + Sub-panel tabs + Pop-out)
        let has_bh_tab = has_bh_or_psi(r, mag);
        ui.horizontal_wrapped(|ui| {
            if n_modes > 1 {
                if has_2d && ui.selectable_label(self.mode == CanvasMode::Field2d, "2D Field").clicked() {
                    self.mode = CanvasMode::Field2d;
                    self.validate_mode_and_panel(r);
                }
                if has_3d && ui.selectable_label(self.mode == CanvasMode::Slice3d, "3D Slice").clicked() {
                    self.mode = CanvasMode::Slice3d;
                    self.validate_mode_and_panel(r);
                }
                if has_0d && ui.selectable_label(self.mode == CanvasMode::Net0d, "0D Schematic").clicked() {
                    self.mode = CanvasMode::Net0d;
                    self.validate_mode_and_panel(r);
                }
                if has_dev && ui.selectable_label(self.mode == CanvasMode::Devices, "Devices").clicked() {
                    self.mode = CanvasMode::Devices;
                    self.validate_mode_and_panel(r);
                }
                ui.separator();
            }

            if matches!(self.mode, CanvasMode::Field2d | CanvasMode::Slice3d | CanvasMode::Net0d)
                && (has_2d || has_3d || has_0d)
                && ui.button("Fit").on_hover_text("Fit canvas view (or double-click canvas)").clicked()
            {
                match self.mode {
                    CanvasMode::Field2d => self.fitted = false,
                    CanvasMode::Slice3d => self.fitted_3d = false,
                    CanvasMode::Net0d => self.cam_0d.fitted = false,
                    CanvasMode::Devices => {}
                }
            }

            if self.mode == CanvasMode::Slice3d && has_3d {
                ui.separator();
                for (ax, lbl) in [(0usize, "X"), (1, "Y"), (2, "Z")] {
                    if ui.selectable_label(self.slice_axis == ax, lbl).clicked() {
                        self.slice_axis = ax;
                        self.fitted_3d = false;
                        self.slice3d_cache = None;
                        self.cut3d_custom = false;
                    }
                }
                if ui
                    .add(egui::Slider::new(&mut self.slice_pos, 0.02..=0.98).max_decimals(2).show_value(false))
                    .on_hover_text("3D cut-plane position")
                    .changed()
                {
                    self.slice3d_cache = None;
                }
                if let Some(sc) = &self.slice3d_cache {
                    ui.label(
                        RichText::new(format!("{}={}", axis_name(self.slice_axis), viewkit::fmt_length(sc.plane_val as f64)))
                            .small()
                            .weak(),
                    );
                }
            }

            if (self.mode == CanvasMode::Field2d && has_2d) || (self.mode == CanvasMode::Slice3d && has_3d) {
                ui.separator();
                if ui
                    .selectable_label(self.cut_on, "Cut Line")
                    .on_hover_text("Toggle spatial line profile cut on the field canvas")
                    .clicked()
                {
                    self.cut_on = !self.cut_on;
                    if self.cut_on {
                        self.profile_mode = ProfileSubMode::LineCut;
                        self.sub_panel = SubPanel::Profile;
                    }
                }

                let pop_btn = ui
                    .add(icons::button(icons::ui::SLIDERS, "Overlays & Cut…"))
                    .on_hover_text("Configure contour levels, vector density, air-gap radius, and cut-line coordinates");
                egui::Popup::from_toggle_button_response(&pop_btn)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(250.0);
                        match self.mode {
                            CanvasMode::Field2d => {
                                let axi = groups.get(self.domain).is_some_and(|g| g.axisymmetric);
                                ui.label(RichText::new("2D Overlays").strong());
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.contours, "Contours");
                                    if self.contours {
                                        ui.label("Levels");
                                        crate::app::numfield::bounded_drag(ui, &mut self.n_contours, 4.0, 48.0, |dv| dv);
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.vectors, "Vectors");
                                    if self.vectors {
                                        ui.radio_value(&mut self.vector_h, false, "B");
                                        ui.radio_value(&mut self.vector_h, true, "H");
                                        ui.label("Grid");
                                        crate::app::numfield::bounded_drag(ui, &mut self.vector_density, 6.0, 40.0, |dv| dv);
                                    }
                                });
                                if !axi {
                                    let max_r = self
                                        .geom_cache
                                        .as_ref()
                                        .map(|gc| (gc.hi[0].abs().max(gc.lo[0].abs())).hypot(gc.hi[1].abs().max(gc.lo[1].abs())) as f64)
                                        .unwrap_or(0.2)
                                        .max(1e-3);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Air-gap r_gap [m]");
                                        crate::app::numfield::bounded_drag(ui, &mut self.gap_radius, 1e-5, max_r, |dv| dv.speed(max_r * 0.005));
                                        if let Some(gc) = &self.geom_cache && ui.small_button("auto").clicked() {
                                            self.gap_radius = gc.default_gap_r;
                                        }
                                    });
                                }
                                ui.separator();
                                ui.label(RichText::new("Line Profile Cut").strong());
                                ui.checkbox(&mut self.cut_on, "Show cut line on canvas");
                                ui.horizontal_wrapped(|ui| {
                                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Horizontal, if axi { "Radial (r)" } else { "Horizontal" });
                                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Vertical, if axi { "Axial (z)" } else { "Vertical" });
                                    if !axi {
                                        ui.selectable_value(&mut self.cut_orient, CutOrientation::Radial, "Radial");
                                    }
                                    ui.selectable_value(&mut self.cut_orient, CutOrientation::Custom, "Custom");
                                });
                                if self.cut_orient != CutOrientation::Custom {
                                    let lbl = match self.cut_orient {
                                        CutOrientation::Radial if !axi => "Angle",
                                        _ => "Position",
                                    };
                                    ui.add(egui::Slider::new(&mut self.cut_frac, 0.02..=0.98).text(lbl).max_decimals(2));
                                } else {
                                    let (wlo, whi) = self.geom_cache.as_ref().map(|g| (g.lo, g.hi)).unwrap_or(([-1.0, -1.0], [1.0, 1.0]));
                                    let pad_x = ((whi[0] - wlo[0]).abs() * 0.5).max(0.1) as f64;
                                    let pad_y = ((whi[1] - wlo[1]).abs() * 0.5).max(0.1) as f64;
                                    let spd = ((whi[0] - wlo[0]).abs().max((whi[1] - wlo[1]).abs()) * 0.005).max(1e-5) as f64;
                                    ui.horizontal(|ui| {
                                        ui.label("A [m]");
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut_start[0], wlo[0] as f64 - pad_x, whi[0] as f64 + pad_x, |dv| dv.speed(spd));
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut_start[1], wlo[1] as f64 - pad_y, whi[1] as f64 + pad_y, |dv| dv.speed(spd));
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("B [m]");
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut_end[0], wlo[0] as f64 - pad_x, whi[0] as f64 + pad_x, |dv| dv.speed(spd));
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut_end[1], wlo[1] as f64 - pad_y, whi[1] as f64 + pad_y, |dv| dv.speed(spd));
                                    });
                                }
                            }
                            CanvasMode::Slice3d => {
                                let (ua, va) = slice_plane_axes(self.slice_axis);
                                ui.label(RichText::new("3D Slice Overlays").strong());
                                ui.horizontal_wrapped(|ui| {
                                    ui.checkbox(&mut self.slice_vectors, "Vectors");
                                    if self.slice_vectors {
                                        ui.radio_value(&mut self.slice_vector_h, false, "B");
                                        ui.radio_value(&mut self.slice_vector_h, true, "H");
                                        ui.label("Grid");
                                        crate::app::numfield::bounded_drag(ui, &mut self.slice_vector_density, 6.0, 36.0, |dv| dv);
                                    }
                                });
                                ui.separator();
                                ui.label(RichText::new("3D Line Profile Cut").strong());
                                ui.checkbox(&mut self.cut_on, "Show cut line on canvas");
                                ui.horizontal_wrapped(|ui| {
                                    if ui.selectable_label(!self.cut3d_custom && self.cut3d_horiz, format!("Along {}", axis_name(ua).to_uppercase())).clicked() {
                                        self.cut3d_custom = false;
                                        self.cut3d_horiz = true;
                                    }
                                    if ui.selectable_label(!self.cut3d_custom && !self.cut3d_horiz, format!("Along {}", axis_name(va).to_uppercase())).clicked() {
                                        self.cut3d_custom = false;
                                        self.cut3d_horiz = false;
                                    }
                                    if ui.selectable_label(self.cut3d_custom, "Custom").clicked() {
                                        if !self.cut3d_custom && let Some(sc) = &self.slice3d_cache {
                                            let (a, b) = self.active_3d_cut_endpoints(sc.lo_2d, sc.hi_2d);
                                            self.cut3d_start = a;
                                            self.cut3d_end = b;
                                        }
                                        self.cut3d_custom = true;
                                    }
                                });
                                if !self.cut3d_custom {
                                    ui.add(egui::Slider::new(&mut self.cut3d_frac, 0.05..=0.95).text("Offset").max_decimals(2));
                                } else if let Some(sc) = &self.slice3d_cache {
                                    let (wlo, whi) = (sc.lo_2d, sc.hi_2d);
                                    let pad_u = ((whi[0] - wlo[0]).abs() * 0.5).max(0.1) as f64;
                                    let pad_v = ((whi[1] - wlo[1]).abs() * 0.5).max(0.1) as f64;
                                    let spd = ((whi[0] - wlo[0]).abs().max((whi[1] - wlo[1]).abs()) * 0.005).max(1e-5) as f64;
                                    ui.horizontal(|ui| {
                                        ui.label("A [m]");
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut3d_start[0], wlo[0] as f64 - pad_u, whi[0] as f64 + pad_u, |dv| dv.speed(spd));
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut3d_start[1], wlo[1] as f64 - pad_v, whi[1] as f64 + pad_v, |dv| dv.speed(spd));
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("B [m]");
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut3d_end[0], wlo[0] as f64 - pad_u, whi[0] as f64 + pad_u, |dv| dv.speed(spd));
                                        crate::app::numfield::bounded_drag(ui, &mut self.cut3d_end[1], wlo[1] as f64 - pad_v, whi[1] as f64 + pad_v, |dv| dv.speed(spd));
                                    });
                                }
                            }
                            _ => {}
                        }
                    });
            }

            ui.separator();
            ui.selectable_value(&mut self.sub_panel, SubPanel::Traces, "Traces");
            ui.selectable_value(&mut self.sub_panel, SubPanel::Quantities, "Quantities");
            if has_bh_tab {
                ui.selectable_value(&mut self.sub_panel, SubPanel::BhPsi, "B-H & ψ-i");
            }
            if has_2d || has_3d {
                ui.selectable_value(&mut self.sub_panel, SubPanel::Profile, "Profile / Air-Gap");
            }

            ui.separator();
            if ui
                .add(icons::button(icons::ui::POP_OUT, "Pop out Quantities…"))
                .on_hover_text("Open all magnetics tables (energy, windings, regions, forces, magnets, probes, devices) in a detached window")
                .clicked()
            {
                self.quantities_popout = true;
            }
        });

        let has_any_canvas = has_2d || has_3d || has_0d || has_dev;
        let bottom_h = if has_any_canvas {
            (ui.available_height() * 0.37).clamp(165.0, 310.0)
        } else {
            ui.available_height().max(240.0)
        };
        let canvas_h = (ui.available_height() - bottom_h - 8.0).max(200.0);

        // 3. Primary Visual Canvas
        if has_any_canvas {
            match self.mode {
                CanvasMode::Field2d if has_2d => {
                    self.show_2d_canvas(ui, r, &groups, k, canvas_h);
                    ui.add_space(6.0);
                }
                CanvasMode::Slice3d if has_3d => {
                    if let Some(m3d) = &r.mag_3d {
                        self.show_3d_slice_canvas(ui, r, m3d, k, canvas_h, &kpi.stamp);
                        ui.add_space(6.0);
                    }
                }
                CanvasMode::Net0d if has_0d => {
                    self.show_0d_canvas(ui, r, mag, k, canvas_h, &kpi.stamp);
                    ui.add_space(6.0);
                }
                CanvasMode::Devices if has_dev => {
                    self.show_devices_canvas(ui, mag, k, canvas_h, &kpi.stamp);
                    ui.add_space(6.0);
                }
                _ => {}
            }
        }

        // 4. Bottom Post-Processing Sub-Panel
        match self.sub_panel {
            SubPanel::Traces => self.show_traces(ui, r, mag, cur_t, cur_freq, bottom_h),
            SubPanel::Quantities => self.show_quantities(ui, r, mag, k, bottom_h),
            SubPanel::BhPsi => self.show_bh_psi(ui, r, mag, k, cur_t, bottom_h),
            SubPanel::Profile => self.show_profile_airgap(ui, r, mag, k, bottom_h),
        }

        // 5. Detached Quantities Window
        if self.quantities_popout {
            let mut open = self.quantities_popout;
            let title = format!("Magnetics Quantities · {} · {}", r.case_name, kpi.stamp);
            crate::app::detach::native_window(
                ui.ctx(),
                "mag_quantities_popout",
                &title,
                [920.0, 620.0],
                &mut open,
                |ui| {
                    egui::ScrollArea::both().id_salt("mag_quantities_popout_scroll").show(ui, |ui| {
                        self.show_quantities_contents(ui, r, mag, k, "pop");
                    });
                },
            );
            self.quantities_popout = open;
        }
    }
}
