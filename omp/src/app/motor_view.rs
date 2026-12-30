//! Motor view of electric machines and drives: for the selected machine the cross-section with
//! stator slots (phase currents as dots / crosses) and the rotor turning at the simulated angle
//! (magnet poles of a PMSM, cage bars of an induction machine, field poles and armature of a DC
//! machine), the stator current and flux space vectors rotating in the stator frame, the
//! dq / αβ vector diagram with the controller references, the torque–speed plane with the
//! operating-point trajectory, the machine's torque limit (or steady-state characteristic) and
//! the load torque, inverter duty ratios and the power balance. The tree lists every machine as a
//! collapsible node with its quantities (speed, torque, phase / dq currents, voltages, flux, duty
//! ratios, DC link, powers, winding temperature, references) nested under it; the checked ones are
//! plotted below, one plot per unit (static operating point: value table and bars instead).

use super::icons::{self, Icon, views};
use super::theme;
use super::viewer_layout;
use super::viewkit::{self, Hover, QSel, Qty, StatRow, Trace, UnitSel, arrow, fmt_unit, fmt2, max_abs, mix, rot};
use super::waterfall::{self, WaterfallData, WaterfallStyle};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Line, LineStyle, PlotPoints, Points, Polygon};
use omp::circuit::viz::{MState, MotorGeo, im_characteristic};
use omp::run::CaseResult;
use std::f32::consts::{PI, TAU};

fn phase_col(idx: usize, dark: bool) -> Color32 {
    match idx % 3 {
        0 => theme::error(dark),
        1 => theme::success(dark),
        _ => theme::accent(dark),
    }
}

fn amber_line(dark: bool) -> Color32 {
    theme::series_line(1, dark)
}
fn amber_text(dark: bool) -> Color32 {
    theme::series_text(1, dark)
}
fn cyan_line(dark: bool) -> Color32 {
    theme::series_line(5, dark)
}
fn cyan_text(dark: bool) -> Color32 {
    theme::series_text(5, dark)
}
fn volt_line(dark: bool) -> Color32 {
    theme::series_line(0, dark)
}
fn volt_text(dark: bool) -> Color32 {
    theme::series_text(0, dark)
}
fn green_line(dark: bool) -> Color32 {
    theme::series_line(2, dark)
}
fn green_text(dark: bool) -> Color32 {
    theme::series_text(2, dark)
}
fn load_line(dark: bool) -> Color32 {
    theme::series_line(3, dark)
}

pub struct MotorView {
    pub sel: usize,
    qs: QSel,
    pub trail: bool,
    pub vectors: bool,
    pub labels: bool,
    pub fe_flux: bool,
    pub eff_bands: bool,
    reset_ts: bool,
    wf_sig: usize,
    wf_cache: Option<(u64, WaterfallData)>,
    /// Cached estimated stator fundamental frequency [Hz] per `(case, machine_idx)` for grid-fed IM.
    im_fs_cache: std::collections::HashMap<(usize, usize), f64>,
}

impl Default for MotorView {
    fn default() -> Self {
        MotorView {
            sel: 0,
            qs: QSel::default(),
            trail: true,
            vectors: true,
            labels: true,
            fe_flux: false,
            eff_bands: true,
            reset_ts: false,
            wf_sig: 0,
            wf_cache: None,
            im_fs_cache: std::collections::HashMap::new(),
        }
    }
}

impl MotorView {
    /// Refits the camera and the plots; the selection and the checked quantities stay.
    pub fn reset_views(&mut self) {
        self.reset_ts = true;
    }

    fn est_im_fs(&mut self, case: usize, mi: usize, m: &MotorGeo, st: &[&MState], times: &[f64]) -> f64 {
        if let Some(&fs) = self.im_fs_cache.get(&(case, mi)) {
            return fs;
        }
        let mut fs = 0.0;
        if m.kind == "im" && st.len() >= 16 && times.len() >= st.len() {
            let t: Vec<f64> = times.iter().take(st.len()).copied().collect();
            let v0: Vec<f64> = st.iter().map(|s| s.vabc[0] as f64).collect();
            fs = viewkit::fundamental(&t, &v0).unwrap_or_else(|| {
                let i0: Vec<f64> = st.iter().map(|s| s.iabc[0] as f64).collect();
                viewkit::fundamental(&t, &i0).unwrap_or(0.0)
            });
        }
        self.im_fs_cache.insert((case, mi), fs);
        fs
    }

    pub fn tree(&mut self, ui: &mut egui::Ui, r: &CaseResult) {
        let Some(c) = &r.circ else { return };
        ui.scope(|ui| self.qs.header(ui, "Components", c.machines.len())).response.on_hover_text(
            "Rotor angle, flux and current vectors turn with the simulated motion. Torque–speed plot supports pan/zoom (double-click or Fit to reset) and overlays torque limits, steady-state IM curve, and efficiency bands.",
        );
        if let Some(m) = c.machines.get(self.sel) {
            let qs = linked_qtys(r, c, self.sel, m);
            self.qs.ensure_defaults(self.sel, &qs);
        }
        self.qs.track(Some(self.sel));
        self.qs.begin_tree(c.frames.len().max(r.sample_count()));
        for (i, m) in c.machines.iter().enumerate() {
            let kind = match m.kind.as_str() {
                "pmsm" => "PMSM",
                "im" => "induction",
                _ => "DC",
            };
            let drive = if m.ctrl.is_empty() { String::new() } else { format!(", {}", m.ctrl) };
            if self.qs.node(ui, i, &format!("{} — {kind}{drive}", m.comp), self.sel == i, &|| linked_qtys(r, c, i, m)) {
                self.sel = i;
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = ci;
        }
        if let Some(m) = c.machines.get(self.sel) {
            viewkit::section_header(ui, "Parameters", None);
            let mut rows: Vec<(String, String)> = vec![];
            match m.kind.as_str() {
                "pmsm" => {
                    rows.push(("Pole pairs".into(), fmt2(m.pp)));
                    rows.push(("R_s".into(), format!("{} Ω", fmt2(m.rs))));
                    rows.push(("L_d / L_q".into(), format!("{} / {} mH", fmt2(m.ld * 1e3), fmt2(m.lq * 1e3))));
                    rows.push(("ψ_f".into(), format!("{} Wb", fmt2(m.psif))));
                }
                "im" => {
                    rows.push(("Pole pairs".into(), fmt2(m.pp)));
                    rows.push(("R_s / R_R".into(), format!("{} / {} Ω", fmt2(m.rs), fmt2(m.rr))));
                    rows.push(("L_σ / L_M".into(), format!("{} / {} mH", fmt2(m.lsgm * 1e3), fmt2(m.lm * 1e3))));
                }
                _ => {
                    rows.push(("R_a / L_a".into(), format!("{} Ω / {} mH", fmt2(m.rs), fmt2(m.la * 1e3))));
                    rows.push(("k".into(), format!("{} N·m/A", fmt2(m.psif))));
                }
            }
            rows.push(("Rotor inertia".into(), format!("{} kg·m²", fmt2(m.j))));
            if !m.ctrl.is_empty() {
                rows.push(("Controller".into(), format!("{} ({})", m.ctrl_comp, m.ctrl)));
            }
            if m.coupled {
                rows.push(("Shaft".into(), "coupled to a Chrono shaft".into()));
            }
            egui::Grid::new("motor_params").num_columns(2).show(ui, |ui| {
                for (a, b) in rows {
                    ui.label(RichText::new(a).weak());
                    ui.label(b);
                    ui.end_row();
                }
            });
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(circ) = &r.circ else { return };
        if circ.machines.is_empty() || circ.motor_frames.is_empty() {
            super::mech_view::not_recorded_state(
                ui,
                icons::ui::PHYS_ELECTRIC,
                "No machine states stored",
                "Run a simulation with a PMSM, induction, or DC machine to inspect its cross-section, vector diagram, and torque–speed curves.",
            );
            return;
        }
        self.sel = self.sel.min(circ.machines.len() - 1);
        let mi = self.sel;
        let k = k.min(circ.motor_frames.len() - 1);
        let st: Vec<&MState> = circ.motor_frames.iter().filter_map(|f| f.m.get(mi)).collect();
        if st.is_empty() {
            super::mech_view::not_recorded_state(
                ui,
                icons::ui::PHYS_ELECTRIC,
                "No machine frames available",
                "No time-series or equilibrium states were recorded for the selected machine.",
            );
            return;
        }
        let times: Vec<f64> = circ.frames.iter().map(|f| f.t).collect();
        let m = &circ.machines[mi];
        let im_fs_est = if m.kind == "im" && st.iter().all(|s| s.f_s <= 0.5) {
            self.est_im_fs(case, mi, m, &st, &times)
        } else {
            0.0
        };
        let fs_ests: Vec<f64> = circ
            .machines
            .iter()
            .enumerate()
            .map(|(i, mc)| {
                let sti: Vec<&MState> = circ.motor_frames.iter().filter_map(|f| f.m.get(i)).collect();
                if mc.kind == "im" && sti.iter().all(|s| s.f_s <= 0.5) {
                    self.est_im_fs(case, i, mc, &sti, &times)
                } else {
                    0.0
                }
            })
            .collect();
        let cur = st[k.min(st.len() - 1)];
        let ctx = ui.ctx().clone();
        let dark = ui.visuals().dark_mode;
        let weak = ui.visuals().weak_text_color();
        let (_, tc, wall) = viewkit::theme(dark);
        let well_bg = theme::canvas_fill(dark);
        let well_border = theme::border_subtle(dark);
        let well_r = CornerRadius::same(theme::r_sm());
        let u_rpm = UnitSel::get(&ctx, "rpm");
        let u_trq = UnitSel::get(&ctx, "N·m");
        let u_cur = UnitSel::get(&ctx, "A");
        let u_vol = UnitSel::get(&ctx, "V");
        let u_flx = UnitSel::get(&ctx, "Wb");
        let u_pwr = UnitSel::get(&ctx, "W");
        let u_tmp = UnitSel::get(&ctx, "°C");
        let rpm_f = 30.0 / PI;
        let ranges = Ranges::new(m, &st);
        let has_fe = r.mag.as_ref().is_some_and(|mag| {
            mag.domains.iter().any(|d| !d.axisymmetric && !d.frames.is_empty() && domain_matches_motor(d, m))
        });

        let state_sub = if r.kind == omp::model::StudyKind::Static {
            format!("{} · {}", m.comp, if k == 0 { "initial" } else { "equilibrium" })
        } else {
            let tf = viewkit::TimeFormat::for_span(
                times.first().copied().unwrap_or(0.0),
                times.last().copied().unwrap_or(0.0),
                times.len(),
            );
            format!("{} · t = {}", m.comp, tf.fmt_with_unit(times.get(k).copied().unwrap_or(0.0)))
        };

        // Precompute KPI tile strings so borrowed notes outlive kpi_strip
        let eta_val: Option<f64> = if cur.p_el > 1e-6 && cur.p_mech >= 0.0 {
            Some(((cur.p_mech / cur.p_el).clamp(0.0, 1.0) * 100.0) as f64)
        } else if cur.p_mech < -1e-6 && cur.p_el <= 0.0 {
            Some((((-cur.p_el) / (-cur.p_mech)).clamp(0.0, 1.0) * 100.0) as f64)
        } else {
            None
        };
        let load_note = format!("load {}", fmt_unit(u_trq.v(cur.tl as f64), &u_trq.shown));
        let elec_note = format!("elec {}", fmt_unit(u_pwr.v(cur.p_el as f64), &u_pwr.shown));
        let loss_note = format!("Cu loss {}", fmt_unit(u_pwr.v(cur.p_cu as f64), &u_pwr.shown));
        let i_peak = if m.kind == "dcm" { cur.idq[0].abs() as f64 } else { cur.iab[0].hypot(cur.iab[1]) as f64 };
        let i_disp = if m.kind == "dcm" { cur.idq[0] as f64 } else { i_peak / std::f64::consts::SQRT_2 };
        let cur_label = if m.kind == "dcm" { "Armature current" } else { "Line current (rms)" };
        let peak_cur_note = format!("amplitude {}", fmt_unit(u_cur.v(i_peak), &u_cur.shown));
        let pf_val: Option<f64> = if m.kind != "dcm" {
            let s_app = 1.5 * (cur.vdq[0].hypot(cur.vdq[1]) as f64) * i_peak;
            (s_app > 1e-6).then(|| (cur.p_el as f64 / s_app).clamp(-1.0, 1.0))
        } else {
            None
        };
        let vdc_note = if m.n_legs > 0 {
            format!("DC link {}", fmt_unit(u_vol.v(cur.vdc as f64), &u_vol.shown))
        } else {
            "Open loop".to_string()
        };

        let trq_scale = u_trq.v(ranges.t_max.abs().max(ranges.t_min.abs()) as f64);
        let spd_scale = u_rpm.v((ranges.w_max.abs().max(ranges.w_min.abs()) * rpm_f) as f64);
        let pwr_scale = u_pwr.v(ranges.p_max as f64);
        let cur_scale = u_cur.v(ranges.i_amp as f64);
        let timed = r.kind == omp::model::StudyKind::Transient;
        let now = |a: &'static str, b: &'static str| if timed { a } else { b };
        let cur_label = match (cur_label, timed) {
            ("Armature current", true) => "Armature current now",
            ("Line current (rms)", true) => "Line current now (rms)",
            (l, _) => l,
        };
        let mut kpis: Vec<viewkit::KpiItem<'_>> = vec![
            viewkit::KpiItem::new(now("Torque now", "Torque"), viewkit::fmt_live(u_trq.v(cur.te as f64), trq_scale), &u_trq.shown)
                .with_note(&load_note, None),
            viewkit::KpiItem::new(now("Speed now", "Speed"), viewkit::fmt_live(u_rpm.v((cur.w * rpm_f) as f64), spd_scale), &u_rpm.shown),
            viewkit::KpiItem::new(now("Shaft power now", "Shaft power"), viewkit::fmt_live(u_pwr.v(cur.p_mech as f64), pwr_scale), &u_pwr.shown)
                .with_note(&elec_note, None),
            match eta_val {
                Some(e) => {
                    let col = if e >= 85.0 {
                        Some(theme::success(dark))
                    } else if e >= 65.0 {
                        Some(theme::warn(dark))
                    } else {
                        None
                    };
                    viewkit::KpiItem::new(now("Efficiency now", "Efficiency"), viewkit::fmt_live(e, 100.0), "%").with_note(&loss_note, col)
                }
                None => viewkit::KpiItem::new(now("Efficiency now", "Efficiency"), "–", "%").with_note(&loss_note, None),
            },
            {
                let item = viewkit::KpiItem::new(
                    cur_label,
                    viewkit::fmt_live(u_cur.v(i_disp), cur_scale),
                    &u_cur.shown,
                );
                if m.kind != "dcm" { item.with_note(&peak_cur_note, None) } else { item }
            },
        ];
        if let Some(pf) = pf_val {
            kpis.push(viewkit::KpiItem::new(now("Power factor now", "Power factor"), viewkit::fmt_live(pf, 1.0), ""));
        }
        if let Some(temp) = cur.temp {
            kpis.push(viewkit::KpiItem::new(now("Winding temperature now", "Winding temperature"), viewkit::fmt_live(u_tmp.v(temp as f64), 0.0), &u_tmp.shown));
        }

        let t_now = times.get(k).copied().unwrap_or(0.0);
        let items: Vec<(usize, String)> =
            self.qs.plotted(Some(mi)).into_iter().filter(|(c, _)| *c < circ.machines.len()).collect();
        let in_3d = omp::mag::viz::has_mag_3d_overlay(&r.mag, &r.mag_3d);

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                egui::ScrollArea::vertical()
                    .id_salt("motor_dash_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let avail_w = (ui.available_width() - 2.0).max(240.0);
                        let avail_h = ui.available_height().max(480.0);

                        // Top KPI strip
                        viewkit::kpi_strip(ui, &kpis);
                        if in_3d {
                            ui.add_space(4.0);
                            viewkit::in_3d_row(ui, &[("Magnetic flux density", "magnetic")]);
                        }
                        ui.add_space(4.0);

                        // Row 1: Cross-section & space vectors | Torque-speed & efficiency map
                        let gap = 10.0;
                        let show_cs = viewer_layout::is_visible(&ctx, "motor", "cross_section", true);
                        let show_ts = viewer_layout::is_visible(&ctx, "motor", "torque_speed", true);
                        let show_traces = viewer_layout::is_visible(&ctx, "motor", "waveforms", true);
                        let show_power = viewer_layout::is_visible(&ctx, "motor", "power", true);
                        let show_wf = viewer_layout::is_visible(&ctx, "motor", "waterfall", true);
                        let base_top_h = if avail_w >= 760.0 { (avail_h * 0.44).clamp(240.0, 380.0) } else { 270.0 };
                        let top_body_h = viewer_layout::scaled_height(&ctx, "motor", "row1", base_top_h, 180.0, 720.0);

                        let draw_schematic_card = |this: &mut Self, ui: &mut egui::Ui, card_w: f32, body_h: f32| {
                            ui.vertical(|ui| {
                                ui.set_width(card_w);
                                ui.set_max_width(card_w);
                                viewkit::viz_card_with(
                                    ui,
                                    "Cross-section and vectors",
                                    Some(&state_sub),
                                    this,
                                    |ui, this| {
                                        viewkit::toggle_chip(ui, &mut this.labels, "Labels", "Names of the parts");
                                        if m.kind != "dcm" {
                                            viewkit::toggle_chip(ui, &mut this.vectors, "Vectors", "Current, voltage and flux space vectors");
                                        }
                                        if has_fe {
                                            viewkit::toggle_chip(ui, &mut this.fe_flux, "FE flux", "Flux density of the finite-element solution");
                                        }
                                        if circ.machines.len() > 1 {
                                            egui::ComboBox::from_id_salt("motor_hdr_sel")
                                                .selected_text(&m.comp)
                                                .width(108.0)
                                                .show_ui(ui, |ui| {
                                                    for (i, mc) in circ.machines.iter().enumerate() {
                                                        ui.selectable_value(&mut this.sel, i, &mc.comp);
                                                    }
                                                });
                                        }
                                    },
                                    |ui, this| {
                                        let inner_w = ui.available_width().max(180.0);
                                        let sub_gap = 8.0;
                                        let split = inner_w >= 340.0;
                                        let (w_cs, w_dq, sub_h) = if split {
                                            let w1 = ((inner_w - sub_gap) * 0.52).floor();
                                            (w1, (inner_w - sub_gap - w1).max(120.0), body_h)
                                        } else {
                                            (inner_w, inner_w, (body_h * 0.82).max(190.0))
                                        };
                                        let paint_cs = |ui: &mut egui::Ui, w: f32, h: f32| {
                                            let (resp_cs, p_cs) = ui.allocate_painter(Vec2::new(w, h), Sense::hover());
                                            p_cs.rect_filled(resp_cs.rect, well_r, well_bg);
                                            p_cs.rect_stroke(
                                                resp_cs.rect,
                                                well_r,
                                                Stroke::new(1.0, well_border),
                                                StrokeKind::Inside,
                                            );
                                            let p_cs_clip = p_cs.with_clip_rect(resp_cs.rect);
                                            let (cs_center, cs_rad) = this.cross_section(
                                                &p_cs_clip,
                                                resp_cs.rect,
                                                m,
                                                cur,
                                                &ranges,
                                                &u_rpm,
                                                tc,
                                                weak,
                                                wall,
                                                dark,
                                            );
                                            if this.fe_flux {
                                                draw_fe_flux_overlay(&p_cs_clip, cs_center, cs_rad, m, r, k, dark);
                                            }
                                            if let Some(pos) = resp_cs.hover_pos() {
                                                let mut tip_txt = format!(
                                                    "{} · {}\nθ_m = {}°",
                                                    m.comp,
                                                    fmt_unit(u_rpm.v((cur.w * rpm_f) as f64), &u_rpm.shown),
                                                    fmt2(cur.th.to_degrees() as f64)
                                                );
                                                if m.kind == "dcm" {
                                                    tip_txt += &format!(
                                                        "\nIa = {}, Va = {}\nEMF = {}",
                                                        fmt_unit(u_cur.v(cur.idq[0] as f64), &u_cur.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[0] as f64), &u_vol.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[1] as f64), &u_vol.shown)
                                                    );
                                                } else {
                                                    tip_txt += &format!(
                                                        "\nθ_e = {}°\nia = {}, ib = {}, ic = {}\n|i| = {}, |ψ| = {}",
                                                        fmt2(cur.th_e.to_degrees() as f64),
                                                        fmt_unit(u_cur.v(cur.iabc[0] as f64), &u_cur.shown),
                                                        fmt_unit(u_cur.v(cur.iabc[1] as f64), &u_cur.shown),
                                                        fmt_unit(u_cur.v(cur.iabc[2] as f64), &u_cur.shown),
                                                        fmt_unit(u_cur.v(cur.iab[0].hypot(cur.iab[1]) as f64), &u_cur.shown),
                                                        fmt_unit(u_flx.v(cur.psi[0].hypot(cur.psi[1]) as f64), &u_flx.shown),
                                                    );
                                                }
                                                viewkit::tip(&p_cs_clip, resp_cs.rect, pos, &tip_txt, dark);
                                            }
                                        };
                                        let paint_dq = |ui: &mut egui::Ui, w: f32, h: f32| {
                                            let (resp_dq, p_dq) = ui.allocate_painter(Vec2::new(w, h), Sense::hover());
                                            p_dq.rect_filled(resp_dq.rect, well_r, well_bg);
                                            p_dq.rect_stroke(
                                                resp_dq.rect,
                                                well_r,
                                                Stroke::new(1.0, well_border),
                                                StrokeKind::Inside,
                                            );
                                            let p_dq_clip = p_dq.with_clip_rect(resp_dq.rect);
                                            this.vector_diagram(
                                                &p_dq_clip,
                                                resp_dq.rect,
                                                m,
                                                cur,
                                                &ranges,
                                                &u_cur,
                                                &u_vol,
                                                &u_flx,
                                                tc,
                                                weak,
                                                wall,
                                                dark,
                                            );
                                            if let Some(pos) = resp_dq.hover_pos() {
                                                let tip_txt = if m.kind == "dcm" {
                                                    let ri = m.rs as f32 * cur.idq[0];
                                                    let ldi = cur.vdq[0] - cur.vdq[1] - ri;
                                                    format!(
                                                        "Armature balance\nVa = {}\nEMF = {}\nR·i = {}\nL·di/dt = {}",
                                                        fmt_unit(u_vol.v(cur.vdq[0] as f64), &u_vol.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[1] as f64), &u_vol.shown),
                                                        fmt_unit(u_vol.v(ri as f64), &u_vol.shown),
                                                        fmt_unit(u_vol.v(ldi as f64), &u_vol.shown),
                                                    )
                                                } else if m.kind == "pmsm" {
                                                    format!(
                                                        "Rotor dq frame\nid = {}, iq = {}\nvd = {}, vq = {}\nψd = {}, ψq = {}{}",
                                                        fmt_unit(u_cur.v(cur.idq[0] as f64), &u_cur.shown),
                                                        fmt_unit(u_cur.v(cur.idq[1] as f64), &u_cur.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[0] as f64), &u_vol.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[1] as f64), &u_vol.shown),
                                                        fmt_unit(u_flx.v(cur.psi[0] as f64), &u_flx.shown),
                                                        fmt_unit(u_flx.v(cur.psi[1] as f64), &u_flx.shown),
                                                        if !m.ctrl.is_empty() {
                                                            format!(
                                                                "\nid* = {}, iq* = {}",
                                                                fmt_unit(u_cur.v(cur.idq_ref[0] as f64), &u_cur.shown),
                                                                fmt_unit(u_cur.v(cur.idq_ref[1] as f64), &u_cur.shown)
                                                            )
                                                        } else {
                                                            String::new()
                                                        }
                                                    )
                                                } else {
                                                    format!(
                                                        "Stator αβ frame\niα = {}, iβ = {}\nvα = {}, vβ = {}\n|ψ_s| = {}, |ψ_R| = {}",
                                                        fmt_unit(u_cur.v(cur.iab[0] as f64), &u_cur.shown),
                                                        fmt_unit(u_cur.v(cur.iab[1] as f64), &u_cur.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[0] as f64), &u_vol.shown),
                                                        fmt_unit(u_vol.v(cur.vdq[1] as f64), &u_vol.shown),
                                                        fmt_unit(u_flx.v(cur.psi[0].hypot(cur.psi[1]) as f64), &u_flx.shown),
                                                        fmt_unit(u_flx.v(cur.psir[0].hypot(cur.psir[1]) as f64), &u_flx.shown),
                                                    )
                                                };
                                                viewkit::tip(&p_dq_clip, resp_dq.rect, pos, &tip_txt, dark);
                                            }
                                        };
                                        if split {
                                            ui.horizontal_top(|ui| {
                                                ui.spacing_mut().item_spacing.x = sub_gap;
                                                paint_cs(ui, w_cs, sub_h);
                                                paint_dq(ui, w_dq, sub_h);
                                            });
                                        } else {
                                            paint_cs(ui, w_cs, sub_h);
                                            ui.add_space(sub_gap);
                                            paint_dq(ui, w_dq, sub_h);
                                        }
                                    },
                                );
                            });
                        };

                        let mut do_reset_ts = std::mem::take(&mut self.reset_ts);
                        let mut eff_bands_val = self.eff_bands;
                        let mut trail_val = self.trail;
                        viewer_layout::split_horizontal(
                            ui,
                            "motor",
                            "row1",
                            avail_w,
                            760.0,
                            0.52,
                            240.0,
                            240.0,
                            show_cs,
                            show_ts,
                            |ui, wl| draw_schematic_card(self, ui, wl, top_body_h),
                            |ui, wr| {
                                let eff_snap = eff_bands_val;
                                let trail_snap = trail_val;
                                let reset_in = do_reset_ts;
                                ui.vertical(|ui| {
                                    ui.set_width(wr);
                                    ui.set_max_width(wr);
                                    viewkit::viz_card(
                                        ui,
                                        "Torque–speed and efficiency",
                                        Some(&u_trq.shown),
                                        |ui| {
                                            viewkit::chart_menu(
                                                ui,
                                                "Torque–speed",
                                                ("speed", &u_rpm.shown),
                                                || {
                                                    let pts = st
                                                        .iter()
                                                        .map(|s| [u_rpm.v((s.w * rpm_f) as f64), u_trq.v(s.te as f64)])
                                                        .collect();
                                                    vec![viewkit::ChartSeries {
                                                        name: "torque".to_string(),
                                                        unit: u_trq.shown.clone(),
                                                        pts: std::sync::Arc::new(pts),
                                                    }]
                                                },
                                            );
                                            if viewkit::fit_button(ui).on_hover_text("Fit the torque–speed plot").clicked() {
                                                do_reset_ts = true;
                                            }
                                            viewkit::toggle_chip(ui, &mut eff_bands_val, "η bands", "Efficiency bands of the torque–speed plane");
                                            viewkit::toggle_chip(ui, &mut trail_val, "Trail", "Path of the operating point up to the shown time");
                                        },
                                        |ui| {
                                            let inner_w = ui.available_width().max(160.0);
                                            let mut rflag = reset_in;
                                            Self::torque_speed_plot(
                                                ui, case, mi, inner_w, top_body_h, m, &st, k, cur, im_fs_est, &u_rpm, &u_trq,
                                                &u_vol, tc, dark, &mut rflag, eff_snap, trail_snap,
                                            );
                                        },
                                    );
                                });
                            },
                        );
                        self.reset_ts = do_reset_ts;
                        self.eff_bands = eff_bands_val;
                        self.trail = trail_val;
                        if show_cs || show_ts {
                            viewer_layout::resize_height_handle(ui, "motor", "row1", top_body_h, base_top_h, 180.0, 720.0);
                        }

                        // Row 2: Checked waveforms / static values | Power balance & inverter duty
                        if show_traces || show_power {
                            ui.add_space(gap);
                        }
                        let base_bot_h = (avail_h * 0.34).clamp(180.0, 260.0);
                        let bot_body_h = viewer_layout::scaled_height(&ctx, "motor", "row2", base_bot_h, 150.0, 640.0);
                        let mut qsel = std::mem::take(&mut self.qs);
                        let sel_name = circ.machines.get(mi).map(|mc| mc.comp.clone());

                        let mut draw_traces_card = |ui: &mut egui::Ui, card_w: f32, body_h: f32| {
                            ui.vertical(|ui| {
                                ui.set_width(card_w);
                                ui.set_max_width(card_w);
                                let title = if r.kind == omp::model::StudyKind::Static {
                                    "Operating point values"
                                } else {
                                    "Waveforms"
                                };
                                let sub = if items.is_empty() {
                                    Some("Nothing checked")
                                } else if r.kind == omp::model::StudyKind::Static {
                                    Some("Initial vs equilibrium")
                                } else {
                                    Some("Checked machine quantities")
                                };
                                viewkit::viz_card_with(
                                    ui,
                                    title,
                                    sub,
                                    &mut qsel,
                                    |ui, qs| qs.plot_controls(ui, sel_name.as_deref()),
                                    |ui, qs| {
                                        if items.is_empty() {
                                            super::mech_view::no_quantities_state(ui, qs, || {
                                                std::iter::once(mi)
                                                    .chain(0..circ.machines.len())
                                                    .map(|c| (c, qtys(circ, c, &circ.machines[c])))
                                                    .collect()
                                            });
                                        } else if r.kind == omp::model::StudyKind::Static {
                                            let rows: Vec<StatRow> = items
                                                .iter()
                                                .filter_map(|(ci, key)| {
                                                    let q = qtys(circ, *ci, &circ.machines[*ci])
                                                        .into_iter()
                                                        .find(|q| &q.key == key)?;
                                                    Some(StatRow {
                                                        label: format!("{}: {}", circ.machines[*ci].comp, q.name),
                                                        unit: q.unit,
                                                        vals: mseries(circ, *ci, key, fs_ests[*ci])
                                                            .iter()
                                                            .map(|p| p[1])
                                                            .collect(),
                                                        color: qs.color(*ci, key, dark),
                                                    })
                                                })
                                                .collect();
                                            viewkit::static_panel(
                                                ui,
                                                "motor_static",
                                                &["Initial", "Equilibrium"],
                                                &rows,
                                                body_h,
                                            );
                                        } else {
                                            let traces: Vec<Trace> = items
                                                .iter()
                                                .filter_map(|(ci, key)| {
                                                    let q = qtys(circ, *ci, &circ.machines[*ci])
                                                        .into_iter()
                                                        .find(|q| &q.key == key)?;
                                                    Some(Trace {
                                                        label: format!("{}: {}", circ.machines[*ci].comp, q.name),
                                                        unit: q.unit,
                                                        pts: mseries(circ, *ci, key, fs_ests[*ci]),
                                                        color: qs.color(*ci, key, dark),
                                                    })
                                                })
                                                .collect();
                                            viewkit::trace_plots_by(
                                                ui,
                                                "motor_trace",
                                                &traces,
                                                ("time", "s"),
                                                Some(t_now),
                                                body_h,
                                                qs.each,
                                            );
                                        }
                                    },
                                );
                            });
                        };

                        let draw_duty_card = |ui: &mut egui::Ui, card_w: f32, body_h: f32| {
                            ui.vertical(|ui| {
                                ui.set_width(card_w);
                                ui.set_max_width(card_w);
                                viewkit::viz_card(
                                    ui,
                                    "Power balance and inverter",
                                    Some(&vdc_note),
                                    |_| {},
                                    |ui| {
                                        let inner_w = ui.available_width().max(140.0);
                                        let (resp, p) = ui.allocate_painter(Vec2::new(inner_w, body_h), Sense::hover());
                                        p.rect_filled(resp.rect, well_r, well_bg);
                                        p.rect_stroke(
                                            resp.rect,
                                            well_r,
                                            Stroke::new(1.0, well_border),
                                            StrokeKind::Inside,
                                        );
                                        self.duty_power(
                                            &p, resp.rect, m, cur, &ranges, &u_vol, &u_pwr, &u_tmp, tc, weak, wall,
                                            dark,
                                        );
                                        if let Some(pos) = resp.hover_pos() {
                                            let mut tip_txt = if m.n_legs > 0 {
                                                let ds: Vec<String> = (0..m.n_legs.min(3))
                                                    .map(|j| format!("d{} = {}", j + 1, fmt2(cur.duty[j] as f64)))
                                                    .collect();
                                                format!(
                                                    "Inverter (V_dc = {})\n{}",
                                                    fmt_unit(u_vol.v(cur.vdc as f64), &u_vol.shown),
                                                    ds.join(", ")
                                                )
                                            } else {
                                                "Inverter: open loop".into()
                                            };
                                            tip_txt += &format!(
                                                "\nP_el = {}\nP_mech = {}\nP_cu = {}",
                                                fmt_unit(u_pwr.v(cur.p_el as f64), &u_pwr.shown),
                                                fmt_unit(u_pwr.v(cur.p_mech as f64), &u_pwr.shown),
                                                fmt_unit(u_pwr.v(cur.p_cu as f64), &u_pwr.shown),
                                            );
                                            if let Some(e) = eta_val {
                                                tip_txt += &format!("\nη = {} %", fmt2(e));
                                            }
                                            if let Some(t) = cur.temp {
                                                tip_txt += &format!("\nWinding = {}", fmt_unit(u_tmp.v(t as f64), &u_tmp.shown));
                                            }
                                            viewkit::tip(&p.with_clip_rect(resp.rect), resp.rect, pos, &tip_txt, dark);
                                        }
                                    },
                                );
                            });
                        };

                        if show_traces || show_power {
                            viewer_layout::split_horizontal(
                                ui,
                                "motor",
                                "row2",
                                avail_w,
                                760.0,
                                0.68,
                                240.0,
                                220.0,
                                show_traces,
                                show_power,
                                |ui, wl| draw_traces_card(ui, wl, bot_body_h),
                                |ui, wr| draw_duty_card(ui, wr, bot_body_h),
                            );
                            viewer_layout::resize_height_handle(ui, "motor", "row2", bot_body_h, base_bot_h, 150.0, 640.0);
                        }
                        self.qs = qsel;

                        // Row 3: Cached NVH spectral waterfall (transient >= 64 samples)
                        if show_wf && r.kind == omp::model::StudyKind::Transient && st.len() >= 64 && times.len() >= st.len() {
                            ui.add_space(gap);
                            let wf_h = viewer_layout::scaled_height(&ctx, "motor", "waterfall", 280.0, 180.0, 640.0);
                            let mut wf_sig = self.wf_sig.min(2);
                            let wf_key = viewkit::hash_with(|h| {
                                use std::hash::Hash;
                                case.hash(h);
                                r.store_key().hash(h);
                                mi.hash(h);
                                st.len().hash(h);
                                wf_sig.hash(h);
                            });
                            if self.wf_cache.as_ref().is_none_or(|(k0, _)| *k0 != wf_key) {
                                let t_slice = &times[..st.len()];
                                let rpm_vec: Vec<f64> = st.iter().map(|s| (s.w * rpm_f) as f64).collect();
                                let (vals, label, unit): (Vec<f64>, &str, &str) = match wf_sig {
                                    0 => (st.iter().map(|s| s.te as f64).collect(), "Electromagnetic torque", "N·m"),
                                    1 => (rpm_vec.clone(), "Rotor speed", "rpm"),
                                    _ => (st.iter().map(|s| s.iabc[0] as f64).collect(), "Phase A current", "A"),
                                };
                                self.wf_cache = waterfall::from_signal_stft(t_slice, &vals, label, unit, Some(&rpm_vec), None)
                                    .map(|wf| (wf_key, wf));
                            }
                            let wf_opt = self.wf_cache.as_ref().map(|(_, wf)| wf);
                            let wf_sig_snap = wf_sig;
                            let sig_opts = [(0usize, "Torque"), (1, "Speed"), (2, "Phase I_a")];
                            viewkit::chart_card(
                                ui,
                                "Spectral waterfall",
                                Some("NVH / harmonic spectrogram"),
                                |ui| {
                                    viewkit::segmented(ui, &mut wf_sig, &sig_opts);
                                },
                                |ui| {
                                    if let Some(wf) = wf_opt {
                                        waterfall::show_waterfall(ui, ("motor_wf", case, mi, wf_sig_snap), wf, wf_h, WaterfallStyle::Ridge3d);
                                    } else {
                                        ui.label(RichText::new("Insufficient samples or flat time axis for STFT.").small().weak());
                                    }
                                },
                            );
                            if wf_sig != self.wf_sig {
                                self.wf_sig = wf_sig;
                                ctx.request_repaint();
                            }
                            viewer_layout::resize_height_handle(ui, "motor", "waterfall", wf_h, 280.0, 180.0, 640.0);
                        }
                    });
            });
    }

    fn cross_section(
        &self,
        p: &egui::Painter,
        rect: Rect,
        m: &MotorGeo,
        s: &MState,
        rg: &Ranges,
        u_rpm: &UnitSel,
        tc: Color32,
        weak: Color32,
        wall: Color32,
        dark: bool,
    ) -> (Pos2, f32) {
        let p = &p.with_clip_rect(rect);
        let f_min = FontId::proportional(theme::FONT_MIN);
        let mut leg: Vec<(Icon, &str, Color32)> = vec![];
        if self.labels {
            leg.push((views::DOT_CROSS, if m.kind == "dcm" { "armature current" } else { "phase a / b / c" }, weak));
            if self.vectors && m.kind != "dcm" {
                leg.push((views::VECTOR, "stator current i", amber_text(dark)));
                leg.push((views::VECTOR, "flux linkage ψ", cyan_text(dark)));
            }
        }
        let pill_h = if leg.is_empty() { 4.0 } else { 10.0 + 14.0 * leg.len() as f32 };
        let top_hdr = 22.0;
        let usable_h = (rect.height() - top_hdr - pill_h - 10.0).max(40.0);
        let rad = (0.5 * (rect.width() - 28.0)).min(0.5 * usable_h).max(20.0);
        let c = Pos2::new(rect.center().x, rect.top() + top_hdr + 4.0 + usable_h * 0.5);

        let iron = mix(theme::panel_alt_fill(dark), theme::border_strong(dark), 0.55);
        let iron2 = mix(theme::panel_alt_fill(dark), theme::border_strong(dark), 0.85);
        let pt = |a: f32, r: f32| -> Pos2 { c + Vec2::new(a.cos(), -a.sin()) * r };
        let rotor_mark = theme::ink_primary(dark);
        let pp = m.pp.max(1.0) as f32;
        let pp_n = m.pp.round().max(1.0) as usize;
        // stator ring
        ring(p, c, rad * 0.74, rad, 0.0, TAU, iron);
        p.circle_stroke(c, rad, Stroke::new(1.2, wall));
        let spp = if pp_n <= 2 { 2 } else { 1 };
        let ns = if m.kind == "dcm" { 0 } else { (6 * pp_n * spp).min(48) };
        let imax = rg.i_amp.max(1e-9);
        // slots with the conductors: phase sequence a, −c, b, −a, c, −b repeated pp times around the stator
        let seq: [(usize, f32); 6] = [(0, 1.0), (2, -1.0), (1, 1.0), (0, -1.0), (2, 1.0), (1, -1.0)];
        let slot_names = ["+a", "−c", "+b", "−a", "+c", "−b"];
        let slot_half = (0.09 * 12.0 / (ns.max(12) as f32)).min(0.09);
        for k in 0..ns {
            let a = TAU * (k as f32 + 0.5) / ns as f32;
            let belt = (k / spp) % 6;
            let (ph, sg) = seq[belt];
            let cur = s.iabc[ph] * sg;
            let col = phase_col(ph, dark);
            let strength = (cur.abs() / imax).clamp(0.0, 1.0);
            ring(p, c, rad * 0.76, rad * 0.9, a - slot_half, a + slot_half, theme::well_fill(dark));
            let q = pt(a, rad * 0.83);
            let fill = mix(theme::border_strong(dark), col, 0.25 + 0.75 * strength);
            p.circle_filled(q, (rad * 0.055 * (12.0 / ns.max(12) as f32).sqrt()).max(2.5), fill);
            if strength > 0.12 {
                let d_sz = (rad * 0.028 * (12.0 / ns.max(12) as f32).sqrt()).max(1.6);
                let sym_ink = theme::contrast_ink(fill);
                if cur > 0.0 {
                    p.circle_filled(q, d_sz * 0.72, sym_ink);
                } else {
                    p.line_segment([q - Vec2::splat(d_sz), q + Vec2::splat(d_sz)], Stroke::new(1.3, sym_ink));
                    p.line_segment([q + Vec2::new(-d_sz, d_sz), q + Vec2::new(d_sz, -d_sz)], Stroke::new(1.3, sym_ink));
                }
            }
            if self.labels && k % spp == 0 && k < 6 * spp && rad >= 42.0 {
                p.text(pt(a, rad * 0.97), Align2::CENTER_CENTER, slot_names[belt], f_min.clone(), tc);
            }
        }
        match m.kind.as_str() {
            "pmsm" => {
                let th = s.th_e / pp;
                ring(p, c, rad * 0.2, rad * 0.68, 0.0, TAU, iron2);
                let np = (2.0 * m.pp).round().max(2.0) as usize;
                let n_col = theme::error(dark);
                let s_col = theme::accent(dark);
                for j in 0..np {
                    let a0 = th + TAU * j as f32 / np as f32 - PI / np as f32 * 0.85;
                    let a1 = a0 + TAU / np as f32 * 0.85;
                    ring(p, c, rad * 0.56, rad * 0.68, a0, a1, if j % 2 == 0 { n_col } else { s_col });
                }
                arrow(p, pt(th, rad * 0.06), pt(th, rad * 0.62), rotor_mark, 1.6, 8.0);
                if self.labels {
                    p.text(
                        pt(th, rad * 0.46) + Vec2::new(6.0, -4.0),
                        Align2::LEFT_BOTTOM,
                        "d",
                        f_min.clone(),
                        rotor_mark,
                    );
                }
            }
            "im" => {
                ring(p, c, rad * 0.2, rad * 0.68, 0.0, TAU, iron2);
                let nb = 18;
                let bar_col = theme::warn(dark);
                for j in 0..nb {
                    let a = s.th + TAU * (j as f32 + 0.5) / nb as f32;
                    p.circle_filled(pt(a, rad * 0.62), (rad * 0.035).max(1.8), bar_col);
                }
                p.line_segment([pt(s.th, rad * 0.2), pt(s.th, rad * 0.5)], Stroke::new(2.0, rotor_mark));
            }
            _ => {
                let n_col = theme::error(dark);
                let s_col = theme::accent(dark);
                ring(p, c, rad * 0.74, rad * 0.9, -0.7, 0.7, s_col);
                ring(p, c, rad * 0.74, rad * 0.9, PI - 0.7, PI + 0.7, n_col);
                if self.labels {
                    p.text(
                        pt(0.0, rad * 0.82),
                        Align2::CENTER_CENTER,
                        "S",
                        FontId::proportional(13.0),
                        theme::on_solid(s_col),
                    );
                    p.text(
                        pt(PI, rad * 0.82),
                        Align2::CENTER_CENTER,
                        "N",
                        FontId::proportional(13.0),
                        theme::on_solid(n_col),
                    );
                }
                ring(p, c, rad * 0.12, rad * 0.62, 0.0, TAU, iron2);
                let nb = 10;
                let amb = amber_line(dark);
                for j in 0..nb {
                    let a = s.th + TAU * (j as f32 + 0.5) / nb as f32;
                    let q = pt(a, rad * 0.54);
                    let under_n = a.cos() < 0.0;
                    let cur = s.idq[0] * if under_n { 1.0 } else { -1.0 };
                    let strength = (cur.abs() / imax).clamp(0.0, 1.0);
                    let fill = mix(theme::border_strong(dark), amb, 0.2 + 0.8 * strength);
                    p.circle_filled(q, (rad * 0.05).max(2.0), fill);
                    if strength > 0.1 {
                        let sym_ink = theme::contrast_ink(fill);
                        if cur > 0.0 {
                            p.circle_filled(q, (rad * 0.018).max(1.2), sym_ink);
                        } else {
                            let d = (rad * 0.024).max(1.4);
                            p.line_segment([q - Vec2::splat(d), q + Vec2::splat(d)], Stroke::new(1.2, sym_ink));
                            p.line_segment([q + Vec2::new(-d, d), q + Vec2::new(d, -d)], Stroke::new(1.2, sym_ink));
                        }
                    }
                }
                p.line_segment([pt(s.th, rad * 0.12), pt(s.th, rad * 0.4)], Stroke::new(2.0, rotor_mark));
            }
        }
        p.circle_filled(c, rad * 0.06, iron);
        // space vectors mapped into the mechanical rotor frame
        if self.vectors && m.kind != "dcm" {
            let mech_angle = |vx: f32, vy: f32| -> f32 {
                let ae = vy.atan2(vx);
                (ae + ((s.th_e - ae) / TAU).round() * TAU) / pp
            };
            let iv = s.iab;
            let il = (iv[0].hypot(iv[1]) / imax).clamp(0.0, 1.2);
            if il > 0.02 {
                let a = mech_angle(iv[0], iv[1]);
                arrow(p, c, pt(a, rad * 0.7 * il.max(0.15)), amber_line(dark), 2.6, 11.0);
            }
            let psi = if m.kind == "pmsm" {
                let (sn, cs) = s.th_e.sin_cos();
                [cs * s.psi[0] - sn * s.psi[1], sn * s.psi[0] + cs * s.psi[1]]
            } else {
                s.psi
            };
            let fl = (psi[0].hypot(psi[1]) / rg.psi.max(1e-9)).clamp(0.0, 1.2);
            if fl > 0.02 {
                let a = mech_angle(psi[0], psi[1]);
                arrow(p, c, pt(a, rad * 0.5 * fl.max(0.15)), cyan_line(dark), 2.2, 9.0);
            }
        }
        // Top title and speed readout
        if self.labels {
            p.text(rect.left_top() + Vec2::new(6.0, 5.0), Align2::LEFT_TOP, "Cross-section", f_min.clone(), weak);
        }
        p.text(
            Pos2::new(rect.right() - 6.0, rect.top() + 5.0),
            Align2::RIGHT_TOP,
            fmt_unit(u_rpm.v((s.w * 30.0 / PI) as f64), &u_rpm.shown),
            FontId::proportional(12.0),
            tc,
        );
        // Compact bottom scrim pill for legend (always outside stator radius and clipped to rect)
        if !leg.is_empty() {
            let max_tw = leg
                .iter()
                .map(|(_, t, col)| p.layout_no_wrap((*t).to_string(), f_min.clone(), *col).size().x)
                .fold(0.0_f32, f32::max);
            let pw = (max_tw + 28.0).min(rect.width() - 8.0);
            let ph = 6.0 + 14.0 * leg.len() as f32;
            let pill = Rect::from_min_size(Pos2::new(rect.left() + 4.0, rect.bottom() - ph - 4.0), Vec2::new(pw, ph));
            p.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
            p.rect_stroke(
                pill,
                CornerRadius::same(theme::R_SM),
                Stroke::new(1.0, theme::popover_stroke(dark)),
                StrokeKind::Inside,
            );
            for (i, (icon, t, col)) in leg.iter().enumerate() {
                let y = pill.top() + 3.0 + 14.0 * i as f32;
                icons::paint(
                    p,
                    Rect::from_center_size(Pos2::new(pill.left() + 11.0, y + 6.5), Vec2::splat(12.0)),
                    *icon,
                    *col,
                );
                p.text(Pos2::new(pill.left() + 20.0, y), Align2::LEFT_TOP, *t, f_min.clone(), *col);
            }
        }
        (c, rad)
    }

    fn vector_diagram(
        &self,
        p: &egui::Painter,
        rect: Rect,
        m: &MotorGeo,
        s: &MState,
        rg: &Ranges,
        u_cur: &UnitSel,
        u_vol: &UnitSel,
        u_flx: &UnitSel,
        tc: Color32,
        weak: Color32,
        wall: Color32,
        dark: bool,
    ) {
        p.rect_stroke(
            rect,
            CornerRadius::same(theme::R_SM),
            Stroke::new(1.0, theme::border_subtle(dark)),
            StrokeKind::Inside,
        );
        let p = &p.with_clip_rect(rect);
        let f_min = FontId::proportional(theme::FONT_MIN);
        let amb_l = amber_line(dark);
        let amb_t = amber_text(dark);
        let cyn_l = cyan_line(dark);
        let cyn_t = cyan_text(dark);
        let vlt_l = volt_line(dark);
        let vlt_t = volt_text(dark);
        let grn_l = green_line(dark);
        let grn_t = green_text(dark);
        if m.kind == "dcm" {
            p.text(rect.left_top() + Vec2::new(6.0, 5.0), Align2::LEFT_TOP, "Armature balance", f_min.clone(), weak);
            let vmax = rg.v_amp.max(1e-9);
            let (v, emf) = (s.vdq[0], s.vdq[1]);
            let ri = m.rs as f32 * s.idq[0];
            let ldi = v - emf - ri;
            let w = (rect.width() - 28.0).max(40.0);
            let row_pitch = ((rect.height() - 34.0) / 4.0).clamp(30.0, 46.0);
            let bar_h = (row_pitch - 18.0).clamp(8.0, 14.0);
            let bar = |p: &egui::Painter, y: f32, val: f32, col: Color32, name: &str| {
                let x0 = rect.left() + 14.0 + w * 0.5;
                p.rect_filled(
                    Rect::from_min_size(Pos2::new(rect.left() + 14.0, y), Vec2::new(w, bar_h)),
                    2.0,
                    tc.gamma_multiply(0.08),
                );
                let x1 = x0 + w * 0.5 * (val / vmax).clamp(-1.0, 1.0);
                p.rect_filled(Rect::from_x_y_ranges(x0.min(x1)..=x0.max(x1), y..=y + bar_h), 2.0, col);
                p.text(
                    Pos2::new(rect.left() + 14.0, y + bar_h + 2.0),
                    Align2::LEFT_TOP,
                    format!("{name} {}", fmt_unit(u_vol.v(val as f64), &u_vol.shown)),
                    f_min.clone(),
                    tc,
                );
            };
            let y0 = rect.top() + 26.0;
            bar(p, y0, v, vlt_l, "supply v");
            bar(p, y0 + row_pitch, emf, amb_l, "back-EMF k·ω");
            bar(p, y0 + 2.0 * row_pitch, ri, theme::error(dark), "R·i drop");
            bar(p, y0 + 3.0 * row_pitch, ldi, cyn_l, "L·di/dt");
            return;
        }
        let pm = m.kind == "pmsm";
        let has_ref = pm && !m.ctrl.is_empty();
        // Title at top-left; reference badge placed on a clean second row when narrow so they never collide
        let title = if pm { "dq vectors (rotor)" } else { "αβ vectors (stator)" };
        let title_r = p.text(rect.left_top() + Vec2::new(6.0, 5.0), Align2::LEFT_TOP, title, f_min.clone(), weak);
        let top_reserved = if has_ref {
            let ref_g = p.layout_no_wrap("ref i*".into(), f_min.clone(), amb_t);
            let same_row = title_r.right() + 24.0 + ref_g.size().x <= rect.right() - 6.0;
            if same_row {
                let r =
                    p.text(rect.right_top() + Vec2::new(-6.0, 5.0), Align2::RIGHT_TOP, "ref i*", f_min.clone(), amb_t);
                icons::paint(
                    p,
                    Rect::from_center_size(Pos2::new(r.left() - 8.0, r.center().y), Vec2::splat(12.0)),
                    views::TARGET,
                    amb_t,
                );
                22.0
            } else {
                icons::paint(
                    p,
                    Rect::from_center_size(Pos2::new(rect.left() + 12.0, rect.top() + 26.0), Vec2::splat(12.0)),
                    views::TARGET,
                    amb_t,
                );
                p.text(
                    Pos2::new(rect.left() + 21.0, rect.top() + 20.0),
                    Align2::LEFT_TOP,
                    "ref i*",
                    f_min.clone(),
                    amb_t,
                );
                36.0
            }
        } else {
            22.0
        };

        let nrm = |a: [f32; 2]| a[0].hypot(a[1]) as f64;
        let rows: Vec<(String, Color32)> = if pm {
            vec![
                (
                    format!(
                        "i  d {}  q {} {}",
                        fmt2(u_cur.v(s.idq[0] as f64)),
                        fmt2(u_cur.v(s.idq[1] as f64)),
                        u_cur.shown
                    ),
                    amb_t,
                ),
                (
                    format!(
                        "v  d {}  q {} {}",
                        fmt2(u_vol.v(s.vdq[0] as f64)),
                        fmt2(u_vol.v(s.vdq[1] as f64)),
                        u_vol.shown
                    ),
                    vlt_t,
                ),
                (
                    format!(
                        "ψ  d {}  q {} {}",
                        fmt2(u_flx.v(s.psi[0] as f64)),
                        fmt2(u_flx.v(s.psi[1] as f64)),
                        u_flx.shown
                    ),
                    cyn_t,
                ),
            ]
        } else {
            vec![
                (format!("|i| {}", fmt_unit(u_cur.v(nrm(s.iab)), &u_cur.shown)), amb_t),
                (format!("|v| {}", fmt_unit(u_vol.v(nrm([s.vdq[0], s.vdq[1]])), &u_vol.shown)), vlt_t),
                (format!("|ψ_s| {}", fmt_unit(u_flx.v(nrm(s.psi)), &u_flx.shown)), cyn_t),
                (format!("|ψ_R| {}", fmt_unit(u_flx.v(nrm(s.psir)), &u_flx.shown)), grn_t),
            ]
        };
        let row_h = 14.0;
        let pill_h = 8.0 + row_h * rows.len() as f32;
        let avail_h = (rect.height() - top_reserved - pill_h - 14.0).max(36.0);
        let rad = (0.5 * (rect.width() - 34.0)).min(0.5 * avail_h).max(16.0);
        let c = Pos2::new(rect.center().x, rect.top() + top_reserved + 6.0 + avail_h * 0.5);

        // axes
        let ax = wall.gamma_multiply(0.55);
        p.line_segment([c - Vec2::new(rad, 0.0), c + Vec2::new(rad, 0.0)], Stroke::new(1.0, ax));
        p.line_segment([c - Vec2::new(0.0, rad), c + Vec2::new(0.0, rad)], Stroke::new(1.0, ax));
        if self.labels {
            p.text(c + Vec2::new(rad + 3.0, 0.0), Align2::LEFT_CENTER, if pm { "d" } else { "α" }, f_min.clone(), tc);
            p.text(c - Vec2::new(0.0, rad + 2.0), Align2::CENTER_BOTTOM, if pm { "q" } else { "β" }, f_min.clone(), tc);
        }
        // current limit circle
        let ic = rg.i_amp.max(1e-9);
        if m.i_max > 0.0 {
            p.circle_stroke(c, rad * (m.i_max as f32 / ic).min(1.0), Stroke::new(1.0, amb_l.gamma_multiply(0.5)));
        }
        let to = |v: [f32; 2], scale: f32| -> Pos2 { c + Vec2::new(v[0], -v[1]) * (rad / scale.max(1e-9)) };
        let (i, v, psi) = if pm { (s.idq, s.vdq, s.psi) } else { (s.iab, [s.vdq[0], s.vdq[1]], s.psi) };
        if has_ref {
            let r = to(s.idq_ref, ic);
            p.circle_stroke(r, 5.0, Stroke::new(1.6, amb_l));
            p.line_segment([r - Vec2::new(3.5, 0.0), r + Vec2::new(3.5, 0.0)], Stroke::new(1.0, amb_l));
            p.line_segment([r - Vec2::new(0.0, 3.5), r + Vec2::new(0.0, 3.5)], Stroke::new(1.0, amb_l));
        }
        let vs = rg.v_amp.max(1e-9);
        arrow(p, c, to(psi, rg.psi), cyn_l, 1.8, 8.0);
        arrow(p, c, to(v, vs), vlt_l, 1.8, 8.0);
        arrow(p, c, to(i, ic), amb_l, 2.4, 9.0);
        if !pm {
            arrow(p, c, to(s.psir, rg.psi), grn_l, 1.6, 7.0);
        }

        // Scrim pill behind value rows
        let max_rw = rows
            .iter()
            .map(|(t, col)| p.layout_no_wrap(t.clone(), f_min.clone(), *col).size().x)
            .fold(0.0_f32, f32::max);
        let pill_w = (max_rw + 12.0).min(rect.width() - 8.0);
        let pill =
            Rect::from_min_size(Pos2::new(rect.left() + 4.0, rect.bottom() - pill_h - 4.0), Vec2::new(pill_w, pill_h));
        p.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
        p.rect_stroke(
            pill,
            CornerRadius::same(theme::R_SM),
            Stroke::new(1.0, theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        let mut y = pill.top() + 4.0;
        for (t, col) in rows {
            p.text(Pos2::new(pill.left() + 6.0, y), Align2::LEFT_TOP, t, f_min.clone(), col);
            y += row_h;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn torque_speed_plot(
        ui: &mut egui::Ui,
        case: usize,
        mi: usize,
        w: f32,
        h: f32,
        m: &MotorGeo,
        st: &[&MState],
        k: usize,
        cur: &MState,
        im_fs_est: f64,
        u_rpm: &UnitSel,
        u_trq: &UnitSel,
        u_vol: &UnitSel,
        tc: Color32,
        dark: bool,
        reset_ts: &mut bool,
        eff_bands: bool,
        trail: bool,
    ) {
        let rpm = 30.0 / std::f64::consts::PI;
        let wx = |w_rad: f32| u_rpm.v(w_rad as f64 * rpm);
        let ty = |trq: f32| u_trq.v(trq as f64);

        // Steady-state characteristic of an induction machine at the present (or grid-estimated) stator frequency
        let mut ch: Vec<[f32; 2]> = vec![];
        let mut ch_label = String::new();
        let fs = if cur.f_s > 0.5 { cur.f_s as f64 } else { im_fs_est };
        if m.kind == "im" && fs > 0.5 {
            let v = cur.vdq[0].hypot(cur.vdq[1]) as f64;
            if v > 1e-3 {
                let ws = std::f64::consts::TAU * fs;
                ch = im_characteristic(m, ws, v, (ws / m.pp.max(1.0)).abs().max(1.0));
                ch_label = format!("steady state: {} Hz, {}", fmt2(fs), fmt_unit(u_vol.v(v), &u_vol.shown));
            }
        }

        let lim_col = theme::error(dark);
        let ch_col = green_line(dark);
        let load_col = load_line(dark);
        let amb_col = amber_line(dark);

        let do_reset = std::mem::take(reset_ts);
        let mut base = viewkit::plot(("motor_ts", case, mi, &u_rpm.shown, &u_trq.shown)).width(w).height(h);
        if do_reset {
            base = base.reset();
        }
        let resp = viewkit::with_legend(ui, base).show(ui, |pu| {
            let mut hv = Hover::begin(pu, None);

            // 1) Torque limit envelope
            if m.limit.len() >= 2 {
                let sym = m.kind == "dcm" || m.kind == "pmsm";
                let up: Vec<[f64; 2]> = m.limit.iter().map(|q| [wx(q[0]), ty(q[1])]).collect();
                let mut poly_pos: Vec<[f64; 2]> = up.clone();
                if let (Some(last), Some(first)) = (up.last(), up.first()) {
                    poly_pos.push([last[0], ty(0.0)]);
                    poly_pos.push([first[0], ty(0.0)]);
                }
                pu.polygon(
                    Polygon::new("", PlotPoints::from(poly_pos))
                        .fill_color(lim_col.gamma_multiply(0.08))
                        .stroke(Stroke::NONE)
                        .allow_hover(false),
                );
                if sym {
                    let dn: Vec<[f64; 2]> = up.iter().map(|p| [p[0], -p[1]]).collect();
                    let mut poly_dn = dn.clone();
                    if let (Some(last), Some(first)) = (dn.last(), dn.first()) {
                        poly_dn.push([last[0], ty(0.0)]);
                        poly_dn.push([first[0], ty(0.0)]);
                    }
                    pu.polygon(
                        Polygon::new("", PlotPoints::from(poly_dn))
                            .fill_color(lim_col.gamma_multiply(0.08))
                            .stroke(Stroke::NONE)
                            .allow_hover(false),
                    );
                    pu.line(Line::new("", PlotPoints::from(dn)).color(lim_col).width(1.5).allow_hover(false));

                    let neg_up: Vec<[f64; 2]> = up.iter().rev().map(|p| [-p[0], p[1]]).collect();
                    let neg_dn: Vec<[f64; 2]> = up.iter().rev().map(|p| [-p[0], -p[1]]).collect();
                    pu.line(
                        Line::new("", PlotPoints::from(neg_up))
                            .color(lim_col.gamma_multiply(0.65))
                            .width(1.2)
                            .allow_hover(false),
                    );
                    pu.line(
                        Line::new("", PlotPoints::from(neg_dn))
                            .color(lim_col.gamma_multiply(0.65))
                            .width(1.2)
                            .allow_hover(false),
                    );
                }
                let lim_name =
                    if m.limit_label.is_empty() { "torque limit".to_string() } else { m.limit_label.clone() };
                hv.line(pu, lim_name, lim_col, 1.6, LineStyle::Solid, &u_trq.shown, up);
            }

            // 2) Steady-state IM characteristic
            if ch.len() >= 2 {
                let pts: Vec<[f64; 2]> = ch.iter().map(|q| [wx(q[0]), ty(q[1])]).collect();
                hv.line(pu, "steady-state IM", ch_col, 1.8, LineStyle::Solid, &u_trq.shown, pts);
            }

            // 3) Efficiency bands along visited operating points (when power data exist)
            if eff_bands {
                let mut bands: [Vec<[f64; 2]>; 4] = Default::default();
                for s in st {
                    let pe = s.p_el as f64;
                    let pm = s.p_mech as f64;
                    let eta = if pe > 1e-6 && pm > 0.0 {
                        Some((pm / pe).clamp(0.0, 1.0) * 100.0)
                    } else if pm < -1e-6 && pe < 0.0 {
                        Some(((-pe) / (-pm)).clamp(0.0, 1.0) * 100.0)
                    } else {
                        None
                    };
                    if let Some(e) = eta {
                        let b = if e >= 90.0 {
                            0
                        } else if e >= 80.0 {
                            1
                        } else if e >= 60.0 {
                            2
                        } else {
                            3
                        };
                        bands[b].push([wx(s.w), ty(s.te)]);
                    }
                }
                let band_meta = [
                    ("η ≥ 90%", theme::success(dark)),
                    ("η 80–90%", theme::series_line(5, dark)),
                    ("η 60–80%", theme::warn(dark)),
                    ("η < 60%", theme::error(dark).gamma_multiply(0.8)),
                ];
                for ((name, col), pts) in band_meta.into_iter().zip(bands) {
                    if !pts.is_empty() {
                        pu.points(
                            Points::new(name, PlotPoints::from(pts))
                                .color(col)
                                .radius(2.6)
                                .filled(true)
                                .allow_hover(false),
                        );
                    }
                }
            }

            // 4) Load torque & electromagnetic torque trajectories
            if trail {
                let load_pts: Vec<[f64; 2]> = st.iter().map(|s| [wx(s.w), ty(s.tl)]).collect();
                hv.line(pu, "load torque", load_col, 1.4, LineStyle::dashed_dense(), &u_trq.shown, load_pts);

                let full_pts: Vec<[f64; 2]> = st.iter().map(|s| [wx(s.w), ty(s.te)]).collect();
                hv.track(pu, "torque", amb_col, &u_trq.shown, &full_pts);
                pu.line(
                    Line::new("torque trajectory", PlotPoints::from(full_pts))
                        .color(amb_col.gamma_multiply(0.45))
                        .width(1.2),
                );

                let k0 = k.min(st.len().saturating_sub(1));
                let start = k0.saturating_sub(60);
                if k0 > start {
                    let recent: Vec<[f64; 2]> = st[start..=k0].iter().map(|s| [wx(s.w), ty(s.te)]).collect();
                    pu.line(Line::new("", PlotPoints::from(recent)).color(amb_col).width(2.4).allow_hover(false));
                }
            }

            // 5) Current operating point & current load torque
            pu.points(
                Points::new("operating point", PlotPoints::from(vec![[wx(cur.w), ty(cur.te)]]))
                    .color(amb_col)
                    .radius(5.5)
                    .filled(true),
            );
            pu.points(
                Points::new("", PlotPoints::from(vec![[wx(cur.w), ty(cur.tl)]]))
                    .color(load_col)
                    .radius(3.8)
                    .filled(true)
                    .allow_hover(false),
            );

            hv
        });

        // Bottom-left compact "now" scrim readout + stacked limit/steady-state badges above it
        // (avoids colliding with the top-right plot legend and top-left Y-axis unit chip).
        let frame = *resp.transform.frame();
        let painter = ui.painter_at(frame);
        let f_min = FontId::proportional(theme::FONT_MIN);
        let now_txt = format!(
            "now: {}, {} (load {})",
            fmt_unit(wx(cur.w), &u_rpm.shown),
            fmt_unit(ty(cur.te), &u_trq.shown),
            fmt_unit(ty(cur.tl), &u_trq.shown)
        );
        let now_g = painter.layout_no_wrap(now_txt, f_min.clone(), tc);
        let now_r = Rect::from_min_size(
            Pos2::new(frame.left() + 6.0, frame.bottom() - now_g.size().y - 10.0),
            now_g.size() + Vec2::new(10.0, 4.0),
        );
        painter.rect_filled(now_r, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
        painter.rect_stroke(
            now_r,
            CornerRadius::same(theme::R_SM),
            Stroke::new(1.0, theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        painter.galley(now_r.min + Vec2::new(5.0, 2.0), now_g, tc);

        let mut badges: Vec<(String, Color32)> = vec![];
        if !m.limit_label.is_empty() && m.limit.len() >= 2 {
            badges.push((m.limit_label.clone(), theme::error(dark)));
        }
        if !ch_label.is_empty() {
            badges.push((ch_label, green_text(dark)));
        }
        if !badges.is_empty() {
            let max_bw = badges
                .iter()
                .map(|(t, c)| painter.layout_no_wrap(t.clone(), f_min.clone(), *c).size().x)
                .fold(0.0_f32, f32::max);
            let ph = 6.0 + 14.0 * badges.len() as f32;
            let pw = (max_bw + 12.0).min(frame.width() - 12.0);
            let pill = Rect::from_min_size(
                Pos2::new(frame.left() + 6.0, (now_r.top() - ph - 4.0).max(frame.top() + 26.0)),
                Vec2::new(pw, ph),
            );
            painter.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
            painter.rect_stroke(
                pill,
                CornerRadius::same(theme::R_SM),
                Stroke::new(1.0, theme::popover_stroke(dark)),
                StrokeKind::Inside,
            );
            for (i, (t, c)) in badges.iter().enumerate() {
                painter.text(
                    Pos2::new(pill.left() + 6.0, pill.top() + 3.0 + 14.0 * i as f32),
                    Align2::LEFT_TOP,
                    t,
                    f_min.clone(),
                    *c,
                );
            }
        }

        resp.inner.paint(ui, &resp.transform, "speed", &u_rpm.shown);
        viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("speed", "rpm")), Some(("torque", "N·m")));
        let _ = rot;
    }

    fn duty_power(
        &self,
        p: &egui::Painter,
        rect: Rect,
        m: &MotorGeo,
        s: &MState,
        rg: &Ranges,
        u_vol: &UnitSel,
        u_pwr: &UnitSel,
        u_tmp: &UnitSel,
        tc: Color32,
        weak: Color32,
        wall: Color32,
        dark: bool,
    ) {
        let p = &p.with_clip_rect(rect);
        let f_min = FontId::proportional(theme::FONT_MIN);
        let split_x = rect.left() + rect.width() * 0.48;

        // Left column: inverter duty (clipped so header never bleeds into right column)
        let left_clip = p.with_clip_rect(Rect::from_min_max(rect.min, Pos2::new(split_x - 4.0, rect.bottom())));
        let duty_hdr = if m.n_legs > 0 {
            if rect.width() < 260.0 {
                format!("duty ({})", fmt_unit(u_vol.v(s.vdc as f64), &u_vol.shown))
            } else {
                format!("inverter duty ({})", fmt_unit(u_vol.v(s.vdc as f64), &u_vol.shown))
            }
        } else {
            "open loop".to_string()
        };
        left_clip.text(rect.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, duty_hdr, f_min.clone(), weak);
        let top = rect.top() + 24.0;
        let bar_area_h = (rect.height() - 48.0).max(24.0);
        let left_w = (split_x - rect.left() - 12.0).max(40.0);
        let nl = m.n_legs.min(3);
        if nl > 0 {
            let gap_x = 8.0;
            let bw = ((left_w - gap_x * (nl as f32 + 1.0)) / nl as f32).clamp(14.0, 26.0);
            for j in 0..nl {
                let x = rect.left() + gap_x + (bw + gap_x) * j as f32;
                let bar = Rect::from_min_size(Pos2::new(x, top), Vec2::new(bw, bar_area_h));
                left_clip.rect_filled(bar, 2.0, tc.gamma_multiply(0.08));
                let d = s.duty[j].clamp(0.0, 1.0);
                left_clip.rect_filled(
                    Rect::from_min_max(Pos2::new(bar.left(), bar.bottom() - d * bar_area_h), bar.right_bottom()),
                    2.0,
                    phase_col(j, dark),
                );
                left_clip.line_segment(
                    [
                        Pos2::new(bar.left(), bar.bottom() - 0.5 * bar_area_h),
                        Pos2::new(bar.right(), bar.bottom() - 0.5 * bar_area_h),
                    ],
                    Stroke::new(1.0, wall.gamma_multiply(0.6)),
                );
                left_clip.text(
                    Pos2::new(bar.center().x, bar.bottom() + 2.0),
                    Align2::CENTER_TOP,
                    fmt2(d as f64),
                    f_min.clone(),
                    tc,
                );
            }
        }

        // Divider between left and right columns
        p.line_segment(
            [Pos2::new(split_x, rect.top() + 6.0), Pos2::new(split_x, rect.bottom() - 6.0)],
            Stroke::new(1.0, theme::border_subtle(dark)),
        );

        // Right column: power balance (clipped, bottom reserved for winding temperature)
        let right_clip = p.with_clip_rect(Rect::from_min_max(Pos2::new(split_x + 2.0, rect.top()), rect.max));
        let px = split_x + 6.0;
        right_clip.text(Pos2::new(px, rect.top() + 4.0), Align2::LEFT_TOP, "Power balance", f_min.clone(), weak);
        let pm = rg.p_max.max(1e-9);
        let rows = [
            ("elec", s.p_el, volt_line(dark)),
            ("mech", s.p_mech, amber_line(dark)),
            ("Cu loss", s.p_cu, theme::error(dark)),
        ];
        let temp_reserve = if s.temp.is_some() { 20.0 } else { 4.0 };
        let avail_rows_h = (rect.height() - 26.0 - temp_reserve).max(66.0);
        let row_pitch = (avail_rows_h / 3.0).clamp(22.0, 38.0);
        let bar_h = (row_pitch - 15.0).clamp(6.0, 14.0);
        let bw = (rect.right() - px - 8.0).max(32.0);
        for (i, (name, val, col)) in rows.iter().enumerate() {
            let y = rect.top() + 24.0 + row_pitch * i as f32;
            let zero = px + bw * 0.5;
            right_clip.rect_filled(
                Rect::from_min_size(Pos2::new(px, y), Vec2::new(bw, bar_h)),
                2.0,
                tc.gamma_multiply(0.08),
            );
            let x1 = zero + bw * 0.5 * (val / pm).clamp(-1.0, 1.0);
            right_clip.rect_filled(Rect::from_x_y_ranges(zero.min(x1)..=zero.max(x1), y..=y + bar_h), 2.0, *col);
            right_clip.text(
                Pos2::new(px, y + bar_h + 1.0),
                Align2::LEFT_TOP,
                format!("{name} {}", fmt_unit(u_pwr.v(*val as f64), &u_pwr.shown)),
                f_min.clone(),
                tc,
            );
        }
        if let Some(t) = s.temp {
            right_clip.text(
                Pos2::new(px, rect.bottom() - 4.0),
                Align2::LEFT_BOTTOM,
                format!("winding {}", fmt_unit(u_tmp.v(t as f64), &u_tmp.shown)),
                f_min,
                tc,
            );
        }
    }
}

/// Quantities of machine `mi`: speed and torque (the defaults), currents, voltages, flux, duty ratios,
/// DC link, powers, temperature and the controller references.
/// [`qtys`] with the recorded ones linked to their result channels.
fn linked_qtys(r: &CaseResult, circ: &omp::circuit::viz::CircuitViz, mi: usize, m: &MotorGeo) -> Vec<Qty> {
    let mut q = qtys(circ, mi, m);
    viewkit::link_channels(r, &m.comp, &mut q, &[("w", "speed (rpm)"), ("te", "electromagnetic torque")]);
    q
}

fn qtys(circ: &omp::circuit::viz::CircuitViz, mi: usize, m: &MotorGeo) -> Vec<Qty> {
    let dc = m.kind == "dcm";
    let ctrl = !m.ctrl.is_empty();
    let mut q = vec![
        Qty::new("w", "speed", "rpm").primary(),
        Qty::new("te", "electromagnetic torque", "N·m").primary(),
        Qty::new("tl", "load torque", "N·m"),
        Qty::new("th", "rotor angle", "rad"),
    ];
    if m.ctrl == "FOC" || m.ctrl == "DC drive" {
        q.push(Qty::new("w_ref", "speed reference", "rpm"));
    }
    if m.ctrl == "FOC" {
        q.push(Qty::new("t_ref", "torque reference", "N·m"));
    }
    if dc {
        q.push(Qty::new("ia", "armature current", "A"));
        q.push(Qty::new("v", "supply voltage", "V"));
        q.push(Qty::new("emf", "back-EMF", "V"));
        if ctrl {
            q.push(Qty::new("ia_ref", "armature current reference", "A"));
        }
    } else {
        q.push(Qty::new("th_e", "electrical angle", "rad"));
        for (k, n) in ["a", "b", "c"].iter().enumerate() {
            q.push(Qty::new(format!("i{k}"), format!("phase current {n}"), "A"));
        }
        for (k, n) in ["a", "b", "c"].iter().enumerate() {
            q.push(Qty::new(format!("v{k}"), format!("phase voltage {n}"), "V"));
        }
        q.push(Qty::new("is", "stator current |i|", "A"));
        if m.kind == "pmsm" {
            q.push(Qty::new("id", "current id", "A"));
            q.push(Qty::new("iq", "current iq", "A"));
            q.push(Qty::new("vd", "voltage vd", "V"));
            q.push(Qty::new("vq", "voltage vq", "V"));
            q.push(Qty::new("psi_d", "flux ψd", "Wb"));
            q.push(Qty::new("psi_q", "flux ψq", "Wb"));
            if ctrl {
                q.push(Qty::new("id_ref", "reference id*", "A"));
                q.push(Qty::new("iq_ref", "reference iq*", "A"));
            }
        } else {
            q.push(Qty::new("vs", "stator voltage |v|", "V"));
        }
        q.push(Qty::new("psi", "stator flux |ψ|", "Wb"));
        if m.kind == "im" {
            q.push(Qty::new("psir", "rotor flux |ψ_R|", "Wb"));
            q.push(Qty::new("fs", "stator frequency", "Hz"));
            q.push(Qty::new("slip", "slip", "-"));
        }
        q.push(Qty::new("pf", "power factor", "-"));
    }
    for k in 0..m.n_legs.min(3) {
        q.push(Qty::new(format!("d{k}"), format!("duty ratio leg {}", k + 1), "-"));
    }
    if m.n_legs > 0 {
        q.push(Qty::new("vdc", "DC link voltage", "V"));
    }
    if ctrl {
        q.push(Qty::new("m_idx", "modulation index", "-"));
        q.push(Qty::new("v_ratio", "voltage demand / limit", "-"));
        q.push(Qty::new("v_lim", "voltage limited", "-"));
        if m.ctrl != "V/Hz" {
            q.push(Qty::new("i_lim", "current limited", "-"));
        }
    }
    q.push(Qty::new("p_el", "electrical power", "W"));
    q.push(Qty::new("p_mech", "mechanical power", "W"));
    q.push(Qty::new("p_cu", "copper loss (total)", "W"));
    if m.kind == "im" {
        q.push(Qty::new("p_cu_s", "stator copper loss", "W"));
        q.push(Qty::new("p_cu_r", "rotor copper loss", "W"));
    }
    q.push(Qty::new("eta", "efficiency η", "%"));
    if circ.motor_frames.iter().any(|f| f.m.get(mi).is_some_and(|s| s.temp.is_some())) {
        q.push(Qty::new("temp", "winding temperature", "°C"));
    }
    let im_ac = m.kind == "im"
        && circ.motor_frames.iter().any(|f| {
            f.m.get(mi).is_some_and(|s| {
                (s.vabc[0] as f64).abs() > viewkit::NEAR_ZERO_TOL || (s.iabc[0] as f64).abs() > viewkit::NEAR_ZERO_TOL
            })
        });
    let im_fs_hint = if im_ac { 50.0 } else { 0.0 };
    for item in &mut q {
        let pts = mseries(circ, mi, &item.key, im_fs_hint);
        item.near_zero = viewkit::is_near_zero_iter(pts.iter().map(|p| p[1]));
    }
    q
}

/// Samples `[t, value]` of a quantity of [`qtys`] over the frames.
fn mseries(circ: &omp::circuit::viz::CircuitViz, mi: usize, key: &str, im_fs_est: f64) -> Vec<[f64; 2]> {
    let rpm = 30.0 / std::f64::consts::PI;
    let m = circ.machines.get(mi);
    let f = |s: &MState| -> Option<f64> {
        let h = |a: [f32; 2]| a[0].hypot(a[1]) as f64;
        Some(match key {
            "w" => s.w as f64 * rpm,
            "w_ref" => s.w_ref as f64 * rpm,
            "th" => s.th as f64,
            "th_e" => s.th_e as f64,
            "te" => s.te as f64,
            "tl" => s.tl as f64,
            "t_ref" => s.t_ref as f64,
            "ia" | "id" => s.idq[0] as f64,
            "iq" => s.idq[1] as f64,
            "ia_ref" | "id_ref" => s.idq_ref[0] as f64,
            "iq_ref" => s.idq_ref[1] as f64,
            "v" | "vd" => s.vdq[0] as f64,
            "emf" | "vq" => s.vdq[1] as f64,
            "i0" => s.iabc[0] as f64,
            "i1" => s.iabc[1] as f64,
            "i2" => s.iabc[2] as f64,
            "v0" => s.vabc[0] as f64,
            "v1" => s.vabc[1] as f64,
            "v2" => s.vabc[2] as f64,
            "is" => h(s.iab),
            "vs" => h(s.vdq),
            "psi" => h(s.psi),
            "psi_d" => s.psi[0] as f64,
            "psi_q" => s.psi[1] as f64,
            "psir" => h(s.psir),
            "fs" => {
                if s.f_s > 0.5 {
                    s.f_s as f64
                } else {
                    im_fs_est
                }
            }
            "slip" => {
                let fs = if s.f_s > 0.5 { s.f_s as f64 } else { im_fs_est };
                let ws = std::f64::consts::TAU * fs;
                let pp = m.map(|g| g.pp.max(1.0)).unwrap_or(1.0);
                if ws.abs() > 1e-6 { (ws - pp * s.w as f64) / ws } else { 0.0 }
            }
            "pf" => {
                let is_ = h(s.iab);
                let vs_ = h(s.vdq);
                let s_app = 1.5 * vs_ * is_;
                if s_app > 1e-6 { (s.p_el as f64 / s_app).clamp(-1.0, 1.0) } else { 0.0 }
            }
            "d0" => s.duty[0] as f64,
            "d1" => s.duty[1] as f64,
            "d2" => s.duty[2] as f64,
            "vdc" => s.vdc as f64,
            "m_idx" => s.m_idx as f64,
            "v_ratio" => s.v_ratio as f64,
            "v_lim" => {
                if s.v_ratio >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            "i_lim" => s.i_lim as f64,
            "p_el" => s.p_el as f64,
            "p_mech" => s.p_mech as f64,
            "p_cu" => s.p_cu as f64,
            "p_cu_s" => {
                let rs = m.map(|g| g.rs).unwrap_or(0.0);
                1.5 * rs * (s.iab[0] as f64 * s.iab[0] as f64 + s.iab[1] as f64 * s.iab[1] as f64)
            }
            "p_cu_r" => {
                let rs = m.map(|g| g.rs).unwrap_or(0.0);
                let ps = 1.5 * rs * (s.iab[0] as f64 * s.iab[0] as f64 + s.iab[1] as f64 * s.iab[1] as f64);
                (s.p_cu as f64 - ps).max(0.0)
            }
            "eta" => {
                let pe = s.p_el as f64;
                let pm = s.p_mech as f64;
                if pe > 1e-6 && pm >= 0.0 {
                    (pm / pe).clamp(0.0, 1.0) * 100.0
                } else if pm < -1e-6 && pe <= 0.0 {
                    ((-pe) / (-pm)).clamp(0.0, 1.0) * 100.0
                } else {
                    0.0
                }
            }
            "temp" => s.temp? as f64,
            _ => return None,
        })
    };
    circ.motor_frames
        .iter()
        .zip(&circ.frames)
        .filter_map(|(fr, c)| fr.m.get(mi).and_then(f).map(|v| [c.t, v]))
        .collect()
}

/// Run-wide extremes used for the scales of the diagrams.
struct Ranges {
    i_amp: f32,
    v_amp: f32,
    psi: f32,
    p_max: f32,
    w_min: f32,
    w_max: f32,
    t_min: f32,
    t_max: f32,
}

impl Ranges {
    fn new(m: &MotorGeo, st: &[&MState]) -> Ranges {
        let mut r = Ranges {
            i_amp: 1e-9,
            v_amp: 1e-9,
            psi: 1e-9,
            p_max: 1e-9,
            w_min: 0.0,
            w_max: 1e-6,
            t_min: 0.0,
            t_max: 1e-6,
        };
        for s in st {
            let i = if m.kind == "dcm" {
                s.idq[0].abs().max(s.idq_ref[0].abs())
            } else {
                s.iab[0].hypot(s.iab[1]).max(s.idq[0].hypot(s.idq[1])).max(s.idq_ref[0].hypot(s.idq_ref[1]))
            };
            r.i_amp = r.i_amp.max(i);
            r.v_amp = r.v_amp.max(if m.kind == "dcm" {
                s.vdq[0].abs().max(s.vdq[1].abs())
            } else {
                s.vdq[0].hypot(s.vdq[1])
            });
            r.psi = r.psi.max(s.psi[0].hypot(s.psi[1])).max(s.psir[0].hypot(s.psir[1]));
            r.p_max = r.p_max.max(max_abs([s.p_el, s.p_mech, s.p_cu].into_iter()));
            r.w_min = r.w_min.min(s.w);
            r.w_max = r.w_max.max(s.w);
            r.t_min = r.t_min.min(s.te.min(s.tl));
            r.t_max = r.t_max.max(s.te.max(s.tl));
        }
        r.i_amp = r.i_amp.max(m.i_max as f32 * if m.i_max > 0.0 { 1.0 } else { 0.0 });
        r.psi = r.psi.max(if m.kind == "pmsm" { m.psif as f32 } else { 0.0 });
        r
    }
}

pub fn has_data(r: &CaseResult) -> bool {
    r.circ.as_ref().is_some_and(|c| !c.machines.is_empty() && !c.motor_frames.is_empty())
}

pub fn times(r: &CaseResult) -> Vec<f64> {
    r.circ.as_ref().map(|c| c.frames.iter().map(|f| f.t).collect()).unwrap_or_default()
}

/// Filled annular sector (angles counter-clockwise from the +x axis, y up).
fn ring(p: &egui::Painter, c: Pos2, r0: f32, r1: f32, a0: f32, a1: f32, col: Color32) {
    let n = (((a1 - a0).abs() / TAU * 72.0).ceil() as usize).max(2);
    let mut mesh = Mesh::default();
    for i in 0..=n {
        let a = a0 + (a1 - a0) * i as f32 / n as f32;
        let d = Vec2::new(a.cos(), -a.sin());
        mesh.colored_vertex(c + d * r1, col);
        mesh.colored_vertex(c + d * r0, col);
        if i > 0 {
            let b = (2 * i) as u32;
            mesh.add_triangle(b - 2, b - 1, b);
            mesh.add_triangle(b - 1, b + 1, b);
        }
    }
    p.add(Shape::mesh(mesh));
}

fn domain_matches_motor(d: &omp::mag::viz::MagDomainViz, m: &MotorGeo) -> bool {
    let base = d.comp.strip_suffix(" (stator)").or_else(|| d.comp.strip_suffix(" (rotor)")).unwrap_or(&d.comp);
    base == m.comp
}

/// Overlays iso-A_z magnetic flux lines from the matching 2D planar FE domain onto the motor cross-section.
fn draw_fe_flux_overlay(p: &egui::Painter, c: Pos2, rad: f32, m: &MotorGeo, r: &CaseResult, k: usize, dark: bool) {
    let Some(mag) = &r.mag else { return };
    let planar: Vec<_> =
        mag.domains.iter().filter(|d| !d.axisymmetric && !d.frames.is_empty() && domain_matches_motor(d, m)).collect();
    if planar.is_empty() {
        return;
    }
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let mut core_lo = [f32::INFINITY; 2];
    let mut core_hi = [f32::NEG_INFINITY; 2];
    let mut alo = f32::INFINITY;
    let mut ahi = f32::NEG_INFINITY;
    for d in &planar {
        for (ei, tri) in d.tris.iter().enumerate() {
            let rid = d.elem_region.get(ei).copied().unwrap_or(0) as usize;
            let is_air = d.region_kinds.get(rid).copied() == Some(omp::mag::viz::MagRegionKind::Air);
            for &ni in tri {
                let pt = d.nodes[ni as usize];
                lo[0] = lo[0].min(pt[0]);
                lo[1] = lo[1].min(pt[1]);
                hi[0] = hi[0].max(pt[0]);
                hi[1] = hi[1].max(pt[1]);
                if !is_air {
                    core_lo[0] = core_lo[0].min(pt[0]);
                    core_lo[1] = core_lo[1].min(pt[1]);
                    core_hi[0] = core_hi[0].max(pt[0]);
                    core_hi[1] = core_hi[1].max(pt[1]);
                }
            }
        }
        if let Some(fr) = d.frames.get(k).or_else(|| d.frames.last()) {
            for &v in &fr.potential {
                if v.is_finite() {
                    alo = alo.min(v);
                    ahi = ahi.max(v);
                }
            }
        }
    }
    let (use_lo, use_hi) = if core_lo[0].is_finite() { (core_lo, core_hi) } else { (lo, hi) };
    if !use_lo[0].is_finite() || !alo.is_finite() || ahi - alo <= 1e-18 {
        return;
    }
    let cx = 0.5 * (use_lo[0] + use_hi[0]);
    let cy = 0.5 * (use_lo[1] + use_hi[1]);
    let r_max = 0.5 * (use_hi[0] - use_lo[0]).max(use_hi[1] - use_lo[1]);
    if r_max <= 1e-6 {
        return;
    }
    let scale = rad / r_max;
    let n_levels = 10usize;
    let levels: Vec<f32> = (1..=n_levels).map(|i| alo + (i as f32) * (ahi - alo) / ((n_levels + 1) as f32)).collect();
    let stroke = Stroke::new(1.0, cyan_line(dark).gamma_multiply(0.75));

    for d in &planar {
        let Some(fr) = d.frames.get(k).or_else(|| d.frames.last()) else { continue };
        if fr.potential.len() < d.nodes.len() {
            continue;
        }
        let is_rotor = d.comp.ends_with(" (rotor)");
        let (sn, cs) = (fr.rotor_angle as f32).sin_cos();
        let xform = |pt: [f32; 2]| -> Pos2 {
            let (lx, ly) = (pt[0] - cx, pt[1] - cy);
            let (wx, wy) =
                if is_rotor && fr.rotor_angle != 0.0 { (lx * cs - ly * sn, lx * sn + ly * cs) } else { (lx, ly) };
            c + Vec2::new(wx * scale, -wy * scale)
        };
        for tri in &d.tris {
            let n = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let v = [fr.potential[n[0]], fr.potential[n[1]], fr.potential[n[2]]];
            let vmin = v[0].min(v[1]).min(v[2]);
            let vmax = v[0].max(v[1]).max(v[2]);
            if vmax - vmin < 1e-20 {
                continue;
            }
            let pts = [xform(d.nodes[n[0]]), xform(d.nodes[n[1]]), xform(d.nodes[n[2]])];
            for &lv in &levels {
                if lv < vmin || lv > vmax {
                    continue;
                }
                let mut hits = [Pos2::ZERO; 2];
                let mut nh = 0usize;
                for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
                    let va = v[a] - lv;
                    let vb = v[b] - lv;
                    if (va <= 0.0 && vb > 0.0) || (va > 0.0 && vb <= 0.0) {
                        let den = v[b] - v[a];
                        if den.abs() > 1e-30 && nh < 2 {
                            let t = ((lv - v[a]) / den).clamp(0.0, 1.0);
                            hits[nh] =
                                Pos2::new(pts[a].x + t * (pts[b].x - pts[a].x), pts[a].y + t * (pts[b].y - pts[a].y));
                            nh += 1;
                        }
                    }
                }
                if nh == 2 {
                    p.line_segment([hits[0], hits[1]], stroke);
                }
            }
        }
    }
}
