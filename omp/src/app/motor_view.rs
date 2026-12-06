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

use super::icons::{self, views, Icon};
use super::viewkit::{self, arrow, max_abs, mix, rot, theme, QSel, Qty, StatRow, Trace};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, Vec2};
use omp::circuit::viz::{im_characteristic, MState, MotorGeo};
use super::viewkit::fmt2;
use omp::run::CaseResult;
use std::f32::consts::{PI, TAU};

const PHASE: [Color32; 3] = [Color32::from_rgb(235, 90, 85), Color32::from_rgb(80, 200, 115), Color32::from_rgb(95, 150, 245)];
const AMBER: Color32 = Color32::from_rgb(255, 190, 60);
const CYAN: Color32 = Color32::from_rgb(70, 200, 220);
const VOLT: Color32 = Color32::from_rgb(120, 150, 255);

pub struct MotorView {
    pub sel: usize,
    qs: QSel,
    pub trail: bool,
    pub vectors: bool,
    pub labels: bool,
    pub fe_flux: bool,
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
            im_fs_cache: std::collections::HashMap::new(),
        }
    }
}

impl MotorView {
    pub fn refit(&mut self) {
        self.sel = 0;
        self.qs.reset();
        self.im_fs_cache.clear();
    }

    pub fn refit_view(&mut self) {}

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
        ui.label(RichText::new("Machines").strong());
        if let Some(m) = c.machines.get(self.sel) {
            let qs = qtys(c, self.sel, m);
            self.qs.ensure_defaults(self.sel, &qs);
        }
        self.qs.track(Some(self.sel));
        self.qs.begin_tree(c.frames.len().max(r.time.len()));
        for (i, m) in c.machines.iter().enumerate() {
            let kind = match m.kind.as_str() {
                "pmsm" => "PMSM",
                "im" => "induction",
                _ => "DC",
            };
            let drive = if m.ctrl.is_empty() { String::new() } else { format!(", {}", m.ctrl) };
            if self.qs.node(ui, i, &format!("{} — {kind}{drive}", m.comp), self.sel == i, &|| qtys(c, i, m)) {
                self.sel = i;
            }
        }
        if let Some(ci) = self.qs.zero_section(ui) {
            self.sel = ci;
        }
        ui.separator();
        ui.label(RichText::new("Display").strong());
        ui.checkbox(&mut self.trail, "torque–speed trajectory").on_hover_text("Operating point history of the whole run (the part up to the shown frame is highlighted)");
        ui.checkbox(&mut self.vectors, "space vectors");
        ui.checkbox(&mut self.labels, "labels");
        if let Some(m) = c.machines.get(self.sel)
            && r.mag.as_ref().is_some_and(|mag| mag.domains.iter().any(|d| !d.axisymmetric && !d.frames.is_empty() && domain_matches_motor(d, m)))
        {
            ui.checkbox(&mut self.fe_flux, "flux lines (FE)")
                .on_hover_text("Overlay iso-potential magnetic flux lines from paired 2D FE domain");
        }
        ui.separator();
        if let Some(m) = c.machines.get(self.sel) {
            ui.label(RichText::new("Parameters").strong());
            let mut rows: Vec<(String, String)> = vec![];
            match m.kind.as_str() {
                "pmsm" => {
                    rows.push(("pole pairs".into(), fmt2(m.pp)));
                    rows.push(("R_s".into(), format!("{} Ω", fmt2(m.rs))));
                    rows.push(("L_d / L_q".into(), format!("{} / {} mH", fmt2(m.ld * 1e3), fmt2(m.lq * 1e3))));
                    rows.push(("ψ_f".into(), format!("{} Wb", fmt2(m.psif))));
                }
                "im" => {
                    rows.push(("pole pairs".into(), fmt2(m.pp)));
                    rows.push(("R_s / R_R".into(), format!("{} / {} Ω", fmt2(m.rs), fmt2(m.rr))));
                    rows.push(("L_σ / L_M".into(), format!("{} / {} mH", fmt2(m.lsgm * 1e3), fmt2(m.lm * 1e3))));
                }
                _ => {
                    rows.push(("R_a / L_a".into(), format!("{} Ω / {} mH", fmt2(m.rs), fmt2(m.la * 1e3))));
                    rows.push(("k".into(), format!("{} N·m/A", fmt2(m.psif))));
                }
            }
            rows.push(("rotor inertia".into(), format!("{} kg·m²", fmt2(m.j))));
            if !m.ctrl.is_empty() {
                rows.push(("controller".into(), format!("{} ({})", m.ctrl_comp, m.ctrl)));
            }
            if m.coupled {
                rows.push(("shaft".into(), "coupled to a Chrono shaft".into()));
            }
            egui::Grid::new("motor_params").num_columns(2).show(ui, |ui| {
                for (a, b) in rows {
                    ui.label(RichText::new(a).weak());
                    ui.label(b);
                    ui.end_row();
                }
            });
        }
        ui.separator();
        ui.label(RichText::new("Rotor angle, flux and current vectors turn with the simulated motion. Torque–speed: trajectory (orange), load torque (grey), torque limit (shaded) or the steady-state characteristic of the induction machine at the present stator frequency.").small().weak());
    }

    pub fn show(&mut self, ui: &mut egui::Ui, case: usize, r: &CaseResult, k: usize) {
        let Some(circ) = &r.circ else { return };
        if circ.machines.is_empty() || circ.motor_frames.is_empty() {
            ui.label(RichText::new("No machine states were stored for this run.").weak());
            return;
        }
        self.sel = self.sel.min(circ.machines.len() - 1);
        let mi = self.sel;
        let k = k.min(circ.motor_frames.len() - 1);
        let st: Vec<&MState> = circ.motor_frames.iter().filter_map(|f| f.m.get(mi)).collect();
        if st.is_empty() {
            return;
        }
        let times: Vec<f64> = circ.frames.iter().map(|f| f.t).collect();
        let m = &circ.machines[mi];
        let im_fs_est = if m.kind == "im" && st.iter().all(|s| s.f_s <= 0.5) {
            self.est_im_fs(case, mi, m, &st, &times)
        } else {
            0.0
        };
        let cur = st[k.min(st.len() - 1)];
        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = theme(dark);

        let bottom_h = (ui.available_height() * 0.34).clamp(150.0, 260.0);
        let top = ui.available_size() - Vec2::new(0.0, bottom_h + 6.0);
        let (resp, painter) = ui.allocate_painter(top.max(Vec2::new(300.0, 200.0)), Sense::hover());
        let rect = resp.rect;
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);
        let header = if r.kind == omp::model::StudyKind::Static {
            format!("{} · {} · DC operating point ({})", r.case_name, m.comp, if k == 0 { "initial" } else { "equilibrium" })
        } else {
            format!("{} · {} · t = {}", r.case_name, m.comp, viewkit::fmt_time(times.get(k).copied().unwrap_or(0.0)))
        };
        painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, header, FontId::proportional(13.0), tc);

        // layout of the panels
        let h = rect.height() - 34.0;
        let w_cs = h.min(rect.width() * 0.3);
        let cs = Rect::from_min_size(rect.left_top() + Vec2::new(6.0, 28.0), Vec2::new(w_cs, h));
        let w_dq = (h * 0.95).min(rect.width() * 0.26);
        let dq = Rect::from_min_size(cs.right_top() + Vec2::new(6.0, 0.0), Vec2::new(w_dq, h));
        let ts = Rect::from_min_max(dq.right_top() + Vec2::new(10.0, 0.0), Pos2::new(rect.right() - 10.0, rect.bottom() - 6.0));

        let ranges = Ranges::new(m, &st);
        self.cross_section(&painter, cs, m, cur, &ranges, tc, wall, dark);
        if self.fe_flux {
            draw_fe_flux_overlay(&painter, cs, m, r, k);
        }
        self.vector_diagram(&painter, dq, m, cur, &ranges, tc, wall, dark);
        let ts_plot = self.torque_speed(&painter, ts, m, &st, k, cur, &ranges, im_fs_est, tc, wall, dark);

        // Hover readouts on top diagrams
        if let Some(pos) = resp.hover_pos() {
            let rpm = 30.0 / PI;
            if cs.contains(pos) {
                let mut tip_txt = format!("{} · {} rpm\nθ_m = {}°", m.comp, fmt2((cur.w * rpm) as f64), fmt2(cur.th.to_degrees() as f64));
                if m.kind == "dcm" {
                    tip_txt += &format!("\nIa = {} A, Va = {} V\nEMF = {} V", fmt2(cur.idq[0] as f64), fmt2(cur.vdq[0] as f64), fmt2(cur.vdq[1] as f64));
                } else {
                    tip_txt += &format!(
                        "\nθ_e = {}°\nia = {} A, ib = {} A, ic = {} A\n|i| = {} A, |ψ| = {} Wb",
                        fmt2(cur.th_e.to_degrees() as f64),
                        fmt2(cur.iabc[0] as f64),
                        fmt2(cur.iabc[1] as f64),
                        fmt2(cur.iabc[2] as f64),
                        fmt2(cur.iab[0].hypot(cur.iab[1]) as f64),
                        fmt2(cur.psi[0].hypot(cur.psi[1]) as f64),
                    );
                }
                viewkit::tip(&painter, rect, pos, &tip_txt, dark);
            } else if dq.contains(pos) {
                let tip_txt = if m.kind == "dcm" {
                    let ri = m.rs as f32 * cur.idq[0];
                    let ldi = cur.vdq[0] - cur.vdq[1] - ri;
                    format!(
                        "Armature balance\nVa = {} V\nEMF = {} V\nR·i = {} V\nL·di/dt = {} V",
                        fmt2(cur.vdq[0] as f64),
                        fmt2(cur.vdq[1] as f64),
                        fmt2(ri as f64),
                        fmt2(ldi as f64),
                    )
                } else if m.kind == "pmsm" {
                    format!(
                        "Rotor dq frame\nid = {} A, iq = {} A\nvd = {} V, vq = {} V\nψd = {} Wb, ψq = {} Wb{}",
                        fmt2(cur.idq[0] as f64),
                        fmt2(cur.idq[1] as f64),
                        fmt2(cur.vdq[0] as f64),
                        fmt2(cur.vdq[1] as f64),
                        fmt2(cur.psi[0] as f64),
                        fmt2(cur.psi[1] as f64),
                        if !m.ctrl.is_empty() {
                            format!("\nid* = {} A, iq* = {} A", fmt2(cur.idq_ref[0] as f64), fmt2(cur.idq_ref[1] as f64))
                        } else {
                            String::new()
                        }
                    )
                } else {
                    format!(
                        "Stator αβ frame\niα = {} A, iβ = {} A\nvα = {} V, vβ = {} V\n|ψ_s| = {} Wb, |ψ_R| = {} Wb",
                        fmt2(cur.iab[0] as f64),
                        fmt2(cur.iab[1] as f64),
                        fmt2(cur.vdq[0] as f64),
                        fmt2(cur.vdq[1] as f64),
                        fmt2(cur.psi[0].hypot(cur.psi[1]) as f64),
                        fmt2(cur.psir[0].hypot(cur.psir[1]) as f64),
                    )
                };
                viewkit::tip(&painter, rect, pos, &tip_txt, dark);
            } else if let Some((plot_rect, xa, xb, ya, yb)) = ts_plot && plot_rect.contains(pos) {
                let w_ptr = xa + ((pos.x - plot_rect.left()) / plot_rect.width().max(1.0)) * (xb - xa);
                let t_ptr = yb - ((pos.y - plot_rect.top()) / plot_rect.height().max(1.0)) * (yb - ya);
                let mut tip_txt = format!("cursor: {} rpm, {} N·m\nnow: {} rpm, Te = {} N·m, TL = {} N·m", fmt2((w_ptr * rpm) as f64), fmt2(t_ptr as f64), fmt2((cur.w * rpm) as f64), fmt2(cur.te as f64), fmt2(cur.tl as f64));
                if let Some((idx, _)) = st.iter().enumerate().min_by(|(_, a), (_, b)| {
                    let sx = |w: f32| plot_rect.left() + (w - xa) / (xb - xa) * plot_rect.width();
                    let sy = |t: f32| plot_rect.bottom() - (t - ya) / (yb - ya) * plot_rect.height();
                    let da = (sx(a.w) - pos.x).hypot(sy(a.te) - pos.y);
                    let db = (sx(b.w) - pos.x).hypot(sy(b.te) - pos.y);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                }).filter(|(idx, s)| {
                    let sx = (s.w - xa) / (xb - xa) * plot_rect.width() + plot_rect.left();
                    let sy = plot_rect.bottom() - (s.te - ya) / (yb - ya) * plot_rect.height();
                    let _ = idx;
                    (sx - pos.x).hypot(sy - pos.y) < 16.0
                }) {
                    let s = st[idx];
                    let tj = times.get(idx).copied().unwrap_or(0.0);
                    tip_txt += &format!("\ntrace @ {}: {} rpm, {} N·m", viewkit::fmt_time(tj), fmt2((s.w * rpm) as f64), fmt2(s.te as f64));
                }
                viewkit::tip(&painter, rect, pos, &tip_txt, dark);
            }
        }

        // ------------------------------------------------------------ bottom: checked quantities, duties, power
        ui.add_space(6.0);
        let t_now = times.get(k).copied().unwrap_or(0.0);
        let items: Vec<(usize, String)> = self.qs.items().iter().filter(|(c, _)| *c < circ.machines.len()).cloned().collect();
        let fs_ests: Vec<f64> = circ.machines.iter().enumerate().map(|(i, mc)| {
            let sti: Vec<&MState> = circ.motor_frames.iter().filter_map(|f| f.m.get(i)).collect();
            if mc.kind == "im" && sti.iter().all(|s| s.f_s <= 0.5) {
                self.est_im_fs(case, i, mc, &sti, &times)
            } else {
                0.0
            }
        }).collect();
        let wl = (ui.available_width() * 0.26).clamp(220.0, 340.0);
        let wp = ui.available_width() - wl - 12.0;
        ui.horizontal_top(|ui| {
            ui.allocate_ui(Vec2::new(wp, bottom_h - 8.0), |ui| {
                if r.kind == omp::model::StudyKind::Static {
                    let rows: Vec<StatRow> = items
                        .iter()
                        .enumerate()
                        .filter_map(|(n, (ci, key))| {
                            let q = qtys(circ, *ci, &circ.machines[*ci]).into_iter().find(|q| &q.key == key)?;
                            Some(StatRow { label: format!("{}: {}", circ.machines[*ci].comp, q.name), unit: q.unit, vals: mseries(circ, *ci, key, fs_ests[*ci]).iter().map(|p| p[1]).collect(), color: viewkit::pal(n) })
                        })
                        .collect();
                    viewkit::static_panel(ui, "motor_static", &["initial", "equilibrium"], &rows, bottom_h - 12.0);
                } else {
                    let traces: Vec<Trace> = items
                        .iter()
                        .enumerate()
                        .filter_map(|(n, (ci, key))| {
                            let q = qtys(circ, *ci, &circ.machines[*ci]).into_iter().find(|q| &q.key == key)?;
                            Some(Trace { label: format!("{}: {}", circ.machines[*ci].comp, q.name), unit: q.unit, pts: mseries(circ, *ci, key, fs_ests[*ci]), color: viewkit::pal(n) })
                        })
                        .collect();
                    viewkit::trace_plots(ui, "motor_trace", &traces, ("time", "s"), Some(t_now), bottom_h - 12.0);
                }
            });
            // inverter duty and power balance
            let (resp, p) = ui.allocate_painter(Vec2::new(wl, bottom_h - 8.0), Sense::hover());
            p.rect_filled(resp.rect, CornerRadius::same(4), bg);
            self.duty_power(&p, resp.rect, m, cur, &ranges, tc, wall);
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn cross_section(&self, p: &egui::Painter, rect: Rect, m: &MotorGeo, s: &MState, rg: &Ranges, tc: Color32, wall: Color32, dark: bool) {
        let c = rect.center() + Vec2::new(0.0, 6.0);
        let rad = 0.5 * rect.size().min_elem() - 16.0;
        let iron = if dark { Color32::from_rgb(58, 64, 76) } else { Color32::from_rgb(196, 202, 214) };
        let iron2 = if dark { Color32::from_rgb(78, 86, 100) } else { Color32::from_rgb(170, 178, 194) };
        let pt = |a: f32, r: f32| -> Pos2 { c + Vec2::new(a.cos(), -a.sin()) * r };
        let rotor_mark = if dark { Color32::WHITE } else { Color32::from_rgb(25, 28, 36) };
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
            let col = PHASE[ph];
            let strength = (cur.abs() / imax).clamp(0.0, 1.0);
            ring(p, c, rad * 0.76, rad * 0.9, a - slot_half, a + slot_half, if dark { Color32::from_rgb(30, 33, 40) } else { Color32::from_rgb(230, 233, 240) });
            let q = pt(a, rad * 0.83);
            p.circle_filled(q, (rad * 0.055 * (12.0 / ns.max(12) as f32).sqrt()).max(2.5), mix(if dark { Color32::from_gray(70) } else { Color32::from_gray(190) }, col, 0.25 + 0.75 * strength));
            if strength > 0.12 {
                let d_sz = (rad * 0.028 * (12.0 / ns.max(12) as f32).sqrt()).max(1.6);
                if cur > 0.0 {
                    p.circle_filled(q, d_sz * 0.72, Color32::BLACK);
                } else {
                    p.line_segment([q - Vec2::splat(d_sz), q + Vec2::splat(d_sz)], Stroke::new(1.3, Color32::BLACK));
                    p.line_segment([q + Vec2::new(-d_sz, d_sz), q + Vec2::new(d_sz, -d_sz)], Stroke::new(1.3, Color32::BLACK));
                }
            }
            if self.labels && k % spp == 0 && k < 6 * spp {
                p.text(pt(a, rad * 0.96), Align2::CENTER_CENTER, slot_names[belt], FontId::proportional(9.5), tc.gamma_multiply(0.85));
            }
        }
        match m.kind.as_str() {
            "pmsm" => {
                // magnets rotate with the electrical angle / pole pairs
                let th = s.th_e / pp;
                ring(p, c, rad * 0.2, rad * 0.68, 0.0, TAU, iron2);
                let np = (2.0 * m.pp).round().max(2.0) as usize;
                for j in 0..np {
                    let a0 = th + TAU * j as f32 / np as f32 - PI / np as f32 * 0.85;
                    let a1 = a0 + TAU / np as f32 * 0.85;
                    ring(p, c, rad * 0.56, rad * 0.68, a0, a1, if j % 2 == 0 { Color32::from_rgb(214, 70, 70) } else { Color32::from_rgb(70, 110, 214) });
                }
                // d-axis
                arrow(p, pt(th, rad * 0.06), pt(th, rad * 0.62), rotor_mark, 1.6, 8.0);
                if self.labels {
                    p.text(pt(th, rad * 0.46) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, "d", FontId::proportional(11.0), rotor_mark);
                }
            }
            "im" => {
                ring(p, c, rad * 0.2, rad * 0.68, 0.0, TAU, iron2);
                let nb = 18;
                for j in 0..nb {
                    let a = s.th + TAU * (j as f32 + 0.5) / nb as f32;
                    p.circle_filled(pt(a, rad * 0.62), rad * 0.035, Color32::from_rgb(210, 170, 90));
                }
                // marker of the shaft position
                p.line_segment([pt(s.th, rad * 0.2), pt(s.th, rad * 0.5)], Stroke::new(2.0, rotor_mark));
            }
            _ => {
                // permanent-magnet field poles (fixed) and the armature
                ring(p, c, rad * 0.74, rad * 0.9, -0.7, 0.7, Color32::from_rgb(70, 110, 214));
                ring(p, c, rad * 0.74, rad * 0.9, PI - 0.7, PI + 0.7, Color32::from_rgb(214, 70, 70));
                if self.labels {
                    p.text(pt(0.0, rad * 0.82), Align2::CENTER_CENTER, "S", FontId::proportional(13.0), Color32::WHITE);
                    p.text(pt(PI, rad * 0.82), Align2::CENTER_CENTER, "N", FontId::proportional(13.0), Color32::WHITE);
                }
                ring(p, c, rad * 0.12, rad * 0.62, 0.0, TAU, iron2);
                let nb = 10;
                for j in 0..nb {
                    let a = s.th + TAU * (j as f32 + 0.5) / nb as f32;
                    let q = pt(a, rad * 0.54);
                    // commutation: the current under the N pole flows one way, under the S pole the other
                    let under_n = a.cos() < 0.0;
                    let cur = s.idq[0] * if under_n { 1.0 } else { -1.0 };
                    let strength = (cur.abs() / imax).clamp(0.0, 1.0);
                    p.circle_filled(q, rad * 0.05, mix(Color32::from_gray(90), AMBER, 0.2 + 0.8 * strength));
                    if strength > 0.1 {
                        if cur > 0.0 {
                            p.circle_filled(q, rad * 0.018, Color32::BLACK);
                        } else {
                            let d = rad * 0.024;
                            p.line_segment([q - Vec2::splat(d), q + Vec2::splat(d)], Stroke::new(1.2, Color32::BLACK));
                            p.line_segment([q + Vec2::new(-d, d), q + Vec2::new(d, -d)], Stroke::new(1.2, Color32::BLACK));
                        }
                    }
                }
                p.line_segment([pt(s.th, rad * 0.12), pt(s.th, rad * 0.4)], Stroke::new(2.0, rotor_mark));
            }
        }
        p.circle_filled(c, rad * 0.06, iron);
        // space vectors mapped into the mechanical rotor frame (electrical angle / pole pairs)
        if self.vectors && m.kind != "dcm" {
            let mech_angle = |vx: f32, vy: f32| -> f32 {
                let ae = vy.atan2(vx);
                (ae + ((s.th_e - ae) / TAU).round() * TAU) / pp
            };
            let iv = s.iab;
            let il = (iv[0].hypot(iv[1]) / imax).clamp(0.0, 1.2);
            if il > 0.02 {
                let a = mech_angle(iv[0], iv[1]);
                arrow(p, c, pt(a, rad * 0.7 * il.max(0.15)), AMBER, 2.6, 11.0);
            }
            // flux
            let psi = if m.kind == "pmsm" {
                let (sn, cs) = s.th_e.sin_cos();
                [cs * s.psi[0] - sn * s.psi[1], sn * s.psi[0] + cs * s.psi[1]]
            } else {
                s.psi
            };
            let fl = (psi[0].hypot(psi[1]) / rg.psi.max(1e-9)).clamp(0.0, 1.2);
            if fl > 0.02 {
                let a = mech_angle(psi[0], psi[1]);
                arrow(p, c, pt(a, rad * 0.5 * fl.max(0.15)), CYAN, 2.2, 9.0);
            }
        }
        let tcol = tc;
        let amber_txt = if dark { AMBER } else { Color32::from_rgb(175, 100, 10) };
        let cyan_txt = if dark { CYAN } else { Color32::from_rgb(15, 125, 150) };
        if self.labels {
            p.text(rect.left_top() + Vec2::new(4.0, 4.0), Align2::LEFT_TOP, "cross-section", FontId::proportional(11.0), tcol.gamma_multiply(0.8));
            let mut leg: Vec<(Icon, &str, Color32)> = vec![(views::DOT_CROSS, if m.kind == "dcm" { "armature conductor current (commutated)" } else { "conductor current (a red, b green, c blue)" }, Color32::from_gray(135))];
            if self.vectors && m.kind != "dcm" {
                leg.push((views::VECTOR, "stator current vector", amber_txt));
                leg.push((views::VECTOR, "flux linkage vector", cyan_txt));
            }
            for (i, (icon, t, col)) in leg.iter().enumerate() {
                let y = rect.bottom() - 4.0 - 13.0 * (leg.len() - 1 - i) as f32;
                icons::paint(p, Rect::from_center_size(Pos2::new(rect.left() + 10.0, y - 6.0), Vec2::splat(13.0)), *icon, *col);
                p.text(Pos2::new(rect.left() + 19.0, y), Align2::LEFT_BOTTOM, *t, FontId::proportional(10.0), *col);
            }
        }
        p.text(Pos2::new(rect.right() - 2.0, rect.top() + 4.0), Align2::RIGHT_TOP, format!("{} rpm", fmt2((s.w * 30.0 / PI) as f64)), FontId::proportional(12.0), tc);
    }

    #[allow(clippy::too_many_arguments)]
    fn vector_diagram(&self, p: &egui::Painter, rect: Rect, m: &MotorGeo, s: &MState, rg: &Ranges, tc: Color32, wall: Color32, dark: bool) {
        p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0, wall.gamma_multiply(0.35)), StrokeKind::Inside);
        let p = &p.with_clip_rect(rect);
        let c = rect.center() + Vec2::new(0.0, 8.0);
        let rad = 0.5 * rect.size().min_elem() - 22.0;
        let f10 = FontId::proportional(10.0);
        let amber_txt = if dark { AMBER } else { Color32::from_rgb(175, 100, 10) };
        let cyan_txt = if dark { CYAN } else { Color32::from_rgb(15, 125, 150) };
        let volt_txt = if dark { VOLT } else { Color32::from_rgb(45, 75, 195) };
        let green_txt = if dark { Color32::from_rgb(150, 220, 130) } else { Color32::from_rgb(35, 140, 60) };
        if m.kind == "dcm" {
            // armature circuit: v = R i + L di/dt + back-EMF
            p.text(rect.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, "armature voltage balance", FontId::proportional(11.0), tc.gamma_multiply(0.8));
            let vmax = rg.v_amp.max(1e-9);
            let (v, emf) = (s.vdq[0], s.vdq[1]);
            let ri = m.rs as f32 * s.idq[0];
            let ldi = v - emf - ri;
            let w = rect.width() - 40.0;
            let bar = |p: &egui::Painter, y: f32, val: f32, col: Color32, name: &str| {
                let x0 = rect.left() + 20.0 + w * 0.5;
                p.rect_filled(Rect::from_min_size(Pos2::new(rect.left() + 20.0, y), Vec2::new(w, 14.0)), 2.0, tc.gamma_multiply(0.08));
                let x1 = x0 + w * 0.5 * (val / vmax).clamp(-1.0, 1.0);
                p.rect_filled(Rect::from_x_y_ranges(x0.min(x1)..=x0.max(x1), y..=y + 14.0), 2.0, col);
                p.text(Pos2::new(rect.left() + 22.0, y + 16.0), Align2::LEFT_TOP, format!("{name} {} V", fmt2(val as f64)), f10.clone(), tc);
            };
            let y0 = rect.top() + 34.0;
            bar(p, y0, v, VOLT, "supply v");
            bar(p, y0 + 44.0, emf, Color32::from_rgb(235, 140, 70), "back-EMF k·ω");
            bar(p, y0 + 88.0, ri, Color32::from_rgb(220, 90, 90), "resistive drop R·i");
            bar(p, y0 + 132.0, ldi, CYAN, "inductive L·di/dt");
            return;
        }
        let pm = m.kind == "pmsm";
        p.text(rect.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, if pm { "dq vectors (rotor frame)" } else { "αβ vectors (stator frame)" }, FontId::proportional(11.0), tc.gamma_multiply(0.8));
        // axes
        let ax = wall.gamma_multiply(0.5);
        p.line_segment([c - Vec2::new(rad, 0.0), c + Vec2::new(rad, 0.0)], Stroke::new(1.0, ax));
        p.line_segment([c - Vec2::new(0.0, rad), c + Vec2::new(0.0, rad)], Stroke::new(1.0, ax));
        if self.labels {
            p.text(c + Vec2::new(rad + 2.0, 0.0), Align2::LEFT_CENTER, if pm { "d" } else { "α" }, f10.clone(), tc);
            p.text(c - Vec2::new(0.0, rad + 2.0), Align2::CENTER_BOTTOM, if pm { "q" } else { "β" }, f10.clone(), tc);
        }
        // current limit circle
        let ic = rg.i_amp.max(1e-9);
        if m.i_max > 0.0 {
            p.circle_stroke(c, rad * (m.i_max as f32 / ic).min(1.0), Stroke::new(1.0, AMBER.gamma_multiply(0.45)));
        }
        let to = |v: [f32; 2], scale: f32| -> Pos2 { c + Vec2::new(v[0], -v[1]) * (rad / scale.max(1e-9)) };
        let (i, v, psi) = if pm { (s.idq, s.vdq, s.psi) } else { (s.iab, [s.vdq[0], s.vdq[1]], s.psi) };
        // references
        if pm && !m.ctrl.is_empty() {
            let r = to(s.idq_ref, ic);
            p.circle_stroke(r, 5.0, Stroke::new(1.6, AMBER));
            p.line_segment([r - Vec2::new(3.5, 0.0), r + Vec2::new(3.5, 0.0)], Stroke::new(1.0, AMBER));
            p.line_segment([r - Vec2::new(0.0, 3.5), r + Vec2::new(0.0, 3.5)], Stroke::new(1.0, AMBER));
        }
        let vs = rg.v_amp.max(1e-9);
        arrow(p, c, to(psi, rg.psi), CYAN, 1.8, 8.0);
        arrow(p, c, to(v, vs), VOLT, 1.8, 8.0);
        arrow(p, c, to(i, ic), AMBER, 2.4, 9.0);
        if !pm {
            // rotor flux
            arrow(p, c, to(s.psir, rg.psi), Color32::from_rgb(150, 220, 130), 1.6, 7.0);
        }
        let mut y = rect.bottom() - 4.0 - 13.0 * if pm { 3.0 } else { 4.0 };
        let mut row = |t: String, col: Color32| {
            p.text(Pos2::new(rect.left() + 6.0, y), Align2::LEFT_TOP, t, f10.clone(), col);
            y += 13.0;
        };
        let nrm = |a: [f32; 2]| a[0].hypot(a[1]) as f64;
        if pm {
            row(format!("i  d {}  q {} A", fmt2(s.idq[0] as f64), fmt2(s.idq[1] as f64)), amber_txt);
            row(format!("v  d {}  q {} V", fmt2(s.vdq[0] as f64), fmt2(s.vdq[1] as f64)), volt_txt);
            row(format!("ψ  d {}  q {} Wb", fmt2(s.psi[0] as f64), fmt2(s.psi[1] as f64)), cyan_txt);
        } else {
            row(format!("|i| {} A", fmt2(nrm(s.iab))), amber_txt);
            row(format!("|v| {} V", fmt2(nrm([s.vdq[0], s.vdq[1]]))), volt_txt);
            row(format!("|ψ_s| {} Wb", fmt2(nrm(s.psi))), cyan_txt);
            row(format!("|ψ_R| {} Wb", fmt2(nrm(s.psir))), green_txt);
        }
        if pm && !m.ctrl.is_empty() {
            let r = p.text(rect.right_top() + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP, "reference i*", f10, amber_txt);
            icons::paint(p, Rect::from_center_size(Pos2::new(r.left() - 8.0, r.center().y), Vec2::splat(12.0)), views::TARGET, amber_txt);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn torque_speed(&self, p: &egui::Painter, rect: Rect, m: &MotorGeo, st: &[&MState], k: usize, cur: &MState, rg: &Ranges, im_fs_est: f64, tc: Color32, wall: Color32, dark: bool) -> Option<(Rect, f32, f32, f32, f32)> {
        let rpm = 30.0 / PI;
        let plot = Rect::from_min_max(rect.min + Vec2::new(54.0, 30.0), rect.max - Vec2::new(10.0, 34.0));
        if plot.width() < 20.0 || plot.height() < 20.0 {
            return None;
        }
        // steady-state characteristic of an induction machine at the present (or grid-estimated) stator frequency
        let mut ch: Vec<[f32; 2]> = vec![];
        let mut ch_label = String::new();
        let fs = if cur.f_s > 0.5 { cur.f_s as f64 } else { im_fs_est };
        if m.kind == "im" && fs > 0.5 {
            let v = cur.vdq[0].hypot(cur.vdq[1]) as f64;
            if v > 1e-3 {
                let ws = std::f64::consts::TAU * fs;
                ch = im_characteristic(m, ws, v, (ws / m.pp.max(1.0)).abs().max(1.0));
                ch_label = format!("steady state at f = {} Hz, |v| = {} V", fmt2(fs), fmt2(v));
            }
        }
        // the run sets the ranges; the limit only adds its peak torque (the curve is clipped)
        let (mut x0, mut x1, mut y0, mut y1) = (rg.w_min * 1.3, rg.w_max * 1.3, rg.t_min, rg.t_max);
        if let Some(q) = m.limit.first() {
            y1 = y1.max(q[1]);
            if m.kind == "dcm" || m.kind == "pmsm" {
                y0 = y0.min(-q[1]);
            }
        }
        if m.kind == "dcm" || (m.kind == "pmsm" && rg.w_min < -1e-3) {
            x0 = x0.min(-x1);
        }
        for q in ch.iter() {
            y1 = y1.max(q[1].min(3.0 * rg.t_max.max(1e-3)));
            y0 = y0.min(q[1].max(3.0 * rg.t_min.min(-1e-3)));
        }
        let pad = |a: f32, b: f32| {
            let d = (b - a).max(1e-6);
            (a - 0.06 * d, b + 0.06 * d)
        };
        x0 = x0.min(0.0);
        y0 = y0.min(0.0);
        x1 = x1.max(1e-6);
        y1 = y1.max(1e-6);
        let (xa, xb) = pad(x0, x1);
        let (ya, yb) = pad(y0, y1);
        let sx = |w: f32| plot.left() + (w - xa) / (xb - xa) * plot.width();
        let sy = |t: f32| plot.bottom() - (t - ya) / (yb - ya) * plot.height();
        p.rect_filled(plot, 2.0, if dark { Color32::from_rgb(18, 20, 24) } else { Color32::WHITE });
        let clip = p.with_clip_rect(plot);
        // grid and axes (speed in rpm)
        let ticks = |lo: f32, hi: f32, n: usize| -> Vec<f32> {
            let span = hi - lo;
            let raw = span / n as f32;
            let mag = 10f32.powf(raw.log10().floor());
            let step = [1.0, 2.0, 5.0, 10.0].iter().map(|f| f * mag).find(|s| *s >= raw).unwrap_or(mag * 10.0);
            let mut v = (lo / step).ceil() * step;
            let mut out = vec![];
            while v <= hi && out.len() < 40 {
                out.push(v);
                v += step;
            }
            out
        };
        let f10 = FontId::proportional(10.0);
        for t in ticks(xa * rpm, xb * rpm, 6) {
            let x = sx(t / rpm);
            clip.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(1.0, wall.gamma_multiply(if t.abs() < 1e-6 { 0.7 } else { 0.18 })));
            p.text(Pos2::new(x, plot.bottom() + 3.0), Align2::CENTER_TOP, fmt2(t as f64), f10.clone(), tc);
        }
        for t in ticks(ya, yb, 5) {
            let y = sy(t);
            clip.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0, wall.gamma_multiply(if t.abs() < 1e-6 { 0.7 } else { 0.18 })));
            p.text(Pos2::new(plot.left() - 4.0, y), Align2::RIGHT_CENTER, fmt2(t as f64), f10.clone(), tc);
        }
        p.text(Pos2::new(plot.center().x, rect.bottom() - 2.0), Align2::CENTER_BOTTOM, "speed [rpm]", FontId::proportional(11.0), tc);
        p.text(rect.left_top() + Vec2::new(2.0, 4.0), Align2::LEFT_TOP, "torque–speed plane  (torque [N·m])", FontId::proportional(11.0), tc.gamma_multiply(0.8));
        // limit region
        if m.limit.len() >= 2 {
            let up: Vec<Pos2> = m.limit.iter().map(|q| Pos2::new(sx(q[0]), sy(q[1]))).collect();
            let sym = m.kind == "dcm" || m.kind == "pmsm";
            let lim_col = Color32::from_rgb(235, 90, 85);
            let z0 = sy(0.0);
            let zx = sx(0.0);
            // shaded interior (between the curve and the axis), one polygon per segment pair
            for w in up.windows(2) {
                let (a, b) = (w[0], w[1]);
                clip.add(Shape::convex_polygon(vec![a, b, Pos2::new(b.x, z0), Pos2::new(a.x, z0)], lim_col.gamma_multiply(0.07), Stroke::NONE));
                if sym {
                    let (a2, b2) = (Pos2::new(a.x, 2.0 * z0 - a.y), Pos2::new(b.x, 2.0 * z0 - b.y));
                    clip.add(Shape::convex_polygon(vec![a2, b2, Pos2::new(b.x, z0), Pos2::new(a.x, z0)], lim_col.gamma_multiply(0.07), Stroke::NONE));
                    let (na, nb) = (Pos2::new(2.0 * zx - a.x, a.y), Pos2::new(2.0 * zx - b.x, b.y));
                    clip.add(Shape::convex_polygon(vec![nb, na, Pos2::new(na.x, z0), Pos2::new(nb.x, z0)], lim_col.gamma_multiply(0.05), Stroke::NONE));
                    let (na2, nb2) = (Pos2::new(2.0 * zx - a.x, 2.0 * z0 - a.y), Pos2::new(2.0 * zx - b.x, 2.0 * z0 - b.y));
                    clip.add(Shape::convex_polygon(vec![nb2, na2, Pos2::new(na2.x, z0), Pos2::new(nb2.x, z0)], lim_col.gamma_multiply(0.05), Stroke::NONE));
                }
            }
            clip.add(Shape::line(up.clone(), Stroke::new(1.6, lim_col)));
            if sym {
                clip.add(Shape::line(up.iter().map(|q| Pos2::new(q.x, 2.0 * z0 - q.y)).collect(), Stroke::new(1.6, lim_col)));
                // mirrored to the negative speeds (4-quadrant envelope)
                clip.add(Shape::line(up.iter().map(|q| Pos2::new(2.0 * zx - q.x, q.y)).collect(), Stroke::new(1.2, lim_col.gamma_multiply(0.7))));
                clip.add(Shape::line(up.iter().map(|q| Pos2::new(2.0 * zx - q.x, 2.0 * z0 - q.y)).collect(), Stroke::new(1.2, lim_col.gamma_multiply(0.7))));
            }
            p.text(plot.right_top() + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP, &m.limit_label, f10.clone(), lim_col);
        }
        if ch.len() >= 2 {
            let pts: Vec<Pos2> = ch.iter().map(|q| Pos2::new(sx(q[0]), sy(q[1]))).collect();
            let ch_col = if dark { Color32::from_rgb(150, 220, 130) } else { Color32::from_rgb(35, 140, 60) };
            clip.add(Shape::line(pts, Stroke::new(1.8, ch_col)));
            p.text(plot.right_top() + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP, &ch_label, f10.clone(), ch_col);
        }
        // load torque (purple) and electromagnetic torque (orange) over the speed
        let load_col = if dark { Color32::from_rgb(180, 120, 220) } else { Color32::from_rgb(135, 65, 175) };
        let amber_txt = if dark { AMBER } else { Color32::from_rgb(185, 105, 10) };
        let n = st.len();
        if self.trail {
            let load: Vec<Pos2> = st.iter().map(|s| Pos2::new(sx(s.w), sy(s.tl))).collect();
            clip.add(Shape::line(load, Stroke::new(1.2, load_col.gamma_multiply(0.7))));
            let full: Vec<Pos2> = st.iter().map(|s| Pos2::new(sx(s.w), sy(s.te))).collect();
            clip.add(Shape::line(full, Stroke::new(1.0, AMBER.gamma_multiply(0.3))));
            // up to the shown frame, brighter toward the present
            let k0 = k.min(n - 1);
            let m_seg = 60.min(k0);
            for j in 0..m_seg {
                let (a, b) = (k0 - m_seg + j, k0 - m_seg + j + 1);
                let al = (j + 1) as f32 / m_seg as f32;
                clip.line_segment([Pos2::new(sx(st[a].w), sy(st[a].te)), Pos2::new(sx(st[b].w), sy(st[b].te))], Stroke::new(2.4, AMBER.gamma_multiply(0.25 + 0.75 * al)));
            }
        }
        let pp = Pos2::new(sx(cur.w), sy(cur.te));
        let ring_col = if dark { Color32::WHITE } else { Color32::from_rgb(28, 32, 40) };
        clip.circle(pp, 6.0, AMBER, Stroke::new(1.5, ring_col));
        clip.circle_filled(Pos2::new(sx(cur.w), sy(cur.tl)), 3.5, load_col);
        // legend
        let lg = [("operating point (torque)", amber_txt), ("load torque", load_col)];
        for (i, (t, col)) in lg.iter().enumerate() {
            let y = plot.top() + 4.0 + 13.0 * i as f32;
            p.circle_filled(Pos2::new(plot.left() + 10.0, y + 6.0), 3.0, *col);
            p.text(Pos2::new(plot.left() + 18.0, y), Align2::LEFT_TOP, *t, f10.clone(), *col);
        }
        p.text(Pos2::new(plot.left() + 6.0, plot.bottom() - 4.0), Align2::LEFT_BOTTOM, format!("now: {} rpm, {} N·m (load {} N·m)", fmt2((cur.w * rpm) as f64), fmt2(cur.te as f64), fmt2(cur.tl as f64)), f10, tc);
        let _ = rot;
        Some((plot, xa, xb, ya, yb))
    }

    #[allow(clippy::too_many_arguments)]
    fn duty_power(&self, p: &egui::Painter, rect: Rect, m: &MotorGeo, s: &MState, rg: &Ranges, tc: Color32, wall: Color32) {
        let p = &p.with_clip_rect(rect);
        let f10 = FontId::proportional(10.0);
        p.text(rect.left_top() + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, if m.n_legs > 0 { format!("inverter duty (V_dc {} V)", fmt2(s.vdc as f64)) } else { "inverter (open loop)".to_string() }, FontId::proportional(11.0), tc.gamma_multiply(0.8));
        let top = rect.top() + 24.0;
        let h = rect.height() - 56.0;
        let half = rect.width() * 0.46;
        let nl = m.n_legs.min(3);
        for j in 0..nl {
            let bw = (half / 4.5).min(26.0);
            let x = rect.left() + 14.0 + (bw + 10.0) * j as f32;
            let bar = Rect::from_min_size(Pos2::new(x, top), Vec2::new(bw, h));
            p.rect_filled(bar, 2.0, tc.gamma_multiply(0.08));
            let d = s.duty[j].clamp(0.0, 1.0);
            p.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), bar.bottom() - d * h), bar.right_bottom()), 2.0, PHASE[j]);
            p.line_segment([Pos2::new(bar.left(), bar.bottom() - 0.5 * h), Pos2::new(bar.right(), bar.bottom() - 0.5 * h)], Stroke::new(1.0, wall.gamma_multiply(0.6)));
            p.text(Pos2::new(bar.center().x, bar.bottom() + 2.0), Align2::CENTER_TOP, fmt2(d as f64).to_string(), f10.clone(), tc);
        }
        // power balance bars: electrical in, copper loss, mechanical out
        let px = rect.left() + rect.width() * 0.5;
        p.text(Pos2::new(px + 6.0, rect.top() + 4.0), Align2::LEFT_TOP, "power balance", FontId::proportional(11.0), tc.gamma_multiply(0.8));
        let pm = rg.p_max.max(1e-9);
        let rows = [("electrical", s.p_el, VOLT), ("mechanical", s.p_mech, AMBER), ("copper loss", s.p_cu, Color32::from_rgb(235, 100, 85))];
        let bw = rect.right() - px - 14.0;
        for (i, (name, val, col)) in rows.iter().enumerate() {
            let y = rect.top() + 28.0 + 38.0 * i as f32;
            let zero = px + 6.0 + bw * 0.5;
            p.rect_filled(Rect::from_min_size(Pos2::new(px + 6.0, y), Vec2::new(bw, 14.0)), 2.0, tc.gamma_multiply(0.08));
            let x1 = zero + bw * 0.5 * (val / pm).clamp(-1.0, 1.0);
            p.rect_filled(Rect::from_x_y_ranges(zero.min(x1)..=zero.max(x1), y..=y + 14.0), 2.0, *col);
            p.text(Pos2::new(px + 6.0, y + 16.0), Align2::LEFT_TOP, format!("{name} {} W", fmt2(*val as f64)), f10.clone(), tc);
        }
        if let Some(t) = s.temp {
            p.text(Pos2::new(px + 6.0, rect.bottom() - 2.0), Align2::LEFT_BOTTOM, format!("winding {} °C", fmt2(t as f64)), f10, tc);
        }
    }
}

/// Quantities of machine `mi`: speed and torque (the defaults), currents, voltages, flux, duty ratios,
/// DC link, powers, temperature and the controller references.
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
        && circ.motor_frames.iter().any(|f| f.m.get(mi).is_some_and(|s| (s.vabc[0] as f64).abs() > viewkit::NEAR_ZERO_TOL || (s.iabc[0] as f64).abs() > viewkit::NEAR_ZERO_TOL));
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
            "fs" => if s.f_s > 0.5 { s.f_s as f64 } else { im_fs_est },
            "slip" => {
                let fs = if s.f_s > 0.5 { s.f_s as f64 } else { im_fs_est };
                let ws = std::f64::consts::TAU * fs;
                let pp = m.map(|g| g.pp.max(1.0)).unwrap_or(1.0);
                if ws.abs() > 1e-6 {
                    (ws - pp * s.w as f64) / ws
                } else {
                    0.0
                }
            }
            "pf" => {
                let is_ = h(s.iab);
                let vs_ = h(s.vdq);
                let s_app = 1.5 * vs_ * is_;
                if s_app > 1e-6 {
                    (s.p_el as f64 / s_app).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            }
            "d0" => s.duty[0] as f64,
            "d1" => s.duty[1] as f64,
            "d2" => s.duty[2] as f64,
            "vdc" => s.vdc as f64,
            "m_idx" => s.m_idx as f64,
            "v_ratio" => s.v_ratio as f64,
            "v_lim" => if s.v_ratio >= 1.0 { 1.0 } else { 0.0 },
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
    circ.motor_frames.iter().zip(&circ.frames).filter_map(|(fr, c)| fr.m.get(mi).and_then(f).map(|v| [c.t, v])).collect()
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
        let mut r = Ranges { i_amp: 1e-9, v_amp: 1e-9, psi: 1e-9, p_max: 1e-9, w_min: 0.0, w_max: 1e-6, t_min: 0.0, t_max: 1e-6 };
        for s in st {
            let i = if m.kind == "dcm" {
                s.idq[0].abs().max(s.idq_ref[0].abs())
            } else {
                s.iab[0]
                    .hypot(s.iab[1])
                    .max(s.idq[0].hypot(s.idq[1]))
                    .max(s.idq_ref[0].hypot(s.idq_ref[1]))
            };
            r.i_amp = r.i_amp.max(i);
            r.v_amp = r.v_amp.max(if m.kind == "dcm" { s.vdq[0].abs().max(s.vdq[1].abs()) } else { s.vdq[0].hypot(s.vdq[1]) });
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
fn draw_fe_flux_overlay(p: &egui::Painter, rect: Rect, m: &MotorGeo, r: &CaseResult, k: usize) {
    let Some(mag) = &r.mag else { return };
    let planar: Vec<_> = mag
        .domains
        .iter()
        .filter(|d| !d.axisymmetric && !d.frames.is_empty() && domain_matches_motor(d, m))
        .collect();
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
    let c = rect.center() + Vec2::new(0.0, 6.0);
    let rad = 0.5 * rect.size().min_elem() - 16.0;
    let scale = rad / r_max;
    let n_levels = 10usize;
    let levels: Vec<f32> = (1..=n_levels).map(|i| alo + (i as f32) * (ahi - alo) / ((n_levels + 1) as f32)).collect();
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(90, 225, 240, 170));

    for d in &planar {
        let Some(fr) = d.frames.get(k).or_else(|| d.frames.last()) else { continue };
        if fr.potential.len() < d.nodes.len() {
            continue;
        }
        let is_rotor = d.comp.ends_with(" (rotor)");
        let (sn, cs) = (fr.rotor_angle as f32).sin_cos();
        let xform = |pt: [f32; 2]| -> Pos2 {
            let (lx, ly) = (pt[0] - cx, pt[1] - cy);
            let (wx, wy) = if is_rotor && fr.rotor_angle != 0.0 {
                (lx * cs - ly * sn, lx * sn + ly * cs)
            } else {
                (lx, ly)
            };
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
                            hits[nh] = Pos2::new(pts[a].x + t * (pts[b].x - pts[a].x), pts[a].y + t * (pts[b].y - pts[a].y));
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
