//! 3D animation, playback bar, force/moment arrows, harmonic response, and mode-shape animation.

use super::anim_export;
use super::state::*;
use crate::app::icons::{self, ui, views};
use crate::app::view3d::{DrawOpts, Field};
use crate::app::viewkit::{self, UnitSel};
use eframe::egui::{self, Color32, RichText};
use omp::model::StudyKind;
use omp::run::{CaseResult, Snapshot};

pub(super) fn force_col(dark: bool) -> Color32 {
    crate::app::theme::series_line(1, dark)
}
pub(super) fn contact_col(dark: bool) -> Color32 {
    crate::app::theme::series_line(2, dark)
}
pub(super) fn moment_col(dark: bool) -> Color32 {
    crate::app::theme::series_line(3, dark)
}
pub(super) fn force_text_col(dark: bool) -> Color32 {
    crate::app::theme::series_text(1, dark)
}
pub(super) fn contact_text_col(dark: bool) -> Color32 {
    crate::app::theme::series_text(2, dark)
}
pub(super) fn moment_text_col(dark: bool) -> Color32 {
    crate::app::theme::series_text(3, dark)
}

impl ResultsView {
    /// Camera controls of the 3D views (everything else is in the tree on the left).
    pub(super) fn anim_controls(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        ui.horizontal_wrapped(|ui| {
            self.anim_controls_inline(ui, results);
        });
    }

    pub(super) fn anim_controls_inline(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        if let Some(r) = results.get(self.anim_case.min(results.len() - 1)) {
            self.view.follow_menu(ui, "anim_follow", &r.visuals);
        }
        if ui.button("Fit").on_hover_text("Fit the camera to the model").clicked() {
            self.view.fitted = false;
        }
    }

    /// Force / moment / contact arrows of a frame: (point, vector [m], color, moment). The
    /// automatic scale is taken over the run frames (or `override_frame` for synthetic harmonic amplitudes).
    pub(super) fn arrows(
        &self,
        r: &CaseResult,
        snap: &Snapshot,
        override_frame: Option<&Snapshot>,
        dark: bool,
    ) -> (Vec<([f64; 3], [f64; 3], Color32, bool)>, String) {
        let f = &self.forces;
        let pick = |v: [f32; 3]| -> [f64; 3] {
            match f.component {
                1 => [v[0] as f64, 0.0, 0.0],
                2 => [0.0, v[1] as f64, 0.0],
                3 => [0.0, 0.0, v[2] as f64],
                _ => [v[0] as f64, v[1] as f64, v[2] as f64],
            }
        };
        let is_contact = |a: &omp::assemble::ArrowMeta| matches!(a.src, omp::assemble::ArrowSrc::Contact(_));
        let shown = |a: &omp::assemble::ArrowMeta| {
            !f.hidden.contains(&a.name) && if is_contact(a) { f.contacts } else { f.forces || f.moments }
        };
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // automatic scales from the largest vectors of the whole run: reaction forces, reaction
        // moments and contact forces separately (their magnitudes differ by orders of magnitude);
        // kept while the run and the vector settings stay the same
        let n_frames = if override_frame.is_some() { 1 } else { r.frame_count() };
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (r.store_key(), n_frames, r.arrows.len(), f.component, f.forces, f.moments, f.contacts, &f.hidden)
                .hash(&mut h);
            h.finish()
        };
        let cached =
            self.arrow_max.get().filter(|(k, _)| *k == key && override_frame.is_none() && n_frames > 1).map(|x| x.1);
        let (mut fmax, mut mmax, mut cmax) = cached.unwrap_or((0.0f64, 0.0f64, 0.0f64));
        let mut accum_frame = |fr: &Snapshot| {
            for (a, v) in r.arrows.iter().zip(&fr.arrows) {
                if !shown(a) {
                    continue;
                }
                let m = norm(pick([v[3], v[4], v[5]]));
                if is_contact(a) {
                    cmax = cmax.max(norm(pick([v[0], v[1], v[2]])));
                    mmax = mmax.max(m);
                } else {
                    fmax = fmax.max(norm(pick([v[0], v[1], v[2]])));
                    mmax = mmax.max(m);
                }
            }
            if f.contacts {
                for c in &fr.contacts {
                    cmax = cmax.max(norm(pick([c[3], c[4], c[5]])));
                }
            }
        };
        if let Some(fr) = override_frame {
            accum_frame(fr);
        } else if cached.is_none() {
            if !r.frames.is_empty() {
                for fr in &r.frames {
                    accum_frame(fr);
                }
            } else if n_frames > 0 {
                // Bounded sample over disk-backed frames so auto-scaling stays O(1) in cache footprint.
                let stride = (n_frames / 64).max(1);
                let mut idx = 0usize;
                while idx < n_frames {
                    if let Some(fr) = r.frame_at(idx) {
                        accum_frame(&fr);
                    }
                    idx += stride;
                }
                if (n_frames - 1) % stride != 0
                    && let Some(fr) = r.frame_at(n_frames - 1)
                {
                    accum_frame(&fr);
                }
            }
        }
        if cached.is_none() && override_frame.is_none() && n_frames > 1 {
            self.arrow_max.set(Some((key, (fmax, mmax, cmax))));
        }
        let len = 0.25 * r.size.max(1e-3) * f.factor as f64;
        let auto = |m: f64| if m > 0.0 { len / m } else { 0.0 };
        let (sf, sm, sc) = if f.auto { (auto(fmax), auto(mmax), auto(cmax)) } else { (f.manual, f.manual, f.manual) };
        let fc = force_col(dark);
        let mc = moment_col(dark);
        let cc = contact_col(dark);
        let mut out = vec![];
        for (a, v) in r.arrows.iter().zip(&snap.arrows) {
            if !shown(a) {
                continue;
            }
            let p = crate::app::view3d::anchor_point(&a.at, snap);
            let contact = is_contact(a);
            if f.forces && !contact || contact {
                let fv = pick([v[0], v[1], v[2]]);
                let top = if contact { cmax } else { fmax };
                if norm(fv) > 1e-9 * top.max(1e-30) {
                    out.push((p, fv.map(|x| x * if contact { sc } else { sf }), if contact { cc } else { fc }, false));
                }
            }
            if f.moments {
                let mv = pick([v[3], v[4], v[5]]);
                if norm(mv) > 1e-9 * mmax.max(1e-30) {
                    out.push((p, mv.map(|x| x * sm), mc, true));
                }
            }
        }
        if f.contacts {
            for c in &snap.contacts {
                let cv = pick([c[3], c[4], c[5]]);
                if norm(cv) > 1e-9 * cmax.max(1e-30) {
                    out.push(([c[0] as f64, c[1] as f64, c[2] as f64], cv.map(|x| x * sc), cc, false));
                }
            }
        }
        let comp = ["", " (x)", " (y)", " (z)"][f.component];
        let mut parts = vec![];
        if f.forces && fmax > 0.0 {
            parts.push(format!("max force {} N", viewkit::fmt2(fmax)));
        }
        if f.moments && mmax > 0.0 {
            parts.push(format!("max moment {} N·m", viewkit::fmt2(mmax)));
        }
        if f.contacts && cmax > 0.0 {
            parts.push(format!("max contact force {} N", viewkit::fmt2(cmax)));
        }
        let legend =
            if f.auto && !parts.is_empty() { format!("vectors{comp}: {}", parts.join(", ")) } else { String::new() };
        (out, legend)
    }

    pub(super) fn animation(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        let has_m3d = omp::mag::viz::has_mag3d_frames(&r.mag_3d);
        let has_mag_ov = crate::app::mag3d::MagOverlay3d::has_data(r.mag.as_ref(), r.mag_3d.as_ref());
        let n_frames = r.frame_count();
        if (n_frames == 0 && !has_m3d && !has_mag_ov)
            || (r.visuals.is_empty()
                && !crate::app::cfd3d::has_data(r)
                && !crate::app::nozzle_view::has_data(r)
                && !has_m3d
                && !has_mag_ov)
        {
            ui.label(RichText::new("This model has no 3D geometry (0D power-train models are shown as plots).").weak());
            return;
        }
        if self.harmonic_mode(r) {
            self.harmonic_animation(ui, results);
            return;
        }
        self.export.render_ok = true;
        self.export.view_3d = true;
        let mag_times = if has_m3d || has_mag_ov { crate::app::mag_view::times(r) } else { vec![] };
        let times: Vec<f64> = if n_frames > 1 || (n_frames == 1 && mag_times.len() <= 1) {
            r.frame_times()
        } else if !mag_times.is_empty() {
            mag_times
        } else {
            vec![0.0]
        };
        if times.len() > 1 {
            let short = n_frames <= 1 && (has_m3d || has_mag_ov);
            self.playback_with(ui, &times, short, |this, ui| {
                this.anim_controls_inline(ui, results);
                ui.separator();
            });
        } else {
            self.anim_controls(ui, results);
        }
        let dummy_snap = Snapshot::default();
        let mut snap_ref = None;
        let mut ref_snap_ref = None;
        if n_frames > 0 {
            let sf = self.frame.min(n_frames - 1);
            snap_ref = r.frame_at(sf);
            ref_snap_ref = r.frame_at(0);
            // deformable terrain: the frames store the changed tiles only, the shown ground accumulates them
            let key = (self.anim_case, r.store_key(), sf, n_frames);
            let mut soil = self.soil_snap.take().filter(|(k, _)| *k == key);
            let has_soil =
                r.visuals.iter().any(|v| matches!(v, omp::assemble::Visual::Terrain { dynamic: Some(_), .. }))
                    || r.has_soil();
            if soil.is_none()
                && has_soil
                && let Some(sr) = &snap_ref
            {
                let mut s = sr.clone().into_owned();
                s.soil = r.soil_at_accum(&mut self.soil_acc, sf);
                soil = Some((key, s));
            }
            self.soil_snap = soil;
        }
        let snap: &Snapshot = self.soil_snap.as_ref().map(|(_, s)| s).or(snap_ref.as_deref()).unwrap_or(&dummy_snap);
        let ref_snap: &Snapshot = ref_snap_ref.as_deref().unwrap_or(&dummy_snap);
        let m3d_freq = r
            .mag_3d
            .as_ref()
            .and_then(|m| m.domains.first())
            .and_then(|d| d.frames.get(self.frame.min(d.frames.len().saturating_sub(1))))
            .and_then(|f| f.freq)
            .or_else(|| {
                r.mag
                    .as_ref()
                    .and_then(|m| m.domains.first())
                    .and_then(|d| d.frames.get(self.frame.min(d.frames.len().saturating_sub(1))))
                    .and_then(|f| f.freq)
            });
        let m3d_harm_anim = !self.export.full_quality_active()
            && self.view.mag3d.animate_harmonic
            && r.mag_3d.as_ref().is_some_and(|m| {
                m.domains.iter().any(|d| {
                    d.frames.get(self.frame.min(d.frames.len().saturating_sub(1))).is_some_and(|fr| {
                        fr.freq.is_some() && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.bz_im.is_empty())
                    })
                })
            });
        let t_now = times.get(self.frame.min(times.len().saturating_sub(1))).copied().unwrap_or(snap.t);
        let overlay = if let Some(fhz) = m3d_freq {
            format!("{} · {} Hz", r.case_name, viewkit::fmt2(fhz))
        } else if r.kind == StudyKind::DcSweep
            && let Some(m) = r.mag.as_ref().filter(|m| !m.sweep_name.is_empty())
        {
            format!("{} · {} = {}", r.case_name, m.sweep_name, viewkit::fmt_unit(t_now, &m.sweep_unit))
        } else {
            format!("{} · t = {}", r.case_name, viewkit::fmt_time(t_now))
        };
        let dark = ui.visuals().dark_mode;
        let (mut arrows, vlegend) = if r.arrows.is_empty() && snap.contacts.is_empty() {
            (vec![], String::new())
        } else {
            self.arrows(r, snap, None, dark)
        };
        let overlay = if vlegend.is_empty() { overlay } else { format!("{overlay}\n{vlegend}") };
        // CFD domains: objects and probes at their poses, box outlines, the flow quantity on the output planes
        let has_cfd3 = crate::app::cfd3d::has_data(r);
        let anim_case = self.anim_case;
        if has_cfd3 {
            self.cfd3.get_or_insert_with(Default::default).prepare(anim_case, r);
        }
        let cmap = self.view.cmap;
        let cm = move |t: f32| -> Color32 {
            match cmap {
                Some(c) => {
                    let x = c.eval(t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None => crate::app::view3d::colormap(t),
            }
        };
        let ui_time = ui.input(|i| i.time);
        let hide_primary = has_cfd3 && !self.cfd3.get_or_insert_with(Default::default).cfg.vis.primary;
        let live_on = self.view.live_active();
        let mut cfd = if has_cfd3 {
            self.cfd3.get_or_insert_with(Default::default).frame(r, snap, &cm, dark, live_on)
        } else {
            Default::default()
        };
        let noz = if !r.nozzle_fields.is_empty() {
            self.nozzle.get_or_insert_with(Default::default).frame3(anim_case, r, snap, &cm)
        } else {
            Default::default()
        };
        let cfd_legend = cfd.legend.is_some();
        let snap = cfd.snap.as_ref().unwrap_or(snap);
        let visuals: &[omp::assemble::Visual] = self.cfd3.as_deref().map_or(r.visuals.as_slice(), |c| c.visuals(r));
        let mag_out = if has_mag_ov {
            self.mag3.get_or_insert_with(Default::default).frame(
                r.mag.as_ref(),
                r.mag_3d.as_ref(),
                self.frame,
                visuals,
                snap,
                &cm,
                dark,
                ui_time,
            )
        } else {
            Default::default()
        };
        if mag_out.animating_harmonic || m3d_harm_anim {
            ui.ctx().request_repaint();
        }
        let mag_3d_phase = if m3d_harm_anim { Some((ui_time as f32) * std::f32::consts::TAU * 0.35) } else { None };
        arrows.extend(mag_out.arrows);
        // tracer particles are traced a little every frame until done
        let overlay = match cfd.tracing {
            Some((k, n)) => {
                ui.ctx().request_repaint();
                format!("{overlay}\ntracing particles … {k} / {n} frames")
            }
            None => overlay,
        };
        let merge_bounds = |a: Option<([f64; 3], [f64; 3])>, b: Option<([f64; 3], [f64; 3])>| match (a, b) {
            (Some((la, ha)), Some((lb, hb))) => Some((
                [la[0].min(lb[0]), la[1].min(lb[1]), la[2].min(lb[2])],
                [ha[0].max(hb[0]), ha[1].max(hb[1]), ha[2].max(hb[2])],
            )),
            (a, b) => a.or(b),
        };
        let rob_ov = crate::app::robotics_viz::anim_overlay(r, self.frame, &self.robotics_ov);
        let overlay =
            if rob_ov.hud_lines.is_empty() { overlay } else { format!("{overlay}\n{}", rob_ov.hud_lines.join("\n")) };
        let sensor_ov = if crate::app::sensor_view::has_data(r) {
            self.sensor.get_or_insert_with(Default::default).anim_overlay(r, t_now, &cm)
        } else {
            Default::default()
        };
        let base_legend = cfd.legend.take().or(noz.legend.clone());
        let had_base_legend = base_legend.is_some();
        let main_legend = base_legend.or(mag_out.legend.clone()).or(sensor_ov.legend.clone());
        let had_mag_or_base = had_base_legend || mag_out.legend.is_some();
        let highlight: Vec<u32> =
            if !self.view.live_active() { self.hover_part_comp.into_iter().collect() } else { Vec::new() };
        let o = DrawOpts {
            reference: Some(ref_snap),
            t_range: self.t_range(r),
            highlight,
            animating: self.playing && !self.export.active(),
            full_quality_export: self.export.full_quality_active(),
            overlay,
            arrows,
            field_label: r.field_name.clone(),
            surfaces: std::mem::take(&mut cfd.surfaces)
                .into_iter()
                .chain(noz.surfaces)
                .chain(mag_out.surfaces)
                .collect(),
            lines3d: std::mem::take(&mut cfd.lines).into_iter().chain(noz.lines).chain(mag_out.lines3d).collect(),
            polylines: mag_out.polylines.into_iter().chain(rob_ov.polylines).collect(),
            legend: main_legend,
            legends: std::mem::take(&mut cfd.legends)
                .into_iter()
                .chain(if cfd_legend { noz.legend.clone() } else { None })
                .chain(noz.legend_plane)
                .chain(if had_base_legend { mag_out.legend } else { None })
                .chain(if had_mag_or_base { sensor_ov.legend } else { None })
                .collect(),
            meshes: std::mem::take(&mut cfd.meshes).into_iter().chain(mag_out.meshes).collect(),
            liquids: std::mem::take(&mut cfd.liquids),
            dots: std::mem::take(&mut cfd.dots)
                .into_iter()
                .chain(mag_out.dots)
                .chain(sensor_ov.dots)
                .chain(rob_ov.dots)
                .collect(),
            spheres: std::mem::take(&mut cfd.spheres),
            sphere_batches: std::mem::take(&mut cfd.sphere_batches),
            values: if hide_primary { None } else { cfd.values.as_ref() },
            paint: if hide_primary { None } else { cfd.paint.as_ref() },
            bounds: merge_bounds(merge_bounds(cfd.bounds.or(noz.bounds), mag_out.bounds), sensor_ov.bounds),
            mag_3d: self.mag3.as_ref().map_or(true, |m| m.enabled).then_some(r.mag_3d.as_ref()).flatten(),
            mag_3d_frame: self.frame,
            mag_3d_phase,
            // the rendered volume of the CFD or magnetics panel (Enhanced / Path traced presets only)
            media: cfd.media.take().or(mag_out.media),
            ..Default::default()
        };
        let view_rect = egui::Rect::from_min_size(ui.cursor().min, ui.available_size());
        let shown_field = self.view.field;
        if hide_primary {
            self.view.field = Field::None;
        }
        let visuals: &[omp::assemble::Visual] = self.cfd3.as_deref().map_or(r.visuals.as_slice(), |c| c.visuals(r));
        if let Some(pk) = self.pending_focus_part.take()
            && let Some((lo, hi)) = omp::render::scene::bbox_iter_opt(
                visuals.iter().filter(|v| crate::app::view3d::part_key(v) == pk),
                snap,
            )
        {
            self.view.follow = false;
            self.view.fit_box(lo, hi);
        }
        let ev = self.view.show(ui, visuals, snap, &o);
        self.view.field = shown_field;
        if crate::app::sensor_view::has_data(r) {
            self.sensor.get_or_insert_with(Default::default).draw_camera_pip(ui, view_rect, r, anim_case, t_now);
        }
        // read-out of the flow or magnetic quantity under the pointer
        let cur_frame = self.frame;
        if let (Some(p), Some(pos)) = (ev.hover_point, ui.input(|i| i.pointer.hover_pos()))
            && view_rect.contains(pos)
            && let Some(text) = (if has_cfd3 { self.cfd3.as_mut().and_then(|c| c.readout(r, &cfd, p)) } else { None })
                .or_else(|| {
                    (has_m3d || has_mag_ov)
                        .then(|| {
                            self.mag3.get_or_insert_with(Default::default).readout(
                                r.mag.as_ref(),
                                r.mag_3d.as_ref(),
                                cur_frame,
                                p,
                                ui_time,
                            )
                        })
                        .flatten()
                })
        {
            crate::app::viewkit::tip(&ui.painter().with_clip_rect(view_rect), view_rect, pos, &text, dark);
        }
    }

    /// Play / pause, speed and frame slider over frames at `times`. `short` runs (gas dynamics:
    /// milliseconds) play in slow motion: the whole run takes a few seconds at speed 1. The bar also
    /// carries the "Export…" menu (PNG frames, GIF, MP4) that captures the viewer below it frame by frame,
    /// so every animated viewer that shows this bar can be exported.
    pub(super) fn playback(&mut self, ui: &mut egui::Ui, times: &[f64], short: bool) {
        self.playback_with(ui, times, short, |_, _| {});
    }

    /// Single-row playback bar with optional leading viewer controls (e.g. camera / Fit) placed on the same row.
    pub(super) fn playback_with(
        &mut self,
        ui: &mut egui::Ui,
        times: &[f64],
        short: bool,
        prefix: impl FnOnce(&mut Self, &mut egui::Ui),
    ) {
        let n = times.len();
        if n == 0 {
            return;
        }
        self.export.touched = true;
        self.export.cyclic = false;
        let live_state = self.export.view_3d.then(|| self.view.live_export_state());
        match self.export.pre(ui.ctx(), live_state) {
            anim_export::Step::Frame(k) => {
                self.frame = k.min(n - 1);
                self.playing = false;
            }
            anim_export::Step::Done(f, p) => {
                self.frame = f.min(n - 1);
                self.playing = p;
                self.play_t = times[self.frame];
            }
            anim_export::Step::Idle => {}
        }
        let exporting = self.export.active();
        let locked_frame = self.frame;
        self.frame = self.frame.min(n - 1);
        let span = times[n - 1] - times[0];
        let uniform_idx = !(span > 0.0);
        let idx_time = |k: usize| -> f64 { if uniform_idx { k as f64 } else { times[k] } };
        // long simulations (e.g. thermal) play in ~10 s, very short ones (shock waves) in ~6 s
        let rate = if uniform_idx {
            if n <= 6 { 1.0 } else { ((n - 1) as f64 / 6.0).max(0.5) }
        } else if span > 20.0 || (short && span < 3.0) {
            span / if short { 6.0 } else { 10.0 }
        } else {
            1.0
        };
        let clip_r = ui.clip_rect().right();
        let row_right = if clip_r.is_finite() { ui.max_rect().right().min(clip_r) } else { ui.max_rect().right() };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            prefix(self, ui);
            if ui
                .button(icons::atom(if self.playing { ui::PAUSE } else { ui::PLAY }))
                .on_hover_text("Play / Pause (Space)")
                .clicked()
                || (!exporting && viewkit::playback_space_pressed(ui))
            {
                self.playing = !self.playing;
                if self.frame + 1 >= n {
                    self.frame = 0;
                }
                self.play_t = idx_time(self.frame);
            }
            if ui.button(icons::atom(views::SKIP_START)).on_hover_text("Jump to first frame").clicked() {
                self.frame = 0;
                self.playing = false;
            }
            viewkit::loop_toggle(ui, &mut self.loop_play);
            ui.spacing_mut().slider_width = 56.0;
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=20.0).logarithmic(true).text("×").max_decimals(2))
                .on_hover_text(if uniform_idx {
                    format!("Playback speed (at 1× advances at {} frames/s)", viewkit::fmt2(rate))
                } else if (rate - 1.0).abs() > 1e-12 {
                    format!("Playback speed (at 1× plays at {} × real time)", viewkit::fmt2(rate))
                } else {
                    "Playback speed (1× = real time)".into()
                });
            let mut f = self.frame;
            let export_reserve = if self.export.full_quality_active() {
                240.0
            } else if self.export.active() || self.export.is_encoding() {
                185.0
            } else {
                84.0
            };
            // Measure remaining width on the current line (not full container width) so the slider
            // never pushes Export… or the 3D viewport's right-side legends/controls off-screen.
            let rem = row_right - ui.cursor().min.x;
            ui.spacing_mut().slider_width = (rem - export_reserve - 104.0).max(44.0);
            if ui.add(egui::Slider::new(&mut f, 0..=n - 1).text("frame")).changed() {
                self.frame = f;
                self.playing = false;
            }
            if let Some((f, p)) = self.export.controls(ui, n, times, self.frame, self.playing) {
                self.frame = f.min(n - 1);
                self.playing = p;
            }
        });
        if exporting && self.export.active() {
            // the bar is locked while frames are captured
            self.frame = locked_frame.min(n - 1);
            self.playing = false;
        }
        // the viewer below the bar is what an export captures
        self.export.set_area(ui);
        if self.playing {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.play_t += dt * self.speed as f64 * rate;
            if uniform_idx {
                self.frame = (self.play_t.floor().max(0.0) as usize).min(n - 1);
            } else {
                while self.frame + 1 < n && times[self.frame + 1] <= self.play_t {
                    self.frame += 1;
                }
            }
            if self.frame + 1 >= n && !self.export.active() {
                if self.loop_play && n > 1 {
                    self.frame = 0;
                    self.play_t = idx_time(0);
                } else {
                    self.playing = false;
                }
            } else if self.frame + 1 >= n {
                self.playing = false;
            }
            ui.ctx().request_repaint();
        }
    }

    /// Initial / equilibrium switch of the schematic views of a static study.
    pub(super) fn state_toggle(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            self.state_toggle_inline(ui);
        });
    }

    pub(super) fn state_toggle_inline(&mut self, ui: &mut egui::Ui) {
        ui.label("state");
        ui.selectable_value(&mut self.frame, 0, "initial");
        ui.selectable_value(&mut self.frame, 1, "equilibrium");
        self.playing = false;
    }

    /// Harmonic response of a frequency-domain study at any frequency of the sweep: the
    /// deformed shape x0 + s·Re(X e^{jωt}) animated over one period, colored by the real /
    /// imaginary part, amplitude or phase of the quantity chosen in the tree.
    pub(super) fn harmonic_animation(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        use crate::app::harmonic::{self, HField};
        let r = &results[self.anim_case];
        self.export.view_3d = true;
        let nf = r.harmonics.len();
        {
            let h = self.harm.get_or_insert_with(Default::default);
            h.freq = h.freq.min(nf - 1);
        }
        // an export of one cycle steps the phase
        let live_state = Some(self.view.live_export_state());
        if let Some(f) = self.export.cycle_pre(ui.ctx(), live_state) {
            self.harm.get_or_insert_with(Default::default).phase = f * std::f64::consts::TAU;
        }
        let exporting = self.export.active();
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            self.anim_controls_inline(ui, results);
            ui.separator();
            let h = self.harm.get_or_insert_with(Default::default);
            harmonic::freq_slider(ui, h, &r.harmonics);
            if ui.button(icons::atom(if h.animate { ui::PAUSE } else { ui::PLAY })).on_hover_text("Time-harmonic animation over one period (Space): the response rotates as X·e^{jωt}; the shape is x0 + s·Re(X e^{jωt})").clicked()
                || (!exporting && viewkit::playback_space_pressed(ui))
            {
                h.animate = !h.animate;
            }
            ui.spacing_mut().slider_width = 56.0;
            ui.add(egui::Slider::new(&mut h.anim_speed, 0.05..=3.0).logarithmic(true).text("cyc/s").max_decimals(2))
                .on_hover_text("Harmonic animation speed in cycles per second");
            let mut deg = h.phase.to_degrees();
            if crate::app::numfield::bounded_drag(ui, &mut deg, (0.0) as f64, (360.0) as f64, |dv| dv.suffix("°").prefix("ωt ").max_decimals(2)).changed() {
                h.phase = deg.to_radians();
                h.animate = false;
            }
            if let Some(f) = self.export.cycle_controls(ui, h.phase / std::f64::consts::TAU) {
                h.phase = f * std::f64::consts::TAU;
            }
        });
        self.export.set_area(ui);
        let export_active = self.export.active();
        let (freq_idx, phase, s, nv, body_vals) = {
            let h = self.harm.get_or_insert_with(Default::default);
            if h.animate && !export_active {
                let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
                h.phase = (h.phase + dt * std::f64::consts::TAU * h.anim_speed as f64) % std::f64::consts::TAU;
                ui.ctx().request_repaint();
            }
            let hk = &r.harmonics[h.freq];
            let dmax = harmonic::disp_max(hk, r.size);
            let s = if h.auto_scale {
                if dmax > 0.0 { 0.08 * r.size.max(1e-6) * h.factor as f64 / dmax } else { 0.0 }
            } else {
                h.manual
            };
            let (nv, body_vals) = harmonic::values(hk, h);
            (h.freq, h.phase, s, nv, body_vals)
        };
        let hk = &r.harmonics[freq_idx];
        let dmax = harmonic::disp_max(hk, r.size);
        let snap = harmonic::snapshot(r, hk, phase, s);
        let h = self.harm.as_deref().expect("harmonic view initialized above");
        let cmap = h.effective_cmap(self.view.cmap);
        let (lo, hi) = h.range;
        let cm = |x: f64| -> Color32 {
            let t = ((x - lo) / (hi - lo).max(1e-300)).clamp(0.0, 1.0);
            match cmap {
                Some(c) => {
                    let v = c.eval(t);
                    Color32::from_rgb(v[0], v[1], v[2])
                }
                None => crate::app::view3d::colormap(t as f32),
            }
        };
        let mut comp_colors = vec![];
        if h.field == HField::Displacement {
            for v in &r.visuals {
                if let omp::assemble::Visual::Body { id, comp, .. } = v
                    && let Some(x) = body_vals.get(*id as usize).filter(|x| x.is_finite())
                {
                    comp_colors.push((*comp, cm(*x)));
                }
            }
        }
        let dark = ui.visuals().dark_mode;
        let (arrows, vlegend) = if r.arrows.is_empty() {
            (vec![], String::new())
        } else {
            let amps = harmonic::arrow_amplitudes(hk);
            self.arrows(r, &snap, Some(&amps), dark)
        };
        let freq_u = UnitSel::get(ui.ctx(), "Hz");
        let len_u = UnitSel::get(ui.ctx(), "m");
        let mut overlay = format!(
            "{} · {} · ωt = {} · deformation ×{}",
            r.case_name,
            viewkit::fmt_unit(freq_u.v(hk.freq), &freq_u.shown),
            viewkit::fmt_deg(h.phase.to_degrees()),
            viewkit::fmt2(s)
        );
        if dmax > 0.0 {
            overlay
                .push_str(&format!("\nmax displacement amplitude {}", viewkit::fmt_unit(len_u.v(dmax), &len_u.shown)));
        }
        if !vlegend.is_empty() {
            overlay = format!("{overlay}\n{vlegend} (dynamic part)");
        }
        let colored = h.field != HField::None;
        let legend =
            colored.then(|| (h.quantity.label(&harmonic::unit(h.field, r), h.color_animating()), lo as f32, hi as f32));
        let animating = h.animate && !self.export.active();
        let highlight: Vec<u32> =
            if !self.view.live_active() { self.hover_part_comp.into_iter().collect() } else { Vec::new() };
        let ref0 = r.frame_at(0);
        let o = DrawOpts {
            reference: ref0.as_deref(),
            t_range: self.t_range(r),
            overlay,
            highlight,
            arrows,
            field_label: r.field_name.clone(),
            legend,
            comp_colors,
            values: Some(&nv),
            animating,
            full_quality_export: self.export.full_quality_active(),
            ..Default::default()
        };
        if let Some(pk) = self.pending_focus_part.take()
            && let Some((lo, hi)) = omp::render::scene::bbox_iter_opt(
                r.visuals.iter().filter(|v| crate::app::view3d::part_key(v) == pk),
                &snap,
            )
        {
            self.view.follow = false;
            self.view.fit_box(lo, hi);
        }
        // meshes are colored by the harmonic values only (no coloring of their own)
        let own = self.view.field;
        self.view.field = Field::None;
        self.view.show(ui, &r.visuals, &snap, &o);
        self.view.field = own;
    }

    pub(super) fn modes(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        self.anim_case = self.anim_case.min(results.len() - 1);
        let r = &results[self.anim_case];
        if r.modes.is_empty() {
            ui.label(RichText::new("This case has no computed modes.").weak());
            return;
        }
        self.mode = self.mode.min(r.modes.len() - 1);
        let m = &r.modes[self.mode];
        if r.visuals.is_empty() {
            ui.label(RichText::new("No 3D geometry to animate — see the frequency table.").weak());
            return;
        }
        if m.frames.is_empty() {
            ui.label(
                RichText::new("No deformed shape frames stored for this mode — see the mode table on the left.").weak(),
            );
            return;
        }
        self.export.view_3d = true;
        // an export of one cycle steps the phase
        let live_state = Some(self.view.live_export_state());
        if let Some(f) = self.export.cycle_pre(ui.ctx(), live_state) {
            self.mode_phase = f;
        }
        let exporting = self.export.active();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            self.anim_controls_inline(ui, results);
            ui.separator();
            if ui
                .button(icons::atom(if self.playing { ui::PAUSE } else { ui::PLAY }))
                .on_hover_text("Play / Pause (Space)")
                .clicked()
                || (!exporting && viewkit::playback_space_pressed(ui))
            {
                self.playing = !self.playing;
            }
            ui.spacing_mut().slider_width = 72.0;
            ui.add(egui::Slider::new(&mut self.speed, 0.05..=5.0).logarithmic(true).text("×").max_decimals(2))
                .on_hover_text("Mode animation speed");
            if let Some(f) = self.export.cycle_controls(ui, self.mode_phase) {
                self.mode_phase = f;
            }
        });
        self.export.set_area(ui);
        if self.playing && !self.export.active() {
            let dt = ui.ctx().input(|i| i.stable_dt).min(0.1) as f64;
            self.mode_phase = (self.mode_phase + dt * self.speed as f64) % 1.0;
            ui.ctx().request_repaint();
        }
        let k = ((self.mode_phase * m.frames.len() as f64) as usize).min(m.frames.len() - 1);
        let snap: &Snapshot = &m.frames[k];
        let ref0 = r.frame_at(0);
        let reference = ref0.as_deref().unwrap_or(snap);
        let overlay = if r.kind == StudyKind::Buckling {
            format!("{} · buckling mode {} · load factor λ = {}", r.case_name, self.mode + 1, viewkit::fmt2(m.freq))
        } else {
            format!(
                "{} · mode {} · {} Hz · ζ = {}",
                r.case_name,
                self.mode + 1,
                viewkit::fmt2(m.freq),
                viewkit::fmt2(m.damping)
            )
        };
        let highlight: Vec<u32> =
            if !self.view.live_active() { self.hover_part_comp.into_iter().collect() } else { Vec::new() };
        let o = DrawOpts {
            reference: Some(reference),
            t_range: self.t_range(r),
            overlay,
            highlight,
            field_label: r.field_name.clone(),
            animating: self.playing && !self.export.active(),
            full_quality_export: self.export.full_quality_active(),
            ..Default::default()
        };
        if let Some(pk) = self.pending_focus_part.take()
            && let Some((lo, hi)) = omp::render::scene::bbox_iter_opt(
                r.visuals.iter().filter(|v| crate::app::view3d::part_key(v) == pk),
                snap,
            )
        {
            self.view.follow = false;
            self.view.fit_box(lo, hi);
        }
        self.view.show(ui, &r.visuals, snap, &o);
    }
}
