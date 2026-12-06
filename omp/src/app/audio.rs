//! Audio tab of the results: listen to any acoustic result of a run. Time-domain pressure signals
//! (microphones, pipe and volume pressures recorded at every study step) are resampled to an
//! audio rate; frequency responses (sound pressure, SPL, transmission loss spectra) filter an
//! impulse, noise, a sweep or a harmonic tone. Clips play through the system audio player and
//! can be saved as WAV files.

use eframe::egui::{self, Color32, RichText};
use super::icons::{self, ui};
use super::viewkit;
use egui_plot::LineStyle;
use omp::audio::{self, Clip, Excitation, Settings, Source};
use omp::run::CaseResult;
use std::collections::HashMap;

type ClipKey = (usize, String, (usize, usize), Settings);

struct CachedClip {
    key: ClipKey,
    clip: Clip,
    env_hi: Vec<[f64; 2]>,
    env_lo: Vec<[f64; 2]>,
    spec_hz: Vec<[f64; 2]>,
}

impl CachedClip {
    fn build(key: ClipKey, clip: Clip) -> Self {
        let n = clip.samples.len();
        let rate = clip.rate.max(1) as f64;
        let cols = 1600.min(n.max(1));
        let mut env_hi = Vec::with_capacity(cols);
        let mut env_lo = Vec::with_capacity(cols);
        if n > 0 {
            for i in 0..cols {
                let (a, b) = (i * n / cols, ((i + 1) * n / cols).max(i * n / cols + 1).min(n));
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for v in &clip.samples[a..b] {
                    lo = lo.min(*v);
                    hi = hi.max(*v);
                }
                let t = a as f64 / rate;
                env_hi.push([t, hi as f64]);
                env_lo.push([t, lo as f64]);
            }
        }
        // averaged spectrum of the clip (Hann-windowed segments), cached once per rendered clip
        let mut spec_hz = vec![];
        if n >= 256 {
            let seg = 8192.min(n.next_power_of_two() / 2).max(256);
            let mut acc = vec![0.0f64; seg / 2];
            let mut count = 0;
            let mut i = 0;
            while i + seg <= n && count < 64 {
                let mut x: Vec<num_complex::Complex64> = (0..seg)
                    .map(|k| {
                        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / seg as f64).cos();
                        num_complex::Complex64::new(clip.samples[i + k] as f64 * w, 0.0)
                    })
                    .collect();
                audio::fft(&mut x, false);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a += x[k].norm_sqr();
                }
                count += 1;
                i += seg / 2;
            }
            if count > 0 {
                let df = rate / seg as f64;
                spec_hz = acc.iter().enumerate().skip(1).map(|(k, a)| [k as f64 * df, 10.0 * (a / count as f64).max(1e-20).log10()]).collect();
            }
        }
        CachedClip { key, clip, env_hi, env_lo, spec_hz }
    }
}

#[derive(Default)]
pub struct AudioView {
    /// selected source: (case, label)
    pub sel: Option<(usize, String)>,
    pub set: Settings,
    per_source: HashMap<(usize, String), Settings>,
    clip: Option<CachedClip>,
    failed_key: Option<(usize, String, (usize, usize))>,
    pub error: Option<String>,
    player: Option<std::process::Child>,
    /// restart the player whenever it ends (loop playback, until Stop)
    looping: bool,
    play_start: Option<std::time::Instant>,
    pub message: String,
}


impl Drop for AudioView {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Whether a result has anything to listen to.
pub fn has_audio(r: &CaseResult) -> bool {
    !audio::sources(r).is_empty()
}

fn tmp_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("omp_audio_{}.wav", std::process::id()))
}

fn source_fingerprint(r: &CaseResult, src: &Source) -> (usize, usize) {
    match src.kind {
        audio::SourceKind::Track(i) => r.audio.get(i).map(|t| (t.data.as_ptr() as usize, t.data.len())).unwrap_or((0, 0)),
        audio::SourceKind::Channel(i) => r.data.get(i).map(|d| (d.as_ptr() as usize, d.len())).unwrap_or((0, 0)),
        audio::SourceKind::Spectrum { amp, .. } => r.spectra.get(amp).map(|s| (s.data.as_ptr() as usize, s.data.len())).unwrap_or((0, 0)),
    }
}

fn default_settings_for(s: &Source) -> Settings {
    let mut set = Settings::default();
    if s.is_spectrum() {
        set.excitation = Excitation::WhiteNoise;
    } else if s.duration > 0.0 {
        set.seconds = s.duration.min(120.0);
    }
    set
}

impl AudioView {
    /// Clears cached audio clips, per-source settings, and selection (called when results change).
    pub fn reset(&mut self) {
        self.stop();
        self.sel = None;
        self.per_source.clear();
        self.clip = None;
        self.failed_key = None;
        self.error = None;
        self.play_start = None;
        self.message.clear();
    }

    pub fn stop(&mut self) {
        self.looping = false;
        if let Some(mut c) = self.player.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn playing(&mut self) -> bool {
        match self.player.as_mut().map(|c| c.try_wait()) {
            Some(Ok(None)) => true,
            Some(_) => {
                self.player = None;
                // loop playback: start the (gapless, repeated) file again; a player that dies at once is not retried
                let ran = self.play_start.is_some_and(|t| t.elapsed().as_secs_f64() > 0.3);
                if self.looping && self.set.looped && ran {
                    match audio::play(&tmp_path()) {
                        Ok(c) => {
                            self.player = Some(c);
                            self.play_start = Some(std::time::Instant::now());
                            return true;
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                self.looping = false;
                false
            }
            None => false,
        }
    }

    fn current<'a>(&self, results: &'a [CaseResult], case: usize) -> Option<(usize, &'a CaseResult, Source)> {
        let (c, lab) = self.sel.clone()?;
        let c = if c < results.len() { c } else { case };
        let r = results.get(c)?;
        audio::sources(r).into_iter().find(|s| s.label() == lab).map(|s| (c, r, s))
    }

    /// The clip of the current selection and settings (rendered when needed).
    fn render(&mut self, results: &[CaseResult], case: usize) -> Option<Clip> {
        let (c, r, src) = self.current(results, case)?;
        let fp = source_fingerprint(r, &src);
        let key: ClipKey = (c, src.label(), fp, self.set.clone());
        if let Some(cached) = &self.clip
            && cached.key == key {
                return Some(cached.clip.clone());
            }
        match audio::render(r, &src, &self.set) {
            Ok(clip) => {
                self.error = None;
                self.failed_key = None;
                self.clip = Some(CachedClip::build(key, clip.clone()));
                Some(clip)
            }
            Err(e) => {
                self.error = Some(e);
                self.failed_key = Some((c, src.label(), fp));
                None
            }
        }
    }

    fn select_source(&mut self, case: usize, s: &Source) {
        if let Some(prev) = self.sel.clone() {
            self.per_source.insert(prev, self.set.clone());
        }
        let next = (case, s.label());
        self.set = self.per_source.get(&next).cloned().unwrap_or_else(|| {
            let mut set = self.set.clone();
            if s.is_spectrum() {
                if set.seconds <= 0.0 {
                    set.seconds = 3.0;
                }
                if set.excitation == Excitation::Impulse && s.name.contains("transmission loss") {
                    set.excitation = Excitation::WhiteNoise;
                }
            } else {
                if s.duration > 0.0 {
                    set.seconds = s.duration.min(120.0);
                }
                if set.t_from > s.duration {
                    set.t_from = 0.0;
                }
            }
            set
        });
        self.sel = Some(next);
        self.failed_key = None;
    }

    /// Source list of the shown case.
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let Some(r) = results.get(case) else { return };
        let srcs = audio::sources(r);
        if self.sel.as_ref().is_none_or(|(c, l)| *c != case || !srcs.iter().any(|s| &s.label() == l)) {
            // default: a microphone, else the first recorded signal, else the first source
            let pick = srcs.iter().find(|s| s.name.contains("sound pressure") && !s.is_spectrum()).or_else(|| srcs.iter().find(|s| s.name.contains("SPL") || s.name.contains("sound"))).or(srcs.first());
            if let Some(s) = pick {
                let key = (case, s.label());
                self.set = self.per_source.get(&key).cloned().unwrap_or_else(|| default_settings_for(s));
                self.sel = Some(key);
                self.failed_key = None;
            } else {
                self.sel = None;
            }
        }
        if srcs.is_empty() {
            ui.label(RichText::new("No acoustic results in this case.").weak());
            return;
        }
        let groups: [(&str, &str, fn(&Source) -> bool); 3] = [
            ("Recorded signals", "recorded at every study step; microphones give the radiated sound, the others are pressures inside the system", |s| matches!(s.kind, audio::SourceKind::Track(_))),
            ("Output channels", "pressure channels at the output interval", |s| matches!(s.kind, audio::SourceKind::Channel(_))),
            ("Frequency responses", "acoustic spectra rendered as filters", |s| s.is_spectrum()),
        ];
        egui::ScrollArea::vertical().id_salt("audio_tree").show(ui, |ui| {
            for (title, hint, f) in groups {
                let items: Vec<&Source> = srcs.iter().filter(|s| f(s)).collect();
                if items.is_empty() {
                    continue;
                }
                egui::CollapsingHeader::new(RichText::new(format!("{title} ({})", items.len())).strong()).id_salt(("audio_grp", title)).default_open(true).show(ui, |ui| {
                    ui.label(RichText::new(hint).small().weak());
                    for s in items {
                        let on = self.sel.as_ref().is_some_and(|(c, l)| *c == case && *l == s.label());
                        if ui.selectable_label(on, s.label()).on_hover_text(s.detail()).clicked() {
                            self.select_source(case, s);
                        }
                    }
                });
            }
        });
    }

    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let Some((c, r, src)) = self.current(results, case) else {
            ui.label(RichText::new("Select a signal or a frequency response in the tree on the left.").weak());
            return;
        };
        let fp = source_fingerprint(r, &src);
        let playing = self.playing();
        if playing {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }
        ui.label(RichText::new(src.label()).strong().size(15.0));
        ui.label(RichText::new(src.detail()).weak());
        ui.add_space(4.0);
        let before_set = self.set.clone();
        let s = &mut self.set;
        egui::Grid::new("audio_settings").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label("Sample rate");
            egui::ComboBox::from_id_salt("audio_rate").selected_text(format!("{} Hz", s.rate)).show_ui(ui, |ui| {
                for r in [22_050u32, 44_100, 48_000, 96_000] {
                    ui.selectable_value(&mut s.rate, r, format!("{r} Hz"));
                }
            });
            ui.end_row();
            ui.label("Playback speed").on_hover_text("1 = real time. Below 1 plays slower and lower (e.g. 0.05 brings 20 kHz detonation waves down to 1 kHz); above 1 faster and higher.");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut s.speed).speed(0.01).range(1e-4..=1e4).max_decimals(4).suffix(" ×"));
                for v in [1.0, 0.5, 0.1, 0.01] {
                    if ui.small_button(format!("{v}×")).clicked() {
                        s.speed = v;
                    }
                }
            });
            ui.end_row();
            ui.label("Length");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut s.seconds).speed(0.1).range(0.0..=120.0).suffix(" s"));
                ui.checkbox(&mut s.looped, "loop").on_hover_text("Play the clip over and over (seamless) until Stop; a periodic time signal shorter than the length is also continued with cross-faded cycles up to it. Takes effect at the next Play.");
            });
            ui.end_row();
            if src.is_spectrum() {
                ui.label("Excitation");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("audio_exc").selected_text(s.excitation.name()).show_ui(ui, |ui| {
                        for e in Excitation::ALL {
                            ui.selectable_value(&mut s.excitation, e, e.name());
                        }
                    });
                    if s.excitation == Excitation::Harmonic {
                        ui.add(egui::DragValue::new(&mut s.f0).speed(1.0).range(1.0..=10_000.0).prefix("f₀ ").suffix(" Hz")).on_hover_text("Fundamental of the tone: harmonics up to the response's range, weighted by it (a four-stroke four-cylinder firing order: rpm / 30)");
                    }
                });
                ui.end_row();
            } else {
                ui.label("Start at").on_hover_text("Skip the start-up transient of the simulation");
                ui.add(egui::DragValue::new(&mut s.t_from).speed(src.duration.max(1e-6) * 0.005).range(0.0..=src.duration.max(0.0)).suffix(" s").max_decimals(6));
                ui.end_row();
                ui.label("Level");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut s.normalize, true, "normalized (−1 dBFS)");
                    ui.radio_value(&mut s.normalize, false, "calibrated");
                    if !s.normalize {
                        ui.add(egui::DragValue::new(&mut s.full_scale).speed(0.5).range(1e-3..=1e7).prefix("full scale ").suffix(" Pa")).on_hover_text(format!("This pressure plays at full scale ({} dB SPL peak): different signals keep their true relative loudness", viewkit::fmt2(20.0 * (s.full_scale / 2e-5).log10())));
                    }
                });
                ui.end_row();
            }
            ui.label("High-pass");
            ui.add(egui::DragValue::new(&mut s.highpass).speed(1.0).range(0.0..=2000.0).suffix(" Hz")).on_hover_text("Removes the mean pressure and slow drift of the clip");
            ui.end_row();
            ui.label("Low-pass");
            ui.add(egui::DragValue::new(&mut s.lowpass).speed(50.0).range(1000.0..=audio::MAX_AUDIO_HZ).suffix(" Hz")).on_hover_text("The preview is limited to the audible band: content above this corner (at most 20 kHz) is removed");
            ui.end_row();
            ui.label("Realism");
            ui.checkbox(&mut s.realism, "additional postprocessing").on_hover_text(
                "The simulation gives the deterministic pulsation and wave dynamics up to the frequency its grid resolves. Real sound also has cycle-to-cycle variation, broadband turbulent flow noise and reflections from the surroundings. These are synthesized and added (listed in the clip note); off: the simulated signal only.",
            );
            ui.end_row();
            if s.realism {
                let periodic = !src.is_spectrum() || s.excitation == Excitation::Harmonic;
                if periodic {
                    ui.label("   cycle variation");
                    let mut pct = s.variation * 100.0;
                    if ui.add(egui::DragValue::new(&mut pct).speed(0.1).range(0.0..=20.0).suffix(" %")).on_hover_text("Strength and duration differences between successive cycles of a looped periodic signal (engines: 1–5 %)").changed() {
                        s.variation = pct / 100.0;
                    }
                    ui.end_row();
                    ui.label("   flow noise");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut s.noise_db).speed(0.5).range(-60.0..=6.0).suffix(" dB")).on_hover_text("Broadband turbulence noise (250 Hz – 4 kHz) following the pulses, relative to the signal; −60 dB: none");
                        ui.label(RichText::new("re signal").weak());
                    });
                    ui.end_row();
                }
                ui.label("   room");
                let mut pct = s.room * 100.0;
                if ui.add(egui::DragValue::new(&mut pct).speed(1.0).range(0.0..=100.0).suffix(" %")).on_hover_text("Reflections of a small room / the surroundings (0: anechoic, as simulated)").changed() {
                    s.room = pct / 100.0;
                }
                ui.end_row();
            }
        });
        if self.set != before_set {
            self.per_source.insert((c, src.label()), self.set.clone());
            self.failed_key = None;
        }
        if let Some(res_hz) = src.resolved {
            ui.label(RichText::new(format!("The gas grid resolves sound up to ≈ {} kHz (ten cells per wavelength); finer pipe cells give more high-frequency content.", viewkit::fmt2(res_hz * 1e-3))).small().weak());
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if playing {
                if ui.add(icons::button(ui::STOP, "Stop")).clicked() {
                    self.stop();
                }
            } else if ui.add(icons::button(ui::PLAY, "Play")).on_hover_text("Render the clip and play it with the system audio player").clicked()
                && let Some(clip) = self.render(results, case) {
                    let p = tmp_path();
                    let looped = self.set.looped;
                    // loop playback: a file of repeated, cross-faded copies, restarted when it ends
                    let file = if looped { audio::repeated(&clip, 30.0) } else { clip };
                    match audio::write_wav(&p, &file).and_then(|_| audio::play(&p)) {
                        Ok(c) => {
                            self.stop();
                            self.player = Some(c);
                            self.looping = looped;
                            self.play_start = Some(std::time::Instant::now());
                            self.error = None;
                            self.message.clear();
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
            if ui.button("Render").on_hover_text("Render the clip for the preview below").clicked() {
                self.render(results, case);
            }
            if ui.add(icons::button(ui::SAVE, "Save WAV…")).clicked()
                && let Some(clip) = self.render(results, case)
                && let Some(path) = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name(format!("{}.wav", audio::file_stem(&src))).save_file() {
                    match audio::write_wav(&path, &clip) {
                        Ok(()) => self.message = format!("saved {}", path.display()),
                        Err(e) => self.error = Some(e),
                    }
                }
            if ui.button("Save all…").on_hover_text("Every source of this case as WAV files (each source's settings, defaulting to current settings) into a folder").clicked()
                && let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    let r = &results[c];
                    let (mut n, mut errs) = (0, vec![]);
                    for s in audio::sources(r) {
                        let set = self.per_source.get(&(c, s.label())).cloned().unwrap_or_else(|| {
                            let mut set = self.set.clone();
                            if s.is_spectrum() {
                                if set.seconds <= 0.0 {
                                    set.seconds = 3.0;
                                }
                                if set.excitation == Excitation::Impulse && s.name.contains("transmission loss") {
                                    set.excitation = Excitation::WhiteNoise;
                                }
                            } else {
                                if s.duration > 0.0 {
                                    set.seconds = s.duration.min(120.0);
                                }
                                if set.t_from > s.duration {
                                    set.t_from = 0.0;
                                }
                            }
                            set
                        });
                        match audio::render(r, &s, &set).and_then(|clip| audio::write_wav(&dir.join(format!("{}.wav", audio::file_stem(&s))), &clip)) {
                            Ok(()) => n += 1,
                            Err(e) => errs.push(format!("{}: {e}", s.label())),
                        }
                    }
                    self.message = format!("{n} WAV file(s) written to {}", dir.display());
                    self.error = (!errs.is_empty()).then(|| errs.join("\n"));
                }
        });
        // auto-render preview when switching to a source (or when underlying data changes)
        let need_preview = self.clip.as_ref().is_none_or(|cc| cc.key.0 != c || cc.key.1 != src.label() || cc.key.2 != fp);
        if need_preview && self.failed_key.as_ref() != Some(&(c, src.label(), fp)) {
            self.render(results, case);
        }
        if let Some(e) = &self.error {
            ui.colored_label(Color32::from_rgb(230, 110, 80), e);
        }
        if !self.message.is_empty() {
            ui.label(RichText::new(&self.message).weak());
        }
        // preview of the last rendered clip of this selection
        let Some(cached) = &self.clip else {
            ui.label(RichText::new("Press Play or Render to preview the clip.").weak());
            return;
        };
        if cached.key.0 != c || cached.key.1 != src.label() || cached.key.2 != fp {
            ui.label(RichText::new("Press Play or Render to preview the clip.").weak());
            return;
        }
        let clip = &cached.clip;
        let set = &cached.key.3;
        ui.separator();
        let stale = *set != self.set;
        ui.label(RichText::new(format!(
            "{}: {} at {} Hz{}{}",
            clip.note,
            viewkit::fmt_time(clip.seconds()),
            clip.rate,
            if !set.normalize && !src.is_spectrum() { format!(", peak {} Pa", viewkit::fmt2(clip.peak)) } else { String::new() },
            if stale { " — settings changed, press Render" } else { "" }
        )).small());
        if clip.clipped {
            ui.colored_label(Color32::from_rgb(230, 170, 70), "the calibrated level exceeds full scale: samples are clipped — raise the full scale");
        }
        let h = ((ui.available_height() - 16.0) * 0.5).max(120.0);
        let t_sel = viewkit::UnitSel::get(ui.ctx(), "s");
        let wave_id = ("audio_wave", c, src.label(), clip.samples.len(), clip.rate, t_sel.shown.as_str());
        let env_hi: Vec<[f64; 2]> = cached.env_hi.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect();
        let env_lo: Vec<[f64; 2]> = cached.env_lo.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect();
        let w_resp = viewkit::with_legend(ui, viewkit::plot(wave_id).height(h).include_y(-1.0).include_y(1.0)).show(ui, |pu| {
            let mut hv = viewkit::Hover::begin(pu, None);
            hv.line(pu, "max", Color32::from_rgb(86, 156, 236), 1.4, LineStyle::Solid, "", env_hi);
            hv.line(pu, "min", Color32::from_rgb(86, 156, 236), 1.4, LineStyle::Solid, "", env_lo);
            hv
        });
        if playing && let Some(t0) = self.play_start {
            let dur = clip.seconds().max(1e-6);
            let elapsed = t0.elapsed().as_secs_f64();
            let cur_t = if self.looping { elapsed % dur } else { elapsed.min(dur) };
            viewkit::now_line(ui, &w_resp.transform, t_sel.v(cur_t), Color32::from_rgb(255, 210, 60));
        }
        w_resp.inner.paint(ui, &w_resp.transform, "t", &t_sel.shown);
        viewkit::axis_chips(ui, &w_resp.response, &w_resp.transform, Some(("clip time", "s")), Some(("amplitude", "")));

        if !cached.spec_hz.is_empty() {
            let ord = viewkit::Orders::get(ui.ctx());
            let hz_sel = viewkit::UnitSel::get(ui.ctx(), "Hz");
            let xs = ord.x_sel(&hz_sel);
            let pts: Vec<[f64; 2]> = cached.spec_hz.iter().map(|p| [xs.v(p[0]), p[1]]).collect();
            let x_axis = if ord.on_axis() { ("order (f / f₀)", "order") } else { ("frequency", "Hz") };
            let spec_id = ("audio_spec", c, src.label(), clip.samples.len(), clip.rate, ord.on_axis(), ord.f0.to_bits(), xs.shown.as_str());
            let resp = viewkit::with_legend(ui, viewkit::plot(spec_id).height(h)).show(ui, |pu| {
                let mut hv = viewkit::Hover::begin(pu, None);
                hv.line(pu, "clip spectrum", Color32::from_rgb(236, 128, 72), 1.6, LineStyle::Solid, "dB", pts);
                hv
            });
            viewkit::order_lines(ui, &resp.transform, &ord, &xs);
            resp.inner.paint(ui, &resp.transform, if ord.on_axis() { "order" } else { "f" }, &xs.shown);
            viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(x_axis), Some(("level (rel.)", "dB")));
        }
    }
}
