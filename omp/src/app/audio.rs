//! Audio tab of the results: listen to any acoustic result of a run. Time-domain pressure signals
//! (microphones, pipe and volume pressures recorded at every study step) are resampled to an
//! audio rate; frequency responses (sound pressure, SPL, transmission loss spectra) filter an
//! impulse, noise, a sweep or a harmonic tone. Clips play through the system audio player and
//! can be saved as WAV files.

use super::icons::{self, ui};
use super::theme;
use super::viewkit;
use eframe::egui::{self, RichText};
use egui_plot::LineStyle;
use omp::audio::{self, Clip, Excitation, Settings, Source};
use omp::psychoacoustics::{self, AirProperties, FieldType, HrtfModel, ListenerPose, TonalityResult, Weighting};
use omp::run::CaseResult;
use std::collections::HashMap;
use std::sync::mpsc;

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
                spec_hz = acc
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(k, a)| [k as f64 * df, 10.0 * (a / count as f64).max(1e-20).log10()])
                    .collect();
            }
        }
        CachedClip { key, clip, env_hi, env_lo, spec_hz }
    }
}

struct CachedPsycho {
    key: (ClipKey, FieldType),
    loudness_sone: f64,
    loudness_phon: f64,
    spl_dba: f64,
    sharpness_acum: f64,
    roughness_asper: f64,
    fluctuation_vacil: f64,
    tonality: TonalityResult,
}

impl CachedPsycho {
    fn compute(key: ClipKey, clip: &Clip, field: FieldType, calibrated_pa: bool, full_scale: f64) -> Self {
        let fs = clip.rate.max(1) as f64;
        // Cap analysis window to 8 s so long clips remain responsive in the GUI
        let max_n = ((clip.rate as usize) * 8).min(clip.samples.len());
        let scale = if calibrated_pa {
            full_scale
        } else if clip.peak > 0.0 && clip.peak.is_finite() {
            clip.peak
        } else {
            1.0
        };
        let pa: Vec<f64> = clip.samples[..max_n].iter().map(|&v| v as f64 * scale).collect();
        let loud = psychoacoustics::zwicker_loudness(&pa, fs, field);
        let spl_dba = psychoacoustics::equivalent_level(&pa, fs, Weighting::A);
        let sharpness_acum = psychoacoustics::sharpness_from_specific(&loud.specific_loudness);
        let roughness_asper = psychoacoustics::roughness(&pa, fs);
        let fluctuation_vacil = psychoacoustics::fluctuation_strength(&pa, fs);
        let tonality = psychoacoustics::analyze_tonality(&pa, fs);
        CachedPsycho {
            key: (key, field),
            loudness_sone: loud.loudness_sone,
            loudness_phon: loud.loudness_phon,
            spl_dba,
            sharpness_acum,
            roughness_asper,
            fluctuation_vacil,
            tonality,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AudioDrawerTab {
    Synthesis,
    Realism,
    Psychoacoustics,
    Binaural,
}

enum BinauralJobResult {
    Saved(String),
    Audition(std::path::PathBuf),
}

pub struct AudioView {
    /// selected source: (case, label)
    pub sel: Option<(usize, String)>,
    pub set: Settings,
    per_source: HashMap<(usize, String), Settings>,
    clip: Option<CachedClip>,
    psycho: Option<CachedPsycho>,
    psycho_field: FieldType,
    psycho_pending: Option<(ClipKey, FieldType)>,
    psycho_rx: Option<mpsc::Receiver<CachedPsycho>>,
    binaural_az_deg: f64,
    binaural_el_deg: f64,
    binaural_dist_m: f64,
    binaural_rx: Option<mpsc::Receiver<Result<BinauralJobResult, String>>>,
    failed_key: Option<(usize, String, (usize, usize))>,
    pub error: Option<String>,
    player: Option<std::process::Child>,
    /// restart the player whenever it ends (loop playback, until Stop)
    looping: bool,
    play_start: Option<std::time::Instant>,
    /// seek offset [s] when clicking the waveform
    seek_s: f64,
    play_offset_s: f64,
    playing_binaural: bool,
    /// sidebar filter query for acoustic sources
    tree_search: String,
    /// collapsible settings/analysis drawer above the plots
    drawer_open: bool,
    drawer_tab: AudioDrawerTab,
    /// set by caller to reset waveform and spectrum plot bounds
    pub reset_plots: bool,
    pub message: String,
}

impl Default for AudioView {
    fn default() -> Self {
        Self {
            sel: None,
            set: Settings::default(),
            per_source: HashMap::new(),
            clip: None,
            psycho: None,
            psycho_field: FieldType::Free,
            psycho_pending: None,
            psycho_rx: None,
            binaural_az_deg: 30.0,
            binaural_el_deg: 0.0,
            binaural_dist_m: 2.0,
            binaural_rx: None,
            failed_key: None,
            error: None,
            player: None,
            looping: false,
            play_start: None,
            seek_s: 0.0,
            play_offset_s: 0.0,
            playing_binaural: false,
            tree_search: String::new(),
            drawer_open: false,
            drawer_tab: AudioDrawerTab::Synthesis,
            reset_plots: false,
            message: String::new(),
        }
    }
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

fn tmp_binaural_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("omp_audio_binaural_{}.wav", std::process::id()))
}

fn source_fingerprint(r: &CaseResult, src: &Source) -> (usize, usize) {
    match src.kind {
        audio::SourceKind::Track(i) => {
            r.audio.get(i).map(|t| (t.data.as_ptr() as usize, t.data.len())).unwrap_or((0, 0))
        }
        audio::SourceKind::Channel(i) => r.data.get(i).map(|d| (d.as_ptr() as usize, d.len())).unwrap_or((0, 0)),
        audio::SourceKind::Spectrum { amp, .. } => {
            r.spectra.get(amp).map(|s| (s.data.as_ptr() as usize, s.data.len())).unwrap_or((0, 0))
        }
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
        self.psycho = None;
        self.psycho_pending = None;
        self.psycho_rx = None;
        self.binaural_rx = None;
        self.failed_key = None;
        self.error = None;
        self.play_start = None;
        self.seek_s = 0.0;
        self.play_offset_s = 0.0;
        self.playing_binaural = false;
        self.message.clear();
    }

    pub fn stop(&mut self) {
        self.looping = false;
        self.playing_binaural = false;
        if let Some(mut c) = self.player.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn start_clip_playback(&mut self, clip: &Clip, start_s: f64) {
        let dur = clip.seconds().max(0.0);
        let offset = start_s.clamp(0.0, (dur - 0.02).max(0.0));
        let start_idx = ((offset * clip.rate.max(1) as f64).round() as usize).min(clip.samples.len());
        let p = tmp_path();
        let looped = self.set.looped && offset <= 1e-6;
        let file = if looped {
            audio::repeated(clip, 30.0)
        } else if start_idx > 0 && start_idx < clip.samples.len() {
            Clip {
                rate: clip.rate,
                samples: clip.samples[start_idx..].to_vec(),
                peak: clip.peak,
                note: clip.note.clone(),
                clipped: clip.clipped,
            }
        } else {
            clip.clone()
        };
        match audio::write_wav(&p, &file).and_then(|_| audio::play(&p)) {
            Ok(c) => {
                self.stop();
                self.player = Some(c);
                self.looping = looped;
                self.play_offset_s = offset;
                self.play_start = Some(std::time::Instant::now());
                self.error = None;
                self.message.clear();
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn spawn_binaural(&mut self, clip: Clip, out_path: Option<std::path::PathBuf>) {
        let az = self.binaural_az_deg.to_radians();
        let el = self.binaural_el_deg.to_radians();
        let d = self.binaural_dist_m.max(0.3);
        let (tx, rx) = mpsc::channel();
        self.binaural_rx = Some(rx);
        std::thread::spawn(move || {
            let mono: Vec<f64> = clip.samples.iter().map(|&v| v as f64).collect();
            let fs = clip.rate.max(1) as f64;
            // ListenerPose::default() has forward=+X, up=+Z, right=cross(fwd,up)=-Y
            let src_pos = [d * el.cos() * az.cos(), -d * el.cos() * az.sin(), d * el.sin()];
            let res = match psychoacoustics::render_binaural_trajectory(
                &mono,
                fs,
                &|_| src_pos,
                &|_| ListenerPose::default(),
                &HrtfModel::default(),
                Some(AirProperties::default()),
            ) {
                Ok((mut left, mut right)) => {
                    let pk = left.iter().chain(right.iter()).fold(0.0f64, |m, &v| m.max(v.abs()));
                    if pk > 1e-12 {
                        let g = 0.9 / pk;
                        for v in &mut left {
                            *v *= g;
                        }
                        for v in &mut right {
                            *v *= g;
                        }
                    }
                    let wav = psychoacoustics::write_stereo_wav(&left, &right, clip.rate);
                    if let Some(path) = out_path {
                        std::fs::write(&path, &wav)
                            .map(|_| BinauralJobResult::Saved(format!("Saved binaural stereo WAV {}", path.display())))
                            .map_err(|e| format!("Failed to write {}: {e}", path.display()))
                    } else {
                        let path = tmp_binaural_path();
                        std::fs::write(&path, &wav)
                            .map(|_| BinauralJobResult::Audition(path))
                            .map_err(|e| format!("Failed to write temporary binaural WAV: {e}"))
                    }
                }
                Err(e) => Err(e),
            };
            let _ = tx.send(res);
        });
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
            && cached.key == key
        {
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
        self.seek_s = 0.0;
        self.play_offset_s = 0.0;
    }

    /// Source list of the shown case.
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let Some(r) = results.get(case) else { return };
        let srcs = audio::sources(r);
        if self.sel.as_ref().is_none_or(|(c, l)| *c != case || !srcs.iter().any(|s| &s.label() == l)) {
            // default: a microphone, else the first recorded signal, else the first source
            let pick = srcs
                .iter()
                .find(|s| s.name.contains("sound pressure") && !s.is_spectrum())
                .or_else(|| srcs.iter().find(|s| s.name.contains("SPL") || s.name.contains("sound")))
                .or(srcs.first());
            if let Some(s) = pick {
                let key = (case, s.label());
                self.set = self.per_source.get(&key).cloned().unwrap_or_else(|| default_settings_for(s));
                self.sel = Some(key);
                self.failed_key = None;
                self.seek_s = 0.0;
            } else {
                self.sel = None;
            }
        }
        if srcs.is_empty() {
            ui.label(RichText::new("No acoustic results in this case.").weak());
            return;
        }
        let q = self.tree_search.trim().to_ascii_lowercase();
        let matched_total = if q.is_empty() {
            srcs.len()
        } else {
            srcs.iter()
                .filter(|s| s.label().to_ascii_lowercase().contains(&q) || s.detail().to_ascii_lowercase().contains(&q))
                .count()
        };
        let badge = (!q.is_empty()).then(|| format!("{matched_total}/{}", srcs.len()));
        viewkit::search_box(
            ui,
            ui.make_persistent_id("audio_tree_search"),
            &mut self.tree_search,
            "Filter audio sources…",
            badge.as_deref(),
        );
        ui.add_space(theme::SP_XS);
        let q = self.tree_search.trim().to_ascii_lowercase();
        let groups: [(&str, &str, fn(&Source) -> bool); 3] = [
            (
                "Recorded Signals",
                "Recorded at every study step; microphones give the radiated sound, others are internal pressures",
                |s| matches!(s.kind, audio::SourceKind::Track(_)),
            ),
            ("Output Channels", "Pressure channels at the output interval", |s| {
                matches!(s.kind, audio::SourceKind::Channel(_))
            }),
            ("Frequency Responses", "Acoustic spectra rendered as filters", |s| s.is_spectrum()),
        ];
        egui::ScrollArea::vertical().id_salt("audio_tree").show(ui, |ui| {
            let mut any_shown = false;
            for (title, hint, f) in groups {
                let items: Vec<&Source> = srcs
                    .iter()
                    .filter(|s| {
                        f(s) && (q.is_empty()
                            || s.label().to_ascii_lowercase().contains(&q)
                            || s.detail().to_ascii_lowercase().contains(&q))
                    })
                    .collect();
                if items.is_empty() {
                    continue;
                }
                any_shown = true;
                egui::CollapsingHeader::new(RichText::new(format!("{title} ({})", items.len())).strong())
                    .id_salt(("audio_grp", title))
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.label(RichText::new(hint).small().weak());
                        for s in items {
                            let on = self.sel.as_ref().is_some_and(|(c, l)| *c == case && *l == s.label());
                            if ui.selectable_label(on, s.label()).on_hover_text(s.detail()).clicked() {
                                self.select_source(case, s);
                            }
                        }
                    });
            }
            if !any_shown {
                ui.label(RichText::new("No matching audio sources.").small().weak());
            }
        });
    }

    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case: usize) {
        let dark = ui.visuals().dark_mode;
        // Poll background workers before painting
        if let Some(rx) = &self.psycho_rx {
            match rx.try_recv() {
                Ok(done) => {
                    self.psycho = Some(done);
                    self.psycho_pending = None;
                    self.psycho_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.psycho_pending = None;
                    self.psycho_rx = None;
                }
            }
        }
        if let Some(rx) = &self.binaural_rx {
            match rx.try_recv() {
                Ok(Ok(BinauralJobResult::Saved(msg))) => {
                    self.message = msg;
                    self.error = None;
                    self.binaural_rx = None;
                }
                Ok(Ok(BinauralJobResult::Audition(path))) => {
                    self.binaural_rx = None;
                    match audio::play(&path) {
                        Ok(child) => {
                            self.stop();
                            self.player = Some(child);
                            self.playing_binaural = true;
                            self.play_offset_s = 0.0;
                            self.play_start = Some(std::time::Instant::now());
                            self.error = None;
                            self.message = "Playing binaural HRTF stereo preview".into();
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                Ok(Err(e)) => {
                    self.error = Some(e);
                    self.binaural_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.binaural_rx = None;
                }
            }
        }

        let Some((c, r, src)) = self.current(results, case) else {
            viewkit::empty_state(
                ui,
                ui::PHYS_ACOUSTICS,
                "No Acoustic Source Selected",
                "Select a recorded signal, pressure channel, or frequency response in the list on the left to listen and inspect its spectrum.",
            );
            return;
        };
        let fp = source_fingerprint(r, &src);
        let playing = self.playing();
        if playing {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }

        egui::ScrollArea::vertical().id_salt("audio_main_scroll").auto_shrink([false, false]).show(ui, |ui| {
            // Header + transport toolbar
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(src.label()).strong().size(15.0));
                ui.label(RichText::new(src.detail()).weak());
            });
            ui.add_space(theme::SP_XS);

            ui.horizontal_wrapped(|ui| {
                let space = viewkit::playback_space_pressed(ui);
                if playing {
                    if ui.add(icons::button(ui::STOP, "Stop")).on_hover_text("Stop playback (Space)").clicked() || space {
                        self.stop();
                    }
                } else if (ui.add(icons::button(ui::PLAY, "Play")).on_hover_text("Render the clip and play it with the system audio player (Space)").clicked() || space)
                    && let Some(clip) = self.render(results, case)
                {
                    let start = self.seek_s;
                    self.start_clip_playback(&clip, start);
                }
                if ui.button("Render").on_hover_text("Render the clip for the preview below").clicked() {
                    self.render(results, case);
                }
                if ui.add(icons::button(ui::SAVE, "Save WAV…")).clicked()
                    && let Some(clip) = self.render(results, case)
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("WAV audio", &["wav"])
                        .set_file_name(format!("{}.wav", audio::file_stem(&src)))
                        .save_file()
                {
                    match audio::write_wav(&path, &clip) {
                        Ok(()) => {
                            self.message = format!("Saved {}", path.display());
                            self.error = None;
                        }
                        Err(e) => self.error = Some(e),
                    }
                }
                if ui
                    .button("Save All…")
                    .on_hover_text("Save every source of this case as WAV files into a folder")
                    .clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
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
                ui.separator();
                let settings_btn = ui
                    .add(icons::selectable(self.drawer_open, ui::SLIDERS, "Settings & Analysis"))
                    .on_hover_text("Toggle Synthesis Settings, Realism, Psychoacoustics (ISO 532-1), and Binaural HRTF");
                if settings_btn.clicked() {
                    self.drawer_open = !self.drawer_open;
                }
                if self.seek_s > 1e-6 && ui.small_button("Seek 0 s").on_hover_text("Reset waveform seek cursor to start").clicked() {
                    self.seek_s = 0.0;
                }
            });

            // Auto-render preview when switching to a source (or when underlying data changes)
            let need_preview = self.clip.as_ref().is_none_or(|cc| cc.key.0 != c || cc.key.1 != src.label() || cc.key.2 != fp);
            if need_preview && self.failed_key.as_ref() != Some(&(c, src.label(), fp)) {
                self.render(results, case);
            }

            // Collapsible Settings & Analysis drawer (tabs keep plots visible and prevent clipping)
            if self.drawer_open {
                ui.add_space(theme::SP_XS);
                egui::Frame::NONE
                    .fill(theme::card_fill(dark, false))
                    .stroke(egui::Stroke::new(1.0, theme::card_stroke(dark)))
                    .corner_radius(theme::R_MD)
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(&mut self.drawer_tab, AudioDrawerTab::Synthesis, "Synthesis");
                            ui.selectable_value(&mut self.drawer_tab, AudioDrawerTab::Realism, "Realism");
                            ui.selectable_value(&mut self.drawer_tab, AudioDrawerTab::Psychoacoustics, "Psychoacoustics");
                            ui.selectable_value(&mut self.drawer_tab, AudioDrawerTab::Binaural, "Binaural HRTF");
                        });
                        ui.separator();

                        let before_set = self.set.clone();
                        match self.drawer_tab {
                            AudioDrawerTab::Synthesis => {
                                let s = &mut self.set;
                                egui::Grid::new("audio_settings").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                                    ui.label("Sample Rate");
                                    egui::ComboBox::from_id_salt("audio_rate").selected_text(format!("{} Hz", s.rate)).show_ui(ui, |ui| {
                                        for r in [22_050u32, 44_100, 48_000, 96_000] {
                                            ui.selectable_value(&mut s.rate, r, format!("{r} Hz"));
                                        }
                                    });
                                    ui.end_row();
                                    ui.label("Playback Speed").on_hover_text("1 = real time. Below 1 plays slower and lower (e.g. 0.05 brings 20 kHz detonation waves down to 1 kHz); above 1 faster and higher.");
                                    ui.horizontal_wrapped(|ui| {
                                        super::numfield::bounded_drag(ui, &mut s.speed, 1e-4_f64, 1e4_f64, |dv| dv.speed(0.01).max_decimals(4).suffix(" ×"));
                                        for v in [1.0, 0.5, 0.1, 0.01] {
                                            if ui.small_button(format!("{}×", viewkit::fmt2(v))).clicked() {
                                                s.speed = v;
                                            }
                                        }
                                    });
                                    ui.end_row();
                                    ui.label("Length");
                                    ui.horizontal_wrapped(|ui| {
                                        super::numfield::bounded_drag(ui, &mut s.seconds, 0.0_f64, 120.0_f64, |dv| dv.speed(0.1).suffix(" s"));
                                        ui.checkbox(&mut s.looped, "Loop").on_hover_text("Play the clip over and over (seamless) until Stop; a periodic time signal shorter than the length is also continued with cross-faded cycles up to it.");
                                    });
                                    ui.end_row();
                                    if src.is_spectrum() {
                                        ui.label("Excitation");
                                        ui.horizontal_wrapped(|ui| {
                                            egui::ComboBox::from_id_salt("audio_exc").selected_text(s.excitation.name()).show_ui(ui, |ui| {
                                                for e in Excitation::ALL {
                                                    ui.selectable_value(&mut s.excitation, e, e.name());
                                                }
                                            });
                                            if s.excitation == Excitation::Harmonic {
                                                super::numfield::bounded_drag(ui, &mut s.f0, 1.0_f64, 10_000.0_f64, |dv| dv.speed(1.0).prefix("f₀ ").suffix(" Hz"))
                                                    .on_hover_text("Fundamental of the tone: harmonics up to the response's range, weighted by it");
                                            }
                                        });
                                        ui.end_row();
                                    } else {
                                        ui.label("Start At").on_hover_text("Skip the start-up transient of the simulation");
                                        super::numfield::bounded_drag(ui, &mut s.t_from, 0.0_f64, src.duration.max(0.0), |dv| dv.speed(src.duration.max(1e-6) * 0.005).suffix(" s").max_decimals(6));
                                        ui.end_row();
                                        ui.label("Level");
                                        ui.horizontal_wrapped(|ui| {
                                            ui.radio_value(&mut s.normalize, true, "Normalized (−1 dBFS)");
                                            ui.radio_value(&mut s.normalize, false, "Calibrated");
                                            if !s.normalize {
                                                super::numfield::bounded_drag(ui, &mut s.full_scale, 1e-3_f64, 1e7_f64, |dv| dv.speed(0.5).prefix("full scale ").suffix(" Pa"))
                                                    .on_hover_text(format!("This pressure plays at full scale ({} dB SPL peak)", viewkit::fmt2(20.0 * (s.full_scale / 2e-5).log10())));
                                            }
                                        });
                                        ui.end_row();
                                    }
                                    ui.label("High-Pass");
                                    super::numfield::bounded_drag(ui, &mut s.highpass, 0.0_f64, 2000.0_f64, |dv| dv.speed(1.0).suffix(" Hz"))
                                        .on_hover_text("Removes the mean pressure and slow drift of the clip");
                                    ui.end_row();
                                    ui.label("Low-Pass");
                                    super::numfield::bounded_drag(ui, &mut s.lowpass, 1000.0_f64, audio::MAX_AUDIO_HZ, |dv| dv.speed(50.0).suffix(" Hz"))
                                        .on_hover_text("Limits the preview to the audible band (at most 20 kHz)");
                                    ui.end_row();
                                });
                                if let Some(res_hz) = src.resolved {
                                    ui.add_space(theme::SP_XS);
                                    ui.label(RichText::new(format!("The gas grid resolves sound up to ≈ {} kHz (ten cells per wavelength); finer pipe cells give more high-frequency content.", viewkit::fmt2(res_hz * 1e-3))).small().weak());
                                }
                            }
                            AudioDrawerTab::Realism => {
                                let s = &mut self.set;
                                ui.checkbox(&mut s.realism, "Enable additional postprocessing").on_hover_text(
                                    "Adds synthesized cycle-to-cycle variation, broadband turbulent flow noise and room reflections. Off: simulated signal only.",
                                );
                                if s.realism {
                                    ui.add_space(theme::SP_XS);
                                    egui::Grid::new("audio_realism_grid").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                                        let periodic = !src.is_spectrum() || s.excitation == Excitation::Harmonic;
                                        if periodic {
                                            ui.label("Cycle Variation");
                                            let mut pct = s.variation * 100.0;
                                            if super::numfield::bounded_drag(ui, &mut pct, 0.0_f64, 20.0_f64, |dv| dv.speed(0.1).suffix(" %"))
                                                .on_hover_text("Strength and duration differences between successive cycles (engines: 1–5 %)")
                                                .changed()
                                            {
                                                s.variation = pct / 100.0;
                                            }
                                            ui.end_row();
                                            ui.label("Flow Noise");
                                            ui.horizontal_wrapped(|ui| {
                                                super::numfield::bounded_drag(ui, &mut s.noise_db, -60.0_f64, 6.0_f64, |dv| dv.speed(0.5).suffix(" dB"))
                                                    .on_hover_text("Broadband turbulence noise (250 Hz – 4 kHz) relative to the signal; −60 dB: none");
                                                ui.label(RichText::new("re signal").weak());
                                            });
                                            ui.end_row();
                                        }
                                        ui.label("Room Reflections");
                                        let mut pct = s.room * 100.0;
                                        if super::numfield::bounded_drag(ui, &mut pct, 0.0_f64, 100.0_f64, |dv| dv.speed(1.0).suffix(" %"))
                                            .on_hover_text("Reflections of a small room / surroundings (0 %: anechoic)")
                                            .changed()
                                        {
                                            s.room = pct / 100.0;
                                        }
                                        ui.end_row();
                                    });
                                }
                            }
                            AudioDrawerTab::Psychoacoustics => {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Field Incidence");
                                    ui.radio_value(&mut self.psycho_field, FieldType::Free, "Free");
                                    ui.radio_value(&mut self.psycho_field, FieldType::Diffuse, "Diffuse");
                                });
                                if let Some(cached) = &self.clip {
                                    let key_clone = cached.key.clone();
                                    let calibrated_pa = !cached.key.3.normalize && !src.is_spectrum();
                                    let full_scale = cached.key.3.full_scale;
                                    let target = (key_clone.clone(), self.psycho_field);
                                    let up_to_date = self.psycho.as_ref().is_some_and(|p| p.key == target);
                                    let already_pending = self.psycho_pending.as_ref() == Some(&target);
                                    if !up_to_date && !already_pending {
                                        let clip_bg = cached.clip.clone();
                                        let field = self.psycho_field;
                                        let (tx, rx) = mpsc::channel();
                                        self.psycho_pending = Some(target);
                                        self.psycho_rx = Some(rx);
                                        std::thread::spawn(move || {
                                            let res = CachedPsycho::compute(key_clone, &clip_bg, field, calibrated_pa, full_scale);
                                            let _ = tx.send(res);
                                        });
                                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
                                    }
                                    if !up_to_date {
                                        ui.horizontal(|ui| {
                                            ui.spinner();
                                            ui.label(RichText::new("Computing ISO 532-1 psychoacoustic metrics…").weak());
                                        });
                                    } else if let Some(p) = &self.psycho {
                                        egui::Grid::new("audio_psycho_grid")
                                            .num_columns(4)
                                            .spacing([14.0, 4.0])
                                            .striped(true)
                                            .show(ui, |ui| {
                                                ui.label(RichText::new("Zwicker Loudness").weak());
                                                ui.label(RichText::new(format!("{} sone ({} phon)", viewkit::fmt2(p.loudness_sone), viewkit::fmt2(p.loudness_phon))).strong());
                                                ui.label(RichText::new("A-Weighted SPL").weak());
                                                ui.label(RichText::new(format!("{} dBA", viewkit::fmt2(p.spl_dba))).strong());
                                                ui.end_row();

                                                ui.label(RichText::new("Sharpness").weak());
                                                ui.label(format!("{} acum", viewkit::fmt2(p.sharpness_acum)));
                                                ui.label(RichText::new("Roughness").weak());
                                                ui.label(format!("{} asper", viewkit::fmt2(p.roughness_asper)));
                                                ui.end_row();

                                                ui.label(RichText::new("Fluctuation Strength").weak());
                                                ui.label(format!("{} vacil", viewkit::fmt2(p.fluctuation_vacil)));
                                                ui.label(RichText::new("Tonal Audibility ΔL_ta / Aures").weak());
                                                ui.label(format!("{} dB ({} tu)", viewkit::fmt2(p.tonality.delta_l_ta_db), viewkit::fmt2(p.tonality.aures_tu)));
                                                ui.end_row();

                                                ui.label(RichText::new("ECMA-74 TNR / PR").weak());
                                                ui.label(format!("{} dB / {} dB", viewkit::fmt2(p.tonality.tnr_db), viewkit::fmt2(p.tonality.pr_db)));
                                                ui.label(RichText::new("Dominant Tone").weak());
                                                if p.tonality.prominent {
                                                    ui.colored_label(
                                                        theme::warn(dark),
                                                        format!("{} Hz (prominent)", viewkit::fmt2(p.tonality.tone_freq_hz)),
                                                    );
                                                } else if p.tonality.tone_freq_hz > 0.0 {
                                                    ui.label(format!("{} Hz (non-prominent)", viewkit::fmt2(p.tonality.tone_freq_hz)));
                                                } else {
                                                    ui.label(RichText::new("None").weak());
                                                }
                                                ui.end_row();
                                            });
                                    }
                                } else {
                                    ui.label(RichText::new("Render a clip first to compute psychoacoustics.").weak());
                                }
                            }
                            AudioDrawerTab::Binaural => {
                                let busy = self.binaural_rx.is_some();
                                let file_stem = audio::file_stem(&src);
                                let clip_opt = self.clip.as_ref().map(|cc| cc.clip.clone());
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Azimuth");
                                    ui.add(egui::Slider::new(&mut self.binaural_az_deg, -180.0..=180.0).suffix("°").max_decimals(0));
                                    ui.label("Elevation");
                                    ui.add(egui::Slider::new(&mut self.binaural_el_deg, -45.0..=90.0).suffix("°").max_decimals(0));
                                    ui.label("Distance");
                                    super::numfield::bounded_drag(ui, &mut self.binaural_dist_m, 0.3_f64, 100.0_f64, |dv| dv.speed(0.1).suffix(" m"));
                                });
                                ui.add_space(theme::SP_XS);
                                ui.horizontal_wrapped(|ui| {
                                    if busy {
                                        ui.spinner();
                                        ui.label(RichText::new("Rendering KEMAR spherical HRTF stereo audio…").weak());
                                    } else {
                                        if ui
                                            .add_enabled(clip_opt.is_some(), icons::button(ui::PLAY, "Audition Binaural"))
                                            .on_hover_text("Spatialize the active clip with KEMAR HRTF + ISO 9613-1 air absorption in the background and play stereo preview")
                                            .clicked()
                                            && let Some(clip) = clip_opt.clone()
                                        {
                                            self.spawn_binaural(clip, None);
                                        }
                                        if ui
                                            .add_enabled(clip_opt.is_some(), icons::button(ui::SAVE, "Save Binaural WAV…"))
                                            .on_hover_text("Spatialize and save as 16-bit stereo WAV")
                                            .clicked()
                                            && let Some(clip) = clip_opt
                                            && let Some(path) = rfd::FileDialog::new()
                                                .add_filter("Stereo WAV audio", &["wav"])
                                                .set_file_name(format!("{file_stem}_binaural.wav"))
                                                .save_file()
                                        {
                                            self.spawn_binaural(clip, Some(path));
                                        }
                                    }
                                });
                            }
                        }
                        if self.set != before_set {
                            self.per_source.insert((c, src.label()), self.set.clone());
                            self.failed_key = None;
                        }
                    });
            }

            if let Some(e) = &self.error {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, viewkit::Severity::Error, e);
            }
            if !self.message.is_empty() {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, viewkit::Severity::Success, &self.message);
            }

            // Preview of the last rendered clip of this selection
            let Some(cached) = &self.clip else {
                ui.add_space(theme::SP_SM);
                viewkit::empty_state(ui, ui::PLAY, "Ready to Preview", "Press Play or Render to generate the audio clip and inspect its waveform and spectrum.");
                return;
            };
            if cached.key.0 != c || cached.key.1 != src.label() || cached.key.2 != fp {
                ui.add_space(theme::SP_SM);
                viewkit::empty_state(ui, ui::PLAY, "Ready to Preview", "Press Play or Render to generate the audio clip for this source.");
                return;
            }
            let clip_note = cached.clip.note.clone();
            let clip_secs = cached.clip.seconds();
            let clip_rate = cached.clip.rate;
            let clip_peak = cached.clip.peak;
            let clip_clipped = cached.clip.clipped;
            let clip_len = cached.clip.samples.len();
            let set = cached.key.3.clone();
            ui.add_space(theme::SP_XS);
            ui.separator();
            let stale = set != self.set;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!(
                    "{}: {} at {} Hz{}{}",
                    clip_note,
                    viewkit::fmt_time(clip_secs),
                    clip_rate,
                    if !set.normalize && !src.is_spectrum() { format!(", peak {} Pa", viewkit::fmt2(clip_peak)) } else { String::new() },
                    if stale { " — settings changed, press Render" } else { "" }
                )).small());
                ui.label(RichText::new("Click waveform to seek").small().weak());
            });
            if clip_clipped {
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Warn,
                    "The calibrated level exceeds full scale: samples are clipped — raise Full Scale in Settings.",
                );
            }

            let reset_now = std::mem::take(&mut self.reset_plots);
            let h = ((ui.available_height() - 16.0) * 0.5).max(160.0);
            let t_sel = viewkit::UnitSel::get(ui.ctx(), "s");
            let wave_id = ("audio_wave", c, src.label(), clip_len, clip_rate, t_sel.shown.as_str());
            let env_hi: Vec<[f64; 2]> = cached.env_hi.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect();
            let env_lo: Vec<[f64; 2]> = cached.env_lo.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect();
            let wave_col = theme::series_line(0, dark);
            let spec_col = theme::series_line(1, dark);
            let mut w_plot = viewkit::with_legend(ui, viewkit::plot(wave_id).height(h).include_y(-1.0).include_y(1.0));
            if reset_now {
                w_plot = w_plot.reset();
            }
            let w_resp = w_plot.show(ui, |pu| {
                let mut hv = viewkit::Hover::begin(pu, None);
                hv.line(pu, "max", wave_col, 1.4, LineStyle::Solid, "", env_hi);
                hv.line(pu, "min", wave_col, 1.4, LineStyle::Solid, "", env_lo);
                hv
            });
            // Interactive waveform click-to-seek
            let mut clicked_seek: Option<f64> = None;
            if w_resp.response.clicked()
                && let Some(pos) = w_resp.response.interact_pointer_pos()
                && w_resp.transform.frame().contains(pos)
            {
                let x_disp = w_resp.transform.value_from_position(pos).x;
                let t_s = if t_sel.a.abs() > 1e-30 { (x_disp - t_sel.b) / t_sel.a } else { x_disp };
                clicked_seek = Some(t_s.clamp(0.0, clip_secs.max(0.0)));
            }
            if playing && let Some(t0) = self.play_start {
                let dur = clip_secs.max(1e-6);
                let elapsed = t0.elapsed().as_secs_f64();
                let cur_t = if self.looping { (self.play_offset_s + elapsed) % dur } else { (self.play_offset_s + elapsed).min(dur) };
                viewkit::now_line_themed(ui, &w_resp.transform, t_sel.v(cur_t));
            } else if self.seek_s > 1e-6 {
                viewkit::now_line_themed(ui, &w_resp.transform, t_sel.v(self.seek_s.min(clip_secs)));
            }
            w_resp.inner.paint(ui, &w_resp.transform, "t", &t_sel.shown);
            viewkit::axis_chips(ui, &w_resp.response, &w_resp.transform, Some(("clip time", "s")), Some(("amplitude", "")));

            if !cached.spec_hz.is_empty() {
                let ord = viewkit::Orders::get(ui.ctx());
                let hz_sel = viewkit::UnitSel::get(ui.ctx(), "Hz");
                let xs = ord.x_sel(&hz_sel);
                let pts: Vec<[f64; 2]> = cached.spec_hz.iter().map(|p| [xs.v(p[0]), p[1]]).collect();
                let x_axis = if ord.on_axis() { ("order (f / f₀)", "order") } else { ("frequency", "Hz") };
                let spec_id = ("audio_spec", c, src.label(), clip_len, clip_rate, ord.on_axis(), ord.f0.to_bits(), xs.shown.as_str());
                let mut s_plot = viewkit::with_legend(ui, viewkit::plot(spec_id).height(h));
                if reset_now {
                    s_plot = s_plot.reset();
                }
                let resp = s_plot.show(ui, |pu| {
                    let mut hv = viewkit::Hover::begin(pu, None);
                    hv.line(pu, "clip spectrum", spec_col, 1.6, LineStyle::Solid, "dB", pts);
                    hv
                });
                viewkit::order_lines(ui, &resp.transform, &ord, &xs);
                resp.inner.paint(ui, &resp.transform, if ord.on_axis() { "order" } else { "f" }, &xs.shown);
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(x_axis), Some(("level (rel.)", "dB")));
            }

            if let Some(t_seek) = clicked_seek {
                self.seek_s = t_seek;
                if playing && !self.playing_binaural && let Some(clip) = self.clip.as_ref().map(|cc| cc.clip.clone()) {
                    self.start_clip_playback(&clip, t_seek);
                }
            }
        });
    }
}
