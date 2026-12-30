//! Audio tab of the results: listen to any acoustic result of a run. Time-domain pressure signals
//! (microphones, pipe and volume pressures recorded at every study step) are resampled to an
//! audio rate; frequency responses (sound pressure, SPL, transmission loss spectra) filter an
//! impulse, noise, a sweep or a harmonic tone. Clips play through the system audio player and
//! can be saved as WAV files.

use super::icons::{self, ui};
use super::theme;
use super::viewer_layout;
use super::viewkit::{self, KpiItem};
use super::waterfall::{self, WaterfallData, WaterfallStyle};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};
use egui_plot::LineStyle;
use omp::audio::{self, Clip, Excitation, Settings, Source};
use omp::colormap::Colormap;
use omp::psychoacoustics::{
    self, AirProperties, FieldType, HrtfModel, ListenerPose, StftConfig, StftResult, ThirdOctaveResult, TonalityResult,
    Weighting, WindowKind,
};
use omp::run::CaseResult;
use std::collections::HashMap;
use std::sync::{Arc, mpsc};

type ClipKey = (usize, String, (usize, usize), Settings);

struct CachedClip {
    key: ClipKey,
    clip: Clip,
    env_hi: Vec<[f64; 2]>,
    env_lo: Vec<[f64; 2]>,
    spec_hz: Vec<[f64; 2]>,
    dom_freq_hz: Option<f64>,
    peak_spl_db: f64,
    third_oct: Option<ThirdOctaveResult>,
    stft: Option<StftResult>,
    stft_db_range: (f64, f64),
}

impl CachedClip {
    fn build(key: ClipKey, clip: Clip, calibrated_pa: bool, full_scale: f64) -> Self {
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
        // Averaged narrowband spectrum of the clip (Hann-windowed segments), cached once per rendered clip
        let mut spec_hz = vec![];
        let mut dom_freq_hz = None;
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
                if let Some(best) = spec_hz.iter().max_by(|a, b| a[1].total_cmp(&b[1]))
                    && best[0].is_finite()
                    && best[0] > 0.0
                {
                    dom_freq_hz = Some(best[0]);
                }
            }
        }

        // Compute Pa-scaled analysis buffer (capped to 8 s so rendering stays responsive)
        let max_n = ((clip.rate as usize) * 8).min(n);
        let scale = if calibrated_pa {
            full_scale
        } else if clip.peak > 0.0 && clip.peak.is_finite() {
            clip.peak
        } else {
            1.0
        };
        let pa: Vec<f64> = clip.samples[..max_n].iter().map(|&v| v as f64 * scale).collect();
        let pa_peak = pa.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let peak_spl_db = psychoacoustics::pa_to_db_spl(pa_peak);

        let third_oct = if pa.len() >= 256 {
            Some(psychoacoustics::third_octave_spectrum(&pa, rate))
        } else {
            None
        };

        let (stft, stft_db_range) = if pa.len() >= 512 {
            let win_len = if pa.len() >= 1024 { 1024 } else { 512 };
            let hop = ((pa.len().saturating_sub(win_len)) / 180).max(win_len / 4).max(64);
            let cfg = StftConfig { window: WindowKind::Hann, win_len, hop, nfft: win_len };
            match psychoacoustics::compute_stft(&pa, rate, &cfg) {
                Ok(res) if !res.mag_db_spl.is_empty() && !res.freq_hz.is_empty() => {
                    let mut db_max = f64::NEG_INFINITY;
                    for frame in &res.mag_db_spl {
                        for &v in frame {
                            if v.is_finite() {
                                db_max = db_max.max(v);
                            }
                        }
                    }
                    let hi = if db_max.is_finite() { db_max } else { 0.0 };
                    let lo = hi - 60.0;
                    (Some(res), (lo, hi))
                }
                _ => (None, (0.0, 60.0)),
            }
        } else {
            (None, (0.0, 60.0))
        };

        CachedClip {
            key,
            clip,
            env_hi,
            env_lo,
            spec_hz,
            dom_freq_hz,
            peak_spl_db,
            third_oct,
            stft,
            stft_db_range,
        }
    }
}

/// Cached GPU texture for the STFT spectrogram card.
struct SpecTexCache {
    key: ClipKey,
    cmap: Colormap,
    tex: egui::TextureHandle,
    n_frames: usize,
    n_bins: usize,
    f_max_hz: f64,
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
    /// colormap for the STFT spectrogram heatmap card
    spec_cmap: Colormap,
    spec_tex: Option<SpecTexCache>,
    /// show 3D stacked-ridge waterfall instead of 2D spectrogram heatmap
    spec_waterfall_3d: bool,
    /// cached WaterfallData converted from STFT for the 3D waterfall view
    spec_wf: Option<(ClipKey, Arc<WaterfallData>)>,
    /// show A-weighted dB(A) vs unweighted dB SPL in the third-octave band chart
    oct_a_weighted: bool,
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
            spec_cmap: Colormap::Viridis,
            spec_tex: None,
            spec_waterfall_3d: false,
            spec_wf: None,
            oct_a_weighted: true,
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
        audio::SourceKind::Channel(i) => {
            let sk = r.store_key();
            let id = (sk.store_id() as usize).wrapping_mul(31).wrapping_add(sk.generation() as usize).wrapping_add(i);
            (id, r.channel_len(i))
        }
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
        self.spec_tex = None;
        self.spec_wf = None;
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
                let calibrated_pa = !self.set.normalize && !src.is_spectrum();
                let full_scale = self.set.full_scale;
                self.clip = Some(CachedClip::build(key, clip.clone(), calibrated_pa, full_scale));
                self.spec_tex = None;
                self.spec_wf = None;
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
                "Recorded signals",
                "Recorded at every study step; microphones give the radiated sound, others are internal pressures",
                |s| matches!(s.kind, audio::SourceKind::Track(_)),
            ),
            ("Output channels", "Pressure channels at the output interval", |s| {
                matches!(s.kind, audio::SourceKind::Channel(_))
            }),
            ("Frequency responses", "Acoustic spectra rendered as filters", |s| s.is_spectrum()),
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

        if self.sel.is_none()
            && let Some((ci, src)) = results
                .get(case)
                .and_then(|r| audio::sources(r).into_iter().next().map(|s| (case, s)))
                .or_else(|| {
                    results.iter().enumerate().find_map(|(i, r)| audio::sources(r).into_iter().next().map(|s| (i, s)))
                })
        {
            self.sel = Some((ci, src.label()));
        }
        let Some((c, r, src)) = self.current(results, case) else {
            egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(12)).show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                viewkit::empty_state(
                    ui,
                    ui::PHYS_ACOUSTICS,
                    "No acoustic source selected",
                    "Select a recorded signal, pressure channel, or frequency response in the list on the left to listen and inspect its spectrum.",
                );
            });
            return;
        };
        let all_srcs = audio::sources(r);
        let fp = source_fingerprint(r, &src);
        let playing = self.playing();
        if playing {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }

        // Auto-render preview when switching to a source (or when underlying data changes)
        let need_preview = self.clip.as_ref().is_none_or(|cc| cc.key.0 != c || cc.key.1 != src.label() || cc.key.2 != fp);
        if need_preview && self.failed_key.as_ref() != Some(&(c, src.label(), fp)) {
            self.render(results, case);
        }

        // Ensure STFT spectrogram GPU texture or 3D waterfall cache is ready before painting
        if let Some(cached) = &self.clip
            && cached.key.0 == c
            && cached.key.1 == src.label()
            && cached.key.2 == fp
            && let Some(stft) = &cached.stft
        {
            if self.spec_waterfall_3d {
                let stale_wf = self.spec_wf.as_ref().is_none_or(|(k, _)| *k != cached.key);
                if stale_wf {
                    self.spec_wf = waterfall::from_stft(stft, Some(16_000.0)).map(|w| (cached.key.clone(), Arc::new(w)));
                }
            } else {
                let stale_tex = self.spec_tex.as_ref().is_none_or(|st| st.key != cached.key || st.cmap != self.spec_cmap);
                if stale_tex {
                    self.spec_tex = build_spectrogram_tex(ui.ctx(), cached.key.clone(), stft, cached.stft_db_range, self.spec_cmap);
                }
            }
        }

        egui::Frame::new()
            .fill(theme::page_fill(dark))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                egui::ScrollArea::vertical().id_salt("audio_main_scroll").auto_shrink([false, false]).show(ui, |ui| {
                    // Top action bar: primary accent Listen/Stop button, source selector, actions, and right-aligned readout chips
                    let mut picked_src: Option<Source> = None;
                    let mut save_wav_req = false;
                    egui::Frame::new()
                        .fill(theme::panel_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_default(dark)))
                        .corner_radius(theme::r_md())
                        .inner_margin(egui::Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let space = viewkit::playback_space_pressed(ui);
                                if playing {
                                    let bg = theme::solid_error_bg(dark);
                                    let ink = theme::on_solid(bg);
                                    let stop_btn = egui::Button::new((
                                        icons::atom_colored(ui::STOP, 14.0, ink),
                                        theme::semibold("Stop").size(12.5).color(ink),
                                    ))
                                    .fill(bg)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(theme::r_sm())
                                    .min_size(Vec2::new(76.0, theme::ctl_h() + 2.0));
                                    if ui.add(stop_btn).on_hover_text("Stop playback (Space)").clicked() || space {
                                        self.stop();
                                    }
                                } else {
                                    let bg = theme::solid_accent_bg(dark);
                                    let ink = theme::on_solid(bg);
                                    let listen_btn = egui::Button::new((
                                        icons::atom_colored(ui::PLAY, 14.0, ink),
                                        theme::semibold("Listen").size(12.5).color(ink),
                                    ))
                                    .fill(bg)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(theme::r_sm())
                                    .min_size(Vec2::new(82.0, theme::ctl_h() + 2.0));
                                    if (ui
                                        .add(listen_btn)
                                        .on_hover_text("Render the clip and play it with the system audio player (Space)")
                                        .clicked()
                                        || space)
                                        && let Some(clip) = self.render(results, case)
                                    {
                                        let start = self.seek_s;
                                        self.start_clip_playback(&clip, start);
                                    }
                                }

                                // Microphone / source selector right beside Listen
                                egui::ComboBox::from_id_salt("audio_top_source_sel")
                                    .selected_text(src.label())
                                    .width(190.0)
                                    .show_ui(ui, |ui| {
                                        for s in &all_srcs {
                                            let on = s.label() == src.label();
                                            if ui.selectable_label(on, s.label()).on_hover_text(s.detail()).clicked() && !on {
                                                picked_src = Some(s.clone());
                                            }
                                        }
                                    });

                                if ui.button("Render").on_hover_text("Render the clip for the preview below").clicked() {
                                    self.render(results, case);
                                }
                                if ui.add(icons::button(ui::SAVE, "Save WAV…")).clicked() {
                                    save_wav_req = true;
                                }
                                if ui
                                    .button("Save all…")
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
                                        match audio::render(r, &s, &set)
                                            .and_then(|clip| audio::write_wav(&dir.join(format!("{}.wav", audio::file_stem(&s))), &clip))
                                        {
                                            Ok(()) => n += 1,
                                            Err(e) => errs.push(format!("{}: {e}", s.label())),
                                        }
                                    }
                                    self.message = format!("{} written to {}", viewkit::plural(n, "WAV file"), dir.display());
                                    self.error = (!errs.is_empty()).then(|| errs.join("\n"));
                                }
                                ui.separator();
                                let settings_btn = ui
                                    .add(icons::selectable(self.drawer_open, ui::SLIDERS, "Settings & analysis"))
                                    .on_hover_text("Toggle synthesis settings, realism, psychoacoustics (ISO 532-1), and binaural HRTF");
                                if settings_btn.clicked() {
                                    self.drawer_open = !self.drawer_open;
                                }
                                if self.seek_s > 1e-6
                                    && ui.small_button("Seek 0 s").on_hover_text("Reset waveform seek cursor to start").clicked()
                                {
                                    self.seek_s = 0.0;
                                }
                            });
                        });

                    if let Some(next_src) = picked_src {
                        self.select_source(c, &next_src);
                        ui.ctx().request_repaint();
                        return;
                    }

                    // Collapsible Settings & analysis drawer (tabs keep plots visible and prevent clipping)
                    if self.drawer_open {
                        ui.add_space(10.0);
                        egui::Frame::new()
                            .fill(theme::panel_fill(dark))
                            .stroke(Stroke::new(1.0, theme::border_default(dark)))
                            .corner_radius(theme::r_md())
                            .inner_margin(egui::Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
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
                                            ui.label("Sample rate");
                                            egui::ComboBox::from_id_salt("audio_rate")
                                                .selected_text(format!("{} Hz", s.rate))
                                                .show_ui(ui, |ui| {
                                                    for r in [22_050u32, 44_100, 48_000, 96_000] {
                                                        ui.selectable_value(&mut s.rate, r, format!("{r} Hz"));
                                                    }
                                                });
                                            ui.end_row();
                                            ui.label("Playback speed").on_hover_text("1 = real time. Below 1 plays slower and lower (e.g. 0.05 brings 20 kHz detonation waves down to 1 kHz); above 1 faster and higher.");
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
                                                    egui::ComboBox::from_id_salt("audio_exc")
                                                        .selected_text(s.excitation.name())
                                                        .show_ui(ui, |ui| {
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
                                                ui.label("Start at").on_hover_text("Skip the start-up transient of the simulation");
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
                                            ui.label("High-pass");
                                            super::numfield::bounded_drag(ui, &mut s.highpass, 0.0_f64, 2000.0_f64, |dv| dv.speed(1.0).suffix(" Hz"))
                                                .on_hover_text("Removes the mean pressure and slow drift of the clip");
                                            ui.end_row();
                                            ui.label("Low-pass");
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
                                                    ui.label("Cycle variation");
                                                    let mut pct = s.variation * 100.0;
                                                    if super::numfield::bounded_drag(ui, &mut pct, 0.0_f64, 20.0_f64, |dv| dv.speed(0.1).suffix(" %"))
                                                        .on_hover_text("Strength and duration differences between successive cycles (engines: 1–5 %)")
                                                        .changed()
                                                    {
                                                        s.variation = pct / 100.0;
                                                    }
                                                    ui.end_row();
                                                    ui.label("Flow noise");
                                                    ui.horizontal_wrapped(|ui| {
                                                        super::numfield::bounded_drag(ui, &mut s.noise_db, -60.0_f64, 6.0_f64, |dv| dv.speed(0.5).suffix(" dB"))
                                                            .on_hover_text("Broadband turbulence noise (250 Hz – 4 kHz) relative to the signal; −60 dB: none");
                                                        ui.label(RichText::new("re signal").weak());
                                                    });
                                                    ui.end_row();
                                                }
                                                ui.label("Room reflections");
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
                                            ui.label("Field incidence");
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
                                                    .spacing([14.0, 5.0])
                                                    .show(ui, |ui| {
                                                        ui.label(RichText::new("Zwicker loudness").weak());
                                                        ui.label(RichText::new(format!("{} sone ({} phon)", viewkit::fmt2(p.loudness_sone), viewkit::fmt2(p.loudness_phon))).strong());
                                                        ui.label(RichText::new("A-weighted SPL").weak());
                                                        ui.label(RichText::new(format!("{} dBA", viewkit::fmt2(p.spl_dba))).strong());
                                                        ui.end_row();

                                                        ui.label(RichText::new("Sharpness").weak());
                                                        ui.label(format!("{} acum", viewkit::fmt2(p.sharpness_acum)));
                                                        ui.label(RichText::new("Roughness").weak());
                                                        ui.label(format!("{} asper", viewkit::fmt2(p.roughness_asper)));
                                                        ui.end_row();

                                                        ui.label(RichText::new("Fluctuation strength").weak());
                                                        ui.label(format!("{} vacil", viewkit::fmt2(p.fluctuation_vacil)));
                                                        ui.label(RichText::new("Tonal audibility ΔL_ta / Aures").weak());
                                                        ui.label(format!("{} dB ({} tu)", viewkit::fmt2(p.tonality.delta_l_ta_db), viewkit::fmt2(p.tonality.aures_tu)));
                                                        ui.end_row();

                                                        ui.label(RichText::new("ECMA-74 TNR / PR").weak());
                                                        ui.label(format!("{} dB / {} dB", viewkit::fmt2(p.tonality.tnr_db), viewkit::fmt2(p.tonality.pr_db)));
                                                        ui.label(RichText::new("Dominant tone").weak());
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
                                                    .add_enabled(clip_opt.is_some(), icons::button(ui::PLAY, "Audition binaural"))
                                                    .on_hover_text("Spatialize the active clip with KEMAR HRTF + ISO 9613-1 air absorption in the background and play stereo preview")
                                                    .clicked()
                                                    && let Some(clip) = clip_opt.clone()
                                                {
                                                    self.spawn_binaural(clip, None);
                                                }
                                                if ui
                                                    .add_enabled(clip_opt.is_some(), icons::button(ui::SAVE, "Save binaural WAV…"))
                                                    .on_hover_text("Spatialize and save as 16-bit stereo WAV")
                                                    .clicked()
                                                    && let Some(clip) = clip_opt
                                                    && let Some(path) = viewkit::save_dialog("Stereo WAV audio", &["wav"], format!("{file_stem}_binaural.wav"))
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
                    let clip_matches = self
                        .clip
                        .as_ref()
                        .is_some_and(|cc| cc.key.0 == c && cc.key.1 == src.label() && cc.key.2 == fp);
                    if !clip_matches {
                        ui.add_space(10.0);
                        viewkit::empty_state(
                            ui,
                            ui::PLAY,
                            "Ready to preview",
                            "Press Listen or Render to generate the audio clip and inspect its waveform, spectrogram, and third-octave bands.",
                        );
                        return;
                    }

                    // Snapshot clip metadata so dashboard cards never contend on &mut self
                    let cached = self.clip.as_ref().unwrap();
                    let clip_note = cached.clip.note.clone();
                    let clip_secs = cached.clip.seconds();
                    let clip_rate = cached.clip.rate;
                    let clip_peak = cached.clip.peak;
                    let clip_clipped = cached.clip.clipped;
                    let clip_len = cached.clip.samples.len();
                    let set = cached.key.3.clone();
                    let dom_freq_hz = cached.dom_freq_hz;
                    let peak_spl_db = cached.peak_spl_db;
                    let stft_db_range = cached.stft_db_range;
                    let overall_dba = cached.third_oct.as_ref().map(|t| t.overall_dba);
                    let overall_spl = cached.third_oct.as_ref().map(|t| t.overall_db_spl);
                    let psycho_ready = self.psycho.as_ref().filter(|p| p.key.0 == cached.key);
                    let psycho_loud = psycho_ready.map(|p| (p.loudness_sone, p.loudness_phon));
                    let psycho_rough = psycho_ready.map(|p| (p.roughness_asper, p.sharpness_acum));
                    let stale = set != self.set;

                    ui.add_space(10.0);

                    // Acoustic KPI strip
                    let dba_val = overall_dba.map(viewkit::fmt2).unwrap_or_else(|| "–".into());
                    let spl_note = overall_spl.map(|v| format!("{} dB SPL", viewkit::fmt2(v)));
                    let pk_val = if peak_spl_db.is_finite() { viewkit::fmt2(peak_spl_db) } else { "–".into() };
                    let pk_note = if !set.normalize && !src.is_spectrum() {
                        format!("{} Pa peak", viewkit::fmt2(clip_peak))
                    } else {
                        "Normalized (−1 dBFS)".into()
                    };
                    let dom_val = dom_freq_hz.map(viewkit::fmt2).unwrap_or_else(|| "–".into());
                    let dom_unit = if dom_freq_hz.is_some() { "Hz" } else { "" };
                    let dur_val = viewkit::fmt_time(clip_secs);
                    let rate_note = format!("{clip_rate} Hz");
                    let loud_val = psycho_loud.map(|(s, _)| viewkit::fmt2(s)).unwrap_or_default();
                    let loud_note = psycho_loud.map(|(_, ph)| format!("{} phon", viewkit::fmt2(ph))).unwrap_or_default();
                    let rough_val = psycho_rough.map(|(r, _)| viewkit::fmt2(r)).unwrap_or_default();
                    let rough_note = psycho_rough.map(|(_, sh)| format!("{} acum", viewkit::fmt2(sh))).unwrap_or_default();

                    let mut kpis: Vec<KpiItem<'_>> = Vec::with_capacity(5);
                    let mut item_dba = KpiItem::new("Overall level", dba_val.as_str(), "dB(A)");
                    if let Some(nt) = spl_note.as_deref() {
                        item_dba = item_dba.with_note(nt, None);
                    }
                    kpis.push(item_dba);
                    kpis.push(KpiItem::new("Peak SPL", pk_val.as_str(), "dB").with_note(pk_note.as_str(), None));
                    kpis.push(KpiItem::new("Dominant freq", dom_val.as_str(), dom_unit));
                    if psycho_loud.is_some() {
                        kpis.push(KpiItem::new("Loudness", loud_val.as_str(), "sone").with_note(loud_note.as_str(), None));
                        kpis.push(KpiItem::new("Roughness", rough_val.as_str(), "asper").with_note(rough_note.as_str(), None));
                    } else {
                        kpis.push(KpiItem::new("Duration", dur_val.as_str(), "").with_note(rate_note.as_str(), None));
                    }
                    viewkit::kpi_strip(ui, &kpis);

                    if clip_clipped {
                        ui.add_space(4.0);
                        viewkit::status_banner(
                            ui,
                            viewkit::Severity::Warn,
                            "The calibrated level exceeds full scale: samples are clipped — raise Full scale in Settings.",
                        );
                    }

                    ui.add_space(6.0);
                    let gap = 10.0_f32;
                    let reset_now = std::mem::take(&mut self.reset_plots);
                    let mut req_reset = false;
                    let mut clicked_seek: Option<f64> = None;

                    let cur_play_t = if playing && let Some(t0) = self.play_start {
                        let dur = clip_secs.max(1e-6);
                        let elapsed = t0.elapsed().as_secs_f64();
                        Some(if self.looping {
                            (self.play_offset_s + elapsed) % dur
                        } else {
                            (self.play_offset_s + elapsed).min(dur)
                        })
                    } else if self.seek_s > 1e-6 {
                        Some(self.seek_s.min(clip_secs))
                    } else {
                        None
                    };

                    let ctx = ui.ctx().clone();
                    let show_wave = viewer_layout::is_visible(&ctx, "audio", "waveform", true);
                    let show_spec = viewer_layout::is_visible(&ctx, "audio", "spectrogram", true);
                    let show_oct = viewer_layout::is_visible(&ctx, "audio", "third_oct", true);
                    let show_narrow = viewer_layout::is_visible(&ctx, "audio", "narrowband", true);
                    let wave_h = viewer_layout::scaled_height(&ctx, "audio", "waveform", 170.0, 110.0, 480.0);
                    let spec_h = viewer_layout::scaled_height(&ctx, "audio", "spectrogram", 240.0, 140.0, 560.0);
                    let row3_h = viewer_layout::scaled_height(&ctx, "audio", "row3", 210.0, 130.0, 520.0);

                    if !show_wave && !show_spec && !show_oct && !show_narrow {
                        ui.add_space(6.0);
                        ui.label(RichText::new("All panels are hidden — use Layout ▾ to restore.").small().weak());
                    }

                    // Card 1: Sound pressure waveform
                    let wave_sub = format!(
                        "{clip_note} · {} at {clip_rate} Hz{}",
                        viewkit::fmt_time(clip_secs),
                        if stale { " · settings changed, press Render" } else { "" }
                    );
                    let t_sel = viewkit::UnitSel::get(&ctx, "s");
                    let wave_col = theme::series_line(0, dark);
                    let spec_col = theme::series_line(1, dark);
                    if show_wave {
                        let cached = self.clip.as_ref().unwrap();
                        let wave_id = ("audio_wave", c, src.label(), clip_len, clip_rate, t_sel.shown.as_str());
                        let env_hi: Vec<[f64; 2]> = cached.env_hi.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect();
                        let env_lo: Vec<[f64; 2]> = cached.env_lo.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect();
                        viewkit::viz_card(
                            ui,
                            "Sound pressure",
                            Some(&wave_sub),
                            |ui| {
                                viewkit::chart_menu(ui, "Sound pressure", ("clip time", t_sel.shown.as_str()), || {
                                    [("max", &cached.env_hi), ("min", &cached.env_lo)]
                                        .into_iter()
                                        .map(|(name, env)| viewkit::ChartSeries {
                                            name: name.into(),
                                            unit: String::new(),
                                            pts: std::sync::Arc::new(env.iter().map(|p| [t_sel.v(p[0]), p[1]]).collect()),
                                        })
                                        .collect()
                                });
                                if ui.small_button("Fit").on_hover_text("Fit waveform bounds to clip").clicked() {
                                    req_reset = true;
                                }
                                ui.label(RichText::new("Click waveform to seek").size(theme::FONT_MIN).color(theme::ink_muted(dark)));
                            },
                            |ui| {
                                let mut w_plot = viewkit::with_legend(
                                    ui,
                                    viewkit::plot(wave_id).height(wave_h).include_y(-1.0).include_y(1.0),
                                );
                                if reset_now {
                                    w_plot = w_plot.reset();
                                }
                                let w_resp = w_plot.show(ui, |pu| {
                                    let mut hv = viewkit::Hover::begin(pu, None);
                                    hv.line(pu, "max", wave_col, 1.4, LineStyle::Solid, "", env_hi);
                                    hv.line(pu, "min", wave_col, 1.4, LineStyle::Solid, "", env_lo);
                                    hv
                                });
                                if w_resp.response.clicked()
                                    && let Some(pos) = w_resp.response.interact_pointer_pos()
                                    && w_resp.transform.frame().contains(pos)
                                {
                                    let x_disp = w_resp.transform.value_from_position(pos).x;
                                    let t_s = if t_sel.a.abs() > 1e-30 { (x_disp - t_sel.b) / t_sel.a } else { x_disp };
                                    clicked_seek = Some(t_s.clamp(0.0, clip_secs.max(0.0)));
                                }
                                if let Some(ct) = cur_play_t {
                                    viewkit::now_line_themed(ui, &w_resp.transform, t_sel.v(ct));
                                }
                                w_resp.inner.paint(ui, &w_resp.transform, "t", &t_sel.shown);
                                viewkit::axis_chips(
                                    ui,
                                    &w_resp.response,
                                    &w_resp.transform,
                                    Some(("clip time", "s")),
                                    Some(("amplitude", "")),
                                );
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "audio", "waveform", wave_h, 170.0, 110.0, 480.0);
                        ui.add_space(gap);
                    }

                    // Card 2: Spectrogram (STFT 2D heatmap or 3D waterfall)
                    let mut next_cmap = self.spec_cmap;
                    let mut next_wf_3d = self.spec_waterfall_3d;
                    let body_wf_3d = self.spec_waterfall_3d;
                    if show_spec {
                        let cached = self.clip.as_ref().unwrap();
                        let stft_ref = cached.stft.as_ref();
                        let tex_ref = self.spec_tex.as_ref();
                        let wf_ref = self.spec_wf.as_ref().filter(|(k, _)| *k == cached.key).map(|(_, w)| w);
                        let card_title = if body_wf_3d { "Waterfall (STFT)" } else { "Spectrogram" };
                        viewkit::viz_card(
                            ui,
                            card_title,
                            Some("Time–frequency magnitude [dB SPL]"),
                            |ui| {
                                viewkit::segmented(
                                    ui,
                                    &mut next_wf_3d,
                                    &[(false, "2D Spectrogram"), (true, "3D Waterfall")],
                                );
                                if let Some(stft) = stft_ref {
                                    viewkit::chart_menu(ui, card_title, ("clip time", t_sel.shown.as_str()), || {
                                        stft.freq_hz
                                            .iter()
                                            .enumerate()
                                            .map(|(bin, f)| viewkit::ChartSeries {
                                                name: format!("{f:.0} Hz"),
                                                unit: "dB SPL".into(),
                                                pts: std::sync::Arc::new(
                                                    stft.time_s
                                                        .iter()
                                                        .zip(&stft.mag_db_spl)
                                                        .filter_map(|(&t, row)| row.get(bin).map(|&v| [t_sel.v(t), v]))
                                                        .collect(),
                                                ),
                                            })
                                            .collect()
                                    });
                                }
                                if !next_wf_3d {
                                    egui::ComboBox::from_id_salt("audio_spec_cmap")
                                        .selected_text(next_cmap.label())
                                        .width(88.0)
                                        .show_ui(ui, |ui| {
                                            for cm in [Colormap::Plasma, Colormap::Viridis, Colormap::Turbo, Colormap::Coolwarm] {
                                                ui.selectable_value(&mut next_cmap, cm, cm.label());
                                            }
                                        });
                                }
                            },
                            |ui| {
                                if body_wf_3d {
                                    if let Some(wf) = wf_ref {
                                        waterfall::show_waterfall(
                                            ui,
                                            ("audio_stft_wf", c, src.label(), clip_len, clip_rate),
                                            wf,
                                            spec_h,
                                            WaterfallStyle::Ridge3d,
                                        );
                                    } else if stft_ref.is_some() {
                                        ui.spinner();
                                    } else {
                                        ui.label(
                                            RichText::new("Clip is too short for STFT waterfall analysis.")
                                                .size(theme::FONT_MIN)
                                                .color(theme::ink_muted(dark)),
                                        );
                                    }
                                } else if let (Some(stft), Some(stex)) = (stft_ref, tex_ref) {
                                    paint_spectrogram_canvas(
                                        ui,
                                        stft,
                                        stex,
                                        stft_db_range,
                                        cur_play_t,
                                        spec_h,
                                    );
                                } else {
                                    ui.label(
                                        RichText::new("Clip is too short for STFT spectrogram analysis.")
                                            .size(theme::FONT_MIN)
                                            .color(theme::ink_muted(dark)),
                                    );
                                }
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "audio", "spectrogram", spec_h, 240.0, 140.0, 560.0);
                        ui.add_space(gap);
                    }
                    self.spec_cmap = next_cmap;
                    if next_wf_3d != self.spec_waterfall_3d {
                        self.spec_waterfall_3d = next_wf_3d;
                        ctx.request_repaint();
                    }

                    // Row 3: Third-octave bands + Narrowband spectrum (draggable horizontal split, stacked on narrow)
                    let avail_w = ui.available_width();
                    let has_narrow = !self.clip.as_ref().unwrap().spec_hz.is_empty();
                    let has_oct = self.clip.as_ref().unwrap().third_oct.is_some();
                    let show_row_oct = show_oct && has_oct;
                    let show_row_narrow = show_narrow && has_narrow;
                    let cur_a_wt = self.oct_a_weighted;
                    let mut next_a_wt = cur_a_wt;

                    let render_third_oct = |ui: &mut egui::Ui, oct: &ThirdOctaveResult, next_wt: &mut bool| {
                        let sub = if cur_a_wt { "dB(A) · IEC 61260" } else { "dB SPL · IEC 61260" };
                        viewkit::viz_card(
                            ui,
                            "Third-octave bands",
                            Some(sub),
                            |ui| {
                                ui.selectable_value(next_wt, false, "dB SPL");
                                ui.selectable_value(next_wt, true, "dB(A)");
                            },
                            |ui| {
                                paint_third_octave_canvas(ui, oct, cur_a_wt, row3_h);
                            },
                        );
                    };

                    let render_narrowband = |ui: &mut egui::Ui, spec_hz: &[[f64; 2]], req_rst: &mut bool| {
                        let ord = viewkit::Orders::get(&ctx);
                        let hz_sel = viewkit::UnitSel::get(&ctx, "Hz");
                        let xs = ord.x_sel(&hz_sel);
                        let pts: Vec<[f64; 2]> = spec_hz.iter().map(|p| [xs.v(p[0]), p[1]]).collect();
                        let x_axis = if ord.on_axis() { ("order (f / f₀)", "order") } else { ("frequency", "Hz") };
                        let spec_id = (
                            "audio_spec",
                            c,
                            src.label(),
                            clip_len,
                            clip_rate,
                            ord.on_axis(),
                            ord.f0.to_bits(),
                            xs.shown.as_str(),
                        );
                        viewkit::chart_card(
                            ui,
                            "Narrowband spectrum",
                            Some("dB"),
                            |ui| {
                                let x = (x_axis.0, xs.shown.as_str());
                                viewkit::chart_menu(ui, "Narrowband spectrum", x, || {
                                    vec![viewkit::ChartSeries {
                                        name: "clip spectrum".into(),
                                        unit: "dB".into(),
                                        pts: std::sync::Arc::new(spec_hz.iter().map(|p| [xs.v(p[0]), p[1]]).collect()),
                                    }]
                                });
                                if ui.small_button("Fit").on_hover_text("Fit spectrum plot bounds").clicked() {
                                    *req_rst = true;
                                }
                            },
                            |ui| {
                                let mut s_plot = viewkit::with_legend(ui, viewkit::plot(spec_id).height(row3_h));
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
                                viewkit::axis_chips(
                                    ui,
                                    &resp.response,
                                    &resp.transform,
                                    Some(x_axis),
                                    Some(("level (rel.)", "dB")),
                                );
                            },
                        );
                    };

                    if show_row_oct || show_row_narrow {
                        let cached = self.clip.as_ref().unwrap();
                        viewer_layout::split_horizontal(
                            ui,
                            "audio",
                            "row3",
                            avail_w,
                            820.0,
                            0.50,
                            260.0,
                            260.0,
                            show_row_oct,
                            show_row_narrow,
                            |ui, _w| {
                                if let Some(oct) = &cached.third_oct {
                                    render_third_oct(ui, oct, &mut next_a_wt);
                                }
                            },
                            |ui, _w| {
                                render_narrowband(ui, &cached.spec_hz, &mut req_reset);
                            },
                        );
                        viewer_layout::resize_height_handle(ui, "audio", "row3", row3_h, 210.0, 130.0, 520.0);
                    }

                    self.oct_a_weighted = next_a_wt;
                    if req_reset {
                        self.reset_plots = true;
                    }
                    if save_wav_req
                        && let Some(clip) = self.render(results, case)
                        && let Some(path) = viewkit::save_dialog("WAV audio", &["wav"], format!("{}.wav", audio::file_stem(&src)))
                    {
                        match audio::write_wav(&path, &clip) {
                            Ok(()) => {
                                self.message = format!("Saved {}", path.display());
                                self.error = None;
                            }
                            Err(e) => self.error = Some(e),
                        }
                    }
                    if let Some(t_seek) = clicked_seek {
                        self.seek_s = t_seek;
                        if playing
                            && !self.playing_binaural
                            && let Some(clip) = self.clip.as_ref().map(|cc| cc.clip.clone())
                        {
                            self.start_clip_playback(&clip, t_seek);
                        }
                    }
                });
            });
    }
}

/// Builds a cached GPU heatmap texture from STFT frames (capped to 16 kHz for acoustic clarity).
fn build_spectrogram_tex(
    ctx: &egui::Context,
    key: ClipKey,
    stft: &StftResult,
    db_range: (f64, f64),
    cmap: Colormap,
) -> Option<SpecTexCache> {
    let n_frames = stft.mag_db_spl.len();
    if n_frames == 0 || stft.freq_hz.is_empty() {
        return None;
    }
    let f_cap = 16_000.0_f64;
    let n_bins = stft
        .freq_hz
        .iter()
        .position(|&f| f > f_cap)
        .unwrap_or(stft.freq_hz.len())
        .max(2)
        .min(stft.freq_hz.len());
    let f_max_hz = stft.freq_hz[n_bins - 1];
    let (lo, hi) = db_range;
    let span = (hi - lo).max(1e-6);

    let mut rgba = vec![0u8; n_frames * n_bins * 4];
    for row in 0..n_bins {
        let bin = (n_bins - 1) - row;
        for col in 0..n_frames {
            let db = stft.mag_db_spl[col].get(bin).copied().unwrap_or(lo);
            let t = if db.is_finite() { ((db - lo) / span).clamp(0.0, 1.0) } else { 0.0 };
            let rgb = omp::colormap::eval_rgb(cmap, t);
            let off = (row * n_frames + col) * 4;
            rgba[off] = rgb[0];
            rgba[off + 1] = rgb[1];
            rgba[off + 2] = rgb[2];
            rgba[off + 3] = 255;
        }
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([n_frames, n_bins], &rgba);
    let tex = ctx.load_texture("omp_audio_spectrogram", img, egui::TextureOptions::LINEAR);
    Some(SpecTexCache { key, cmap, tex, n_frames, n_bins, f_max_hz })
}

/// Paints the cached STFT spectrogram heatmap with time/frequency axes, playhead, colorbar, and hover tooltip.
fn paint_spectrogram_canvas(
    ui: &mut egui::Ui,
    stft: &StftResult,
    stex: &SpecTexCache,
    db_range: (f64, f64),
    play_t: Option<f64>,
    height: f32,
) {
    let dark = ui.visuals().dark_mode;
    let (bg, tc, wall) = viewkit::theme(dark);
    let w = ui.available_width().max(240.0);
    let (outer, resp) = ui.allocate_exact_size(Vec2::new(w, height), egui::Sense::hover());
    let painter = ui.painter_at(outer);
    painter.rect_filled(outer, CornerRadius::same(theme::r_sm()), bg);

    let left_m = 54.0_f32;
    let right_m = 66.0_f32;
    let top_m = 10.0_f32;
    let bot_m = 32.0_f32;
    let plot_rect = Rect::from_min_max(
        Pos2::new(outer.left() + left_m, outer.top() + top_m),
        Pos2::new(
            (outer.right() - right_m).max(outer.left() + left_m + 40.0),
            (outer.bottom() - bot_m).max(outer.top() + top_m + 30.0),
        ),
    );
    painter.image(
        stex.tex.id(),
        plot_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    painter.rect_stroke(plot_rect, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);

    let t_lo = stft.time_s.first().copied().unwrap_or(0.0);
    let t_hi = stft.time_s.last().copied().unwrap_or(1.0).max(t_lo + 1e-6);
    let tick_font = FontId::proportional(theme::FONT_MIN);

    // X ticks (time)
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let sx = plot_rect.left() + frac * plot_rect.width();
        let tv = t_lo + frac as f64 * (t_hi - t_lo);
        painter.line_segment(
            [Pos2::new(sx, plot_rect.bottom()), Pos2::new(sx, plot_rect.bottom() + 4.0)],
            Stroke::new(1.0, wall),
        );
        painter.text(Pos2::new(sx, plot_rect.bottom() + 5.0), Align2::CENTER_TOP, viewkit::fmt2(tv), tick_font.clone(), tc);
    }
    painter.text(
        Pos2::new(plot_rect.center().x, outer.bottom() - 2.0),
        Align2::CENTER_BOTTOM,
        "Time [s]",
        tick_font.clone(),
        theme::ink_muted(dark),
    );

    // Y ticks (frequency in kHz if >= 2000 Hz, else Hz)
    let use_khz = stex.f_max_hz >= 2000.0;
    for i in 0..=4 {
        let frac = i as f32 / 4.0;
        let sy = plot_rect.bottom() - frac * plot_rect.height();
        let fv = frac as f64 * stex.f_max_hz;
        let lbl = if use_khz { viewkit::fmt2(fv * 1e-3) } else { viewkit::fmt2(fv) };
        painter.line_segment(
            [Pos2::new(plot_rect.left() - 4.0, sy), Pos2::new(plot_rect.left(), sy)],
            Stroke::new(1.0, wall),
        );
        painter.text(Pos2::new(plot_rect.left() - 6.0, sy), Align2::RIGHT_CENTER, lbl, tick_font.clone(), tc);
    }
    painter.text(
        Pos2::new(outer.left() + 4.0, plot_rect.top()),
        Align2::LEFT_TOP,
        if use_khz { "kHz" } else { "Hz" },
        tick_font.clone(),
        theme::ink_muted(dark),
    );

    // Playhead cursor on spectrogram
    if let Some(pt) = play_t {
        let u = ((pt - t_lo) / (t_hi - t_lo)) as f32;
        if (0.0..=1.0).contains(&u) {
            let sx = plot_rect.left() + u * plot_rect.width();
            painter.line_segment(
                [Pos2::new(sx, plot_rect.top()), Pos2::new(sx, plot_rect.bottom())],
                Stroke::new(1.5, theme::cursor_now(dark)),
            );
        }
    }

    // Vertical colorbar
    let bar = Rect::from_min_max(
        Pos2::new(plot_rect.right() + 10.0, plot_rect.top()),
        Pos2::new(plot_rect.right() + 22.0, plot_rect.bottom()),
    );
    let segs = 32usize;
    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let y1 = bar.bottom() - t0 * bar.height();
        let y0 = bar.bottom() - t1 * bar.height();
        let rgb = omp::colormap::eval_rgb(stex.cmap, (0.5 * (t0 + t1)) as f64);
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)),
            0.0,
            Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
        );
    }
    painter.rect_stroke(bar, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);
    painter.text(Pos2::new(bar.right() + 4.0, bar.top()), Align2::LEFT_TOP, viewkit::fmt2(db_range.1), tick_font.clone(), tc);
    painter.text(Pos2::new(bar.right() + 4.0, bar.bottom()), Align2::LEFT_BOTTOM, viewkit::fmt2(db_range.0), tick_font, tc);

    // Hover readout
    if let Some(hp) = resp.hover_pos().filter(|p| plot_rect.contains(*p)) {
        let u = ((hp.x - plot_rect.left()) / plot_rect.width()).clamp(0.0, 1.0);
        let v = ((plot_rect.bottom() - hp.y) / plot_rect.height()).clamp(0.0, 1.0);
        let col = ((u * (stex.n_frames.saturating_sub(1)) as f32).round() as usize).min(stex.n_frames.saturating_sub(1));
        let bin = ((v * (stex.n_bins.saturating_sub(1)) as f32).round() as usize).min(stex.n_bins.saturating_sub(1));
        let tv = stft.time_s.get(col).copied().unwrap_or(0.0);
        let fv = stft.freq_hz.get(bin).copied().unwrap_or(0.0);
        let db = stft.mag_db_spl.get(col).and_then(|r| r.get(bin)).copied().unwrap_or(f64::NAN);
        let txt = format!(
            "t = {}\nf = {} Hz\nLevel = {} dB SPL",
            viewkit::fmt_time(tv),
            viewkit::fmt2(fv),
            viewkit::fmt2(db),
        );
        viewkit::tip(&painter, outer, hp, &txt, dark);
    }
}

/// Paints an interactive IEC 61260 third-octave band bar chart with hover tooltips.
fn paint_third_octave_canvas(ui: &mut egui::Ui, oct: &ThirdOctaveResult, a_weighted: bool, height: f32) {
    let dark = ui.visuals().dark_mode;
    let (bg, tc, wall) = viewkit::theme(dark);
    let levels = if a_weighted { &oct.band_dba } else { &oct.band_db_spl };
    let n = oct.nominal_hz.len().min(levels.len());
    let w = ui.available_width().max(220.0);
    let (outer, resp) = ui.allocate_exact_size(Vec2::new(w, height), egui::Sense::hover());
    let painter = ui.painter_at(outer);
    painter.rect_filled(outer, CornerRadius::same(theme::r_sm()), bg);
    if n == 0 {
        return;
    }

    let mut db_max = f64::NEG_INFINITY;
    for &v in &levels[..n] {
        if v.is_finite() {
            db_max = db_max.max(v);
        }
    }
    let y_hi = if db_max.is_finite() { (db_max / 10.0).ceil() * 10.0 } else { 80.0 };
    let y_lo = (y_hi - 70.0).min(0.0);
    let y_span = (y_hi - y_lo).max(10.0);

    let left_m = 42.0_f32;
    let right_m = 12.0_f32;
    let top_m = 10.0_f32;
    let bot_m = 28.0_f32;
    let plot_rect = Rect::from_min_max(
        Pos2::new(outer.left() + left_m, outer.top() + top_m),
        Pos2::new((outer.right() - right_m).max(outer.left() + left_m + 40.0), (outer.bottom() - bot_m).max(outer.top() + top_m + 30.0)),
    );

    let tick_font = FontId::proportional(theme::FONT_MIN);
    let grid_col = theme::vp_grid_minor(dark);
    for i in 0..=3 {
        let frac = i as f32 / 3.0;
        let sy = plot_rect.bottom() - frac * plot_rect.height();
        let val = y_lo + frac as f64 * y_span;
        painter.hline(plot_rect.x_range(), sy, Stroke::new(1.0, grid_col));
        painter.text(Pos2::new(plot_rect.left() - 6.0, sy), Align2::RIGHT_CENTER, viewkit::fmt2(val), tick_font.clone(), tc);
    }

    let cw = plot_rect.width() / n as f32;
    let bar_col = theme::series_line(0, dark);
    let hi_col = theme::accent(dark);
    let hp = resp.hover_pos().filter(|p| plot_rect.contains(*p));
    let mut hovered_band: Option<usize> = None;

    for i in 0..n {
        let lv = levels[i];
        let norm = if lv.is_finite() { ((lv - y_lo) / y_span).clamp(0.0, 1.0) as f32 } else { 0.0 };
        let bh = norm * plot_rect.height();
        let x0 = plot_rect.left() + i as f32 * cw + 1.0;
        let x1 = (plot_rect.left() + (i + 1) as f32 * cw - 1.0).max(x0 + 1.5);
        let col_rect = Rect::from_min_max(Pos2::new(x0, plot_rect.top()), Pos2::new(x1, plot_rect.bottom()));
        let is_hov = hp.is_some_and(|p| col_rect.contains(p));
        if is_hov {
            hovered_band = Some(i);
        }
        if bh > 0.5 {
            let br = Rect::from_min_max(Pos2::new(x0, plot_rect.bottom() - bh), Pos2::new(x1, plot_rect.bottom()));
            painter.rect_filled(br, CornerRadius { nw: 2, ne: 2, sw: 0, se: 0 }, if is_hov { hi_col } else { bar_col });
        }
        // Label every 3rd band (full octave steps) so ticks stay crisp and legible
        let step = if cw < 18.0 { 3 } else if cw < 28.0 { 2 } else { 1 };
        if i % step == 0 {
            let f = oct.nominal_hz[i];
            let lbl = if f >= 1000.0 {
                let k = f / 1000.0;
                if (k - k.round()).abs() < 0.05 { format!("{}k", k.round() as u32) } else { format!("{k:.1}k") }
            } else {
                format!("{}", f.round() as u32)
            };
            painter.text(
                Pos2::new(0.5 * (x0 + x1), plot_rect.bottom() + 4.0),
                Align2::CENTER_TOP,
                lbl,
                tick_font.clone(),
                theme::ink_muted(dark),
            );
        }
    }
    painter.rect_stroke(plot_rect, 0.0, Stroke::new(1.0, wall), StrokeKind::Outside);

    if let (Some(hp), Some(idx)) = (hp, hovered_band) {
        let f = oct.nominal_hz[idx];
        let f_lbl = if f >= 1000.0 { format!("{} kHz", viewkit::fmt2(f * 1e-3)) } else { format!("{} Hz", viewkit::fmt2(f)) };
        let unit_lbl = if a_weighted { "dB(A)" } else { "dB SPL" };
        let txt = format!("{f_lbl} band\nLevel = {} {unit_lbl}", viewkit::fmt2(levels[idx]));
        viewkit::tip(&painter, outer, hp, &txt, dark);
    }
}
