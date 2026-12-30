//! Audio from simulation results: any run with acoustics can be listened to.
//!
//! * Time-domain runs: pressure signals (microphones, pipe probes, cylinder and plenum pressures)
//!   recorded at every study step ([`Track`], much finer than the result frames) or the output
//!   channels in Pa, band-limited resampled to an audio rate, with optional slow motion (pitch
//!   shift), start time, looping and absolute (calibrated) or normalized level.
//! * Frequency-domain runs: acoustic spectra (sound pressure amplitudes, SPL, transmission loss)
//!   become a filter (minimum phase unless a phase spectrum is available) excited by an impulse,
//!   white or pink noise, a sine sweep or a harmonic tone (an engine order).
//!
//! Clips are written as 16-bit mono WAV files; [`play`] hands them to the system audio player.

use crate::run::CaseResult;
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// A signal recorded at every study step (or every few steps of very long runs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Track {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub t0: f64,
    pub dt: f64,
    /// samples minus `offset` (keeps the f32 resolution of small fluctuations on a large mean)
    pub offset: f64,
    pub data: Vec<f32>,
}

/// Records step-rate audio tracks of the acoustic channels during a transient run.
pub struct Recorder {
    /// (channel index, gas output index)
    idx: Vec<(usize, usize)>,
    every: usize,
    tracks: Vec<Track>,
    /// tonal sources of the CFD rotors (synthesized at the audio rate when the run ends)
    tones: Vec<ToneRec>,
    tone_every: usize,
    /// component that carries the combined track of several rotors
    combined: Option<String>,
}

/// Name of the synthesized rotor sound track.
pub const TONAL_SOUND: &str = "sound pressure, tonal noise (steady loading + thickness, no broadband)";

/// Name of the synthesized sound track of all rotors of a model at their combined microphone.
pub const TONAL_SOUND_ALL: &str =
    "sound pressure, tonal noise of all rotors at the combined microphone (steady loading + thickness, no broadband)";

/// Sample rate [Hz] of the synthesized rotor tones.
const TONE_RATE: f64 = 48_000.0;

/// The knots of one CFD rotor's tonal source over the run.
struct ToneRec {
    comp: String,
    blades: usize,
    knots: Vec<crate::cfd::acoustic::ToneKnot>,
    /// the same rotor's knots for its harmonics at the combined microphone (with two rotors or more)
    common: Vec<crate::cfd::acoustic::ToneKnot>,
}

impl ToneRec {
    /// The tonal sound pressure at the rotor's microphone at the audio rate (silent rotors give none).
    fn track(&self) -> Option<Track> {
        if self.knots.len() < 8 {
            return None;
        }
        let data = crate::cfd::acoustic::synthesize_tones(&self.knots, self.blades, TONE_RATE, MAX_AUDIO_HZ);
        if data.iter().all(|v| v.abs() < 1e-12) {
            return None;
        }
        Some(Track {
            comp: self.comp.clone(),
            name: TONAL_SOUND.into(),
            unit: "Pa".into(),
            t0: self.knots[0].t,
            dt: 1.0 / TONE_RATE,
            offset: 0.0,
            data,
        })
    }

    /// The tonal sound pressure of this rotor at the combined microphone (empty without one).
    fn common_signal(&self) -> Vec<f32> {
        if self.common.len() < 8 {
            return vec![];
        }
        crate::cfd::acoustic::synthesize_tones(&self.common, self.blades, TONE_RATE, MAX_AUDIO_HZ)
    }
}

/// The sound of all rotors at the combined microphone: the sum of the rotors' pressures there (each rotor's tones
/// with its own blade angle, integrated over the run, so rotors at the same speed interfere and rotors at different
/// speeds beat).
fn combined_track(comp: &str, tones: &[ToneRec]) -> Option<Track> {
    let parts: Vec<Vec<f32>> = tones.iter().map(|r| r.common_signal()).filter(|v| !v.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let n = parts.iter().map(|v| v.len()).min()?;
    let data: Vec<f32> = (0..n).map(|j| parts.iter().map(|v| v[j]).sum()).collect();
    if data.iter().all(|v| v.abs() < 1e-12) {
        return None;
    }
    let t0 = tones.iter().find(|r| r.common.len() >= 8)?.common[0].t;
    Some(Track {
        comp: comp.to_string(),
        name: TONAL_SOUND_ALL.into(),
        unit: "Pa".into(),
        t0,
        dt: 1.0 / TONE_RATE,
        offset: 0.0,
        data,
    })
}

/// Samples kept in all tracks of a run together.
const MAX_SAMPLES: usize = 40_000_000;

impl Recorder {
    /// Pressure channels of the gas network (sound pressure of microphones included), recorded
    /// when the study step is finer than the output interval.
    pub fn new(b: &crate::assemble::Built, dt: f64, out_dt: f64, nsteps: usize) -> Recorder {
        let mut idx = vec![];
        if b.gas().is_some() && out_dt > 1.5 * dt {
            for (i, ch) in b.channels.iter().enumerate() {
                if let crate::assemble::Probe::Gas(g) = ch.probe
                    && ((ch.unit == "Pa" && !ch.name.contains("peak")) || ch.name == "volume velocity")
                {
                    idx.push((i, g));
                }
            }
        }
        let total = idx.len() * (nsteps + 1);
        let every = total.div_ceil(MAX_SAMPLES).max(1);
        let tones: Vec<ToneRec> = b
            .cfd()
            .map(|c| {
                c.rotor_logs()
                    .map(|(n, _)| ToneRec { comp: n.to_string(), blades: 0, knots: vec![], common: vec![] })
                    .collect()
            })
            .unwrap_or_default();
        let combined = b.cfd().and_then(|c| c.combined_info()).map(|(comp, _)| comp.to_string());
        let tone_every = nsteps.div_ceil(200_000).max(1);
        let tracks = idx
            .iter()
            .map(|(i, _)| {
                let ch = &b.channels[*i];
                Track {
                    comp: ch.comp.clone(),
                    name: ch.name.clone(),
                    unit: ch.unit.clone(),
                    t0: 0.0,
                    dt: dt * every as f64,
                    offset: f64::NAN,
                    data: Vec::with_capacity(nsteps / every + 1),
                }
            })
            .collect();
        Recorder { idx, every, tracks, tones, tone_every, combined }
    }

    /// Returns `true` when audio recording reads domain step outputs on study step `k` at time `_t`.
    pub fn needs_step_outputs(&self, k: usize, _t: f64) -> bool {
        !self.idx.is_empty() && k.is_multiple_of(self.every)
    }

    /// Records the state after study step `k` (0 = initial state).
    pub fn sample(&mut self, b: &crate::assemble::Built, k: usize) {
        if k > 0 && !self.tones.is_empty() && k.is_multiple_of(self.tone_every) {
            self.sample_tones(b);
        }
        if self.idx.is_empty() || !k.is_multiple_of(self.every) {
            return;
        }
        let Some(g) = b.gas() else { return };
        for (tr, (_, gi)) in self.tracks.iter_mut().zip(&self.idx) {
            let v = g.net.out.get(*gi).copied().unwrap_or(0.0);
            if tr.offset.is_nan() {
                tr.offset = v;
            }
            tr.data.push((v - tr.offset) as f32);
        }
    }

    /// Records the tonal source of every CFD rotor at its last exchange (one knot per new exchange).
    fn sample_tones(&mut self, b: &crate::assemble::Built) {
        let Some(c) = b.cfd() else { return };
        for (name, log) in c.rotor_logs() {
            let (Some(st), Some(r)) = (&log.last, self.tones.iter_mut().find(|r| r.comp == name)) else { continue };
            if r.knots.last().is_some_and(|l| st.t <= l.t) {
                continue;
            }
            r.blades = st.src.blades;
            r.knots.push(crate::cfd::acoustic::ToneKnot::from_state(st));
            if !st.p_common.is_empty() {
                r.common.push(crate::cfd::acoustic::ToneKnot::from_pressure(st, &st.p_common));
            }
        }
    }

    /// The recorded tracks: step-rate signals of the gas network and the tonal sound of the CFD rotors (each at its
    /// own microphone, and with two rotors or more their sum at the combined microphone), synthesized at the audio
    /// rate from the harmonic amplitudes and the integrated (signed) blade angles of the rotor model.
    pub fn finish(self) -> Vec<Track> {
        let mut out: Vec<Track> = self.tracks.into_iter().filter(|t| t.data.len() > 16).collect();
        out.extend(self.tones.iter().filter_map(|r| r.track()));
        if let Some(c) = &self.combined {
            out.extend(combined_track(c, &self.tones));
        }
        out
    }
}

// ------------------------------------------------------------------------------------ sources

/// Where an audio source comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SourceKind {
    /// step-rate recording (index into `CaseResult::audio`)
    Track(usize),
    /// output channel (index into `CaseResult::channels`)
    Channel(usize),
    /// frequency response (index into `CaseResult::spectra`, matching phase spectrum)
    Spectrum { amp: usize, phase: Option<usize> },
}

#[derive(Clone, Debug)]
pub struct Source {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub kind: SourceKind,
    /// sample rate [Hz] (time signals) or frequency range [Hz] (spectra)
    pub rate: f64,
    pub f_range: (f64, f64),
    /// duration of a time signal [s]
    pub duration: f64,
    /// highest frequency the gas network grid resolves (ten cells per wavelength) [Hz]
    pub resolved: Option<f64>,
}

impl Source {
    pub fn label(&self) -> String {
        format!("{}: {}", self.comp, self.name)
    }
    pub fn is_spectrum(&self) -> bool {
        matches!(self.kind, SourceKind::Spectrum { .. })
    }
    /// One-line description of the data behind the source.
    /// Radiated sound (what a listener hears) rather than a pressure inside a duct or volume.
    pub fn radiated(&self) -> bool {
        let n = self.name.to_lowercase();
        n.contains("sound")
            || n.contains("spl")
            || n.contains("transmission loss")
            || n.contains("level")
            || n.contains("radiated")
    }
    pub fn detail(&self) -> String {
        let f = crate::model::fmt_num;
        let res = self
            .resolved
            .map(|r| format!("; the gas grid resolves up to ≈ {} kHz", f((r * 1e-2).round() / 10.0)))
            .unwrap_or_default();
        if self.name == TONAL_SOUND_ALL {
            return format!(
                "tonal noise of all rotors of the model at their combined microphone (the centroid of the rotors' microphones), synthesized at {} kHz: the sum of the rotors' tones, each with the blade angle it has turned through (rotors at the same speed interfere, at different speeds they beat), its geometry and its retarded time to the microphone; steady loading and thickness noise only: no broadband, unsteady-load or turbulence noise; {} s",
                f(self.rate * 1e-3),
                f(self.duration)
            );
        }
        if self.name == TONAL_SOUND {
            return format!(
                "tonal rotor noise at the rotor's microphone, synthesized at {} kHz from the harmonic amplitudes and phases of the Ffowcs Williams–Hawkings model (tones at m × blade passing frequency, the phase integrated over the run); steady loading and thickness noise only: no broadband, unsteady-load or turbulence noise; {} s",
                f(self.rate * 1e-3),
                f(self.duration)
            );
        }
        let kind = if self.radiated() {
            "radiated sound"
        } else {
            "pressure inside the system (not what a listener hears: a Microphone gives the radiated sound)"
        };
        match self.kind {
            SourceKind::Track(_) => {
                format!("{kind}; recorded every study step: {} kHz, {} s{res}", f(self.rate * 1e-3), f(self.duration))
            }
            SourceKind::Channel(_) => {
                format!("{kind}; output channel: {} kHz, {} s{res}", f(self.rate * 1e-3), f(self.duration))
            }
            SourceKind::Spectrum { phase, .. } => format!(
                "frequency response {}–{} Hz [{}]{}",
                f(self.f_range.0),
                f(self.f_range.1),
                self.unit,
                if phase.is_some() { ", with phase" } else { ", minimum phase" }
            ),
        }
    }
}

/// Whether a spectrum is an acoustic quantity that can be listened to.
fn acoustic_spectrum(s: &crate::wbm_link::Spectrum) -> bool {
    let n = s.name.to_lowercase();
    // a handful of rotor tones does not define a filter: their audio is the tonal track
    if n.ends_with(" phase") || n.contains("impedance") || n.contains("rotor tones") {
        return false;
    }
    match s.unit.as_str() {
        "Pa" => n.contains("pressure") || n.contains("sound"),
        "dB" => n.contains("spl") || n.contains("sound") || n.contains("transmission loss") || n.contains("level"),
        _ => false,
    }
}

/// Audio sources of a result: step-rate recordings, pressure channels and acoustic spectra.
pub fn sources(r: &CaseResult) -> Vec<Source> {
    let mut v = vec![];
    let resolved = resolved_band(r);
    for (i, t) in r.audio.iter().enumerate().filter(|(_, t)| t.unit == "Pa") {
        v.push(Source {
            comp: t.comp.clone(),
            name: t.name.clone(),
            unit: t.unit.clone(),
            kind: SourceKind::Track(i),
            rate: 1.0 / t.dt,
            f_range: (0.0, 0.5 / t.dt),
            duration: t.dt * (t.data.len().saturating_sub(1)) as f64,
            resolved,
        });
    }
    let n_samp = r.sample_count();
    if r.kind == crate::model::StudyKind::Transient && n_samp > 16 {
        let t_vec = r.time_cow();
        let span = t_vec[t_vec.len() - 1] - t_vec[0];
        // a component of the gas network
        let gas_comp = |c: &str| {
            r.flow.as_ref().is_some_and(|l| {
                l.pipes.iter().any(|p| p.comp == c)
                    || l.vols.iter().any(|x| x.comp == c)
                    || l.mics.iter().any(|m| m.comp == c)
            })
        };
        for (i, ch) in r.channels.iter().enumerate() {
            // the rotor's sound pressure channel (output interval) is replaced by its tonal track at the audio rate
            let tonal = (ch.name == "sound pressure"
                && r.audio.iter().any(|t| t.comp == ch.comp && t.name == TONAL_SOUND))
                || (ch.name == "sound pressure (all rotors)"
                    && r.audio.iter().any(|t| t.comp == ch.comp && t.name == TONAL_SOUND_ALL));
            if ch.unit != "Pa"
                || ch.name.contains("peak")
                || tonal
                || r.audio.iter().any(|t| t.comp == ch.comp && t.name == ch.name)
            {
                continue;
            }
            let rate = (n_samp - 1) as f64 / span.max(1e-300);
            v.push(Source {
                comp: ch.comp.clone(),
                name: ch.name.clone(),
                unit: ch.unit.clone(),
                kind: SourceKind::Channel(i),
                rate,
                f_range: (0.0, 0.5 * rate),
                duration: span,
                resolved: gas_comp(&ch.comp).then_some(resolved).flatten(),
            });
        }
    }
    for (i, s) in r.spectra.iter().enumerate() {
        if !acoustic_spectrum(s) || s.freq.len() < 2 {
            continue;
        }
        let base = s.name.strip_suffix(" amplitude");
        let phase = base.and_then(|b| {
            r.spectra.iter().position(|p| {
                p.comp == s.comp && p.name == format!("{b} phase") && p.unit == "deg" && p.freq.len() == s.freq.len()
            })
        });
        let lo = s.freq.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = s.freq.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        v.push(Source {
            comp: s.comp.clone(),
            name: s.name.clone(),
            unit: s.unit.clone(),
            kind: SourceKind::Spectrum { amp: i, phase },
            rate: 0.0,
            f_range: (lo, hi),
            duration: 0.0,
            resolved: None,
        });
    }
    v
}

/// Highest frequency the pipes of a gas network resolve: the speed of sound over ten cells,
/// the lowest of all pipes.
fn resolved_band(r: &CaseResult) -> Option<f64> {
    let l = r.flow.as_ref()?;
    let fr = r.flow_frames.last()?;
    l.pipes
        .iter()
        .enumerate()
        .filter(|(_, p)| p.n >= 4 && p.len > 0.0)
        .filter_map(|(i, p)| {
            let v = fr.pipes.get(i)?;
            let n = v.len() / crate::gas::viz::CELL_STRIDE;
            let c = (0..n).map(|k| v[k * crate::gas::viz::CELL_STRIDE + 4] as f64).sum::<f64>() / n.max(1) as f64;
            (c > 0.0).then(|| c / (10.0 * p.len / p.n as f64))
        })
        .reduce(f64::min)
}

// ------------------------------------------------------------------------------------ settings

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Excitation {
    /// the impulse response (a tap)
    Impulse,
    WhiteNoise,
    PinkNoise,
    /// exponential sine sweep over the frequency range
    Sweep,
    /// fundamental and harmonics (an engine firing order, a blade-passing tone)
    Harmonic,
}

impl Excitation {
    pub const ALL: [Excitation; 5] =
        [Excitation::Impulse, Excitation::WhiteNoise, Excitation::PinkNoise, Excitation::Sweep, Excitation::Harmonic];
    pub fn name(self) -> &'static str {
        match self {
            Excitation::Impulse => "Impulse (tap)",
            Excitation::WhiteNoise => "White noise",
            Excitation::PinkNoise => "Pink noise",
            Excitation::Sweep => "Sine sweep",
            Excitation::Harmonic => "Harmonic tone",
        }
    }
    pub fn parse(s: &str) -> Option<Excitation> {
        let s = s.to_lowercase();
        Excitation::ALL
            .into_iter()
            .find(|e| e.name().to_lowercase().starts_with(&s) || format!("{e:?}").to_lowercase() == s)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// output sample rate [Hz]
    pub rate: u32,
    /// playback speed (1 = real time; 0.1 = ten times slower, a decade lower in pitch)
    pub speed: f64,
    /// clip length [s] (0: the recorded signal once)
    pub seconds: f64,
    /// time signals start here [s] (skip the start-up transient)
    pub t_from: f64,
    /// repeat a short time signal up to `seconds` (cross-faded)
    pub looped: bool,
    /// peak normalized to −1 dBFS; otherwise full scale = `full_scale` Pa
    pub normalize: bool,
    pub full_scale: f64,
    /// high-pass corner [Hz] of the output (removes the mean pressure and drift)
    pub highpass: f64,
    /// low-pass corner [Hz] of the output; never above [`MAX_AUDIO_HZ`] (the audible band)
    pub lowpass: f64,
    pub excitation: Excitation,
    /// fundamental of the harmonic tone [Hz]
    pub f0: f64,
    /// add what the simulation does not resolve (marked in the clip note): cycle-to-cycle
    /// variation, turbulent flow noise, room reflections
    pub realism: bool,
    /// cycle-to-cycle variation of looped periodic signals (relative, 1σ of the level)
    pub variation: f64,
    /// level of the flow noise relative to the signal [dB] (≤ −60: none)
    pub noise_db: f64,
    /// room reflections (wet mix 0..1)
    pub room: f64,
}

/// Upper limit of the audio preview band [Hz].
pub const MAX_AUDIO_HZ: f64 = 20_000.0;

impl Default for Settings {
    fn default() -> Self {
        Settings {
            rate: 48_000,
            speed: 1.0,
            seconds: 3.0,
            t_from: 0.0,
            looped: true,
            normalize: true,
            full_scale: 20.0,
            highpass: 20.0,
            lowpass: MAX_AUDIO_HZ,
            excitation: Excitation::WhiteNoise,
            f0: 100.0,
            realism: true,
            variation: 0.03,
            noise_db: -12.0,
            room: 0.2,
        }
    }
}

/// A rendered clip.
#[derive(Clone, Debug, Default)]
pub struct Clip {
    pub rate: u32,
    pub samples: Vec<f32>,
    /// peak of the rendered signal before scaling (Pa for calibrated time signals)
    pub peak: f64,
    /// what was done (shown with the clip)
    pub note: String,
    /// samples were clipped (calibrated level above full scale)
    pub clipped: bool,
}

impl Clip {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate.max(1) as f64
    }
}

// ------------------------------------------------------------------------------------ rendering

pub fn render(r: &CaseResult, src: &Source, s: &Settings) -> Result<Clip, String> {
    let fs = s.rate.clamp(8000, 192_000) as f64;
    let speed = s.speed.clamp(1e-4, 1e4);
    let mut clip = match src.kind {
        SourceKind::Track(i) => {
            let t = r.audio.get(i).ok_or("no such recording")?;
            let x: Vec<f64> = t.data.iter().map(|v| *v as f64).collect();
            // the volume velocity leaving the ends radiated to a microphone
            let q: Option<Vec<f64>> = r
                .audio
                .iter()
                .find(|q| q.comp == t.comp && q.name == "volume velocity")
                .map(|q| q.data.iter().map(|v| *v as f64 + q.offset).collect());
            let qt = r.audio.iter().find(|q| q.comp == t.comp && q.name == "volume velocity").map(|q| (q.t0, q.dt));
            if t.name == TONAL_SOUND || t.name == TONAL_SOUND_ALL {
                // the tones of the model only: no synthesized flow noise (the other realism steps stay as set)
                let tonal = Settings { noise_db: -90.0, ..s.clone() };
                let mut c = time_clip(t.t0, t.dt, &x, fs, speed, &tonal, None)?;
                c.note.push_str("; tonal rotor noise only (steady loading and thickness at the blade passing harmonics, no broadband)");
                c
            } else {
                time_clip(t.t0, t.dt, &x, fs, speed, s, qt.zip(q.as_deref()).map(|((a, b), c)| (a, b, c)))?
            }
        }
        SourceKind::Channel(i) => {
            if i >= r.channels.len() {
                return Err("no such channel".into());
            }
            let tv = r.time_cow();
            let cv = r.channel_cow(i);
            let (t0, dt, x) = uniform(&tv, &cv)?;
            time_clip(t0, dt, &x, fs, speed, s, None)?
        }
        SourceKind::Spectrum { amp, phase } => {
            let a = r.spectra.get(amp).ok_or("no such spectrum")?;
            spectrum_clip(a, phase.and_then(|p| r.spectra.get(p)), fs, speed, s)?
        }
    };
    clip.rate = fs as u32;
    band_limit(&mut clip, s.lowpass);
    Ok(clip)
}

/// Limits the clip to the audible band: a fourth-order Butterworth low-pass (two cascaded
/// biquads) at `fc`, never above [`MAX_AUDIO_HZ`]. Skipped when the corner is near the Nyquist
/// frequency of the clip anyway.
fn band_limit(clip: &mut Clip, fc: f64) {
    let fs = clip.rate as f64;
    let fc = fc.clamp(20.0, MAX_AUDIO_HZ);
    if fs <= 0.0 || fc >= 0.45 * fs || clip.samples.is_empty() {
        return;
    }
    let w0 = 2.0 * PI * fc / fs;
    let (sw, cw) = w0.sin_cos();
    let mut y: Vec<f64> = clip.samples.iter().map(|v| *v as f64).collect();
    for q in [0.5412, 1.3066] {
        let alpha = sw / (2.0 * q);
        let a0 = 1.0 + alpha;
        let b1 = (1.0 - cw) / a0;
        let b0 = 0.5 * b1;
        let a1 = -2.0 * cw / a0;
        let a2 = (1.0 - alpha) / a0;
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for v in y.iter_mut() {
            let x0 = *v;
            let o = b0 * x0 + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = o;
            *v = o;
        }
    }
    for (d, v) in clip.samples.iter_mut().zip(y) {
        *d = v.clamp(-1.0, 1.0) as f32;
    }
}

/// A (nearly) uniformly sampled copy of a signal given at times `t`.
fn uniform(t: &[f64], y: &[f64]) -> Result<(f64, f64, Vec<f64>), String> {
    let n = t.len().min(y.len());
    if n < 4 {
        return Err("too few samples".into());
    }
    let (t0, t1) = (t[0], t[n - 1]);
    let dt = (t1 - t0) / (n - 1) as f64;
    if dt <= 0.0 {
        return Err("the signal has no duration".into());
    }
    let mut j = 0;
    let x = (0..n)
        .map(|i| {
            let ti = t0 + i as f64 * dt;
            while j + 2 < n && t[j + 1] < ti {
                j += 1;
            }
            let w = if t[j + 1] > t[j] { ((ti - t[j]) / (t[j + 1] - t[j])).clamp(0.0, 1.0) } else { 0.0 };
            let v = y[j] + w * (y[j + 1] - y[j]);
            if v.is_finite() { v } else { 0.0 }
        })
        .collect();
    Ok((t0, dt, x))
}

fn blackman(x: f64) -> f64 {
    // x in [−1, 1]
    if x.abs() >= 1.0 {
        return 0.0;
    }
    let u = 0.5 * (x + 1.0);
    0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos()
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 { 1.0 } else { (PI * x).sin() / (PI * x) }
}

/// Band-limited resampling of x (uniform at `dt` from `t0`) at the times `t_start + n·step`,
/// with a windowed-sinc kernel whose cutoff is `fc` [Hz of the source time].
fn resample(t0: f64, dt: f64, x: &[f64], t_start: f64, step: f64, n_out: usize, fc: f64) -> Vec<f64> {
    let fc = fc.min(0.5 / dt);
    let half = 4.0 / fc; // eight zero crossings on each side
    let nk = (half / dt).ceil() as isize;
    let n = x.len() as isize;
    (0..n_out)
        .map(|i| {
            let tau = t_start + i as f64 * step;
            let c = ((tau - t0) / dt).round() as isize;
            let mut acc = 0.0;
            for k in (c - nk).max(0)..=(c + nk).min(n - 1) {
                let d = tau - (t0 + k as f64 * dt);
                acc += x[k as usize] * 2.0 * fc * dt * sinc(2.0 * fc * d) * blackman(d / half);
            }
            acc
        })
        .collect()
}

fn highpass(y: &mut [f64], fc: f64, fs: f64) {
    if fc <= 0.0 || y.is_empty() {
        return;
    }
    // second-order (two cascaded one-pole) high-pass
    let r = (-2.0 * PI * fc / fs).exp();
    for _ in 0..2 {
        let (mut xp, mut yp) = (y[0], 0.0);
        for v in y.iter_mut() {
            let o = *v - xp + r * yp;
            xp = *v;
            yp = o;
            *v = o;
        }
    }
}

fn fade(y: &mut [f64], n: usize) {
    let n = n.min(y.len() / 2);
    for i in 0..n {
        let w = 0.5 - 0.5 * (PI * i as f64 / n as f64).cos();
        y[i] *= w;
        let l = y.len();
        y[l - 1 - i] *= w;
    }
}

/// Peak-normalized (−1 dBFS) or calibrated (full scale in Pa) 16-bit-ready samples.
fn finish(y: Vec<f64>, s: &Settings, calibrated_ok: bool, note: String) -> Clip {
    let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let calibrated = !s.normalize && calibrated_ok;
    let scale = if calibrated {
        1.0 / s.full_scale.max(1e-12)
    } else if peak > 0.0 {
        0.891 / peak
    } else {
        0.0
    };
    let mut clipped = false;
    let samples = y
        .iter()
        .map(|v| {
            let o = v * scale;
            if o.abs() > 1.0 {
                clipped = true;
            }
            o.clamp(-1.0, 1.0) as f32
        })
        .collect();
    Clip { rate: 0, samples, peak, note, clipped }
}

/// `flow`: the volume velocity leaving the radiating ends (t0, dt, samples) when known: the flow
/// noise of the realism layer follows it.
fn time_clip(
    t0: f64,
    dt: f64,
    x: &[f64],
    fs: f64,
    speed: f64,
    s: &Settings,
    flow: Option<(f64, f64, &[f64])>,
) -> Result<Clip, String> {
    let t_end = t0 + dt * (x.len() - 1) as f64;
    let t_start = s.t_from.max(t0);
    if t_start >= t_end - 4.0 * dt {
        return Err(format!("the signal ends at {} s: choose an earlier start time", crate::model::fmt_num(t_end)));
    }
    // mean removed over the played part (the high-pass takes the drift)
    let k0 = ((t_start - t0) / dt).floor().max(0.0) as usize;
    let mean = x[k0..].iter().sum::<f64>() / (x.len() - k0) as f64;
    let xm: Vec<f64> = x.iter().map(|v| v - mean).collect();
    // output sample n plays source time t_start + n·speed/fs
    let step = speed / fs;
    let n_seg = ((t_end - t_start) / step).floor() as usize;
    if n_seg < 8 {
        return Err("the clip would be shorter than a few samples: lower the playback speed".into());
    }
    if n_seg > 50_000_000 {
        return Err("the clip would be too long: raise the playback speed or the start time".into());
    }
    let fc = 0.45 * fs / speed;
    let mut seg = resample(t0, dt, &xm, t_start, step, n_seg, fc);
    highpass(&mut seg, s.highpass, fs);
    // exit flow on the same clock (|q|, smooth)
    let mut fseg: Option<Vec<f64>> = flow.filter(|_| s.realism).map(|(ft0, fdt, fx)| {
        resample(ft0, fdt, fx, t_start, step, n_seg, (0.45 * fs / speed).min(2000.0))
            .into_iter()
            .map(f64::abs)
            .collect()
    });
    let mut note = format!(
        "{} s of signal from t = {} s at {}× speed{}",
        crate::model::fmt_num(t_end - t_start),
        crate::model::fmt_num(t_start),
        crate::model::fmt_num(speed),
        if 0.5 / dt * speed < 0.5 * fs {
            format!(" (content up to {} Hz in the clip)", crate::model::fmt_num(0.5 / dt * speed))
        } else {
            String::new()
        }
    );
    let want = (s.seconds.max(0.0) * fs) as usize;
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let period = if s.looped && want > seg.len() { find_period(&seg, fs) } else { None };
    if s.looped && want > seg.len() {
        match period {
            Some(p) => {
                // continue with whole cycles of the steady end of the signal, picked at random,
                // so the loop has no seam (and, with variation, no machine-like repetition)
                let var = if s.realism { s.variation.clamp(0.0, 0.2) } else { 0.0 };
                let xf = ((0.003 * fs) as usize).max(4).min((p * 0.25) as usize).max(1);
                let last = seg.len() as f64;
                let l = p.round() as usize;
                // the clip ends with xf samples past a cycle boundary; every slice starts at the
                // same phase (k whole cycles earlier) and carries xf samples for the cross-fade
                let n_cyc = (((last - xf as f64) * 0.6 / p).floor() as usize).clamp(1, 64);
                let starts: Vec<usize> = (1..=n_cyc)
                    .filter_map(|k| {
                        let b = (last - xf as f64 - k as f64 * p).round().max(0.0) as usize;
                        (b + l + xf <= seg.len()).then_some(b)
                    })
                    .collect();
                let cycles: Vec<Vec<f64>> = starts.iter().map(|b| seg[*b..b + l + xf].to_vec()).collect();
                let fcycles: Vec<Vec<f64>> = fseg
                    .as_ref()
                    .map(|f| starts.iter().map(|b| f[*b..b + l + xf].to_vec()).collect())
                    .unwrap_or_default();
                let mut fout = fseg.clone();
                let n_cyc = cycles.len();
                if n_cyc == 0 {
                    return Err("the signal is shorter than one cycle".into());
                }
                let mut out = seg.clone();
                let mut prev = 0usize;
                while out.len() < want {
                    // a different cycle than the previous one when there are several
                    let mut k = (rng.next() * n_cyc as f64) as usize % n_cyc;
                    if n_cyc > 1 && k == prev {
                        k = (k + 1) % n_cyc;
                    }
                    prev = k;
                    let c = &cycles[k];
                    // cycle-to-cycle variation: duration and strength
                    let stretch = 1.0 + 0.25 * var * gauss(&mut rng);
                    let gain = 1.0 + var * gauss(&mut rng);
                    let len = ((c.len() - xf.min(c.len() - 1)) as f64 * stretch).round().max(2.0) as usize;
                    let m = len + xf;
                    let cyc: Vec<f64> = (0..m).map(|i| gain * lerp_at(c, i as f64 / stretch)).collect();
                    // overlap-add over the cross-fade (the exit flow follows the same cycles)
                    let o = out.len().saturating_sub(xf);
                    let add = |out: &mut Vec<f64>, cyc: &[f64]| {
                        for i in 0..m {
                            if o + i < out.len() {
                                let w = 0.5 - 0.5 * (PI * i as f64 / xf as f64).cos();
                                out[o + i] = out[o + i] * (1.0 - w) + cyc[i] * w;
                            } else {
                                out.push(cyc[i]);
                            }
                        }
                    };
                    add(&mut out, &cyc);
                    if let (Some(fo), Some(fc)) = (fout.as_mut(), fcycles.get(k)) {
                        let fcyc: Vec<f64> = (0..m).map(|i| gain * lerp_at(fc, i as f64 / stretch)).collect();
                        add(fo, &fcyc);
                    }
                }
                out.truncate(want);
                if let Some(fo) = fout.as_mut() {
                    fo.truncate(want);
                }
                fseg = fout;
                note.push_str(&format!(
                    ", continued with whole {} ms cycles of the steady state to {} s{}",
                    crate::model::fmt_num((p / fs * 1e3 * 10.0).round() / 10.0),
                    crate::model::fmt_num(s.seconds),
                    if var > 0.0 {
                        format!(" with ±{} % cycle-to-cycle variation", crate::model::fmt_num(var * 100.0))
                    } else {
                        String::new()
                    }
                ));
                seg = out;
            }
            None => {
                // not periodic (a decay, a single event): looping would repeat it
                let tail = if s.realism && s.room > 0.0 { (1.2 * fs) as usize } else { (0.05 * fs) as usize };
                seg.resize(seg.len() + tail, 0.0);
                if let Some(f) = fseg.as_mut() {
                    f.resize(f.len() + tail, 0.0);
                }
                note.push_str(", played once (not periodic: looping would repeat the transient)");
            }
        }
    } else if want > 0 && want < seg.len() {
        seg.truncate(want);
        if let Some(f) = fseg.as_mut() {
            f.truncate(want);
        }
    }
    if s.realism {
        add_realism(&mut seg, fs, s, &mut rng, &mut note, true, fseg.as_deref());
    }
    fade(&mut seg, (0.005 * fs) as usize);
    Ok(finish(seg, s, true, note))
}

/// Linear interpolation of samples at a fractional index (0 beyond the end).
fn lerp_at(c: &[f64], i: f64) -> f64 {
    let k = i.floor() as usize;
    if k + 1 >= c.len() {
        return c.last().copied().unwrap_or(0.0);
    }
    let w = i - k as f64;
    c[k] * (1.0 - w) + c[k + 1] * w
}

fn gauss(r: &mut Rng) -> f64 {
    // Box–Muller
    let (u, v) = (r.next().max(1e-12), r.next());
    (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
}

/// Fundamental period [samples at `fs`] of the steady end of a signal (normalized
/// autocorrelation of its last 1.5 s); None when it is not periodic or not steady.
fn find_period(y: &[f64], fs: f64) -> Option<f64> {
    let win = ((1.5 * fs) as usize).min(y.len());
    let x = &y[y.len() - win..];
    // steady: the level of the first and the last third agree
    let rms = |v: &[f64]| (v.iter().map(|a| a * a).sum::<f64>() / v.len().max(1) as f64).sqrt();
    let (a, b) = (rms(&x[..win / 3]), rms(&x[win - win / 3..]));
    if a <= 0.0 || b <= 0.0 || a / b > 1.6 || b / a > 1.6 {
        return None;
    }
    // coarse search on a decimated copy (≈ 4 kHz), lags 2.5 ms … a third of the window
    let dec = ((fs / 4000.0).floor() as usize).max(1);
    let d: Vec<f64> = x.chunks(dec).map(|c| c.iter().sum::<f64>() / c.len() as f64).collect();
    let ac = |v: &[f64], lag: usize| -> f64 {
        let n = v.len() - lag;
        let (mut s, mut e0, mut e1) = (0.0, 0.0, 0.0);
        for i in 0..n {
            s += v[i] * v[i + lag];
            e0 += v[i] * v[i];
            e1 += v[i + lag] * v[i + lag];
        }
        s / (e0 * e1).sqrt().max(1e-300)
    };
    let (l0, l1) = (((0.0025 * fs) as usize / dec).max(1), d.len() / 3);
    if l1 <= l0 + 2 {
        return None;
    }
    let r: Vec<f64> = (l0..l1).map(|l| ac(&d, l)).collect();
    // first strong peak (avoids picking a multiple of the period)
    let best = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if best < 0.6 {
        return None;
    }
    let i = (1..r.len() - 1).find(|&i| r[i] >= 0.9 * best && r[i] >= r[i - 1] && r[i] >= r[i + 1])?;
    // refine at the full rate
    let c = (l0 + i) * dec;
    let (lo, hi) = (c.saturating_sub(dec), (c + dec).min(x.len() / 2));
    let mut bl = c;
    let mut bv = f64::NEG_INFINITY;
    for l in lo..=hi {
        let v = ac(x, l);
        if v > bv {
            bv = v;
            bl = l;
        }
    }
    // parabolic interpolation of the peak
    let (ym, yp) = (ac(x, bl.saturating_sub(1)), ac(x, bl + 1));
    let den = ym - 2.0 * bv + yp;
    let off = if den.abs() > 1e-12 { (0.5 * (ym - yp) / den).clamp(-0.5, 0.5) } else { 0.0 };
    Some(bl as f64 + off)
}

/// What the simulation does not contain, added to a clip (marked in its note): broadband
/// turbulent flow noise following the envelope of the pulses (`flow_noise`), and the reflections
/// of a room / the surroundings.
fn add_realism(
    y: &mut [f64],
    fs: f64,
    s: &Settings,
    rng: &mut Rng,
    note: &mut String,
    flow_noise: bool,
    exit_flow: Option<&[f64]>,
) {
    let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len().max(1) as f64).sqrt();
    if rms <= 0.0 {
        return;
    }
    let mut added = vec![];
    if flow_noise && s.noise_db > -60.0 {
        // envelope: the simulated exit flow |q| when known (jet noise grows steeply with the exit
        // velocity), else the rectified pulses (4 ms smoothing)
        let a = (-1.0 / (0.004 * fs)).exp();
        let mut e = 0.0;
        let src: Vec<f64> = match exit_flow {
            Some(q) if q.len() == y.len() => {
                let qm = q.iter().cloned().fold(0.0, f64::max).max(1e-300);
                q.iter().map(|v| (v / qm).powi(2)).collect()
            }
            _ => y.iter().map(|v| v.abs()).collect(),
        };
        let env: Vec<f64> = src
            .iter()
            .map(|v| {
                e = a * e + (1.0 - a) * v;
                e
            })
            .collect();
        let emax = env.iter().cloned().fold(0.0, f64::max).max(1e-300);
        // band-limited noise: 2nd-order high-pass at 250 Hz, two poles at 4 kHz
        let mut n: Vec<f64> = (0..y.len()).map(|_| gauss(rng)).collect();
        highpass(&mut n, 250.0, fs);
        let b = (-2.0 * PI * 4000.0 / fs).exp();
        for _ in 0..2 {
            let mut z = 0.0;
            for v in n.iter_mut() {
                z = b * z + (1.0 - b) * *v;
                *v = z;
            }
        }
        let shaped: Vec<f64> = n.iter().zip(&env).map(|(v, e)| v * (0.15 + 0.85 * (e / emax).powf(1.5))).collect();
        let nr = (shaped.iter().map(|v| v * v).sum::<f64>() / shaped.len().max(1) as f64).sqrt().max(1e-300);
        let g = rms * 10f64.powf(s.noise_db / 20.0) / nr;
        for (v, w) in y.iter_mut().zip(shaped) {
            *v += g * w;
        }
        added.push(format!(
            "turbulent flow noise at {} dB{}",
            crate::model::fmt_num(s.noise_db),
            if exit_flow.is_some() { " following the simulated exit flow" } else { "" }
        ));
    }
    if s.room > 0.0 {
        reverb(y, fs, s.room.clamp(0.0, 1.0));
        added.push(format!("room reflections ({} %)", crate::model::fmt_num((s.room * 100.0).round())));
    }
    if !added.is_empty() {
        note.push_str(&format!("; added (not simulated): {}", added.join(", ")));
    }
}

/// Small-room reverberation (Schroeder: four damped combs and two all-passes), `mix` wet.
fn reverb(y: &mut [f64], fs: f64, mix: f64) {
    let ms = |t: f64| ((t * 1e-3 * fs) as usize).max(1);
    let rt60 = 0.45;
    let mut wet = vec![0.0; y.len()];
    for d in [29.7, 37.1, 41.1, 43.7] {
        let n = ms(d);
        let g = 10f64.powf(-3.0 * d * 1e-3 / rt60);
        let mut buf = vec![0.0; n];
        let (mut k, mut lp) = (0usize, 0.0);
        for (i, v) in y.iter().enumerate() {
            let out = buf[k];
            lp = 0.7 * out + 0.3 * lp; // damping of the high frequencies
            buf[k] = v + g * lp;
            k = (k + 1) % n;
            wet[i] += 0.25 * out;
        }
    }
    for d in [5.0, 1.7] {
        let n = ms(d);
        let g = 0.7;
        let mut buf = vec![0.0; n];
        let mut k = 0usize;
        for v in wet.iter_mut() {
            let b = buf[k];
            let o = -g * *v + b;
            buf[k] = *v + g * o;
            k = (k + 1) % n;
            *v = o;
        }
    }
    for (v, w) in y.iter_mut().zip(wet) {
        *v = (1.0 - 0.5 * mix) * *v + mix * w;
    }
}

/// Linear interpolation in a table sorted by x; None outside its range.
fn interp(x: &[f64], y: &[f64], at: f64) -> Option<f64> {
    if x.is_empty() || at < x[0] || at > x[x.len() - 1] {
        return None;
    }
    let k = x.partition_point(|v| *v < at).clamp(1, x.len() - 1);
    let (x0, x1) = (x[k - 1], x[k]);
    let w = if x1 > x0 { (at - x0) / (x1 - x0) } else { 0.0 };
    Some(y[k - 1] + w * (y[k] - y[k - 1]))
}

/// Magnitude (linear) and phase [rad] tables of a spectrum sorted by frequency.
fn response(
    a: &crate::wbm_link::Spectrum,
    ph: Option<&crate::wbm_link::Spectrum>,
) -> (Vec<f64>, Vec<f64>, Option<Vec<f64>>) {
    let n = a.name.to_lowercase();
    let mut idx: Vec<usize> = (0..a.freq.len()).filter(|i| a.freq[*i].is_finite()).collect();
    idx.sort_by(|i, j| a.freq[*i].partial_cmp(&a.freq[*j]).unwrap_or(std::cmp::Ordering::Equal));
    idx.dedup_by(|i, j| a.freq[*i] == a.freq[*j]);
    let f: Vec<f64> = idx.iter().map(|i| a.freq[*i]).collect();
    let m: Vec<f64> = idx
        .iter()
        .map(|i| {
            let v = a.data[*i];
            let m = if a.unit == "dB" {
                // transmission loss attenuates; levels are amplitudes
                if n.contains("transmission loss") {
                    10f64.powf(-v / 20.0)
                } else {
                    10f64.powf(v / 20.0) * 2e-5 * std::f64::consts::SQRT_2
                }
            } else {
                v.abs()
            };
            if m.is_finite() { m } else { 0.0 }
        })
        .collect();
    let p = ph.map(|p| {
        let mut out: Vec<f64> = idx.iter().map(|i| p.data[*i].to_radians()).collect();
        for k in 1..out.len() {
            while out[k] - out[k - 1] > PI {
                out[k] -= 2.0 * PI;
            }
            while out[k] - out[k - 1] < -PI {
                out[k] += 2.0 * PI;
            }
        }
        out
    });
    (f, m, p)
}

/// Magnitude at a source frequency: the table inside its range, faded out over half an octave
/// beyond it.
fn mag_at(f: &[f64], m: &[f64], at: f64) -> f64 {
    if f.is_empty() {
        return 0.0;
    }
    if let Some(v) = interp(f, m, at) {
        return v;
    }
    let (lo, hi) = (f[0].max(1e-6), f[f.len() - 1]);
    let oct = if at < lo { (lo / at.max(1e-9)).log2() } else { (at / hi).log2() };
    let edge = if at < lo { m[0] } else { m[m.len() - 1] };
    if oct >= 0.5 { 0.0 } else { edge * (0.5 + 0.5 * (PI * oct / 0.5).cos()) }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn spectrum_clip(
    a: &crate::wbm_link::Spectrum,
    ph: Option<&crate::wbm_link::Spectrum>,
    fs: f64,
    speed: f64,
    s: &Settings,
) -> Result<Clip, String> {
    let (f, m, p) = response(a, ph);
    if f.len() < 2 || m.iter().all(|v| *v <= 0.0) {
        return Err("the spectrum is empty".into());
    }
    let seconds = if s.seconds > 0.0 { s.seconds.min(120.0) } else { 3.0 };
    let n_out = (seconds * fs) as usize;
    // clip frequency fc plays source frequency fc / speed
    let h_of = |fc: f64| -> C {
        let src = fc / speed;
        let mg = mag_at(&f, &m, src);
        match &p {
            Some(p) => {
                let phi = interp(&f, p, src).unwrap_or(if src < f[0] { p[0] } else { p[p.len() - 1] });
                C::from_polar(mg, phi)
            }
            None => C::new(mg, 0.0),
        }
    };
    let (flo, fhi) = (f[0] * speed, f[f.len() - 1] * speed);
    let note = format!(
        "{} through the response of {} ({}–{} Hz{})",
        s.excitation.name().to_lowercase(),
        a.name,
        crate::model::fmt_num(f[0]),
        crate::model::fmt_num(f[f.len() - 1]),
        if (speed - 1.0).abs() > 1e-9 {
            format!(", played at {}–{} Hz", crate::model::fmt_num(flo), crate::model::fmt_num(fhi))
        } else {
            String::new()
        }
    );
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let y: Vec<f64> = match s.excitation {
        Excitation::WhiteNoise | Excitation::PinkNoise => {
            // random-phase synthesis: loopable noise with the response as its spectrum
            let n = n_out.next_power_of_two().max(1024);
            let mut x = vec![C::new(0.0, 0.0); n];
            for k in 1..n / 2 {
                let fk = k as f64 * fs / n as f64;
                let w = if s.excitation == Excitation::PinkNoise { (100.0 / fk.max(20.0)).sqrt() } else { 1.0 };
                let v = h_of(fk).norm() * w * C::from_polar(1.0, 2.0 * PI * rng.next());
                x[k] = v;
                x[n - k] = v.conj();
            }
            fft(&mut x, true);
            x.iter().take(n_out).map(|c| c.re).collect()
        }
        Excitation::Impulse | Excitation::Sweep => {
            let ir = impulse_response(&h_of, fs, p.is_some());
            if s.excitation == Excitation::Impulse {
                let mut y: Vec<f64> = ir.into_iter().take(n_out).collect();
                y.resize(n_out, 0.0);
                y
            } else {
                // exponential sweep over the (played) range of the response
                let (f1, f2) = (flo.max(20.0).min(0.4 * fs), fhi.min(0.45 * fs).max(flo.max(20.0) * 1.01));
                let ns = (n_out as f64 * 0.85) as usize;
                let tt = ns as f64 / fs;
                let kk = (f2 / f1).ln();
                let sw: Vec<f64> = (0..ns)
                    .map(|i| (2.0 * PI * f1 * tt / kk * (((i as f64 / fs) * kk / tt).exp() - 1.0)).sin())
                    .collect();
                let mut y = convolve(&sw, &ir);
                y.truncate(n_out);
                y.resize(n_out, 0.0);
                y
            }
        }
        Excitation::Harmonic => {
            let f0 = s.f0.max(1.0);
            // with realism the fundamental wanders slowly (speed fluctuation) and every cycle
            // differs a little in strength (cycle-to-cycle variation)
            let var = if s.realism { s.variation.clamp(0.0, 0.2) } else { 0.0 };
            let a_lp = (-2.0 * PI * 2.0 / fs).exp();
            let (mut wob, mut ph, mut cyc_gain, mut last_cyc) = (0.0f64, 0.0f64, 1.0f64, 0i64);
            let mut base = Vec::with_capacity(n_out);
            let mut gain = Vec::with_capacity(n_out);
            for _ in 0..n_out {
                wob = a_lp * wob + (1.0 - a_lp) * gauss(&mut rng) * 30.0;
                ph += 2.0 * PI * f0 * (1.0 + 0.15 * var * wob) / fs;
                let c = (ph / (2.0 * PI)).floor() as i64;
                if c != last_cyc {
                    last_cyc = c;
                    cyc_gain = 1.0 + var * gauss(&mut rng);
                }
                base.push(ph);
                gain.push(cyc_gain);
            }
            let mut y = vec![0.0; n_out];
            let mut k = 1.0;
            while k * f0 < 0.45 * fs && k < 400.0 {
                let a = h_of(k * f0).norm();
                if a > 0.0 {
                    let phi = 2.0 * PI * rng.next();
                    for (i, v) in y.iter_mut().enumerate() {
                        *v += a * gain[i] * (k * base[i] + phi).sin();
                    }
                }
                k += 1.0;
            }
            y
        }
    };
    let mut y = y;
    if y.iter().all(|v| v.abs() < 1e-300) {
        return Err(match s.excitation {
            Excitation::Harmonic => {
                "no harmonic of the fundamental falls into the frequency range of the response".into()
            }
            _ => "the response is zero over the audible range: try another playback speed".into(),
        });
    }
    let mut note = note;
    if s.realism {
        add_realism(&mut y, fs, s, &mut rng, &mut note, s.excitation == Excitation::Harmonic, None);
    }
    fade(&mut y, (0.005 * fs) as usize);
    Ok(finish(y, s, false, note))
}

/// Impulse response of the response H(f) on the clip's frequency axis: minimum phase from the
/// magnitude (real cepstrum) unless the phase is known.
fn impulse_response(h_of: &dyn Fn(f64) -> C, fs: f64, has_phase: bool) -> Vec<f64> {
    let n = 1usize << 17;
    let mut x = vec![C::new(0.0, 0.0); n];
    for k in 0..=n / 2 {
        let fk = k as f64 * fs / n as f64;
        x[k] = h_of(fk);
    }
    let peak = x.iter().take(n / 2 + 1).fold(0.0f64, |a, c| a.max(c.norm()));
    if peak <= 0.0 {
        return vec![0.0; n];
    }
    if has_phase {
        for k in 1..n / 2 {
            x[n - k] = x[k].conj();
        }
        x[0] = C::new(x[0].re, 0.0);
        x[n / 2] = C::new(x[n / 2].norm(), 0.0);
    } else {
        // minimum phase: fold the real cepstrum of log |H|
        let floor = peak * 1e-5;
        let mut c: Vec<C> = (0..n)
            .map(|k| {
                let kk = if k <= n / 2 { k } else { n - k };
                C::new(x[kk].norm().max(floor).ln(), 0.0)
            })
            .collect();
        fft(&mut c, true);
        for k in 1..n / 2 {
            c[k] *= 2.0;
            c[n - k] = C::new(0.0, 0.0);
        }
        fft(&mut c, false);
        for k in 0..n {
            x[k] = c[k].exp();
        }
    }
    fft(&mut x, true);
    let mut h: Vec<f64> = x.iter().map(|c| c.re).collect();
    // taper the tail
    let nt = n / 8;
    for i in 0..nt {
        h[n - 1 - i] *= (i as f64 / nt as f64).powi(2);
    }
    h
}

fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = (a.len() + b.len()).next_power_of_two();
    let mut x: Vec<C> = (0..n).map(|i| C::new(a.get(i).copied().unwrap_or(0.0), 0.0)).collect();
    let mut y: Vec<C> = (0..n).map(|i| C::new(b.get(i).copied().unwrap_or(0.0), 0.0)).collect();
    fft(&mut x, false);
    fft(&mut y, false);
    for i in 0..n {
        x[i] *= y[i];
    }
    fft(&mut x, true);
    x.iter().take(a.len() + b.len() - 1).map(|c| c.re).collect()
}

/// In-place radix-2 FFT (length a power of two); the inverse is scaled by 1/n.
pub fn fft(a: &mut [C], inverse: bool) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two());
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let w = C::from_polar(1.0, sign * 2.0 * PI / len as f64);
        for i in (0..n).step_by(len) {
            let mut wk = C::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = a[i + k];
                let v = a[i + k + len / 2] * wk;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                wk *= w;
            }
        }
        len <<= 1;
    }
    if inverse {
        let s = 1.0 / n as f64;
        for v in a.iter_mut() {
            *v *= s;
        }
    }
}

// ------------------------------------------------------------------------------------ output

/// 16-bit PCM mono WAV file contents.
pub fn wav_bytes(c: &Clip) -> Vec<u8> {
    let n = c.samples.len();
    let data_len = (n * 2) as u32;
    let mut b = Vec::with_capacity(44 + n * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&c.rate.to_le_bytes());
    b.extend_from_slice(&(c.rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in &c.samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}

pub fn write_wav(path: &std::path::Path, c: &Clip) -> Result<(), String> {
    std::fs::write(path, wav_bytes(c)).map_err(|e| format!("{}: {e}", path.display()))
}

/// 16-bit PCM stereo WAV file contents from left/right samples in `[-1.0, 1.0]`.
pub fn stereo_wav_bytes(left: &[f64], right: &[f64], rate: u32) -> Vec<u8> {
    crate::psychoacoustics::write_stereo_wav(left, right, rate)
}

/// Write a 16-bit PCM stereo WAV file from left/right samples in `[-1.0, 1.0]`.
pub fn write_stereo_wav(path: &std::path::Path, left: &[f64], right: &[f64], rate: u32) -> Result<(), String> {
    std::fs::write(path, stereo_wav_bytes(left, right, rate)).map_err(|e| format!("{}: {e}", path.display()))
}

/// File name made of a source label.
pub fn file_stem(src: &Source) -> String {
    let raw = src.label();
    // Compact long fractional float substrings (e.g. `0.8660254037844386` -> `0.866`) before
    // sanitizing punctuation so generated WAV stems stay short and readable.
    let mut compacted = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let int_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                let frac_start = i + 1;
                i = frac_start;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let frac_len = i - frac_start;
                let is_sci = i < bytes.len() && matches!(bytes[i], b'e' | b'E');
                if frac_len > 3 && !is_sci {
                    if let Ok(v) = raw[int_start..i].parse::<f64>() {
                        let rounded = format!("{v:.3}");
                        let trimmed = rounded.trim_end_matches('0').trim_end_matches('.');
                        compacted.push_str(trimmed);
                    } else {
                        compacted.push_str(&raw[int_start..frac_start + 3]);
                    }
                } else {
                    compacted.push_str(&raw[int_start..i]);
                }
            } else {
                compacted.push_str(&raw[int_start..i]);
            }
        } else {
            let ch = raw[i..].chars().next().unwrap();
            compacted.push(ch);
            i += ch.len_utf8();
        }
    }
    let s: String =
        compacted.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    let mut out = String::new();
    for c in s.chars() {
        if !(c == '_' && out.ends_with('_')) {
            out.push(c);
        }
    }
    out.trim_matches('_').to_string()
}

/// The clip repeated back to back for at least `min_seconds` (one copy when it is longer), for looped
/// playback with a system player that plays a file once: the raised-cosine faded ends of successive
/// copies overlap, which cross-fades them (no gap, no click at the seam).
pub fn repeated(c: &Clip, min_seconds: f64) -> Clip {
    let n = c.samples.len();
    let ov = (((0.005 * c.rate as f64) as usize).min(n / 2)).max(1);
    if n < 4 * ov || n <= ov {
        return c.clone();
    }
    let hop = n - ov;
    let copies = ((min_seconds * c.rate as f64 / hop as f64).ceil() as usize).clamp(1, 400);
    if copies == 1 {
        return c.clone();
    }
    let mut out = Vec::with_capacity(hop * copies + ov);
    out.extend_from_slice(&c.samples);
    for _ in 1..copies {
        let o = out.len() - ov;
        for i in 0..ov {
            out[o + i] += c.samples[i];
        }
        out.extend_from_slice(&c.samples[ov..]);
    }
    Clip { samples: out, ..c.clone() }
}

/// Plays a WAV file with the system audio player (afplay on macOS, PipeWire / PulseAudio / ALSA
/// players on Linux, the .NET sound player on Windows). The returned process can be killed to stop.
pub fn play(path: &std::path::Path) -> Result<std::process::Child, String> {
    use std::process::{Command, Stdio};
    let p = path.to_string_lossy().to_string();
    let candidates: Vec<(&str, Vec<String>)> = if cfg!(target_os = "macos") {
        vec![("afplay", vec![p])]
    } else if cfg!(target_os = "windows") {
        vec![(
            "powershell",
            vec![
                "-NoProfile".into(),
                "-Command".into(),
                format!("(New-Object Media.SoundPlayer '{}').PlaySync()", p.replace('\'', "''")),
            ],
        )]
    } else {
        vec![
            ("pw-play", vec![p.clone()]),
            ("paplay", vec![p.clone()]),
            ("aplay", vec!["-q".into(), p.clone()]),
            ("ffplay", vec!["-nodisp".into(), "-autoexit".into(), "-loglevel".into(), "quiet".into(), p]),
        ]
    };
    let mut last = String::new();
    for (cmd, args) in candidates {
        let mut c = Command::new(cmd);
        c.args(&args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(windows)]
        {
            // no console window flashing up from the (windows-subsystem) GUI
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        match c.spawn() {
            Ok(c) => return Ok(c),
            Err(e) => last = format!("{cmd}: {e}"),
        }
    }
    Err(format!("no audio player found ({last}): save the clip as a WAV file instead"))
}

// ------------------------------------------------------------------------------------ modal impact & machine synthesis

/// A single underdamped linear structural vibration mode used for modal impact audio synthesis.
///
/// # Governing equation (SI units)
/// The unit-impulse displacement / acoustic radiation response of mode $k$ is:
/// $$h_k(t) = A_k \, e^{-\zeta_k \omega_k t} \sin(\omega_{d,k} t), \quad t \ge 0$$
/// where $\omega_k = 2\pi f_k$ [rad/s] is the undamped natural angular frequency, $\zeta_k \in (0, 1)$
/// [-] is the viscous damping ratio, $\omega_{d,k} = \omega_k \sqrt{1 - \zeta_k^2}$ [rad/s] is the
/// damped natural angular frequency, and $A_k$ [-] is the relative modal excitation gain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModalResonator {
    /// Undamped natural frequency $f_k$ [Hz].
    pub freq_hz: f64,
    /// Viscous damping ratio $\zeta_k$ [-].
    pub damping_ratio: f64,
    /// Relative modal gain $A_k$ [-].
    pub gain: f64,
}

/// Bending modes of a thin isotropic steel square plate (Kirchhoff–Love plate theory).
///
/// # Governing equation (SI units)
/// For a simply-supported square plate of thickness $h$ (`thickness_m`) and side length $a$
/// (`span_m`), with flexural rigidity $D = E h^3 / [12 (1 - \nu^2)]$ [N·m]:
/// $$f_{m,n} = \frac{\pi h}{2 a^2} (m^2 + n^2) \sqrt{\frac{E}{12 \rho (1 - \nu^2)}} \quad [\mathrm{Hz}]$$
/// using structural steel properties $E = 205\,\mathrm{GPa}$, $\rho = 7850\,\mathrm{kg/m^3}$,
/// $\nu = 0.29$ (Leissa, *Vibration of Plates*; Blevins, *Formulas for Natural Frequency and Mode Shape*).
pub fn steel_plate_modes(thickness_m: f64, span_m: f64) -> Vec<ModalResonator> {
    const E: f64 = 205.0e9;
    const RHO: f64 = 7850.0;
    const NU: f64 = 0.29;
    let h = thickness_m.max(1e-4);
    let a = span_m.max(1e-3);
    let c_plate = (E / (12.0 * RHO * (1.0 - NU * NU))).sqrt();
    let base = 0.5 * PI * h / (a * a) * c_plate;
    // Distinct (m, n) mode pairs ordered by (m^2 + n^2)
    let pairs: [(u32, u32); 8] = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (1, 4), (3, 3), (2, 4)];
    let f1 = (base * 2.0).max(20.0);
    let mut modes = Vec::with_capacity(pairs.len());
    for (idx, (m, n)) in pairs.into_iter().enumerate() {
        let f = base * (m * m + n * n) as f64;
        if !(20.0..=18_000.0).contains(&f) {
            continue;
        }
        let zeta = (0.0018 * (1.0 + 0.18 * (f / f1).max(1.0).ln())).clamp(0.0005, 0.05);
        let gain = 1.0 / (idx as f64 + 1.0).powf(0.65);
        modes.push(ModalResonator { freq_hz: f, damping_ratio: zeta, gain });
    }
    if modes.is_empty() {
        let f = (base * 2.0).clamp(40.0, 16_000.0);
        modes.push(ModalResonator { freq_hz: f, damping_ratio: 0.0025, gain: 1.0 });
    }
    modes
}

/// Bending and fundamental longitudinal modes of a free–free cylindrical steel bolt/rod
/// (Euler–Bernoulli beam theory).
///
/// # Governing equations (SI units)
/// For a circular rod of diameter $d$ (`diameter_m`) and length $L$ (`length_m`) with radius of
/// gyration $r_g = d / 4$ and longitudinal wave speed $c_L = \sqrt{E / \rho}$:
/// $$f_{b,n} = \frac{(\beta_n L)^2}{2 \pi L^2} \frac{d}{4} \sqrt{\frac{E}{\rho}}, \qquad
///   f_{a,1} = \frac{1}{2 L} \sqrt{\frac{E}{\rho}}$$
/// where $\beta_n L \in \{4.730041, 7.853205, 10.995608, 14.137165, 17.278760\}$ are the roots of
/// $\cos(\beta L)\cosh(\beta L) = 1$ (Blevins, *Formulas for Natural Frequency and Mode Shape*).
pub fn steel_bolt_modes(diameter_m: f64, length_m: f64) -> Vec<ModalResonator> {
    const E: f64 = 205.0e9;
    const RHO: f64 = 7850.0;
    const BETAS: [f64; 5] = [4.730041, 7.853205, 10.995608, 14.137165, 17.278760];
    let d = diameter_m.max(1e-3);
    let l = length_m.max(5e-3);
    let c_l = (E / RHO).sqrt();
    let rg = 0.25 * d;
    let mut modes = Vec::with_capacity(6);
    for (idx, &bl) in BETAS.iter().enumerate() {
        let f = (bl * bl / (2.0 * PI * l * l)) * rg * c_l;
        if !(20.0..=18_500.0).contains(&f) {
            continue;
        }
        let zeta = (0.0008 + 0.00025 * idx as f64).clamp(0.0004, 0.02);
        let gain = 1.0 / (idx as f64 + 1.0).powf(0.7);
        modes.push(ModalResonator { freq_hz: f, damping_ratio: zeta, gain });
    }
    let f_axial = c_l / (2.0 * l);
    if (20.0..=18_500.0).contains(&f_axial) {
        modes.push(ModalResonator { freq_hz: f_axial, damping_ratio: 0.0006, gain: 0.45 });
    }
    if modes.is_empty() {
        let f = ((BETAS[0] * BETAS[0] / (2.0 * PI * l * l)) * rg * c_l).clamp(200.0, 16_000.0);
        modes.push(ModalResonator { freq_hz: f, damping_ratio: 0.001, gain: 1.0 });
    }
    modes.sort_by(|a, b| a.freq_hz.partial_cmp(&b.freq_hz).unwrap_or(std::cmp::Ordering::Equal));
    modes
}

/// Structural enclosure modes of a thin-walled 6061-T6 aluminum housing of characteristic outer
/// dimension `size_m` [m] (Kirchhoff plate wall panels with aspect ratio $1 : 0.72$).
///
/// # Governing equation (SI units)
/// For panel spans $a = \text{size\_m}$, $b = 0.72\,a$ and representative wall thickness
/// $h = \mathrm{clamp}(0.025\,a, 1.5\,\mathrm{mm}, 15\,\mathrm{mm})$:
/// $$f_{m,n} = \frac{\pi h}{2} \left(\frac{m^2}{a^2} + \frac{n^2}{b^2}\right) \sqrt{\frac{E}{12 \rho (1 - \nu^2)}}$$
/// with $E = 68.9\,\mathrm{GPa}$, $\rho = 2700\,\mathrm{kg/m^3}$, $\nu = 0.33$.
pub fn aluminum_housing_modes(size_m: f64) -> Vec<ModalResonator> {
    const E: f64 = 68.9e9;
    const RHO: f64 = 2700.0;
    const NU: f64 = 0.33;
    let a = size_m.max(0.02);
    let b = 0.72 * a;
    let h = (0.025 * a).clamp(0.0015, 0.015);
    let c_plate = (E / (12.0 * RHO * (1.0 - NU * NU))).sqrt();
    let pairs: [(u32, u32); 8] = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (3, 2), (1, 3), (2, 3)];
    let mut freqs: Vec<f64> = pairs
        .iter()
        .map(|&(m, n)| 0.5 * PI * h * ((m * m) as f64 / (a * a) + (n * n) as f64 / (b * b)) * c_plate)
        .filter(|f| (20.0..=18_000.0).contains(f))
        .collect();
    freqs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let f1 = freqs.first().copied().unwrap_or(200.0).max(20.0);
    let mut modes: Vec<ModalResonator> = freqs
        .into_iter()
        .enumerate()
        .map(|(idx, f)| {
            let zeta = (0.0045 * (1.0 + 0.25 * (f / f1).max(1.0).ln())).clamp(0.002, 0.06);
            let gain = 1.0 / (idx as f64 + 1.0).powf(0.6);
            ModalResonator { freq_hz: f, damping_ratio: zeta, gain }
        })
        .collect();
    if modes.is_empty() {
        modes.push(ModalResonator { freq_hz: 650.0, damping_ratio: 0.006, gain: 1.0 });
    }
    modes
}

/// A discrete mechanical impact extracted from a contact-force time series.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImpactEvent {
    /// Peak impact time $t_i$ [s].
    pub time_s: f64,
    /// Peak normal contact force $F_{\mathrm{peak}}$ [N].
    pub peak_force_n: f64,
    /// Integrated normal impulse $J_i = \int F_n(t)\,dt$ [N·s].
    pub impulse_ns: f64,
    /// Contact excursion duration $\tau_c$ [s].
    pub duration_s: f64,
    /// Channel / source index for multi-sensor runs.
    pub source_index: usize,
}

/// Extracts discrete impact events and peak impulses from a contact normal-force channel
/// (such as `sensor_contact` `fn` or `|F|`).
///
/// Contiguous excursions where $|F_n(t)| \ge \text{threshold\_n}$ are integrated with the
/// trapezoidal rule to obtain impulse $J_i = \int |F_n|\,dt$ [N·s]. Consecutive impacts separated
/// by less than `min_gap_s` [s] are merged into a single event preserving the higher peak force
/// and summed impulse.
pub fn detect_impact_events(
    time: &[f64],
    normal_force_n: &[f64],
    threshold_n: f64,
    min_gap_s: f64,
) -> Vec<ImpactEvent> {
    let n = time.len().min(normal_force_n.len());
    if n < 2 {
        return Vec::new();
    }
    let thr = threshold_n.max(1e-9);
    let gap = min_gap_s.max(0.0);
    let force = |i: usize| -> f64 {
        let v = normal_force_n[i];
        if v.is_finite() { v.abs() } else { 0.0 }
    };

    let mut events: Vec<ImpactEvent> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if force(i) < thr {
            i += 1;
            continue;
        }
        let start = i;
        let mut peak_f = force(i);
        let mut peak_t = time[i];
        let mut impulse = 0.0f64;
        while i + 1 < n && force(i + 1) >= thr {
            let dt = (time[i + 1] - time[i]).max(0.0);
            let f0 = force(i);
            let f1 = force(i + 1);
            impulse += 0.5 * (f0 + f1) * dt;
            i += 1;
            if f1 > peak_f {
                peak_f = f1;
                peak_t = time[i];
            }
        }
        let end = i;
        // Include half-step tails when the excursion is brief or single-sample.
        let dt_pre = if start > 0 { (time[start] - time[start - 1]).max(0.0) } else { 0.0 };
        let dt_post = if end + 1 < n { (time[end + 1] - time[end]).max(0.0) } else { 0.0 };
        let f_start = force(start);
        let f_end = force(end);
        let f_pre = if start > 0 { force(start - 1) } else { 0.0 };
        let f_post = if end + 1 < n { force(end + 1) } else { 0.0 };
        impulse += 0.5 * (f_pre + f_start) * dt_pre * 0.5 + 0.5 * (f_end + f_post) * dt_post * 0.5;
        let dur_span = (time[end] - time[start]).max(0.0);
        let dt_local =
            if dt_pre > 0.0 && dt_post > 0.0 { 0.5 * (dt_pre + dt_post) } else { dt_pre.max(dt_post).max(1e-4) };
        let duration_s = if dur_span > 0.0 { dur_span } else { dt_local };
        if impulse <= 0.0 {
            impulse = 0.5 * peak_f * duration_s;
        }

        if let Some(last) = events.last_mut()
            && (peak_t - last.time_s).abs() < gap
        {
            if peak_f > last.peak_force_n {
                last.peak_force_n = peak_f;
                last.time_s = peak_t;
            }
            last.impulse_ns += impulse;
            last.duration_s = (last.duration_s + duration_s).max(duration_s);
        } else {
            events.push(ImpactEvent {
                time_s: peak_t,
                peak_force_n: peak_f,
                impulse_ns: impulse,
                duration_s,
                source_index: 0,
            });
        }
        i += 1;
    }
    events
}

/// Synthesizes event-triggered modal impact audio as a 16-bit-ready [`Clip`].
///
/// # Governing equation
/// For each impact event $i$ at time $t_i$ with impulse weight $W_i$ (proportional to `impulse_ns`,
/// falling back to `peak_force_n`), the synthesized pressure signal is:
/// $$y(t) = \sum_i W_i \left[ c_H(t - t_i) + \sum_k A_k \, e^{-\zeta_k \omega_k (t - t_i)} \sin\!\big(\omega_{d,k} (t - t_i)\big) \right] u(t - t_i)$$
/// where $c_H(\tau)$ is a brief Hertzian contact transient ($\tau \in [0, \tau_h]$, $\tau_h \le 1.5\,\mathrm{ms}$)
/// and $\omega_k = 2\pi f_k$, $\omega_{d,k} = \omega_k \sqrt{1 - \zeta_k^2}$.
/// The rendered clip is peak-normalized to $-1\,\mathrm{dBFS}$ (`0.891`) for headroom.
pub fn synthesize_impact_audio(
    events: &[ImpactEvent],
    modes: &[ModalResonator],
    duration_s: f64,
    sample_rate: u32,
) -> Clip {
    let rate = sample_rate.clamp(8_000, 192_000);
    let fs = rate as f64;
    let n = ((duration_s.max(0.0) * fs).round() as usize).min(50_000_000);
    if n == 0 || events.is_empty() || modes.is_empty() {
        return Clip {
            rate,
            samples: vec![0.0; n],
            peak: 0.0,
            note: format!("modal impact audio: {} event(s), {} mode(s) (silent)", events.len(), modes.len()),
            clipped: false,
        };
    }

    let mut y = vec![0.0f64; n];
    let mode_gain_sum: f64 = modes.iter().map(|m| m.gain.abs()).sum::<f64>().max(1e-12);
    let mut rng = Rng(0xA5A5_1F3B_9C7D_4E21);

    for ev in events {
        if !ev.time_s.is_finite() || ev.time_s >= duration_s {
            continue;
        }
        let weight = if ev.impulse_ns.is_finite() && ev.impulse_ns > 0.0 {
            ev.impulse_ns
        } else if ev.peak_force_n.is_finite() && ev.peak_force_n > 0.0 {
            ev.peak_force_n
        } else {
            continue;
        };
        let t0 = ev.time_s.max(0.0);
        let i0 = (t0 * fs).ceil() as usize;
        if i0 >= n {
            continue;
        }

        // 1. Short Hertzian contact transient burst (half-sine contact force rate + damped micro-click).
        let tau_h = ev.duration_s.clamp(0.00025, 0.0015);
        let n_click = ((tau_h * fs).ceil() as usize).min(n - i0);
        if n_click >= 2 {
            let click_amp = 0.12 * mode_gain_sum * weight;
            for k in 0..n_click {
                let tau = (i0 + k) as f64 / fs - t0;
                if tau < 0.0 || tau > tau_h {
                    continue;
                }
                let u = tau / tau_h;
                let env = (PI * u).sin().powi(2);
                // Force-rate doublet (sin(2*pi*u)) + subtle micro-asperity broadband tick
                let burst = (2.0 * PI * u).sin() + 0.35 * gauss(&mut rng);
                y[i0 + k] += click_amp * env * burst;
            }
        }

        // 2. Damped sinusoidal modal rings via exact complex phasor recurrence.
        for m in modes {
            if !m.freq_hz.is_finite() || m.freq_hz <= 0.0 || m.freq_hz >= 0.49 * fs || m.gain == 0.0 {
                continue;
            }
            let zeta = m.damping_ratio.clamp(1e-5, 0.999);
            let omega = 2.0 * PI * m.freq_hz;
            let sigma = zeta * omega;
            let omega_d = omega * (1.0 - zeta * zeta).sqrt();
            // Truncate once envelope falls below 1e-4 (-80 dB).
            let decay_s = (9.21034 / sigma).min(duration_s);
            let n_ring = ((decay_s * fs).ceil() as usize).min(n - i0);
            if n_ring == 0 {
                continue;
            }
            let tau0 = i0 as f64 / fs - t0;
            let env0 = (-sigma * tau0).exp();
            let (s0, c0) = (omega_d * tau0).sin_cos();
            let mut re = env0 * c0;
            let mut im = env0 * s0;
            let step_env = (-sigma / fs).exp();
            let (ds, dc) = (omega_d / fs).sin_cos();
            let step_re = step_env * dc;
            let step_im = step_env * ds;
            let amp = weight * m.gain;
            for sample in &mut y[i0..i0 + n_ring] {
                *sample += amp * im;
                let next_re = re * step_re - im * step_im;
                let next_im = re * step_im + im * step_re;
                re = next_re;
                im = next_im;
            }
        }
    }

    let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if peak > 0.0 { 0.891 / peak } else { 0.0 };
    let samples: Vec<f32> = y.iter().map(|&v| (v * scale).clamp(-1.0, 1.0) as f32).collect();
    Clip {
        rate,
        samples,
        peak,
        note: format!(
            "modal impact audio: {} event(s), {} mode(s), peak-normalized (-1 dBFS)",
            events.len(),
            modes.len()
        ),
        clipped: false,
    }
}

/// Optional physics-synchronized machine background audio tracks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MachineAudioTrack {
    /// Rectified welding-arc mains hum (typically 100–120 Hz) plus stochastic arc crackle.
    ArcWeldHum {
        t_start: f64,
        t_end: f64,
        /// Fundamental hum frequency [Hz] (typically 100.0–120.0 Hz).
        base_hz: f64,
        /// Arc plasma crackle / spatter intensity in `[0.0, 1.0]`.
        crackle: f64,
    },
    /// Speed-synchronized electric servo / gearbox whine.
    ServoWhine {
        /// Monotonic timestamps [s].
        speed_times: Vec<f64>,
        /// Angular speed samples [rad/s] corresponding to `speed_times`.
        speed_rad_s: Vec<f64>,
        /// Carrier / base mesh frequency [Hz].
        base_hz: f64,
    },
    /// Compressed-air pneumatic solenoid valve exhaust bursts at discrete trigger times.
    PneumaticValve {
        /// Actuation times [s].
        pulse_times: Vec<f64>,
    },
    /// Band-shaped workshop / factory ambient floor.
    AmbientWorkshop {
        /// Linear output level in `[0.0, 1.0]`.
        level: f64,
    },
}

/// Synthesizes physics-synchronized industrial machine background tracks into a mono [`Clip`].
pub fn synthesize_machine_bed(duration_s: f64, sample_rate: u32, tracks: &[MachineAudioTrack]) -> Clip {
    let rate = sample_rate.clamp(8_000, 192_000);
    let fs = rate as f64;
    let n = ((duration_s.max(0.0) * fs).round() as usize).min(50_000_000);
    if n == 0 || tracks.is_empty() {
        return Clip { rate, samples: vec![0.0; n], peak: 0.0, note: "machine bed: empty".to_string(), clipped: false };
    }

    let mut y = vec![0.0f64; n];
    let mut rng = Rng(0xC0DE_5EED_8123_4567);

    for track in tracks {
        match track {
            MachineAudioTrack::ArcWeldHum { t_start, t_end, base_hz, crackle } => {
                let ts = t_start.max(0.0);
                let te = t_end.min(duration_s);
                if !(te > ts) {
                    continue;
                }
                let i0 = (ts * fs).floor() as usize;
                let i1 = ((te * fs).ceil() as usize).min(n);
                let f0 = base_hz.clamp(40.0, 400.0);
                let crk = crackle.clamp(0.0, 1.0);
                let fade_s = 0.015f64.min(0.25 * (te - ts));
                let mut lp_noise = 0.0f64;
                let mut hp_prev = 0.0f64;
                let mut burst_env = 0.0f64;
                let decay_burst = (-1.0 / (0.0025 * fs)).exp();
                let lp_alpha = (-2.0 * PI * 3500.0 / fs).exp();
                for (k, sample) in y[i0..i1].iter_mut().enumerate() {
                    let t = (i0 + k) as f64 / fs;
                    let rel = t - ts;
                    let rem = te - t;
                    let env = if fade_s > 0.0 {
                        let fin = (rel / fade_s).clamp(0.0, 1.0);
                        let fout = (rem / fade_s).clamp(0.0, 1.0);
                        (0.5 - 0.5 * (PI * fin.min(fout)).cos()).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let ph = 2.0 * PI * f0 * t;
                    let hum =
                        0.45 * ph.sin() + 0.24 * (2.0 * ph).sin() + 0.11 * (3.0 * ph).sin() + 0.05 * (4.0 * ph).sin();
                    let w = gauss(&mut rng);
                    lp_noise = lp_alpha * lp_noise + (1.0 - lp_alpha) * w;
                    let hi = w - hp_prev;
                    hp_prev = 0.85 * hp_prev + 0.15 * w;
                    if rng.next() < (180.0 / fs) * crk {
                        burst_env = (burst_env + 0.8 + 0.6 * rng.next()).min(2.0);
                    }
                    burst_env *= decay_burst;
                    let spatter = crk * (0.14 * lp_noise + 0.28 * burst_env * hi);
                    *sample += env * (hum + spatter);
                }
            }
            MachineAudioTrack::ServoWhine { speed_times, speed_rad_s, base_hz } => {
                let m = speed_times.len().min(speed_rad_s.len());
                if m == 0 {
                    continue;
                }
                let f_base = base_hz.clamp(60.0, 0.35 * fs);
                let mut phase = 0.0f64;
                let mut j = 0usize;
                for (i, sample) in y.iter_mut().enumerate() {
                    let t = i as f64 / fs;
                    while j + 2 < m && speed_times[j + 1] < t {
                        j += 1;
                    }
                    let spd = if m == 1 {
                        speed_rad_s[0].abs()
                    } else if t <= speed_times[0] {
                        speed_rad_s[0].abs()
                    } else if t >= speed_times[m - 1] {
                        speed_rad_s[m - 1].abs()
                    } else {
                        let dt = (speed_times[j + 1] - speed_times[j]).max(1e-12);
                        let u = ((t - speed_times[j]) / dt).clamp(0.0, 1.0);
                        (speed_rad_s[j] + u * (speed_rad_s[j + 1] - speed_rad_s[j])).abs()
                    };
                    let spd = if spd.is_finite() { spd } else { 0.0 };
                    let inst_hz = (f_base * (1.0 + 0.12 * spd)).clamp(40.0, 0.42 * fs);
                    let amp = 0.28 * (spd / (1.5 + spd));
                    phase += 2.0 * PI * inst_hz / fs;
                    if phase > 2.0 * PI {
                        phase -= 2.0 * PI * (phase / (2.0 * PI)).floor();
                    }
                    *sample += amp * (phase.sin() + 0.32 * (2.0 * phase).sin() + 0.10 * (3.0 * phase).sin());
                }
            }
            MachineAudioTrack::PneumaticValve { pulse_times } => {
                let a_lp = (-2.0 * PI * 6500.0 / fs).exp();
                let a_hp = (-2.0 * PI * 900.0 / fs).exp();
                for &tp in pulse_times {
                    if !tp.is_finite() || tp < 0.0 || tp >= duration_s {
                        continue;
                    }
                    let i0 = (tp * fs).floor() as usize;
                    let pulse_len = ((0.45 * fs).ceil() as usize).min(n.saturating_sub(i0));
                    let (mut lp, mut hp_x, mut hp_y) = (0.0f64, 0.0f64, 0.0f64);
                    for k in 0..pulse_len {
                        let tau = k as f64 / fs;
                        let atk = (tau / 0.006).clamp(0.0, 1.0);
                        let env = atk * (-tau / 0.085).exp();
                        let w = gauss(&mut rng);
                        lp = a_lp * lp + (1.0 - a_lp) * w;
                        let hp = lp - hp_x + a_hp * hp_y;
                        hp_x = lp;
                        hp_y = hp;
                        let thump = 0.35 * (-tau / 0.008).exp() * (2.0 * PI * 185.0 * tau).sin();
                        y[i0 + k] += 0.42 * env * hp + thump;
                    }
                }
            }
            MachineAudioTrack::AmbientWorkshop { level } => {
                let lvl = level.clamp(0.0, 1.0);
                if lvl <= 0.0 {
                    continue;
                }
                let a_lo = (-2.0 * PI * 320.0 / fs).exp();
                let mut lp = 0.0f64;
                for (i, sample) in y.iter_mut().enumerate() {
                    let t = i as f64 / fs;
                    lp = a_lo * lp + (1.0 - a_lo) * gauss(&mut rng);
                    let hum = 0.15 * (2.0 * PI * 60.0 * t).sin() + 0.08 * (2.0 * PI * 120.0 * t).sin();
                    *sample += lvl * (1.8 * lp + hum);
                }
            }
        }
    }

    let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if peak > 0.891 { 0.891 / peak } else { 1.0 };
    let samples: Vec<f32> = y.iter().map(|&v| (v * scale).clamp(-1.0, 1.0) as f32).collect();
    Clip { rate, samples, peak, note: format!("machine bed: {} track(s)", tracks.len()), clipped: false }
}

/// Mixes multiple clips with linear per-clip gains into a single headroom-protected mono [`Clip`].
///
/// Tracks with differing sample rates are linearly resampled to the sample rate of the first
/// non-empty clip. If the summed peak exceeds `-1 dBFS` (`0.891`), the output is scaled uniformly
/// to prevent clipping.
pub fn mix_clips(tracks: &[(&Clip, f32)]) -> Clip {
    let rate = tracks.iter().find(|(c, _)| c.rate > 0 && !c.samples.is_empty()).map(|(c, _)| c.rate).unwrap_or(48_000);
    let max_len = tracks
        .iter()
        .map(|(c, _)| {
            if c.rate == 0 || c.rate == rate {
                c.samples.len()
            } else {
                (c.samples.len() as f64 * rate as f64 / c.rate as f64).round() as usize
            }
        })
        .max()
        .unwrap_or(0);
    if max_len == 0 {
        return Clip { rate, samples: Vec::new(), peak: 0.0, note: "empty mix".into(), clipped: false };
    }

    let mut acc = vec![0.0f64; max_len];
    for &(clip, gain) in tracks {
        if clip.samples.is_empty() || gain == 0.0 || !gain.is_finite() {
            continue;
        }
        let g = gain as f64;
        if clip.rate == 0 || clip.rate == rate {
            for (d, &s) in acc.iter_mut().zip(&clip.samples) {
                *d += g * s as f64;
            }
        } else {
            let ratio = clip.rate as f64 / rate as f64;
            let src_len = clip.samples.len();
            let dst_len = ((src_len as f64 / ratio).round() as usize).min(max_len);
            for (i, d) in acc.iter_mut().enumerate().take(dst_len) {
                let pos = i as f64 * ratio;
                let k = (pos.floor() as usize).min(src_len - 1);
                let frac = pos - k as f64;
                let s0 = clip.samples[k] as f64;
                let s1 = clip.samples[(k + 1).min(src_len - 1)] as f64;
                *d += g * (s0 + frac * (s1 - s0));
            }
        }
    }

    let peak = acc.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if peak > 0.891 { 0.891 / peak } else { 1.0 };
    let samples: Vec<f32> = acc.iter().map(|&v| (v * scale).clamp(-1.0, 1.0) as f32).collect();
    Clip { rate, samples, peak, note: format!("mixed {} clip(s)", tracks.len()), clipped: false }
}

/// Configuration for [`synthesize_case_impact_wav`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImpactSynthConfig {
    /// Output sample rate [Hz] (default: 48 000 Hz).
    pub sample_rate: u32,
    /// Minimum normal contact force [N] to register an impact (default: 5.0 N).
    pub force_threshold_n: f64,
    /// Minimum gap between consecutive impacts [s] (default: 0.02 s).
    pub min_gap_s: f64,
    /// Optional substring / name filter on `ChannelMeta::comp` (`None` scans all contact sensors).
    pub component_filter: Option<String>,
    /// Structural modal resonators excited by impacts (default: 5 mm × 0.35 m steel plate).
    pub modes: Vec<ModalResonator>,
    /// Extra tail time [s] appended after simulation end for modal decay (default: 0.5 s).
    pub tail_s: f64,
    /// Optional physics-synchronized machine background tracks mixed underneath the impacts.
    pub machine_tracks: Vec<MachineAudioTrack>,
    /// Mix gain for the modal impact track (default: 1.0).
    pub impact_gain: f32,
    /// Mix gain for the machine background bed (default: 0.35).
    pub machine_gain: f32,
}

impl Default for ImpactSynthConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            force_threshold_n: 5.0,
            min_gap_s: 0.02,
            component_filter: None,
            modes: steel_plate_modes(0.005, 0.35),
            tail_s: 0.5,
            machine_tracks: Vec::new(),
            impact_gain: 1.0,
            machine_gain: 0.35,
        }
    }
}

/// One-call helper: extracts contact-force impact events from `res`, synthesizes modal impact audio
/// (plus optional machine bed tracks), and writes a 16-bit mono PCM WAV file at `path`.
///
/// Returns the number of detected impact events.
pub fn synthesize_case_impact_wav(
    res: &CaseResult,
    path: &std::path::Path,
    cfg: &ImpactSynthConfig,
) -> Result<usize, String> {
    let t_end = res.time.last().copied().or_else(|| res.frames.last().map(|f| f.t)).unwrap_or(1.0).max(0.0);
    let duration_s = (t_end + cfg.tail_s.max(0.0)).max(0.1);

    let comp_matches = |comp: &str| -> bool {
        match cfg.component_filter.as_deref() {
            None | Some("") => true,
            Some(f) => comp.eq_ignore_ascii_case(f) || comp.to_ascii_lowercase().contains(&f.to_ascii_lowercase()),
        }
    };

    let mut events: Vec<ImpactEvent> = Vec::new();
    let mut matched_direct = false;
    for (idx, ch) in res.channels.iter().enumerate() {
        if !comp_matches(&ch.comp) || ch.unit != "N" {
            continue;
        }
        let low = ch.name.to_ascii_lowercase();
        let is_normal = low == "fn"
            || low == "|f|"
            || low == "f_n"
            || low.contains("normal force")
            || low.contains("contact force")
            || (low.contains("contact") && low.contains("force"));
        if !is_normal {
            continue;
        }
        let Some(series) = res.data.get(idx) else { continue };
        matched_direct = true;
        let mut evs = detect_impact_events(&res.time, series, cfg.force_threshold_n, cfg.min_gap_s);
        for e in &mut evs {
            e.source_index = idx;
        }
        events.extend(evs);
    }

    // Fallback: if no `fn`/`|F|` channel exists, combine any `(fx, fy, fz)` triplet in N.
    if !matched_direct && !res.time.is_empty() {
        let mut comps: Vec<String> = res
            .channels
            .iter()
            .filter(|c| comp_matches(&c.comp) && c.unit == "N" && matches!(c.name.as_str(), "fx" | "fy" | "fz"))
            .map(|c| c.comp.clone())
            .collect();
        comps.sort();
        comps.dedup();
        for comp in comps {
            let find = |n: &str| {
                res.channels
                    .iter()
                    .position(|c| c.comp == comp && c.name == n && c.unit == "N")
                    .and_then(|i| res.data.get(i))
            };
            if let (Some(fx), Some(fy), Some(fz)) = (find("fx"), find("fy"), find("fz")) {
                let len = fx.len().min(fy.len()).min(fz.len()).min(res.time.len());
                let mag: Vec<f64> = (0..len).map(|k| (fx[k] * fx[k] + fy[k] * fy[k] + fz[k] * fz[k]).sqrt()).collect();
                events.extend(detect_impact_events(&res.time[..len], &mag, cfg.force_threshold_n, cfg.min_gap_s));
            }
        }
    }

    events.sort_by(|a, b| a.time_s.partial_cmp(&b.time_s).unwrap_or(std::cmp::Ordering::Equal));
    let modes = if cfg.modes.is_empty() { steel_plate_modes(0.005, 0.35) } else { cfg.modes.clone() };
    let impact_clip = synthesize_impact_audio(&events, &modes, duration_s, cfg.sample_rate);
    let final_clip = if cfg.machine_tracks.is_empty() {
        impact_clip
    } else {
        let bed = synthesize_machine_bed(duration_s, cfg.sample_rate, &cfg.machine_tracks);
        mix_clips(&[(&impact_clip, cfg.impact_gain), (&bed, cfg.machine_gain)])
    };

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    write_wav(path, &final_clip)?;
    Ok(events.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_roundtrip() {
        let mut x: Vec<C> = (0..64).map(|i| C::new((i as f64 * 0.3).sin(), 0.0)).collect();
        let y = x.clone();
        fft(&mut x, false);
        fft(&mut x, true);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).norm() < 1e-12);
        }
    }

    #[test]
    fn resampled_tone_keeps_its_frequency() {
        // 440 Hz recorded at 20 kHz, resampled to 48 kHz
        let dt = 5e-5;
        let x: Vec<f64> = (0..4000).map(|i| (2.0 * PI * 440.0 * i as f64 * dt).sin()).collect();
        let s = Settings { seconds: 0.0, highpass: 0.0, realism: false, ..Default::default() };
        let c = time_clip(0.0, dt, &x, 48000.0, 1.0, &s, None).unwrap();
        let zc = c.samples.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count() as f64;
        // time_clip leaves the rate to render(), so divide by the 48 kHz it was asked for
        let f = zc / (c.samples.len() as f64 / 48000.0);
        assert!((f - 440.0).abs() < 5.0, "{f}");
    }

    #[test]
    fn wav_header() {
        let c = Clip { rate: 48000, samples: vec![0.0; 10], ..Default::default() };
        let b = wav_bytes(&c);
        assert_eq!(b.len(), 64);
        assert_eq!(&b[0..4], b"RIFF");
    }

    #[test]
    fn modal_impact_peak_frequency_and_energy_decay_match_theory() {
        // Single resonator at f_k = 1200 Hz, zeta = 0.004 struck at t = 0.05 s.
        let f_k = 1200.0;
        let zeta = 0.004;
        let rate = 48_000u32;
        let ev =
            ImpactEvent { time_s: 0.05, peak_force_n: 200.0, impulse_ns: 0.2, duration_s: 0.0005, source_index: 0 };
        let mode = ModalResonator { freq_hz: f_k, damping_ratio: zeta, gain: 1.0 };
        let clip = synthesize_impact_audio(&[ev], &[mode], 0.5, rate);
        assert_eq!(clip.rate, rate);
        assert_eq!(clip.samples.len(), 24_000);

        // 1. Verify peak frequency via radix-2 DFT after the short (< 2 ms) Hertzian click.
        let start = (0.06 * rate as f64) as usize;
        let n_fft = 16_384usize;
        let mut buf: Vec<C> =
            (0..n_fft).map(|k| C::new(clip.samples.get(start + k).copied().unwrap_or(0.0) as f64, 0.0)).collect();
        fft(&mut buf, false);
        let (peak_bin, _) = buf[1..n_fft / 2]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.norm().partial_cmp(&b.norm()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        let f_peak = (peak_bin + 1) as f64 * rate as f64 / n_fft as f64;
        let f_d = f_k * (1.0 - zeta * zeta).sqrt();
        let bin_hz = rate as f64 / n_fft as f64;
        assert!(
            (f_peak - f_d).abs() <= 1.5 * bin_hz,
            "DFT peak {f_peak:.2} Hz should match damped modal freq {f_d:.2} Hz (bin {bin_hz:.2} Hz)"
        );

        // 2. Verify short-time energy decays as exp(-2 * zeta * omega * dt).
        let win = (0.02 * rate as f64) as usize; // 20 ms = 24 exact cycles of 1200 Hz
        let i1 = (0.08 * rate as f64) as usize;
        let i2 = (0.14 * rate as f64) as usize; // dt = 0.06 s
        let energy =
            |idx: usize| -> f64 { clip.samples[idx..idx + win].iter().map(|&s| (s as f64) * (s as f64)).sum() };
        let ratio = energy(i2) / energy(i1);
        let omega = 2.0 * PI * f_k;
        let expected = (-2.0 * zeta * omega * 0.06).exp();
        assert!(
            (ratio - expected).abs() / expected < 0.03,
            "energy decay ratio {ratio:.5} vs theoretical exp(-2*zeta*omega*dt) = {expected:.5}"
        );
    }

    #[test]
    fn detect_impacts_and_synthesize_case_wav() {
        let dt = 0.001;
        let n = 400;
        let time: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
        let mut fn_n = vec![0.0; n];
        // Two separated impacts at t = 0.08 s and t = 0.24 s
        fn_n[79] = 40.0;
        fn_n[80] = 120.0;
        fn_n[81] = 35.0;
        fn_n[239] = 60.0;
        fn_n[240] = 210.0;
        fn_n[241] = 50.0;

        let events = detect_impact_events(&time, &fn_n, 10.0, 0.02);
        assert_eq!(events.len(), 2);
        assert!((events[0].time_s - 0.08).abs() < 1e-6);
        assert!((events[0].peak_force_n - 120.0).abs() < 1e-6);
        assert!((events[1].time_s - 0.24).abs() < 1e-6);
        assert!(events[1].impulse_ns > events[0].impulse_ns);

        // Verify analytic presets return physically ordered audible modes.
        let plate = steel_plate_modes(0.006, 0.4);
        let bolt = steel_bolt_modes(0.010, 0.08);
        let housing = aluminum_housing_modes(0.25);
        assert!(!plate.is_empty() && !bolt.is_empty() && !housing.is_empty());
        assert!(plate.windows(2).all(|w| w[0].freq_hz <= w[1].freq_hz));

        // Verify machine bed & mixing + case WAV export.
        let mut res = crate::run::empty_result(&crate::model::Project::default(), 0);
        res.time = time;
        res.channels.push(crate::run::ChannelMeta {
            comp: "gripper_contact".into(),
            name: "fn".into(),
            unit: "N".into(),
        });
        res.data.push(fn_n);

        let cfg = ImpactSynthConfig {
            sample_rate: 16_000,
            tail_s: 0.1,
            machine_tracks: vec![
                MachineAudioTrack::ArcWeldHum { t_start: 0.05, t_end: 0.3, base_hz: 120.0, crackle: 0.5 },
                MachineAudioTrack::ServoWhine {
                    speed_times: vec![0.0, 0.2, 0.4],
                    speed_rad_s: vec![0.0, 6.0, 0.0],
                    base_hz: 600.0,
                },
                MachineAudioTrack::PneumaticValve { pulse_times: vec![0.15] },
                MachineAudioTrack::AmbientWorkshop { level: 0.04 },
            ],
            ..Default::default()
        };
        let wav_path = std::env::temp_dir().join(format!("omp_audio_impact_test_{}.wav", std::process::id()));
        let count = synthesize_case_impact_wav(&res, &wav_path, &cfg).expect("write impact wav");
        assert_eq!(count, 2);
        let bytes = std::fs::read(&wav_path).expect("read wav");
        let _ = std::fs::remove_file(&wav_path);
        assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    }
}
