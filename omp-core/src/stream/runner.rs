//! The streaming loop: steps a [`Plant`] against the wall clock, publishes its channels, applies received inputs.
//!
//! Pacing, with `speed` simulated seconds per wall second and study step `dt`: step number `j` (counted from the anchor,
//! which is the start, a resume or the last overrun) is started at wall time `anchor + j * dt / speed` and never earlier;
//! the frame published after it carries the time `(j + 1) * dt` (the output leads the wall clock by at most one step, the
//! usual convention of fixed-step real-time targets). A step that starts later than `max_lag_s` after its due time is an
//! overrun: the schedule is re-anchored instead of catching up in a burst. `speed <= 0` runs as fast as possible.
//!
//! A frame is published every `pub_every = max(1, round(speed / (rate_hz * dt)))` steps. Inputs and measurements
//! received between two steps are applied before the next step (zero-order hold), so the input latency is the transport
//! latency plus at most `poll_s`.

use super::StreamError;
use super::assim::Assimilate;
use super::codec::{ChannelInfo, Command, Format, Frame, Hello, Kind, Message, decode_for_topic};
use super::transport::{Packet, PacketKind, Transport};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// A model stepped by the runner: the `step(u) -> y` interface of [`crate::cosim::CoSim`].
pub trait Plant {
    /// Study step [s].
    fn dt(&self) -> f64;
    /// Simulation time [s].
    fn time(&mut self) -> f64;
    fn inputs(&self) -> Vec<ChannelInfo>;
    fn outputs(&self) -> Vec<ChannelInfo>;
    /// Sets input `i`, held until set again.
    fn set_input(&mut self, i: usize, value: f64) -> Result<(), String>;
    /// Advances by one study step with the held inputs.
    fn step(&mut self) -> Result<(), String>;
    /// All outputs now.
    fn sample(&mut self) -> Vec<f64>;
    /// Evaluates only the output channels listed in `indices` into `dst` (same length as `indices`).
    fn sample_selected_into(&mut self, indices: &[usize], dst: &mut [f64]) -> Result<(), String> {
        if dst.len() != indices.len() {
            return Err(format!(
                "output buffer length {} does not match {} requested channel(s)",
                dst.len(),
                indices.len()
            ));
        }
        let full = self.sample();
        for (slot, &i) in dst.iter_mut().zip(indices.iter()) {
            *slot = *full.get(i).ok_or_else(|| format!("output index {i} out of range (model has {})", full.len()))?;
        }
        Ok(())
    }
    /// Back to time 0 and the initial state.
    fn reset(&mut self) -> Result<(), String> {
        Err("this model cannot be reset while streaming".into())
    }
}

impl Plant for crate::cosim::CoSim {
    fn dt(&self) -> f64 {
        crate::cosim::CoSim::dt(self)
    }
    fn time(&mut self) -> f64 {
        crate::cosim::CoSim::time(self)
    }
    fn inputs(&self) -> Vec<ChannelInfo> {
        crate::cosim::CoSim::inputs(self)
            .iter()
            .map(|i| ChannelInfo { name: i.name.clone(), unit: i.unit.clone(), min: Some(i.min), max: Some(i.max) })
            .collect()
    }
    fn outputs(&self) -> Vec<ChannelInfo> {
        crate::cosim::CoSim::outputs(self).iter().map(|o| ChannelInfo::new(o.name.clone(), o.unit.clone())).collect()
    }
    fn set_input(&mut self, i: usize, value: f64) -> Result<(), String> {
        crate::cosim::CoSim::set_input(self, i, value)
    }
    fn step(&mut self) -> Result<(), String> {
        crate::cosim::CoSim::step(self)
    }
    fn sample(&mut self) -> Vec<f64> {
        crate::cosim::CoSim::sample(self)
    }
    fn sample_selected_into(&mut self, indices: &[usize], dst: &mut [f64]) -> Result<(), String> {
        crate::cosim::CoSim::sample_selected_into(self, indices, dst)
    }
    fn reset(&mut self) -> Result<(), String> {
        crate::cosim::CoSim::reset(self)
    }
}

/// Lower-case identifier of a channel name for per-channel topics: `"Heater | Heat flow"` becomes `heater_heat_flow`.
pub fn slug(name: &str) -> String {
    let mut s = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "ch".into() } else { s }
}

/// [`slug`] of every name, repeated ones numbered (`_2`, `_3`).
pub fn unique_slugs(names: &[String]) -> Vec<String> {
    let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    names
        .iter()
        .map(|n| {
            let s = slug(n);
            let c = seen.entry(s.clone()).or_insert(0);
            *c += 1;
            if *c == 1 { s } else { format!("{s}_{c}") }
        })
        .collect()
}

/// Topic names of a stream: frames `<prefix>/y`, per-channel `<prefix>/y/<channel>`, description `<prefix>/hello`, and
/// the input topics `<prefix>/u`, `<prefix>/meas`, `<prefix>/r`, `<prefix>/ctl`.
#[derive(Clone, Debug, PartialEq)]
pub struct Topics {
    pub prefix: String,
}

impl Topics {
    pub fn new(prefix: &str) -> Topics {
        Topics { prefix: prefix.trim_matches('/').to_string() }
    }
    fn join(&self, leaf: &str) -> String {
        if self.prefix.is_empty() { leaf.to_string() } else { format!("{}/{leaf}", self.prefix) }
    }
    pub fn y(&self) -> String {
        self.join("y")
    }
    pub fn hello(&self) -> String {
        self.join("hello")
    }
    pub fn channel(&self, slug: &str) -> String {
        self.join(&format!("y/{slug}"))
    }
    pub fn u(&self) -> String {
        self.join("u")
    }
    pub fn meas(&self) -> String {
        self.join("meas")
    }
    pub fn r(&self) -> String {
        self.join("r")
    }
    pub fn ctl(&self) -> String {
        self.join("ctl")
    }
    /// The topics a backend with subscriptions listens on.
    pub fn subscriptions(&self) -> Vec<String> {
        vec![self.u(), self.meas(), self.r(), self.ctl()]
    }
}

/// Settings of [`run`].
#[derive(Clone, Debug)]
pub struct StreamConfig {
    /// topic prefix, `omp`
    pub prefix: String,
    /// model name, for the hello message
    pub model: String,
    pub format: Format,
    /// frame rate [Hz of wall time]
    pub rate_hz: f64,
    /// simulated seconds per wall second (1 = real time); `<= 0` as fast as possible
    pub speed: f64,
    /// stop when the simulation time reaches this [s]
    pub t_end: Option<f64>,
    /// stop after this wall time [s]
    pub max_wall_s: Option<f64>,
    /// also publish every channel on its own topic
    pub per_channel: bool,
    /// a step later than this [s of wall time] re-anchors the schedule (overrun)
    pub max_lag_s: f64,
    /// how often the transports are polled and the longest sleep [s]
    pub poll_s: f64,
    /// optional subset of output channel names to evaluate and publish (empty = all outputs)
    pub channels: Vec<String>,
}

impl Default for StreamConfig {
    fn default() -> Self {
        StreamConfig {
            prefix: "omp".into(),
            model: String::new(),
            format: Format::Json,
            rate_hz: 50.0,
            speed: 1.0,
            t_end: None,
            max_wall_s: None,
            per_channel: false,
            max_lag_s: 0.2,
            poll_s: 0.001,
            channels: Vec::new(),
        }
    }
}

/// What a run did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamStats {
    pub steps: u64,
    /// data frames published
    pub frames: u64,
    /// steps that started later than `max_lag_s` after their due time
    pub overruns: u64,
    /// largest start delay of a step [s]
    pub max_lag_s: f64,
    pub wall_s: f64,
    pub sim_s: f64,
    /// simulated seconds per wall second achieved
    pub rtf: f64,
    pub inputs_applied: u64,
    pub measurements_applied: u64,
    /// inputs / measurements refused (unknown channel, not finite, no filter)
    pub rejected: u64,
    pub decode_errors: u64,
    pub transport_errors: u64,
    /// packets a backend dropped for slow peers or a full queue
    pub dropped: u64,
}

/// Position of `name` in `list`: exact, then trimmed and case-insensitive.
fn find(list: &[ChannelInfo], name: &str) -> Option<usize> {
    let t = name.trim();
    list.iter().position(|c| c.name == t).or_else(|| list.iter().position(|c| c.name.eq_ignore_ascii_case(t)))
}

struct Loop<'a> {
    cfg: &'a StreamConfig,
    topics: Topics,
    stats: StreamStats,
    seq: u32,
    slugs: Vec<String>,
    log: &'a mut dyn FnMut(&str),
    errors_logged: u32,
}

impl Loop<'_> {
    fn note(&mut self, what: &str) {
        // the first few of a kind are worth a line, the rest would flood the log at the frame rate
        if self.errors_logged < 8 {
            self.errors_logged += 1;
            (self.log)(what);
        }
    }

    fn send(&mut self, tx: &mut dyn Transport, p: &Packet) {
        if let Err(e) = tx.publish(p) {
            self.stats.transport_errors += 1;
            self.note(&format!("stream: {e}"));
        }
    }

    fn publish_frame(&mut self, tx: &mut dyn Transport, t: f64, y: Vec<f64>) {
        self.seq = self.seq.wrapping_add(1);
        if self.cfg.per_channel {
            for (i, v) in y.iter().enumerate().take(self.slugs.len()) {
                let (payload, text) = self.cfg.format.encode_scalar(*v);
                let p = Packet {
                    topic: self.topics.channel(&self.slugs[i]),
                    payload,
                    text,
                    retain: false,
                    kind: PacketKind::Scalar,
                };
                self.send(tx, &p);
            }
        }
        let frame = Frame::dense(Kind::Data, self.seq, t, y);
        match self.cfg.format.encode_frame(&frame) {
            Ok((payload, text)) => {
                let p = Packet { topic: self.topics.y(), payload, text, retain: false, kind: PacketKind::Data };
                self.send(tx, &p);
                self.stats.frames += 1;
            }
            Err(e) => self.note(&format!("stream: cannot encode a frame: {e}")),
        }
    }
}

/// Steps `plant` against the wall clock and streams it through `tx` until `t_end`, `max_wall_s`, a `stop` command from a
/// client, or `stop` is set. `assim`: optional assimilation filter fed by the measurement frames; its estimates are
/// appended to every data frame. `log` receives warnings (rejected inputs, transport errors).
pub fn run(
    plant: &mut dyn Plant,
    tx: &mut dyn Transport,
    cfg: &StreamConfig,
    mut assim: Option<&mut dyn Assimilate>,
    stop: &AtomicBool,
    log: &mut dyn FnMut(&str),
) -> Result<StreamStats, StreamError> {
    let dt = plant.dt();
    if !(dt.is_finite() && dt > 0.0) {
        return Err(StreamError::Plant(format!("the study step {dt} s must be positive")));
    }
    if !(cfg.rate_hz.is_finite() && cfg.rate_hz > 0.0) {
        return Err(StreamError::Plant(format!("the frame rate {} Hz must be positive", cfg.rate_hz)));
    }
    let in_info = plant.inputs();
    let out_info = plant.outputs();
    let selected_indices: Vec<usize> = if cfg.channels.is_empty() {
        (0..out_info.len()).collect()
    } else {
        let mut idx = Vec::with_capacity(cfg.channels.len());
        for name in &cfg.channels {
            let Some(i) = find(&out_info, name) else {
                return Err(StreamError::Plant(format!("unknown output channel '{name}'")));
            };
            if !idx.contains(&i) {
                idx.push(i);
            }
        }
        idx
    };
    let est_info = assim.as_ref().map(|a| a.estimate_info()).unwrap_or_default();
    let mut all_out: Vec<ChannelInfo> = selected_indices.iter().map(|&i| out_info[i].clone()).collect();
    all_out.extend(est_info.iter().map(|c| ChannelInfo { name: format!("est | {}", c.name), ..c.clone() }));
    let paced = cfg.speed.is_finite() && cfg.speed > 0.0;
    let sim_per_frame = if paced { cfg.speed / cfg.rate_hz } else { 1.0 / cfg.rate_hz };
    let pub_every = ((sim_per_frame / dt).round() as u64).max(1);
    let poll = Duration::from_secs_f64(cfg.poll_s.max(1e-4));

    let names: Vec<String> = all_out.iter().map(|c| c.name.clone()).collect();
    let mut lp = Loop {
        cfg,
        topics: Topics::new(&cfg.prefix),
        stats: StreamStats::default(),
        seq: 0,
        slugs: unique_slugs(&names),
        log,
        errors_logged: 0,
    };

    let hello = Hello {
        model: cfg.model.clone(),
        dt,
        rate_hz: cfg.rate_hz,
        speed: if paced { cfg.speed } else { 0.0 },
        prefix: lp.topics.prefix.clone(),
        inputs: in_info.clone(),
        outputs: all_out.clone(),
    };
    let hello_packet = Packet {
        topic: lp.topics.hello(),
        payload: hello.to_json().into_bytes(),
        text: true,
        retain: true,
        kind: PacketKind::Hello,
    };
    lp.send(tx, &hello_packet);

    let t_start = Instant::now();
    let mut anchor = t_start;
    let mut anchor_k = 0u64;
    let mut k = 0u64;
    let mut next_poll = t_start;
    let mut paused = false;
    let mut stop_requested = false;
    let mut inbox: Vec<Packet> = Vec::new();
    let mut sample_buf = vec![0.0; selected_indices.len()];
    let assim_in: Vec<usize> = assim.as_ref().map(|a| a.input_channels().to_vec()).unwrap_or_default();
    let mut assim_sel_buf = vec![0.0; assim_in.len()];
    let mut assim_sparse_y = if assim_in.is_empty() { Vec::new() } else { vec![0.0; out_info.len()] };

    let sample_selected_frame = |plant: &mut dyn Plant,
                                 indices: &[usize],
                                 buf: &mut [f64],
                                 assim: &mut Option<&mut dyn Assimilate>|
     -> Result<Vec<f64>, StreamError> {
        plant.sample_selected_into(indices, buf).map_err(StreamError::Plant)?;
        let mut y = Vec::with_capacity(buf.len() + assim.as_ref().map_or(0, |a| a.estimate_info().len()));
        y.extend_from_slice(buf);
        if let Some(a) = assim.as_mut() {
            y.extend(a.estimate());
        }
        Ok(y)
    };

    // frame at t = 0
    let y0 = sample_selected_frame(plant, &selected_indices, &mut sample_buf, &mut assim)?;
    let t0 = plant.time();
    lp.publish_frame(tx, t0, y0);

    loop {
        if stop.load(Ordering::Relaxed) || stop_requested {
            break;
        }
        let now = Instant::now();
        if cfg.max_wall_s.is_some_and(|w| now.duration_since(t_start).as_secs_f64() >= w) {
            break;
        }

        if now >= next_poll {
            next_poll = now + poll;
            inbox.clear();
            if let Err(e) = tx.poll(&mut inbox) {
                lp.stats.transport_errors += 1;
                lp.note(&format!("stream: {e}"));
            }
            for pkt in inbox.drain(..) {
                let msg = match decode_for_topic(&pkt.topic, &pkt.payload) {
                    Ok(m) => m,
                    Err(e) => {
                        lp.stats.decode_errors += 1;
                        lp.note(&format!("stream: message on '{}' ignored: {e}", pkt.topic));
                        continue;
                    }
                };
                match msg {
                    Message::Frame(f) => {
                        let pairs = f.pairs();
                        apply(
                            &mut lp,
                            plant,
                            &mut assim,
                            f.kind,
                            pairs.into_iter().map(|(i, v)| (Ok(i), v)).collect(),
                            out_info.len(),
                        );
                    }
                    Message::Named { kind, values, .. } => {
                        let list = if kind == Kind::Input { &in_info } else { &out_info };
                        let pairs = values.into_iter().map(|(name, v)| (find(list, &name).ok_or(name), v)).collect();
                        apply(&mut lp, plant, &mut assim, kind, pairs, out_info.len());
                    }
                    Message::Command(Command::Pause) => paused = true,
                    Message::Command(Command::Resume) => {
                        paused = false;
                        anchor = Instant::now();
                        anchor_k = k;
                    }
                    Message::Command(Command::Stop) => stop_requested = true,
                    Message::Command(Command::Reset) => match plant.reset() {
                        Ok(()) => {
                            k = 0;
                            anchor = Instant::now();
                            anchor_k = 0;
                            let y = sample_selected_frame(plant, &selected_indices, &mut sample_buf, &mut assim)?;
                            let t = plant.time();
                            lp.publish_frame(tx, t, y);
                        }
                        Err(e) => lp.note(&format!("stream: reset refused: {e}")),
                    },
                    Message::Hello(_) => {}
                }
            }
            if stop_requested {
                continue;
            }
        }

        if paused {
            std::thread::sleep(poll);
            continue;
        }
        if cfg.t_end.is_some_and(|te| k as f64 * dt >= te - 1e-9 * dt) {
            break;
        }

        if paced {
            let due = anchor + Duration::from_secs_f64((k - anchor_k) as f64 * dt / cfg.speed);
            let now = Instant::now();
            if now < due {
                let rem = due - now;
                if rem > Duration::from_micros(300) {
                    // sleep a little short of the due time and spin the rest: sleeping is only accurate to ~1 ms
                    std::thread::sleep((rem - Duration::from_micros(200)).min(poll));
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }
            let lag = (now - due).as_secs_f64();
            lp.stats.max_lag_s = lp.stats.max_lag_s.max(lag);
            if lag > cfg.max_lag_s {
                lp.stats.overruns += 1;
                anchor = now;
                anchor_k = k;
            }
        }

        plant.step().map_err(StreamError::Plant)?;
        k += 1;
        if let Some(a) = assim.as_mut() {
            if !assim_in.is_empty() {
                plant.sample_selected_into(&assim_in, &mut assim_sel_buf).map_err(StreamError::Plant)?;
                for (&ch_idx, &val) in assim_in.iter().zip(&assim_sel_buf) {
                    if let Some(slot) = assim_sparse_y.get_mut(ch_idx) {
                        *slot = val;
                    }
                }
                a.plant_sample(&assim_sparse_y);
            }
            a.step(dt);
        }
        if k % pub_every == 0 {
            let y = sample_selected_frame(plant, &selected_indices, &mut sample_buf, &mut assim)?;
            let t = plant.time();
            lp.publish_frame(tx, t, y);
        }
    }

    // the state the run ended in, if the last step was not a frame boundary
    if k > 0 && k % pub_every != 0 {
        let y = sample_selected_frame(plant, &selected_indices, &mut sample_buf, &mut assim)?;
        let t = plant.time();
        lp.publish_frame(tx, t, y);
    }

    let mut stats = lp.stats;
    stats.steps = k;
    stats.wall_s = t_start.elapsed().as_secs_f64();
    stats.sim_s = plant.time();
    stats.rtf = if stats.wall_s > 0.0 { stats.sim_s / stats.wall_s } else { 0.0 };
    stats.dropped = tx.dropped();
    Ok(stats)
}

/// Applies the values of an input / measurement frame; `pairs` holds a channel index or the unknown name of each value.
fn apply(
    lp: &mut Loop<'_>,
    plant: &mut dyn Plant,
    assim: &mut Option<&mut dyn Assimilate>,
    kind: Kind,
    pairs: Vec<(Result<usize, String>, f64)>,
    n_out: usize,
) {
    for (target, v) in pairs {
        let i = match target {
            Ok(i) => i,
            Err(name) => {
                lp.stats.rejected += 1;
                lp.note(&format!("stream: unknown channel '{name}'"));
                continue;
            }
        };
        match kind {
            Kind::Input => match plant.set_input(i, v) {
                Ok(()) => lp.stats.inputs_applied += 1,
                Err(e) => {
                    lp.stats.rejected += 1;
                    lp.note(&format!("stream: input {i} refused: {e}"));
                }
            },
            Kind::Meas | Kind::MeasVar => {
                let ok = i < n_out
                    && assim
                        .as_mut()
                        .is_some_and(|a| if kind == Kind::Meas { a.measure(i, v, None) } else { a.set_variance(i, v) });
                if ok {
                    lp.stats.measurements_applied += 1;
                } else {
                    lp.stats.rejected += 1;
                }
            }
            Kind::Data | Kind::Ctl => {}
        }
    }
}
