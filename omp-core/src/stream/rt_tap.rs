//! Streaming tap for the GUI real-time worker ([`crate::realtime::spawn_realtime`]): publishes its 60 Hz samples and turns
//! received inputs into [`RtCmd`]s, without any change to `realtime.rs`.
//!
//! The owner of the worker channels (the real-time view) keeps an [`RtTap`] next to them:
//!
//! ```ignore
//! let (cmd_tx, evt_rx, cancel) = realtime::spawn_realtime(project, case, wake);
//! let mut tap: Option<RtTap> = None;
//! // every UI frame:
//! while let Ok(ev) = evt_rx.try_recv() {
//!     if let RtEvent::Ready(init) = &ev {
//!         tap = Some(RtTap::new(endpoint::open("ws-listen://0.0.0.0:8765", &Topics::new("omp"))?, &StreamConfig::default(), init));
//!     }
//!     if let Some(t) = tap.as_mut() { t.on_event(&ev); }
//!     /* usual handling of ev */
//! }
//! if let Some(t) = tap.as_mut() { t.pump(&cmd_tx); }
//! ```
//!
//! Inputs are the live controls of [`RtInit::controls`] (`"<component> | <label>"`, set in manual override), outputs
//! the channels of [`RtInit::channels`] (`"<component> | <channel>"`), the same naming as [`crate::cosim::CoSim`].

use super::codec::{ChannelInfo, Command, Frame, Hello, Kind, Message, decode_for_topic};
use super::runner::{StreamConfig, Topics, unique_slugs};
use super::transport::{Packet, PacketKind, Transport};
use crate::realtime::{RtCmd, RtEvent, RtInit};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

/// Makes names unique by appending ` #2`, ` #3`, ... to repeated ones (as `CoSim` does).
fn unique(names: Vec<String>) -> Vec<String> {
    let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    names
        .into_iter()
        .map(|n| {
            let c = seen.entry(n.clone()).or_insert(0);
            *c += 1;
            if *c == 1 { n } else { format!("{n} #{c}") }
        })
        .collect()
}

/// Publishes the samples of a real-time worker and feeds the inputs it receives back to it.
pub struct RtTap {
    tx: Box<dyn Transport>,
    cfg: StreamConfig,
    topics: Topics,
    inputs: Vec<ChannelInfo>,
    /// worker control id and range of every input
    controls: Vec<(usize, f64, f64)>,
    slugs: Vec<String>,
    seq: u32,
    last_frame: Option<Instant>,
    inbox: Vec<Packet>,
}

impl RtTap {
    /// Builds the tap from the description the worker sent with `RtEvent::Ready` and publishes the hello message.
    pub fn new(mut tx: Box<dyn Transport>, cfg: &StreamConfig, init: &RtInit) -> RtTap {
        let topics = Topics::new(&cfg.prefix);
        let in_names = unique(init.controls.iter().map(|c| format!("{} | {}", c.comp_name, c.label)).collect());
        let inputs: Vec<ChannelInfo> = init
            .controls
            .iter()
            .zip(in_names)
            .map(|(c, name)| ChannelInfo { name, unit: c.unit.clone(), min: Some(c.min), max: Some(c.max) })
            .collect();
        let out_names = unique(init.channels.iter().map(|(comp, ch, _)| format!("{comp} | {ch}")).collect());
        let outputs: Vec<ChannelInfo> = init
            .channels
            .iter()
            .zip(&out_names)
            .map(|((_, _, unit), name)| ChannelInfo::new(name.clone(), unit.clone()))
            .collect();
        let hello = Hello {
            model: cfg.model.clone(),
            dt: init.dt,
            rate_hz: cfg.rate_hz,
            speed: init.default_speed,
            prefix: topics.prefix.clone(),
            inputs: inputs.clone(),
            outputs,
        };
        let p = Packet {
            topic: topics.hello(),
            payload: hello.to_json().into_bytes(),
            text: true,
            retain: true,
            kind: PacketKind::Hello,
        };
        let _ = tx.publish(&p);
        RtTap {
            tx,
            cfg: cfg.clone(),
            topics,
            inputs,
            controls: init.controls.iter().map(|c| (c.id, c.min, c.max)).collect(),
            slugs: unique_slugs(&out_names),
            seq: 0,
            last_frame: None,
            inbox: Vec::new(),
        }
    }

    /// Description of the transports (`ws-listen 127.0.0.1:8765 + mqtt broker:1883`).
    pub fn name(&self) -> String {
        self.tx.name()
    }

    /// Data frames published so far.
    pub fn frames(&self) -> u32 {
        self.seq
    }

    /// Packets the transports dropped (full peer or backend queues).
    pub fn dropped(&self) -> u64 {
        self.tx.dropped()
    }

    /// Releases the connections (the tap publishes nothing afterwards).
    pub fn close(&mut self) {
        self.tx.close();
    }

    /// Publishes the sample of a frame event, at most `rate_hz` times per wall second. Other events are ignored.
    pub fn on_event(&mut self, ev: &RtEvent) {
        let RtEvent::Frame(f) = ev else { return };
        let now = Instant::now();
        if self
            .last_frame
            .is_some_and(|t| now.duration_since(t) < Duration::from_secs_f64(1.0 / self.cfg.rate_hz.max(1e-3)))
        {
            return;
        }
        self.last_frame = Some(now);
        self.seq = self.seq.wrapping_add(1);
        if self.cfg.per_channel {
            for (v, slug) in f.sample.iter().zip(&self.slugs) {
                let (payload, text) = self.cfg.format.encode_scalar(*v);
                let p =
                    Packet { topic: self.topics.channel(slug), payload, text, retain: false, kind: PacketKind::Scalar };
                let _ = self.tx.publish(&p);
            }
        }
        let frame = Frame::dense(Kind::Data, self.seq, f.sim_time, f.sample.clone());
        if let Ok((payload, text)) = self.cfg.format.encode_frame(&frame) {
            let _ = self.tx.publish(&Packet {
                topic: self.topics.y(),
                payload,
                text,
                retain: false,
                kind: PacketKind::Data,
            });
        }
    }

    /// Polls the transport and sends the inputs and run commands received to the worker. Returns the number of commands sent.
    pub fn pump(&mut self, cmd_tx: &Sender<RtCmd>) -> usize {
        self.inbox.clear();
        if self.tx.poll(&mut self.inbox).is_err() {
            return 0;
        }
        let mut sent = 0;
        let packets = std::mem::take(&mut self.inbox);
        for pkt in &packets {
            let Ok(msg) = decode_for_topic(&pkt.topic, &pkt.payload) else { continue };
            let mut to_set: Vec<(usize, f64)> = Vec::new();
            match msg {
                Message::Frame(f) if f.kind == Kind::Input => to_set = f.pairs(),
                Message::Named { kind: Kind::Input, values, .. } => {
                    for (name, v) in values {
                        let t = name.trim();
                        if let Some(i) = self.inputs.iter().position(|c| c.name == t || c.name.eq_ignore_ascii_case(t))
                        {
                            to_set.push((i, v));
                        }
                    }
                }
                Message::Command(c) => {
                    let cmd = match c {
                        Command::Pause => RtCmd::SetPaused(true),
                        Command::Resume => RtCmd::SetPaused(false),
                        Command::Reset => RtCmd::Reset,
                        Command::Stop => RtCmd::Stop { save_to_results: false },
                    };
                    if cmd_tx.send(cmd).is_ok() {
                        sent += 1;
                    }
                }
                _ => {}
            }
            for (i, v) in to_set {
                if let Some(&(id, lo, hi)) = self.controls.get(i)
                    && v.is_finite()
                    && cmd_tx.send(RtCmd::SetControl { id, manual: true, value: v.clamp(lo, hi) }).is_ok()
                {
                    sent += 1;
                }
            }
        }
        self.inbox = packets;
        sent
    }
}
