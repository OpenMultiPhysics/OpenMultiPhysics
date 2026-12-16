//! MQTT 3.1.1 transport on `rumqttc` (Apache-2.0, built without its TLS features: use a broker listener on a trusted
//! network or a TLS terminating proxy).
//!
//! The model publishes to `<prefix>/y` (frame), `<prefix>/y/<channel>` (one value per channel, optional) and the
//! retained `<prefix>/hello`, and subscribes to `<prefix>/u` (inputs), `<prefix>/meas` (+ `/r`, sensor data) and
//! `<prefix>/ctl`. The connection runs on a thread driving the `rumqttc` event loop (reconnects every 0.5 s while the
//! broker is away and subscribes again on every connect); `publish` only queues and drops when disconnected or the queue
//! is full, so the stepping thread never waits for the network. Telemetry uses QoS 0; retained packets QoS 1.

use super::StreamError;
use super::transport::{Packet, Transport};
use bytes::BytesMut;
use rumqttc::{Client, ClientError, Event, MqttOptions, Packet as MqttPacket, Publish, QoS};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Largest MQTT packet accepted or produced [bytes] (a frame of ~100k doubles).
const MAX_PACKET: usize = 1 << 20;

/// Connection settings.
#[derive(Clone, Debug)]
pub struct MqttConfig {
    pub host: String,
    pub port: u16,
    pub client_id: String,
    /// QoS of telemetry, 0 or 1 (retained packets always use 1)
    pub qos: u8,
    pub keep_alive_s: u64,
    pub username: Option<String>,
    pub password: Option<String>,
    /// topic filters to subscribe to (on every connect)
    pub subscribe: Vec<String>,
    /// requests queued towards the event loop
    pub queue: usize,
}

impl MqttConfig {
    pub fn new(host: impl Into<String>, port: u16) -> MqttConfig {
        MqttConfig {
            host: host.into(),
            port,
            client_id: format!("omp-stream-{}", std::process::id()),
            qos: 0,
            keep_alive_s: 5,
            username: None,
            password: None,
            subscribe: Vec::new(),
            queue: 1024,
        }
    }
}

fn qos_of(q: u8) -> QoS {
    if q == 0 { QoS::AtMostOnce } else { QoS::AtLeastOnce }
}

/// MQTT client transport.
pub struct MqttTransport {
    client: Client,
    rx: Receiver<Packet>,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    /// retained packets (topic, payload), published again after every (re)connect
    retained: Arc<Mutex<Vec<(String, Vec<u8>)>>>,
    qos: QoS,
    label: String,
    dropped: u64,
}

impl MqttTransport {
    /// Starts the client; it connects in the background (see [`MqttTransport::connected`]).
    pub fn connect(cfg: &MqttConfig) -> Result<MqttTransport, StreamError> {
        let mut opts = MqttOptions::new(cfg.client_id.clone(), cfg.host.clone(), cfg.port);
        opts.set_keep_alive(Duration::from_secs(cfg.keep_alive_s.max(1)));
        opts.set_max_packet_size(MAX_PACKET, MAX_PACKET);
        opts.set_clean_session(true);
        if let (Some(u), Some(p)) = (&cfg.username, &cfg.password) {
            opts.set_credentials(u.clone(), p.clone());
        }
        let (client, mut connection) = Client::new(opts, cfg.queue.max(16));
        let (tx, rx) = mpsc::channel::<Packet>();
        let stop = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));
        let retained: Arc<Mutex<Vec<(String, Vec<u8>)>>> = Arc::new(Mutex::new(Vec::new()));

        let worker_client = client.clone();
        let (stop_w, connected_w, retained_w) = (stop.clone(), connected.clone(), retained.clone());
        let subs = cfg.subscribe.clone();
        thread::Builder::new().name("omp-stream-mqtt".into()).spawn(move || {
            for event in connection.iter() {
                if stop_w.load(Ordering::Relaxed) {
                    break;
                }
                match event {
                    Ok(Event::Incoming(MqttPacket::ConnAck(_))) => {
                        connected_w.store(true, Ordering::Relaxed);
                        for s in &subs {
                            let _ = worker_client.try_subscribe(s.clone(), QoS::AtMostOnce);
                        }
                        if let Ok(list) = retained_w.lock() {
                            for (topic, payload) in list.iter() {
                                let _ =
                                    worker_client.try_publish(topic.clone(), QoS::AtLeastOnce, true, payload.clone());
                            }
                        }
                    }
                    Ok(Event::Incoming(MqttPacket::Publish(p))) => {
                        let _ = tx.send(Packet::data(p.topic, p.payload.to_vec(), false));
                    }
                    Ok(_) => {}
                    Err(_) => {
                        connected_w.store(false, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(500));
                    }
                }
            }
        })?;

        Ok(MqttTransport {
            client,
            rx,
            stop,
            connected,
            retained,
            qos: qos_of(cfg.qos),
            label: format!("mqtt {}:{}", cfg.host, cfg.port),
            dropped: 0,
        })
    }

    /// `true` while the broker connection is up.
    pub fn connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }
}

impl Transport for MqttTransport {
    fn name(&self) -> String {
        self.label.clone()
    }

    fn publish(&mut self, p: &Packet) -> Result<(), StreamError> {
        let (qos, retain) = if p.retain { (QoS::AtLeastOnce, true) } else { (self.qos, false) };
        if retain && let Ok(mut list) = self.retained.lock() {
            match list.iter_mut().find(|(t, _)| *t == p.topic) {
                Some(slot) => slot.1 = p.payload.clone(),
                None => list.push((p.topic.clone(), p.payload.clone())),
            }
        }
        if !self.connected() {
            // sent again after the connect if retained, dropped otherwise: stale telemetry is of no use
            self.dropped += (!retain) as u64;
            return Ok(());
        }
        match self.client.try_publish(p.topic.clone(), qos, retain, p.payload.clone()) {
            Ok(()) => Ok(()),
            Err(ClientError::TryRequest(_)) => {
                self.dropped += 1;
                Ok(())
            }
            Err(e) => Err(StreamError::Transport(format!("MQTT publish on '{}' failed: {e}", p.topic))),
        }
    }

    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError> {
        while let Ok(p) = self.rx.try_recv() {
            out.push(p);
        }
        Ok(())
    }

    fn dropped(&self) -> u64 {
        self.dropped
    }

    fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.client.try_disconnect();
    }
}

impl Drop for MqttTransport {
    fn drop(&mut self) {
        self.close();
    }
}

/// The MQTT 3.1.1 PUBLISH packet (QoS 0) the transport sends for `topic` / `payload`, as bytes. Used to check the wire
/// format without a broker.
pub fn encode_publish(topic: &str, payload: &[u8], retain: bool) -> Result<Vec<u8>, StreamError> {
    if topic.contains(['+', '#']) {
        return Err(StreamError::Codec(format!("'{topic}' is a topic filter, not a topic name")));
    }
    let mut p = Publish::new(topic, QoS::AtMostOnce, payload.to_vec());
    p.retain = retain;
    let mut buf = BytesMut::new();
    MqttPacket::Publish(p)
        .write(&mut buf, MAX_PACKET)
        .map_err(|e| StreamError::Codec(format!("MQTT encode: {e:?}")))?;
    Ok(buf.to_vec())
}

/// Parses one PUBLISH packet: `(topic, payload, retain)`.
pub fn decode_publish(bytes: &[u8]) -> Result<(String, Vec<u8>, bool), StreamError> {
    let mut buf = BytesMut::from(bytes);
    match MqttPacket::read(&mut buf, MAX_PACKET) {
        Ok(MqttPacket::Publish(p)) => Ok((p.topic, p.payload.to_vec(), p.retain)),
        Ok(other) => Err(StreamError::Codec(format!("expected a PUBLISH packet, found {other:?}"))),
        Err(e) => Err(StreamError::Codec(format!("MQTT decode: {e:?}"))),
    }
}
