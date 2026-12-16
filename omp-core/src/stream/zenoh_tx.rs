//! Zenoh transport (cargo feature `zenoh`, crate `zenoh` under EPL-2.0 OR Apache-2.0, used here under Apache-2.0).
//!
//! Key expressions are the topics of [`super::runner::Topics`] (`omp/y`, `omp/u`, ...): publishing is a `put` on the key,
//! inputs are received by subscriptions on `<prefix>/u`, `<prefix>/meas`, `<prefix>/r` and `<prefix>/ctl`. Zenoh has no
//! retained messages, so the retained `hello` is put again every 5 s, and late joiners learn the channel list within that
//! time.
//!
//! ROS 2: with `zenoh-bridge-ros2dds` the ROS topic `/omp/y` is the key `omp/y` (no leading slash; mind the bridge
//! `namespace`). Use `--format cdr`: the payload is then a `std_msgs/Float64MultiArray` CDR message the bridge forwards
//! to DDS, `ros2 topic echo /omp/y` shows `data: [...]`, and `ros2 topic pub /omp/u std_msgs/msg/Float64MultiArray`
//! drives the inputs. `rmw_zenoh` uses another key layout (domain id, type hash, attachments) and is not supported.
//!
//! Written against the zenoh 1.10 sources (`zenoh::open`, `Session::put`, `declare_subscriber().callback()`,
//! `zenoh::Wait`); the feature is not part of the default build.

use super::StreamError;
use super::transport::{Packet, Transport};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use zenoh::Wait;

/// Session settings.
#[derive(Clone, Debug, Default)]
pub struct ZenohConfig {
    /// `peer` (default), `client` or `router`
    pub mode: Option<String>,
    /// endpoints to connect to, for example `tcp/127.0.0.1:7447`
    pub connect: Vec<String>,
    /// endpoints to listen on
    pub listen: Vec<String>,
    /// UDP multicast scouting on (default) or off
    pub multicast: Option<bool>,
    /// key expressions to subscribe to
    pub subscribe: Vec<String>,
}

fn json_string(s: &str) -> String {
    serde_json::Value::from(s).to_string()
}

fn json_list(v: &[String]) -> String {
    serde_json::Value::from(v.to_vec()).to_string()
}

/// Zenoh session as a transport.
pub struct ZenohTransport {
    session: zenoh::Session,
    subs: Vec<zenoh::pubsub::Subscriber<()>>,
    rx: Arc<Mutex<Vec<Packet>>>,
    retained: Vec<(String, Vec<u8>)>,
    last_retained: Instant,
    label: String,
}

impl ZenohTransport {
    pub fn connect(cfg: &ZenohConfig) -> Result<ZenohTransport, StreamError> {
        let bad = |what: &str, e: &dyn std::fmt::Debug| {
            StreamError::Transport(format!("Zenoh configuration '{what}': {e:?}"))
        };
        let mut config = zenoh::Config::default();
        if let Some(m) = &cfg.mode {
            config.insert_json5("mode", &json_string(m)).map_err(|e| bad("mode", &e))?;
        }
        if !cfg.connect.is_empty() {
            config
                .insert_json5("connect/endpoints", &json_list(&cfg.connect))
                .map_err(|e| bad("connect/endpoints", &e))?;
        }
        if !cfg.listen.is_empty() {
            config
                .insert_json5("listen/endpoints", &json_list(&cfg.listen))
                .map_err(|e| bad("listen/endpoints", &e))?;
        }
        if let Some(on) = cfg.multicast {
            config
                .insert_json5("scouting/multicast/enabled", if on { "true" } else { "false" })
                .map_err(|e| bad("scouting/multicast/enabled", &e))?;
        }
        let session =
            zenoh::open(config).wait().map_err(|e| StreamError::Transport(format!("Zenoh open failed: {e}")))?;
        let rx: Arc<Mutex<Vec<Packet>>> = Arc::new(Mutex::new(Vec::new()));
        let mut subs = Vec::new();
        for key in &cfg.subscribe {
            let queue = Arc::clone(&rx);
            let sub = session
                .declare_subscriber(key.clone())
                .callback(move |sample| {
                    let pkt = Packet::data(sample.key_expr().as_str(), sample.payload().to_bytes().into_owned(), false);
                    if let Ok(mut g) = queue.lock() {
                        g.push(pkt);
                    }
                })
                .wait()
                .map_err(|e| StreamError::Transport(format!("Zenoh subscription '{key}' failed: {e}")))?;
            subs.push(sub);
        }
        Ok(ZenohTransport {
            session,
            subs,
            rx,
            retained: Vec::new(),
            last_retained: Instant::now(),
            label: "zenoh".into(),
        })
    }

    fn put(&mut self, key: &str, payload: Vec<u8>) -> Result<(), StreamError> {
        self.session
            .put(key.to_string(), payload)
            .wait()
            .map_err(|e| StreamError::Transport(format!("Zenoh put on '{key}' failed: {e}")))
    }
}

impl Transport for ZenohTransport {
    fn name(&self) -> String {
        self.label.clone()
    }

    fn publish(&mut self, p: &Packet) -> Result<(), StreamError> {
        if p.retain {
            match self.retained.iter_mut().find(|(t, _)| *t == p.topic) {
                Some(slot) => slot.1 = p.payload.clone(),
                None => self.retained.push((p.topic.clone(), p.payload.clone())),
            }
        } else if self.last_retained.elapsed() >= Duration::from_secs(5) {
            self.last_retained = Instant::now();
            for (key, payload) in self.retained.clone() {
                self.put(&key, payload)?;
            }
        }
        self.put(&p.topic, p.payload.clone())
    }

    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError> {
        let mut g = self.rx.lock().unwrap_or_else(|e| e.into_inner());
        out.append(&mut *g);
        Ok(())
    }

    fn close(&mut self) {
        self.subs.clear();
        let _ = self.session.close().wait();
    }
}
