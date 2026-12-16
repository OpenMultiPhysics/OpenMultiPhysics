//! Transport backends: how packets reach the clients and come back.
//!
//! A [`Transport`] is non-blocking: [`Transport::publish`] queues a packet and never waits for a slow peer (a packet a
//! peer cannot take is dropped for that peer and counted), [`Transport::poll`] drains what has arrived. Both are called
//! from the thread that steps the plant, which is what keeps the pacing deterministic.

use super::StreamError;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

/// What a published packet is, so a backend without topics (WebSocket) can forward only what its clients expect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    /// a frame of all channels (`<prefix>/y`), or any packet received from a peer
    Data,
    /// the channel description (`<prefix>/hello`), retained: new peers get the last one
    Hello,
    /// one value of one channel (`<prefix>/y/<channel>`), only for backends with topics
    Scalar,
}

/// A message with its topic.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    /// MQTT topic / Zenoh key expression; empty for packets received over a WebSocket
    pub topic: String,
    pub payload: Vec<u8>,
    /// the payload is UTF-8 text (JSON): sent as a WebSocket text message
    pub text: bool,
    pub retain: bool,
    pub kind: PacketKind,
}

impl Packet {
    pub fn data(topic: impl Into<String>, payload: Vec<u8>, text: bool) -> Packet {
        Packet { topic: topic.into(), payload, text, retain: false, kind: PacketKind::Data }
    }
}

/// A way to exchange packets with clients.
pub trait Transport: Send {
    /// Short description (`ws-listen 127.0.0.1:8765`).
    fn name(&self) -> String;
    /// Sends `p` to the peers without blocking.
    fn publish(&mut self, p: &Packet) -> Result<(), StreamError>;
    /// Appends the packets received since the last call to `out`, without blocking.
    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError>;
    /// Packets dropped because a peer or the backend queue was full.
    fn dropped(&self) -> u64 {
        0
    }
    /// Releases the connections.
    fn close(&mut self) {}
}

/// One end of an in-memory link, see [`loopback_pair`].
pub struct LoopbackTransport {
    tx: Sender<Packet>,
    rx: Receiver<Packet>,
    label: String,
}

/// Two connected in-memory ends: what one publishes the other polls. For tests and for embedding the stream in a process.
pub fn loopback_pair() -> (LoopbackTransport, LoopbackTransport) {
    let (a_tx, b_rx) = mpsc::channel();
    let (b_tx, a_rx) = mpsc::channel();
    (
        LoopbackTransport { tx: a_tx, rx: a_rx, label: "loopback A".into() },
        LoopbackTransport { tx: b_tx, rx: b_rx, label: "loopback B".into() },
    )
}

impl Transport for LoopbackTransport {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn publish(&mut self, p: &Packet) -> Result<(), StreamError> {
        // a closed far end is not an error for a publisher: nobody listens
        let _ = self.tx.send(p.clone());
        Ok(())
    }
    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError> {
        loop {
            match self.rx.try_recv() {
                Ok(p) => out.push(p),
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => return Ok(()),
            }
        }
    }
}

/// Several backends at once (for example WebSocket for the browser and MQTT for the plant floor).
#[derive(Default)]
pub struct MultiTransport {
    pub backends: Vec<Box<dyn Transport>>,
}

impl MultiTransport {
    pub fn new(backends: Vec<Box<dyn Transport>>) -> MultiTransport {
        MultiTransport { backends }
    }
}

impl Transport for MultiTransport {
    fn name(&self) -> String {
        self.backends.iter().map(|b| b.name()).collect::<Vec<_>>().join(" + ")
    }
    /// Publishes on every backend; the first error is returned after all have been tried.
    fn publish(&mut self, p: &Packet) -> Result<(), StreamError> {
        let mut first = None;
        for b in &mut self.backends {
            if let Err(e) = b.publish(p) {
                first.get_or_insert(e);
            }
        }
        first.map_or(Ok(()), Err)
    }
    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError> {
        let mut first = None;
        for b in &mut self.backends {
            if let Err(e) = b.poll(out) {
                first.get_or_insert(e);
            }
        }
        first.map_or(Ok(()), Err)
    }
    fn dropped(&self) -> u64 {
        self.backends.iter().map(|b| b.dropped()).sum()
    }
    fn close(&mut self) {
        for b in &mut self.backends {
            b.close();
        }
    }
}
