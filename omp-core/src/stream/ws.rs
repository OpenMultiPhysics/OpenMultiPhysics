//! WebSocket transport on `tungstenite` (synchronous, `ws://` only; put a TLS terminating proxy in front for `wss://`).
//!
//! * [`WsServer`]: listens, every browser / script that connects receives the published frames and may send inputs and
//!   measurements. The handshake of a new connection runs on its own short-lived thread (3 s timeout), so a slow or
//!   hostile peer cannot stall the stepping thread. After the handshake the socket is non-blocking and is driven from
//!   [`Transport::publish`] / [`Transport::poll`] only.
//! * [`WsClient`]: connects to a server (a relay, a dashboard) and pushes the frames to it.
//!
//! JSON frames are sent as WebSocket text messages, binary frames and CDR as binary messages. The retained `hello`
//! message is replayed to every new connection. A peer whose socket buffer is full gets the packet dropped (counted in
//! [`Transport::dropped`]) once more than 1 MiB is waiting; a peer that closed is forgotten.

use super::StreamError;
use super::transport::{Packet, PacketKind, Transport};
use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{Error as WsError, Message, WebSocket};

type Ws = WebSocket<TcpStream>;

/// Messages read per peer and poll, so one chatty peer cannot starve the stepping loop.
const MAX_READS_PER_POLL: usize = 64;
/// Connections accepted at the same time.
const MAX_PEERS: usize = 64;

fn ws_config() -> WebSocketConfig {
    WebSocketConfig::default()
        .read_buffer_size(16 * 1024)
        .write_buffer_size(0)
        .max_write_buffer_size(1 << 20)
        .max_message_size(Some(1 << 20))
        .max_frame_size(Some(1 << 20))
}

fn would_block(e: &WsError) -> bool {
    matches!(e, WsError::Io(io) if io.kind() == io::ErrorKind::WouldBlock)
}

fn to_message(p: &Packet) -> Message {
    if p.text {
        Message::text(String::from_utf8_lossy(&p.payload).into_owned())
    } else {
        Message::binary(p.payload.clone())
    }
}

#[derive(Default)]
struct Peers {
    list: Vec<Ws>,
    dropped: u64,
}

impl Peers {
    fn broadcast(&mut self, msg: &Message) {
        let mut dropped = 0u64;
        self.list.retain_mut(|ws| match ws.send(msg.clone()) {
            Ok(()) => true,
            // the frame is in the write buffer of the socket and goes out with a later call
            Err(e) if would_block(&e) => true,
            Err(WsError::WriteBufferFull(_)) => {
                dropped += 1;
                true
            }
            Err(_) => false,
        });
        self.dropped += dropped;
    }

    fn drain(&mut self, out: &mut Vec<Packet>) {
        self.list.retain_mut(|ws| {
            for _ in 0..MAX_READS_PER_POLL {
                match ws.read() {
                    Ok(Message::Text(t)) => out.push(Packet::data("", t.as_bytes().to_vec(), true)),
                    Ok(Message::Binary(b)) => out.push(Packet::data("", b.to_vec(), false)),
                    // ping / pong / close are answered by tungstenite; a close ends in ConnectionClosed
                    Ok(_) => {}
                    Err(e) if would_block(&e) => break,
                    Err(_) => return false,
                }
            }
            match ws.flush() {
                Ok(()) => true,
                Err(e) => would_block(&e),
            }
        });
    }

    fn close(&mut self) {
        for ws in &mut self.list {
            let _ = ws.close(None);
            let _ = ws.flush();
        }
        self.list.clear();
    }
}

/// Server side handshake on a blocking socket; the socket is made non-blocking afterwards.
fn accept_peer(stream: TcpStream) -> Option<Ws> {
    stream.set_nonblocking(false).ok()?;
    stream.set_nodelay(true).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    stream.set_write_timeout(Some(Duration::from_secs(3))).ok()?;
    let ws = tungstenite::accept_with_config(stream, Some(ws_config())).ok()?;
    ws.get_ref().set_read_timeout(None).ok()?;
    ws.get_ref().set_write_timeout(None).ok()?;
    ws.get_ref().set_nonblocking(true).ok()?;
    Some(ws)
}

/// WebSocket server: clients connect to it.
pub struct WsServer {
    addr: SocketAddr,
    peers: Peers,
    new_rx: Receiver<Ws>,
    stop: Arc<AtomicBool>,
    acceptor: Option<JoinHandle<()>>,
    /// retained packets by topic, replayed to new connections
    retained: Vec<(String, Message)>,
}

impl WsServer {
    /// Starts listening on `addr` (`"0.0.0.0:8765"`, or `"127.0.0.1:0"` for a free port, see [`WsServer::local_addr`]).
    pub fn bind(addr: impl ToSocketAddrs) -> Result<WsServer, StreamError> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local = listener.local_addr()?;
        let (tx, rx) = mpsc::channel::<Ws>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_acceptor = stop.clone();
        let acceptor = thread::Builder::new().name("omp-stream-ws-accept".into()).spawn(move || {
            while !stop_acceptor.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let tx = tx.clone();
                        // the handshake may take up to its timeout: not on the acceptor
                        let _ = thread::Builder::new().name("omp-stream-ws-handshake".into()).spawn(move || {
                            if let Some(ws) = accept_peer(stream) {
                                let _ = tx.send(ws);
                            }
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                    Err(_) => thread::sleep(Duration::from_millis(50)),
                }
            }
        })?;
        Ok(WsServer {
            addr: local,
            peers: Peers::default(),
            new_rx: rx,
            stop,
            acceptor: Some(acceptor),
            retained: Vec::new(),
        })
    }

    /// The address the server listens on (with the real port when bound to port 0).
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Connected clients (after the handshakes finished so far).
    pub fn client_count(&mut self) -> usize {
        self.accept_new();
        self.peers.list.len()
    }

    fn accept_new(&mut self) {
        while let Ok(mut ws) = self.new_rx.try_recv() {
            if self.peers.list.len() >= MAX_PEERS {
                let _ = ws.close(None);
                let _ = ws.flush();
                continue;
            }
            for (_, m) in &self.retained {
                match ws.send(m.clone()) {
                    Ok(()) => {}
                    Err(e) if would_block(&e) => {}
                    Err(_) => break,
                }
            }
            self.peers.list.push(ws);
        }
    }
}

impl Transport for WsServer {
    fn name(&self) -> String {
        format!("ws-listen {}", self.addr)
    }

    fn publish(&mut self, p: &Packet) -> Result<(), StreamError> {
        self.accept_new();
        if p.kind == PacketKind::Scalar {
            // a WebSocket has no topics: per-channel values would be ambiguous
            return Ok(());
        }
        let msg = to_message(p);
        if p.retain {
            match self.retained.iter_mut().find(|(t, _)| *t == p.topic) {
                Some(slot) => slot.1 = msg.clone(),
                None => self.retained.push((p.topic.clone(), msg.clone())),
            }
        }
        self.peers.broadcast(&msg);
        Ok(())
    }

    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError> {
        self.accept_new();
        self.peers.drain(out);
        Ok(())
    }

    fn dropped(&self) -> u64 {
        self.peers.dropped
    }

    fn close(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.acceptor.take() {
            let _ = h.join();
        }
        self.peers.close();
    }
}

impl Drop for WsServer {
    fn drop(&mut self) {
        self.close();
    }
}

/// WebSocket client: connects to a server and exchanges the same messages with it.
pub struct WsClient {
    url: String,
    peer: Peers,
}

impl WsClient {
    /// Connects to `ws://host[:port][/path]` (blocking, 3 s timeouts for the handshake).
    pub fn connect(url: &str) -> Result<WsClient, StreamError> {
        let rest = url
            .strip_prefix("ws://")
            .ok_or_else(|| StreamError::Unsupported(format!("'{url}': only ws:// is supported (no TLS)")))?;
        let host_port = rest.split('/').next().unwrap_or(rest);
        let host_port = if host_port.contains(':') { host_port.to_string() } else { format!("{host_port}:80") };
        let stream = TcpStream::connect(&host_port)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(3)))?;
        stream.set_write_timeout(Some(Duration::from_secs(3)))?;
        let (ws, _response) = tungstenite::client::client_with_config(url, stream, Some(ws_config()))
            .map_err(|e| StreamError::Transport(format!("WebSocket handshake with {url} failed: {e:?}")))?;
        ws.get_ref().set_read_timeout(None)?;
        ws.get_ref().set_write_timeout(None)?;
        ws.get_ref().set_nonblocking(true)?;
        Ok(WsClient { url: url.to_string(), peer: Peers { list: vec![ws], dropped: 0 } })
    }

    /// `false` once the server has closed the connection.
    pub fn connected(&self) -> bool {
        !self.peer.list.is_empty()
    }
}

impl Transport for WsClient {
    fn name(&self) -> String {
        format!("ws-connect {}", self.url)
    }

    fn publish(&mut self, p: &Packet) -> Result<(), StreamError> {
        if p.kind == PacketKind::Scalar {
            return Ok(());
        }
        if self.peer.list.is_empty() {
            return Err(StreamError::Transport(format!("the connection to {} is closed", self.url)));
        }
        self.peer.broadcast(&to_message(p));
        Ok(())
    }

    fn poll(&mut self, out: &mut Vec<Packet>) -> Result<(), StreamError> {
        self.peer.drain(out);
        Ok(())
    }

    fn dropped(&self) -> u64 {
        self.peer.dropped
    }

    fn close(&mut self) {
        self.peer.close();
    }
}
