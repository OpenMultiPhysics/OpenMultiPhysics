//! WebSocket publish / subscribe round trip on localhost, binary and JSON. A client connects to the `WsServer` of a running
//! stream, receives the retained hello (JSON text), sends an input (u = 2) and reads frames until the first-order lag
//! plant (tau = 50 ms) has settled: x > 0.95 u after about 3 tau = 150 ms of simulated time, 2 (1 - e^-t/tau) exactly.

use crate::plants::Lag;
use omp::stream::codec::{decode_binary, decode_json, encode_binary};
use omp::stream::ws::WsServer;
use omp::stream::{Format, Frame, Hello, Kind, Message, StreamConfig, Transport, run};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message as Ws, connect};

fn client(addr: std::net::SocketAddr, format: Format, stop: Arc<AtomicBool>) -> Result<(Hello, Vec<Frame>), String> {
    let (mut ws, _) = connect(format!("ws://{addr}")).map_err(|e| format!("connect: {e}"))?;
    if let MaybeTlsStream::Plain(s) = ws.get_mut() {
        s.set_read_timeout(Some(Duration::from_secs(5))).map_err(|e| e.to_string())?;
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut hello = None;
    let mut frames = Vec::new();
    while Instant::now() < deadline {
        let msg = ws.read().map_err(|e| format!("read: {e}"))?;
        match (msg, format) {
            (Ws::Text(t), _) if hello.is_none() => match decode_json(t.as_str()).map_err(|e| e.to_string())? {
                Message::Hello(h) => {
                    hello = Some(h);
                    let send = match format {
                        Format::Json => Ws::text(r#"{"type":"u","v":{"u":2.0}}"#),
                        _ => {
                            Ws::binary(encode_binary(&Frame::indexed(Kind::Input, 1, 0.0, vec![0], vec![2.0])).unwrap())
                        }
                    };
                    ws.send(send).map_err(|e| format!("send: {e}"))?;
                }
                other => return Err(format!("first message is not a hello: {other:?}")),
            },
            (Ws::Text(t), Format::Json) => match decode_json(t.as_str()).map_err(|e| e.to_string())? {
                Message::Frame(f) => frames.push(f),
                other => return Err(format!("{other:?}")),
            },
            (Ws::Binary(b), Format::Binary) => frames.push(decode_binary(&b).map_err(|e| e.to_string())?),
            (other, _) => return Err(format!("unexpected message {other:?}")),
        }
        if frames.last().is_some_and(|f| f.values[0] > 0.95 * 2.0) {
            break;
        }
    }
    stop.store(true, Ordering::Relaxed);
    let _ = ws.close(None);
    hello.map(|h| (h, frames)).ok_or_else(|| "no hello".to_string())
}

#[test]
fn websocket_clients_receive_frames_and_drive_inputs() {
    for format in [Format::Binary, Format::Json] {
        let mut server = WsServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let stop = stop.clone();
            thread::spawn(move || client(addr, format, stop))
        };

        let mut plant = Lag::new(0.05, 0.01);
        let cfg = StreamConfig {
            rate_hz: 50.0,
            speed: 1.0,
            t_end: Some(8.0),
            max_wall_s: Some(8.0),
            format,
            ..Default::default()
        };
        let stats = run(&mut plant, &mut server, &cfg, None, &stop, &mut |l| eprintln!("{l}")).unwrap();
        server.close();
        let (hello, frames) = handle.join().unwrap().unwrap_or_else(|e| panic!("{format:?} client: {e}"));

        assert_eq!((hello.dt, hello.rate_hz, hello.prefix.as_str()), (0.01, 50.0, "omp"));
        assert_eq!(hello.inputs[0].name, "u");
        assert_eq!(hello.outputs.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["x", "u"]);
        assert!(frames.len() >= 3, "{} frames", frames.len());
        assert!(frames.windows(2).all(|w| w[1].seq > w[0].seq && w[1].t > w[0].t), "frames in order");
        let last = frames.last().unwrap();
        assert!(last.values[0] > 1.9 && last.values[0] <= 2.0, "x = {}", last.values[0]);
        // the value is the exact response of the plant at the frame time to u = 2 applied at some time before it
        assert!(last.values[0] <= 2.0 * (1.0 - (-last.t / 0.05f64).exp()) + 1e-12, "x cannot lead the step response");
        assert_eq!(last.values[1], 2.0);
        assert!(stats.inputs_applied >= 1 && stats.frames >= 3 && stats.transport_errors == 0, "{stats:?}");
    }
}
