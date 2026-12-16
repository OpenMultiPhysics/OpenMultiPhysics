//! Endpoint strings of `omp-stream --endpoint`: `ws-listen://0.0.0.0:8765`, `ws://host:8765/path`,
//! `mqtt://[user:pass@]broker[:1883][?client_id=omp&qos=1]`, `zenoh://[peer|client|router][?connect=tcp/h:7447,...
//! &listen=tcp/0.0.0.0:7447&multicast=false]` (cargo feature `zenoh`). Other crates add URL schemes with
//! [`register_scheme`].

use super::StreamError;
use super::runner::Topics;
use super::transport::Transport;
use std::sync::Mutex;

/// The endpoint kinds understood by [`open`], for the usage text.
pub const USAGE: &str = "ws-listen://HOST:PORT (WebSocket server), ws://HOST:PORT/PATH (WebSocket client), \
mqtt://[USER:PASS@]HOST[:PORT][?client_id=ID&qos=0|1], zenoh://[peer|client|router][?connect=EP,EP&listen=EP&multicast=false] \
(build with --features zenoh)";

/// Constructor of a transport for an endpoint string, see [`register_scheme`].
pub type ConnectFn = fn(&str) -> Result<Box<dyn Transport>, StreamError>;

static SCHEMES: Mutex<Vec<(Vec<String>, ConnectFn)>> = Mutex::new(Vec::new());

/// Registers a transport for further URL schemes, process wide, so that a separate crate can add a backend without
/// a change here. `prefixes` are the leading parts of the endpoint strings the backend handles, including the
/// separator (for example `"mybus://"`); `connect` receives the whole trimmed endpoint string. [`open`] consults the
/// registry only after the built-in schemes and before it reports an unknown endpoint, so a built-in scheme can
/// not be replaced. A later registration of the same prefix takes precedence over an earlier one.
pub fn register_scheme(prefixes: &[&str], connect: ConnectFn) {
    let mut g = SCHEMES.lock().unwrap_or_else(|e| e.into_inner());
    g.push((prefixes.iter().map(|p| p.to_string()).collect(), connect));
}

/// The connect function registered for the scheme of `spec`, if any.
fn registered(spec: &str) -> Option<ConnectFn> {
    let g = SCHEMES.lock().unwrap_or_else(|e| e.into_inner());
    g.iter()
        .rev()
        .find(|(prefixes, _)| prefixes.iter().any(|p| !p.is_empty() && spec.starts_with(p.as_str())))
        .map(|(_, f)| *f)
}

/// The prefixes added by [`register_scheme`], for messages.
fn registered_prefixes() -> Vec<String> {
    SCHEMES.lock().unwrap_or_else(|e| e.into_inner()).iter().flat_map(|(p, _)| p.iter().cloned()).collect()
}

/// `key=value` pairs of a query string.
fn query(q: &str) -> Vec<(&str, &str)> {
    q.split('&').filter(|s| !s.is_empty()).map(|kv| kv.split_once('=').unwrap_or((kv, ""))).collect()
}

fn split_query(s: &str) -> (&str, &str) {
    s.split_once('?').unwrap_or((s, ""))
}

/// Parses `host[:port]` with a default port.
fn host_port(s: &str, default_port: u16) -> Result<(String, u16), StreamError> {
    let s = s.trim_end_matches('/');
    match s.rsplit_once(':') {
        Some((h, p)) if !h.is_empty() && p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty() => {
            let port = p.parse::<u16>().map_err(|_| StreamError::Io(format!("'{p}' is not a port number")))?;
            Ok((h.trim_matches(['[', ']']).to_string(), port))
        }
        _ if s.is_empty() => Err(StreamError::Io("missing host".into())),
        _ => Ok((s.to_string(), default_port)),
    }
}

/// Opens the transport an endpoint string names. `topics` gives the subscriptions of the backends that have them.
pub fn open(spec: &str, topics: &Topics) -> Result<Box<dyn Transport>, StreamError> {
    let spec = spec.trim();
    if let Some(rest) = spec.strip_prefix("ws-listen://") {
        let (h, p) = host_port(rest, 8765)?;
        return Ok(Box::new(super::ws::WsServer::bind((h.as_str(), p))?));
    }
    if spec.starts_with("ws://") {
        return Ok(Box::new(super::ws::WsClient::connect(spec)?));
    }
    if let Some(rest) = spec.strip_prefix("mqtt://") {
        let (auth_host, q) = split_query(rest);
        let (cred, hostport) = match auth_host.rsplit_once('@') {
            Some((c, h)) => (Some(c), h),
            None => (None, auth_host),
        };
        let (h, p) = host_port(hostport, 1883)?;
        let mut cfg = super::mqtt::MqttConfig::new(h, p);
        if let Some((u, pw)) = cred.and_then(|c| c.split_once(':')) {
            cfg.username = Some(u.to_string());
            cfg.password = Some(pw.to_string());
        }
        for (k, v) in query(q) {
            match k {
                "client_id" => cfg.client_id = v.to_string(),
                "qos" => cfg.qos = v.parse().map_err(|_| StreamError::Io(format!("qos '{v}' must be 0 or 1")))?,
                "keep_alive" => {
                    cfg.keep_alive_s =
                        v.parse().map_err(|_| StreamError::Io(format!("keep_alive '{v}' must be seconds")))?
                }
                other => return Err(StreamError::Io(format!("unknown MQTT option '{other}'"))),
            }
        }
        cfg.subscribe = topics.subscriptions();
        return Ok(Box::new(super::mqtt::MqttTransport::connect(&cfg)?));
    }
    if let Some(rest) = spec.strip_prefix("zenoh:") {
        return open_zenoh(rest.trim_start_matches('/'), topics);
    }
    if let Some(connect) = registered(spec) {
        return connect(spec);
    }
    let extra = registered_prefixes();
    let extra = if extra.is_empty() { String::new() } else { format!(", {} (registered backends)", extra.join(", ")) };
    Err(StreamError::Io(format!("unknown endpoint '{spec}'; expected one of: {USAGE}{extra}")))
}

#[cfg(feature = "zenoh")]
fn open_zenoh(rest: &str, topics: &Topics) -> Result<Box<dyn Transport>, StreamError> {
    let (mode, q) = split_query(rest);
    let mut cfg = super::zenoh_tx::ZenohConfig { subscribe: topics.subscriptions(), ..Default::default() };
    if !mode.is_empty() {
        cfg.mode = Some(mode.to_string());
    }
    for (k, v) in query(q) {
        let list = || v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>();
        match k {
            "connect" => cfg.connect = list(),
            "listen" => cfg.listen = list(),
            "multicast" => cfg.multicast = Some(v != "false" && v != "0"),
            other => return Err(StreamError::Io(format!("unknown Zenoh option '{other}'"))),
        }
    }
    Ok(Box::new(super::zenoh_tx::ZenohTransport::connect(&cfg)?))
}

#[cfg(not(feature = "zenoh"))]
fn open_zenoh(_rest: &str, _topics: &Topics) -> Result<Box<dyn Transport>, StreamError> {
    Err(StreamError::Unsupported("this build has no Zenoh support: rebuild with `cargo build --release -p omp --features zenoh` (a second build configuration with its own artifacts)".into()))
}
