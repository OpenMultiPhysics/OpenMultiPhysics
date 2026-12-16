//! A small synchronous HTTP/1.1 server on `std::net` (one thread per connection, `Connection: close`),
//! enough for the JSON protocols of `omp-worker` and `omp-server`: request line, headers, a body with
//! `Content-Length`, percent-decoded paths and query strings, bearer-token checks, CORS. It has no
//! dependencies, so the daemons build without extra crates; TLS is left to a reverse proxy.

use serde_json::{Value as Json, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Longest request line or header line accepted (bytes).
const MAX_LINE: usize = 16 * 1024;
/// Most header lines accepted.
const MAX_HEADERS: usize = 100;

/// A parsed request.
#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    /// Percent-decoded path without the query string.
    pub path: String,
    /// Percent-decoded query pairs in order of appearance.
    pub query: Vec<(String, String)>,
    /// Header names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub peer: Option<SocketAddr>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        let n = name.to_ascii_lowercase();
        self.headers.iter().find(|(k, _)| *k == n).map(|(_, v)| v.as_str())
    }

    /// First query value of `key`.
    pub fn q(&self, key: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// The bearer token: `Authorization: Bearer <t>`, or (for downloads and image tags) `?token=<t>` of a GET.
    pub fn token(&self) -> Option<String> {
        if let Some(a) = self.header("authorization") {
            let a = a.trim();
            if a.len() > 7 && a[..7].eq_ignore_ascii_case("bearer ") {
                return Some(a[7..].trim().to_string());
            }
        }
        if self.method == "GET" || self.method == "HEAD" {
            return self.q("token").map(|s| s.to_string());
        }
        None
    }

    /// The path split at `/`, empty segments dropped: `/api/v1/runs/r-1` -> `["api","v1","runs","r-1"]`.
    pub fn segments(&self) -> Vec<&str> {
        self.path.split('/').filter(|s| !s.is_empty()).collect()
    }

    /// The body as a JSON value (an empty body is `{}`).
    pub fn json(&self) -> Result<Json, String> {
        if self.body.iter().all(|b| b.is_ascii_whitespace()) {
            return Ok(json!({}));
        }
        serde_json::from_slice(&self.body).map_err(|e| format!("the body is not valid JSON: {e}"))
    }
}

/// A response to write.
#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn bytes(status: u16, content_type: &str, body: Vec<u8>) -> Response {
        Response { status, headers: vec![("Content-Type".into(), content_type.into())], body }
    }

    pub fn json(status: u16, v: &Json) -> Response {
        Response::bytes(status, "application/json", serde_json::to_vec(v).unwrap_or_else(|_| b"null".to_vec()))
    }

    pub fn text(status: u16, s: &str) -> Response {
        Response::bytes(status, "text/plain; charset=utf-8", s.as_bytes().to_vec())
    }

    pub fn empty(status: u16) -> Response {
        Response { status, headers: vec![], body: vec![] }
    }

    /// `{"error": {"code": code, "message": message}}`, with the status that belongs to the code.
    pub fn error(code: &str, message: &str) -> Response {
        let status = match code {
            "bad_request" => 400,
            "unauthorized" => 401,
            "forbidden" => 403,
            "not_found" => 404,
            "conflict" => 409,
            "too_large" => 413,
            "invalid_model" => 422,
            "busy" => 429,
            _ => 500,
        };
        Response::json(status, &json!({"error": {"code": code, "message": message}}))
    }

    pub fn with_header(mut self, k: &str, v: &str) -> Response {
        self.headers.push((k.into(), v.into()));
        self
    }
}

pub fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        411 => "Length Required",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// `host:port` to listen on.
    pub bind: String,
    /// Largest request body accepted (bytes).
    pub max_body: usize,
    /// Most connections served at the same time; more get `503`.
    pub max_connections: usize,
    /// `Access-Control-Allow-Origin` value, if CORS is wanted.
    pub cors_origin: Option<String>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        ServerOptions { bind: "127.0.0.1:0".into(), max_body: 256 << 20, max_connections: 256, cors_origin: None }
    }
}

/// Request handler of a server.
pub type Handler = dyn Fn(&Request) -> Response + Send + Sync;

/// A bound listener (so that tests and daemons can read the port before serving).
pub struct Server {
    listener: TcpListener,
    opts: ServerOptions,
}

impl Server {
    pub fn bind(opts: ServerOptions) -> std::io::Result<Server> {
        let listener = TcpListener::bind(&opts.bind)?;
        Ok(Server { listener, opts })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Serves until the process ends (or `stop` is set and one more connection arrives).
    pub fn serve(self, handler: Arc<Handler>, stop: Arc<std::sync::atomic::AtomicBool>) {
        let active = Arc::new(AtomicUsize::new(0));
        let opts = Arc::new(self.opts);
        for conn in self.listener.incoming() {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let Ok(stream) = conn else { continue };
            if active.load(Ordering::Relaxed) >= opts.max_connections {
                let _ = write_response(
                    &stream,
                    &Response::error("busy", "too many connections").with_header("Retry-After", "1"),
                    false,
                    None,
                );
                continue;
            }
            active.fetch_add(1, Ordering::Relaxed);
            let (h, o, a) = (handler.clone(), opts.clone(), active.clone());
            let spawned = std::thread::Builder::new().name("omp-http".into()).stack_size(8 << 20).spawn(move || {
                let _ = handle_connection(stream, &o, &*h);
                a.fetch_sub(1, Ordering::Relaxed);
            });
            if spawned.is_err() {
                active.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

/// Binds and serves in a background thread; returns the address and the stop flag. For tests and embedding.
pub fn spawn(
    opts: ServerOptions,
    handler: Arc<Handler>,
) -> std::io::Result<(SocketAddr, Arc<std::sync::atomic::AtomicBool>)> {
    let server = Server::bind(opts)?;
    let addr = server.local_addr()?;
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    std::thread::Builder::new().name("omp-http-accept".into()).spawn(move || server.serve(handler, stop2))?;
    Ok((addr, stop))
}

fn handle_connection(stream: TcpStream, opts: &ServerOptions, handler: &Handler) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    stream.set_write_timeout(Some(Duration::from_secs(120)))?;
    let peer = stream.peer_addr().ok();
    let mut reader = BufReader::new(stream.try_clone()?);
    let req = match read_request(&mut reader, &stream, opts.max_body, peer) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err((status, msg)) => {
            let code = if status == 413 { "too_large" } else { "bad_request" };
            let mut r = Response::error(code, &msg);
            r.status = status;
            return write_response(&stream, &r, false, opts.cors_origin.as_deref());
        }
    };
    if req.method == "OPTIONS" {
        let r = Response::empty(204)
            .with_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS")
            .with_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            .with_header("Access-Control-Max-Age", "600");
        return write_response(&stream, &r, false, opts.cors_origin.as_deref());
    }
    let head = req.method == "HEAD";
    let resp = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handler(&req)))
        .unwrap_or_else(|_| Response::error("internal", "the request handler panicked"));
    write_response(&stream, &resp, head, opts.cors_origin.as_deref())
}

fn read_line_limited(r: &mut impl BufRead) -> Result<Option<String>, (u16, String)> {
    let mut buf = Vec::new();
    let n = r
        .by_ref()
        .take(MAX_LINE as u64 + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|e| (400, format!("read error: {e}")))?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > MAX_LINE {
        return Err((400, "header line too long".into()));
    }
    while buf.last().is_some_and(|b| *b == b'\n' || *b == b'\r') {
        buf.pop();
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn read_request(
    r: &mut BufReader<TcpStream>,
    stream: &TcpStream,
    max_body: usize,
    peer: Option<SocketAddr>,
) -> Result<Option<Request>, (u16, String)> {
    let Some(line) = read_line_limited(r)? else { return Ok(None) };
    if line.is_empty() {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target), Some(ver)) = (parts.next(), parts.next(), parts.next()) else {
        return Err((400, "malformed request line".into()));
    };
    if !ver.starts_with("HTTP/1.") {
        return Err((400, "only HTTP/1.x is supported".into()));
    }
    let mut headers = vec![];
    loop {
        let Some(h) = read_line_limited(r)? else { return Err((400, "connection closed inside the headers".into())) };
        if h.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADERS {
            return Err((400, "too many headers".into()));
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let get = |n: &str| headers.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
    if get("transfer-encoding").is_some_and(|v| !v.eq_ignore_ascii_case("identity")) {
        return Err((411, "chunked request bodies are not supported: send Content-Length".into()));
    }
    let len: usize = match get("content-length") {
        Some(v) => v.parse().map_err(|_| (400, "bad Content-Length".to_string()))?,
        None => 0,
    };
    if len > max_body {
        return Err((413, format!("the body is larger than the limit of {} MB", max_body >> 20)));
    }
    if len > 0 && get("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        let mut s = stream;
        let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).map_err(|e| (400, format!("incomplete body: {e}")))?;
    let (path_raw, query_raw) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let path = percent_decode(path_raw, false);
    let query = query_raw
        .split('&')
        .filter(|s| !s.is_empty())
        .map(|kv| match kv.split_once('=') {
            Some((k, v)) => (percent_decode(k, true), percent_decode(v, true)),
            None => (percent_decode(kv, true), String::new()),
        })
        .collect();
    Ok(Some(Request { method: method.to_ascii_uppercase(), path, query, headers, body, peer }))
}

/// Decodes `%XX` (and `+` as space in query strings).
pub fn percent_decode(s: &str, plus_space: bool) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                let h = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|x| u8::from_str_radix(x, 16).ok());
                match h {
                    Some(v) => {
                        out.push(v);
                        i += 3;
                    }
                    None => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            b'+' if plus_space => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Percent-encodes everything except unreserved characters (for query values built by clients).
pub fn percent_encode(s: &str) -> String {
    let mut out = String::new();
    for &c in s.as_bytes() {
        if c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.' | b'~') {
            out.push(c as char);
        } else {
            out.push_str(&format!("%{c:02X}"));
        }
    }
    out
}

fn write_response(mut stream: &TcpStream, r: &Response, head_only: bool, cors: Option<&str>) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(256 + if head_only { 0 } else { r.body.len() });
    out.extend_from_slice(format!("HTTP/1.1 {} {}\r\n", r.status, reason(r.status)).as_bytes());
    for (k, v) in &r.headers {
        out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    if let Some(o) = cors {
        out.extend_from_slice(format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n").as_bytes());
    }
    out.extend_from_slice(
        format!("Content-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n", r.body.len()).as_bytes(),
    );
    if !head_only {
        out.extend_from_slice(&r.body);
    }
    stream.write_all(&out)?;
    stream.flush()
}

/// Constant-time comparison of two secrets (the length is not secret).
pub fn secrets_equal(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// `Some(error response)` when `token` is required and the request does not carry it.
pub fn check_token(req: &Request, token: Option<&str>) -> Option<Response> {
    let want = token?;
    match req.token() {
        Some(t) if secrets_equal(&t, want) => None,
        _ => Some(
            Response::error("unauthorized", "missing or wrong bearer token").with_header("WWW-Authenticate", "Bearer"),
        ),
    }
}

/// Whether `addr` (a `host:port` string) is a loopback address.
pub fn is_loopback_bind(addr: &str) -> bool {
    let host = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr).trim_matches(|c| c == '[' || c == ']');
    host == "localhost" || host.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

/// MIME type of a static file by extension.
pub fn mime_of(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "wasm" => "application/wasm",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "txt" | "md" => "text/plain; charset=utf-8",
        "glb" => "model/gltf-binary",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}
