//! Message schema of `omp-stream`: JSON, compact binary frames and ROS 2 CDR.
//!
//! All numbers are SI as in the model (the `unit` of a channel is display text only). A *frame* carries values of
//! channels addressed by their index in the channel lists of the [`Hello`] message (dense frame: channels `0..n`;
//! indexed frame: an explicit `u16` index per value, for sparse updates).
//!
//! # Binary frame (little-endian)
//!
//! ```text
//! offset size  field
//!   0     2    magic "OS" (0x4F 0x53)
//!   2     1    version (1)
//!   3     1    kind: 1 data (model outputs y), 2 input (u), 3 measurement, 4 measurement variance, 5 command
//!   4     4    seq    u32, frame counter of the sender
//!   8     8    t      f64, simulation time [s]
//!  16     2    n      u16, number of values
//!  18     2    flags  u16, bit 0: indexed
//!  20     4    reserved (0)
//!  24    2n    channel indices u16 (only if indexed), zero padded to a multiple of 8 bytes
//!  ..    8n    values f64
//! ```
//!
//! A command frame (kind 5) has one value, the command code (1 pause, 2 resume, 3 reset, 4 stop).
//!
//! # JSON
//!
//! `{"type":"y","seq":12,"t":0.12,"v":[...]}` with optional `"idx":[...]`. `type` is `y`, `u`, `meas` or `r`; inputs
//! and measurements may also be named, `{"type":"u","v":{"Heater | Heat flow":120.0}}`. Commands are
//! `{"type":"ctl","cmd":"pause"|"resume"|"reset"|"stop"}`. Non-finite values are `null` (read back as NaN). The
//! `{"type":"hello",...}` message lists the channels, see [`Hello`].
//!
//! # ROS 2 CDR
//!
//! `std_msgs/Float64MultiArray` (and `std_msgs/Float64` for per-channel topics) serialized as little-endian CDR with the
//! 4-byte encapsulation header `00 01 00 00`, the payload `zenoh-bridge-ros2dds` forwards unchanged.

use super::StreamError;
use serde_json::{Map, Value};

/// First two bytes of a binary frame.
pub const MAGIC: [u8; 2] = *b"OS";
/// Binary frame version.
pub const VERSION: u8 = 1;
/// Size of the fixed binary header [bytes].
pub const HEADER_LEN: usize = 24;
/// CDR encapsulation header, little endian, no options.
pub const CDR_LE: [u8; 4] = [0x00, 0x01, 0x00, 0x00];

fn err<T>(s: impl Into<String>) -> Result<T, StreamError> {
    Err(StreamError::Codec(s.into()))
}

/// What a frame carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// model outputs (result channels), model to clients
    Data = 1,
    /// values for the live controls of the model, clients to model
    Input = 2,
    /// measured sensor values for the data-assimilation filter, clients to model
    Meas = 3,
    /// variances of measured sensor values (same indices as `Meas`)
    MeasVar = 4,
    /// pause / resume / reset / stop
    Ctl = 5,
}

impl Kind {
    pub fn from_u8(b: u8) -> Option<Kind> {
        Some(match b {
            1 => Kind::Data,
            2 => Kind::Input,
            3 => Kind::Meas,
            4 => Kind::MeasVar,
            5 => Kind::Ctl,
            _ => return None,
        })
    }
    /// The `type` tag of the JSON form.
    pub fn tag(self) -> &'static str {
        match self {
            Kind::Data => "y",
            Kind::Input => "u",
            Kind::Meas => "meas",
            Kind::MeasVar => "r",
            Kind::Ctl => "ctl",
        }
    }
    pub fn from_tag(s: &str) -> Option<Kind> {
        Some(match s {
            "y" => Kind::Data,
            "u" => Kind::Input,
            "meas" => Kind::Meas,
            "r" => Kind::MeasVar,
            "ctl" => Kind::Ctl,
            _ => return None,
        })
    }
}

/// Run control sent by a client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Pause = 1,
    Resume = 2,
    Reset = 3,
    Stop = 4,
}

impl Command {
    pub fn from_code(c: f64) -> Option<Command> {
        Some(match c as i64 {
            1 => Command::Pause,
            2 => Command::Resume,
            3 => Command::Reset,
            4 => Command::Stop,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Command::Pause => "pause",
            Command::Resume => "resume",
            Command::Reset => "reset",
            Command::Stop => "stop",
        }
    }
    pub fn from_name(s: &str) -> Option<Command> {
        Some(match s {
            "pause" => Command::Pause,
            "resume" => Command::Resume,
            "reset" => Command::Reset,
            "stop" => Command::Stop,
            _ => return None,
        })
    }
}

/// One frame: values of some channels at one time.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub kind: Kind,
    /// frame counter of the sender (wraps at `u32::MAX`)
    pub seq: u32,
    /// simulation time [s]
    pub t: f64,
    /// channel index of every value; `None`: the values are channels `0..n`
    pub idx: Option<Vec<u16>>,
    pub values: Vec<f64>,
}

impl Frame {
    pub fn dense(kind: Kind, seq: u32, t: f64, values: Vec<f64>) -> Frame {
        Frame { kind, seq, t, idx: None, values }
    }

    pub fn indexed(kind: Kind, seq: u32, t: f64, idx: Vec<u16>, values: Vec<f64>) -> Frame {
        Frame { kind, seq, t, idx: Some(idx), values }
    }

    /// `(channel index, value)` of every value.
    pub fn pairs(&self) -> Vec<(usize, f64)> {
        match &self.idx {
            Some(ix) => ix.iter().map(|&i| i as usize).zip(self.values.iter().copied()).collect(),
            None => self.values.iter().copied().enumerate().collect(),
        }
    }

    fn validate(&self) -> Result<(), StreamError> {
        if self.values.len() > u16::MAX as usize {
            return err(format!("a frame holds at most {} values, got {}", u16::MAX, self.values.len()));
        }
        if let Some(ix) = &self.idx
            && ix.len() != self.values.len()
        {
            return err(format!("{} indices for {} values", ix.len(), self.values.len()));
        }
        Ok(())
    }
}

/// A decoded incoming message.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    Frame(Frame),
    /// values addressed by channel name (JSON only)
    Named {
        kind: Kind,
        t: f64,
        values: Vec<(String, f64)>,
    },
    Command(Command),
    /// channel lists announced by a peer; ignored by the runner
    Hello(Hello),
}

/// Name, unit and range of a channel.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelInfo {
    pub name: String,
    pub unit: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl ChannelInfo {
    pub fn new(name: impl Into<String>, unit: impl Into<String>) -> ChannelInfo {
        ChannelInfo { name: name.into(), unit: unit.into(), min: None, max: None }
    }

    fn to_json(&self) -> Value {
        let mut o = Map::new();
        o.insert("name".into(), Value::from(self.name.clone()));
        o.insert("unit".into(), Value::from(self.unit.clone()));
        if let Some(m) = self.min.filter(|m| m.is_finite()) {
            o.insert("min".into(), Value::from(m));
        }
        if let Some(m) = self.max.filter(|m| m.is_finite()) {
            o.insert("max".into(), Value::from(m));
        }
        Value::Object(o)
    }

    fn from_json(v: &Value) -> Result<ChannelInfo, StreamError> {
        let name =
            v.get("name").and_then(Value::as_str).ok_or_else(|| StreamError::Codec("channel without a name".into()))?;
        Ok(ChannelInfo {
            name: name.to_string(),
            unit: v.get("unit").and_then(Value::as_str).unwrap_or("").to_string(),
            min: v.get("min").and_then(Value::as_f64),
            max: v.get("max").and_then(Value::as_f64),
        })
    }
}

/// Self description of a stream, sent as retained message / on connect: the channel lists give the meaning of the
/// channel indices of the frames.
#[derive(Clone, Debug, PartialEq)]
pub struct Hello {
    pub model: String,
    /// study step [s]
    pub dt: f64,
    /// frame rate [Hz of wall time]
    pub rate_hz: f64,
    /// simulated seconds per wall second
    pub speed: f64,
    /// topic prefix (`omp`): frames are on `<prefix>/y`, inputs on `<prefix>/u`, measurements on `<prefix>/meas`
    pub prefix: String,
    pub inputs: Vec<ChannelInfo>,
    pub outputs: Vec<ChannelInfo>,
}

impl Hello {
    pub fn to_json(&self) -> String {
        let mut o = Map::new();
        o.insert("type".into(), Value::from("hello"));
        o.insert("version".into(), Value::from(VERSION));
        o.insert("model".into(), Value::from(self.model.clone()));
        o.insert("dt".into(), Value::from(self.dt));
        o.insert("rate_hz".into(), Value::from(self.rate_hz));
        o.insert("speed".into(), Value::from(self.speed));
        o.insert("prefix".into(), Value::from(self.prefix.clone()));
        o.insert("inputs".into(), Value::Array(self.inputs.iter().map(ChannelInfo::to_json).collect()));
        o.insert("outputs".into(), Value::Array(self.outputs.iter().map(ChannelInfo::to_json).collect()));
        Value::Object(o).to_string()
    }

    fn from_value(v: &Value) -> Result<Hello, StreamError> {
        let list = |key: &str| -> Result<Vec<ChannelInfo>, StreamError> {
            match v.get(key) {
                Some(Value::Array(a)) => a.iter().map(ChannelInfo::from_json).collect(),
                _ => Ok(Vec::new()),
            }
        };
        Ok(Hello {
            model: v.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
            dt: v.get("dt").and_then(Value::as_f64).unwrap_or(f64::NAN),
            rate_hz: v.get("rate_hz").and_then(Value::as_f64).unwrap_or(f64::NAN),
            speed: v.get("speed").and_then(Value::as_f64).unwrap_or(f64::NAN),
            prefix: v.get("prefix").and_then(Value::as_str).unwrap_or("").to_string(),
            inputs: list("inputs")?,
            outputs: list("outputs")?,
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// binary

/// Encodes a frame as a binary message (see the module documentation).
pub fn encode_binary(f: &Frame) -> Result<Vec<u8>, StreamError> {
    f.validate()?;
    let n = f.values.len();
    let indexed = f.idx.is_some();
    let idx_bytes = if indexed { 2 * n + (8 - (2 * n) % 8) % 8 } else { 0 };
    let mut b = Vec::with_capacity(HEADER_LEN + idx_bytes + 8 * n);
    b.extend_from_slice(&MAGIC);
    b.push(VERSION);
    b.push(f.kind as u8);
    b.extend_from_slice(&f.seq.to_le_bytes());
    b.extend_from_slice(&f.t.to_le_bytes());
    b.extend_from_slice(&(n as u16).to_le_bytes());
    b.extend_from_slice(&(indexed as u16).to_le_bytes());
    b.extend_from_slice(&[0u8; 4]);
    if let Some(ix) = &f.idx {
        for i in ix {
            b.extend_from_slice(&i.to_le_bytes());
        }
        b.resize(HEADER_LEN + idx_bytes, 0);
    }
    for v in &f.values {
        b.extend_from_slice(&v.to_le_bytes());
    }
    Ok(b)
}

/// Decodes a binary message; the length must match the header exactly.
pub fn decode_binary(b: &[u8]) -> Result<Frame, StreamError> {
    if b.len() < HEADER_LEN {
        return err(format!("binary frame of {} bytes is shorter than the {HEADER_LEN}-byte header", b.len()));
    }
    if b[..2] != MAGIC {
        return err("binary frame without the 'OS' magic");
    }
    if b[2] != VERSION {
        return err(format!("binary frame version {} (this build reads version {VERSION})", b[2]));
    }
    let kind = Kind::from_u8(b[3]).ok_or_else(|| StreamError::Codec(format!("unknown frame kind {}", b[3])))?;
    let seq = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let t = f64::from_le_bytes(b[8..16].try_into().unwrap());
    let n = u16::from_le_bytes(b[16..18].try_into().unwrap()) as usize;
    let flags = u16::from_le_bytes(b[18..20].try_into().unwrap());
    let indexed = flags & 1 != 0;
    let idx_bytes = if indexed { 2 * n + (8 - (2 * n) % 8) % 8 } else { 0 };
    let expected = HEADER_LEN + idx_bytes + 8 * n;
    if b.len() != expected {
        return err(format!("binary frame of {} bytes, the header announces {expected}", b.len()));
    }
    let idx = indexed
        .then(|| b[HEADER_LEN..HEADER_LEN + 2 * n].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect());
    let values =
        b[HEADER_LEN + idx_bytes..].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(Frame { kind, seq, t, idx, values })
}

// ---------------------------------------------------------------------------------------------------------------------
// JSON

fn json_value(x: f64) -> Value {
    // From<f64> maps NaN and infinities to null
    Value::from(x)
}

/// Encodes a frame as a JSON text.
pub fn encode_json(f: &Frame) -> Result<String, StreamError> {
    f.validate()?;
    let mut o = Map::new();
    o.insert("type".into(), Value::from(f.kind.tag()));
    o.insert("seq".into(), Value::from(f.seq));
    o.insert("t".into(), json_value(f.t));
    if let Some(ix) = &f.idx {
        o.insert("idx".into(), Value::Array(ix.iter().map(|&i| Value::from(i)).collect()));
    }
    o.insert("v".into(), Value::Array(f.values.iter().map(|&x| json_value(x)).collect()));
    Ok(Value::Object(o).to_string())
}

/// Encodes a run command as JSON.
pub fn encode_command_json(c: Command) -> String {
    format!("{{\"type\":\"ctl\",\"cmd\":\"{}\"}}", c.name())
}

fn json_number(v: &Value) -> Result<f64, StreamError> {
    match v {
        Value::Null => Ok(f64::NAN),
        Value::Number(n) => n.as_f64().ok_or_else(|| StreamError::Codec("number out of range".into())),
        other => err(format!("expected a number, found {other}")),
    }
}

/// Decodes a JSON message.
pub fn decode_json(s: &str) -> Result<Message, StreamError> {
    let v: Value = serde_json::from_str(s).map_err(|e| StreamError::Codec(format!("invalid JSON: {e}")))?;
    let ty =
        v.get("type").and_then(Value::as_str).ok_or_else(|| StreamError::Codec("message without a \"type\"".into()))?;
    if ty == "hello" {
        return Hello::from_value(&v).map(Message::Hello);
    }
    if ty == "ctl" {
        let name = v.get("cmd").and_then(Value::as_str).unwrap_or("");
        return Command::from_name(name)
            .map(Message::Command)
            .ok_or_else(|| StreamError::Codec(format!("unknown command '{name}'")));
    }
    let kind = Kind::from_tag(ty).ok_or_else(|| StreamError::Codec(format!("unknown message type '{ty}'")))?;
    let seq = v.get("seq").and_then(Value::as_u64).unwrap_or(0) as u32;
    let t = v.get("t").map(json_number).transpose()?.unwrap_or(0.0);
    match v.get("v") {
        Some(Value::Array(a)) => {
            let values = a.iter().map(json_number).collect::<Result<Vec<_>, _>>()?;
            let idx = match v.get("idx") {
                None | Some(Value::Null) => None,
                Some(Value::Array(ix)) => {
                    let ix = ix
                        .iter()
                        .map(|x| {
                            x.as_u64()
                                .and_then(|i| u16::try_from(i).ok())
                                .ok_or_else(|| StreamError::Codec(format!("bad channel index {x}")))
                        })
                        .collect::<Result<Vec<u16>, _>>()?;
                    if ix.len() != values.len() {
                        return err(format!("{} indices for {} values", ix.len(), values.len()));
                    }
                    Some(ix)
                }
                Some(other) => return err(format!("\"idx\" must be an array, found {other}")),
            };
            Ok(Message::Frame(Frame { kind, seq, t, idx, values }))
        }
        Some(Value::Object(m)) => {
            let values =
                m.iter().map(|(k, x)| json_number(x).map(|x| (k.clone(), x))).collect::<Result<Vec<_>, _>>()?;
            Ok(Message::Named { kind, t, values })
        }
        _ => err("message without \"v\" (array or object of name: value)"),
    }
}

fn frame_message(f: Frame) -> Result<Message, StreamError> {
    if f.kind == Kind::Ctl {
        let c = f.values.first().copied().unwrap_or(f64::NAN);
        return Command::from_code(c)
            .map(Message::Command)
            .ok_or_else(|| StreamError::Codec(format!("unknown command code {c}")));
    }
    Ok(Message::Frame(f))
}

/// Decodes a message, binary or JSON by its first bytes (`OS` magic or `{`).
pub fn decode_any(payload: &[u8]) -> Result<Message, StreamError> {
    if payload.len() >= 2 && payload[..2] == MAGIC {
        return frame_message(decode_binary(payload)?);
    }
    match payload.iter().find(|b| !b.is_ascii_whitespace()) {
        Some(b'{') => decode_json(
            std::str::from_utf8(payload).map_err(|e| StreamError::Codec(format!("JSON is not UTF-8: {e}")))?,
        ),
        _ => err("unrecognized payload (neither a binary frame nor JSON)"),
    }
}

/// Decodes a message received on `topic`: like [`decode_any`], and also ROS 2 CDR `Float64MultiArray` payloads, whose
/// kind comes from the last topic segment (`u`, `meas`, `r`).
pub fn decode_for_topic(topic: &str, payload: &[u8]) -> Result<Message, StreamError> {
    if payload.len() >= 4 && payload[..4] == CDR_LE {
        let kind = match topic.rsplit('/').next().unwrap_or("") {
            "u" => Kind::Input,
            "meas" => Kind::Meas,
            "r" => Kind::MeasVar,
            other => {
                return err(format!("a CDR payload on topic '{topic}' ('{other}') has no known kind (u, meas, r)"));
            }
        };
        return Ok(Message::Frame(Frame::dense(kind, 0, 0.0, decode_cdr_float64_multiarray(payload)?)));
    }
    decode_any(payload)
}

// ---------------------------------------------------------------------------------------------------------------------
// ROS 2 CDR

/// `std_msgs/Float64MultiArray` with an empty layout, little-endian CDR. Body offsets (after the 4-byte header):
/// `dim` length 0 (u32 at 0), `data_offset` 0 (u32 at 4), `data` length (u32 at 8), 4 bytes padding, `n` doubles at 16.
pub fn encode_cdr_float64_multiarray(values: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(20 + 8 * values.len());
    b.extend_from_slice(&CDR_LE);
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&(values.len() as u32).to_le_bytes());
    b.extend_from_slice(&[0u8; 4]);
    for v in values {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

/// Reads what [`encode_cdr_float64_multiarray`] writes (layouts with dimensions are not supported).
pub fn decode_cdr_float64_multiarray(b: &[u8]) -> Result<Vec<f64>, StreamError> {
    if b.len() < 20 || b[..4] != CDR_LE {
        return err("not a little-endian CDR Float64MultiArray");
    }
    let dims = u32::from_le_bytes(b[4..8].try_into().unwrap());
    if dims != 0 {
        return err("Float64MultiArray with layout dimensions is not supported (use an empty layout)");
    }
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let Some(expected) = n.checked_mul(8).and_then(|v| v.checked_add(20)) else {
        return err(format!("CDR array length overflows usize ({n} elements)"));
    };
    if b.len() != expected {
        return err(format!("CDR array of {} bytes, the header announces {}", b.len(), expected));
    }
    Ok(b[20..].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
}

/// `std_msgs/Float64` as little-endian CDR.
pub fn encode_cdr_float64(v: f64) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    b.extend_from_slice(&CDR_LE);
    b.extend_from_slice(&v.to_le_bytes());
    b
}

// ---------------------------------------------------------------------------------------------------------------------
// formats

/// Wire format of the published frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Json,
    Binary,
    /// ROS 2 CDR `std_msgs/Float64MultiArray` (data frames only, dense)
    Cdr,
}

impl Format {
    pub fn parse(s: &str) -> Option<Format> {
        match s.to_ascii_lowercase().as_str() {
            "json" => Some(Format::Json),
            "bin" | "binary" => Some(Format::Binary),
            "cdr" | "ros2" | "ros" => Some(Format::Cdr),
            _ => None,
        }
    }

    /// Encodes a frame; the flag is `true` for text payloads (WebSocket text message).
    pub fn encode_frame(self, f: &Frame) -> Result<(Vec<u8>, bool), StreamError> {
        match self {
            Format::Json => encode_json(f).map(|s| (s.into_bytes(), true)),
            Format::Binary => encode_binary(f).map(|b| (b, false)),
            Format::Cdr => {
                if f.kind != Kind::Data || f.idx.is_some() {
                    return err("the CDR format carries dense data frames only");
                }
                Ok((encode_cdr_float64_multiarray(&f.values), false))
            }
        }
    }

    /// Encodes one value for a per-channel topic: a JSON number (`null` if not finite), 8 bytes little-endian `f64`, or
    /// CDR `std_msgs/Float64`.
    pub fn encode_scalar(self, v: f64) -> (Vec<u8>, bool) {
        match self {
            Format::Json => (json_value(v).to_string().into_bytes(), true),
            Format::Binary => (v.to_le_bytes().to_vec(), false),
            Format::Cdr => (encode_cdr_float64(v), false),
        }
    }
}
