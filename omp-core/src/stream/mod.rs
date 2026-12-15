//! `omp-stream`: live streaming of a running real-time / hardware-in-the-loop simulation.
//!
//! A [`Plant`] (normally a [`crate::cosim::CoSim`], the headless `step(u) -> y` model of `pyomp` and the exported FMUs)
//! is stepped against the wall clock by [`run`]; every `1 / rate_hz` seconds its result channels are published through a
//! [`Transport`], and values received on the input topics drive the live controls of the model (the same controls the
//! real-time GUI mode and `pyomp` use) or feed a data-assimilation filter with measured sensor data.
//!
//! * [`codec`]: the message schema. JSON (text) and a compact little-endian binary frame with a channel-index header, plus
//!   ROS 2 CDR `std_msgs/Float64MultiArray` for bridges.
//! * [`transport`]: the [`Transport`] trait, in-memory loopback, fan-out over several backends.
//! * [`ws`]: WebSocket server and client (`tungstenite`, synchronous, MIT / Apache-2.0).
//! * [`mqtt`]: MQTT 3.1.1 client (`rumqttc`, Apache-2.0, no TLS feature).
//! * [`zenoh_tx`] (cargo feature `zenoh`): Zenoh session (`zenoh`, EPL-2.0 OR Apache-2.0 taken as Apache-2.0); ROS 2
//!   interop through `zenoh-bridge-ros2dds` topic naming.
//! * [`endpoint`]: the endpoint strings of `omp-stream --endpoint` and [`endpoint::register_scheme`], the hook with
//!   which a separate crate adds a transport for another URL scheme.
//! * [`assim`]: hook for the online data-assimilation filters of `crate::assimilate` (EnKF / UKF).
//! * [`rt_tap`]: tap on the GUI real-time worker ([`crate::realtime`]) with no change to it.
//!
//! # Pacing
//!
//! With `speed` simulated seconds per wall second and study step `dt`, step number `k` (counted from the anchor) is due
//! at wall time `t0 + k * dt / speed`; the runner never takes a step early. If a step is late by more than
//! `max_lag_s` the schedule is re-anchored at the current time (an *overrun*, counted in [`StreamStats`]) instead of
//! stepping in a burst to catch up, so the plant never runs faster than the requested speed and a stalled model does
//! not flood the transports. Frames are published every `round(speed / (rate_hz * dt))` steps (at least one), so the
//! publish rate in wall time is `rate_hz` to within one step.
//!
//! Input latency is at most one poll period (`poll_s`, 1 ms by default) plus the transport latency; an input received
//! is held (zero-order hold) by the plant until replaced, exactly like `CoSim::set_input`.

pub mod assim;
pub mod codec;
pub mod endpoint;
pub mod mqtt;
pub mod rt_tap;
pub mod runner;
pub mod transport;
pub mod ws;
#[cfg(feature = "zenoh")]
pub mod zenoh_tx;

pub use codec::{ChannelInfo, Command, Format, Frame, Hello, Kind, Message};
pub use runner::{Plant, StreamConfig, StreamStats, Topics, run};
pub use transport::{LoopbackTransport, MultiTransport, Packet, PacketKind, Transport, loopback_pair};

use std::fmt;

/// Error of the streaming layer.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamError {
    /// A socket or file operation failed.
    Io(String),
    /// A message could not be encoded or decoded.
    Codec(String),
    /// The transport backend reported an error (connection lost, broker refused, ...).
    Transport(String),
    /// The plant (the simulated model) reported an error.
    Plant(String),
    /// The backend is not available in this build or not implemented yet.
    Unsupported(String),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamError::Io(s) => write!(f, "I/O error: {s}"),
            StreamError::Codec(s) => write!(f, "message error: {s}"),
            StreamError::Transport(s) => write!(f, "transport error: {s}"),
            StreamError::Plant(s) => write!(f, "model error: {s}"),
            StreamError::Unsupported(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for StreamError {}

impl From<std::io::Error> for StreamError {
    fn from(e: std::io::Error) -> Self {
        StreamError::Io(e.to_string())
    }
}
