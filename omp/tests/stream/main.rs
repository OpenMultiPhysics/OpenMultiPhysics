//! `omp-stream`: message codecs, transports (WebSocket loopback, MQTT packet format), real-time pacing, input routing and the
//! data-assimilation hook, all on a synthetic first-order-lag plant (no Chrono model needed).

#[path = "../common/mod.rs"]
mod common;

mod assimilation_hook;
mod binary_frame_roundtrip;
mod cdr_multiarray_layout;
mod cli_arguments;
mod json_frame_roundtrip;
mod mqtt_publish_encode;
mod plants;
mod runner_loopback_lag;
mod runner_named_input_and_commands;
mod runner_pacing;
mod ws_loopback_roundtrip;
