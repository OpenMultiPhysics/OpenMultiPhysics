//! JSON inputs addressed by channel name, rejection of unknown names, and run commands: a JSON message sets input `u`, an
//! unknown channel is counted as rejected and the `stop` command ends the run before the first step.

use crate::plants::Lag;
use omp::stream::{Packet, StreamConfig, Transport, loopback_pair, run};
use std::sync::atomic::AtomicBool;

#[test]
fn named_inputs_unknown_names_and_the_stop_command() {
    let (mut model_end, mut client) = loopback_pair();
    for msg in [
        r#"{"type":"u","v":{"U":1.5}}"#,
        r#"{"type":"u","v":{"nope":1.0}}"#,
        r#"{"type":"u","v":[null]}"#,
        "garbage",
        r#"{"type":"ctl","cmd":"stop"}"#,
    ] {
        client.publish(&Packet::data("omp/u", msg.as_bytes().to_vec(), true)).unwrap();
    }
    let mut plant = Lag::new(0.05, 0.01);
    let cfg = StreamConfig { speed: 0.0, t_end: Some(10.0), ..Default::default() };
    let stop = AtomicBool::new(false);
    let mut log = Vec::new();
    let s = run(&mut plant, &mut model_end, &cfg, None, &stop, &mut |l| log.push(l.to_string())).unwrap();
    assert_eq!(s.steps, 0, "stop was processed before the first step");
    assert_eq!(s.inputs_applied, 1, "name match is case-insensitive");
    assert_eq!(s.rejected, 2, "unknown channel, and NaN (null) refused by the plant");
    assert_eq!(s.decode_errors, 1);
    assert_eq!(plant.u, 1.5);
    assert!(log.iter().any(|l| l.contains("nope")), "{log:?}");
}
