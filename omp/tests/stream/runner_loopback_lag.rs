//! An input frame drives the plant. First-order lag x' = (u - x)/tau with the exact zero-order-hold step: after
//! N steps of dt from x = 0 with u = 2 held, x = u (1 - exp(-N dt / tau)). N dt = 0.5 s, tau = 0.05 s gives 2 (1 - e^-10).

use crate::plants::{Lag, data_frames};
use omp::stream::codec::encode_binary;
use omp::stream::{Format, Frame, Kind, Packet, StreamConfig, Transport, loopback_pair, run};
use std::sync::atomic::AtomicBool;

#[test]
fn a_binary_input_frame_sets_the_plant_input_and_frames_carry_the_response() {
    let (mut model_end, mut client) = loopback_pair();
    let input = encode_binary(&Frame::indexed(Kind::Input, 1, 0.0, vec![0], vec![2.0])).unwrap();
    client.publish(&Packet::data("omp/u", input, false)).unwrap();

    let mut plant = Lag::new(0.05, 0.01);
    let cfg =
        StreamConfig { rate_hz: 50.0, speed: 0.0, t_end: Some(0.5), format: Format::Binary, ..Default::default() };
    let stop = AtomicBool::new(false);
    let stats = run(&mut plant, &mut model_end, &cfg, None, &stop, &mut |l| eprintln!("{l}")).unwrap();
    assert_eq!((stats.steps, stats.inputs_applied, stats.rejected, stats.decode_errors), (50, 1, 0, 0));

    let mut got = Vec::new();
    client.poll(&mut got).unwrap();
    // the retained hello comes first and is JSON text
    assert!(got[0].retain && got[0].text && got[0].topic == "omp/hello");
    let frames = data_frames(&got);
    assert_eq!(frames.len(), 26, "t = 0 and a frame every 2 steps (speed 0: 1 / rate = 20 ms of simulated time)");
    let last = frames.last().unwrap();
    let exact = 2.0 * (1.0 - (-0.5f64 / 0.05).exp());
    assert!((last.values[0] - exact).abs() < 1e-12, "x = {}, exact {exact}", last.values[0]);
    assert_eq!(last.values[1], 2.0, "the input channel echoes the held input");
    assert_eq!(frames[0].values, vec![0.0, 0.0], "frame at t = 0 precedes the input");
}
