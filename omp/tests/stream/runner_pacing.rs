//! Real-time pacing. A plant with step dt = 10 ms run to t = 0.5 s at speed 1 starts step j at wall time j dt, so 50 steps
//! take (50 - 1) dt = 0.49 s and never less; frames every round(speed / (rate dt)) = 5 steps give 1 + 10 frames at 20 Hz.
//! At speed 5 the run takes about 0.1 s; speed 0 runs unpaced; a plant slower than real time is reported as overruns.
//! Upper bounds are loose on purpose (loaded machines: 1.5 s for the 0.49 s and 0.098 s runs, 0.9 s for 1000 unpaced
//! steps; pacing is the feature under test, not speed); the lower bounds are exact to the timer: a step is never
//! started early, so the runs last 0.49 s and 0.098 s at least (observed 0.4901 s and 0.09801 s; 1 ms and 0.5 ms are
//! left for the clock).

use crate::common::measure;
use crate::plants::{Lag, data_frames};
use omp::stream::{StreamConfig, Transport, loopback_pair, run};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

fn go(plant: &mut Lag, cfg: &StreamConfig) -> (omp::stream::StreamStats, Vec<omp::stream::Frame>) {
    let (mut a, mut b) = loopback_pair();
    let stop = AtomicBool::new(false);
    let stats = run(plant, &mut a, cfg, None, &stop, &mut |l| eprintln!("{l}")).unwrap();
    let mut got = Vec::new();
    b.poll(&mut got).unwrap();
    (stats, data_frames(&got))
}

#[test]
fn the_runner_follows_the_wall_clock_and_reports_overruns() {
    // real time
    let cfg = StreamConfig { rate_hz: 20.0, speed: 1.0, t_end: Some(0.5), ..Default::default() };
    let (s, frames) = go(&mut Lag::new(0.05, 0.01), &cfg);
    assert_eq!(s.steps, 50);
    measure("pacing_wall_s_speed1", s.wall_s, 0.49);
    assert!(s.wall_s >= 0.489 && s.wall_s < 1.5, "wall {} s", s.wall_s);
    assert!((s.sim_s - 0.5).abs() < 1e-9);
    assert!(s.rtf > 0.3 && s.rtf <= 1.05, "rtf {}", s.rtf);
    assert_eq!(frames.len(), 11, "initial frame + one every 5 steps");
    assert!(frames.windows(2).all(|w| w[1].seq == w[0].seq + 1 && (w[1].t - w[0].t - 0.05).abs() < 1e-9));
    assert!((frames.last().unwrap().t - 0.5).abs() < 1e-9);

    // 5x faster than real time
    let cfg = StreamConfig { rate_hz: 20.0, speed: 5.0, t_end: Some(0.5), ..Default::default() };
    let (s, _) = go(&mut Lag::new(0.05, 0.01), &cfg);
    measure("pacing_wall_s_speed5", s.wall_s, 0.098);
    assert!(s.wall_s >= 0.0975 && s.wall_s < 1.5, "wall {} s", s.wall_s);
    assert!(s.rtf <= 5.6, "rtf {}", s.rtf);

    // unpaced: 1000 steps of 1 ms in far less than the 1 s of simulated time
    let cfg = StreamConfig { rate_hz: 100.0, speed: 0.0, t_end: Some(1.0), ..Default::default() };
    let (s, _) = go(&mut Lag::new(0.05, 0.001), &cfg);
    assert_eq!(s.steps, 1000);
    measure("pacing_wall_s_unpaced", s.wall_s, 0.0);
    assert!(s.wall_s < 0.9, "wall {} s", s.wall_s);

    // a plant that needs 15 ms per 5 ms step cannot keep up: the schedule is re-anchored, not caught up in a burst
    let mut slow = Lag::new(0.05, 0.005);
    slow.work = Duration::from_millis(15);
    let cfg = StreamConfig { rate_hz: 100.0, speed: 1.0, t_end: Some(0.05), max_lag_s: 0.03, ..Default::default() };
    let (s, _) = go(&mut slow, &cfg);
    assert_eq!(s.steps, 10);
    assert!(s.overruns >= 1, "{s:?}");
    assert!(s.rtf < 0.6, "rtf {}", s.rtf);
}
