//! Measured sensor frames reach the assimilation filter. A scalar Kalman filter per measured channel (state x, variance p,
//! no process noise): after predict, update with y of variance r gives K = p / (p + r), x += K (y - x), p *= 1 - K. With
//! p0 = 1, x0 = 0, r = 0.01, y = 1.5: K = 1 / 1.01, x = 1.5 / 1.01 = 1.485148. The unmeasured channel must receive an
//! infinite variance (no information) and stay at 0; the estimates are appended to every data frame.

use crate::plants::{Lag, data_frames};
use omp::stream::assim::{Assimilate, Assimilator, Filter};
use omp::stream::codec::encode_binary;
use omp::stream::{ChannelInfo, Format, Frame, Kind, Packet, StreamConfig, Transport, loopback_pair, run};
use std::sync::atomic::AtomicBool;

struct Kf {
    x: Vec<f64>,
    p: Vec<f64>,
    predicts: u32,
    last_r: Vec<f64>,
}

impl Filter for Kf {
    fn predict(&mut self, _dt: f64) {
        self.predicts += 1;
    }
    fn update(&mut self, y: &[f64], r: &[f64]) {
        self.last_r = r.to_vec();
        for i in 0..y.len() {
            if r[i].is_finite() {
                let k = self.p[i] / (self.p[i] + r[i]);
                self.x[i] += k * (y[i] - self.x[i]);
                self.p[i] *= 1.0 - k;
            }
        }
    }
}

#[test]
fn measurement_frames_drive_filter_updates_with_infinite_variance_for_unmeasured_channels() {
    let (mut model_end, mut client) = loopback_pair();
    let var = encode_binary(&Frame::indexed(Kind::MeasVar, 1, 0.0, vec![0], vec![0.01])).unwrap();
    let meas = encode_binary(&Frame::indexed(Kind::Meas, 2, 0.0, vec![0], vec![1.5])).unwrap();
    // a measurement of a channel the filter does not use is rejected
    let stray = encode_binary(&Frame::indexed(Kind::Meas, 3, 0.0, vec![7], vec![1.0])).unwrap();
    for b in [var, meas, stray] {
        client.publish(&Packet::data("omp/meas", b, false)).unwrap();
    }

    let kf = Kf { x: vec![0.0; 2], p: vec![1.0; 2], predicts: 0, last_r: vec![] };
    let mut assim = Assimilator::new(
        kf,
        vec![0, 1],
        vec![1.0, 1.0],
        vec![ChannelInfo::new("x", "-"), ChannelInfo::new("u", "-")],
        |f: &Kf| f.x.clone(),
    )
    .unwrap();
    let mut plant = Lag::new(0.05, 0.01);
    let cfg =
        StreamConfig { speed: 0.0, rate_hz: 100.0, t_end: Some(0.1), format: Format::Binary, ..Default::default() };
    let stop = AtomicBool::new(false);
    let stats = run(&mut plant, &mut model_end, &cfg, Some(&mut assim), &stop, &mut |_| {}).unwrap();

    assert_eq!(stats.steps, 10);
    assert_eq!(
        (stats.measurements_applied, stats.rejected),
        (2, 1),
        "variance + measurement applied, stray channel rejected"
    );
    assert_eq!(assim.updates(), 1, "one update for the one measurement");
    let kf = assim.filter();
    assert_eq!(kf.predicts, 10);
    assert_eq!(kf.last_r, vec![0.01, f64::INFINITY]);
    let exact = 1.5 / 1.01;
    assert!((kf.x[0] - exact).abs() < 1e-12 && kf.x[1] == 0.0, "{:?}", kf.x);

    let mut got = Vec::new();
    client.poll(&mut got).unwrap();
    let last = data_frames(&got).pop().unwrap();
    assert_eq!(last.values.len(), 4, "2 plant outputs + 2 estimates");
    assert!((last.values[2] - exact).abs() < 1e-12);
    let hello: omp::stream::Message =
        omp::stream::codec::decode_json(std::str::from_utf8(&got[0].payload).unwrap()).unwrap();
    match hello {
        omp::stream::Message::Hello(h) => assert_eq!(h.outputs.last().unwrap().name, "est | u"),
        other => panic!("{other:?}"),
    }
}
