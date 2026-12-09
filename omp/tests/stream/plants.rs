//! Synthetic plant: first-order lag x' = (u - x) / tau with the exact zero-order-hold step
//! x(t + dt) = u + (x(t) - u) exp(-dt / tau). Output `[x, u]`, input `[u]`.

use omp::stream::{ChannelInfo, Plant};
use std::time::Duration;

pub struct Lag {
    pub tau: f64,
    pub dt: f64,
    pub x: f64,
    pub u: f64,
    pub k: u64,
    /// extra wall time spent in every step (to provoke overruns)
    pub work: Duration,
}

impl Lag {
    pub fn new(tau: f64, dt: f64) -> Lag {
        Lag { tau, dt, x: 0.0, u: 0.0, k: 0, work: Duration::ZERO }
    }
}

impl Plant for Lag {
    fn dt(&self) -> f64 {
        self.dt
    }
    fn time(&mut self) -> f64 {
        self.k as f64 * self.dt
    }
    fn inputs(&self) -> Vec<ChannelInfo> {
        vec![ChannelInfo { name: "u".into(), unit: "-".into(), min: Some(-10.0), max: Some(10.0) }]
    }
    fn outputs(&self) -> Vec<ChannelInfo> {
        vec![ChannelInfo::new("x", "-"), ChannelInfo::new("u", "-")]
    }
    fn set_input(&mut self, i: usize, value: f64) -> Result<(), String> {
        if i != 0 {
            return Err(format!("no input {i}"));
        }
        if !value.is_finite() {
            return Err("not finite".into());
        }
        self.u = value.clamp(-10.0, 10.0);
        Ok(())
    }
    fn step(&mut self) -> Result<(), String> {
        self.x = self.u + (self.x - self.u) * (-self.dt / self.tau).exp();
        self.k += 1;
        if !self.work.is_zero() {
            std::thread::sleep(self.work);
        }
        Ok(())
    }
    fn sample(&mut self) -> Vec<f64> {
        vec![self.x, self.u]
    }
    fn reset(&mut self) -> Result<(), String> {
        self.x = 0.0;
        self.u = 0.0;
        self.k = 0;
        Ok(())
    }
}

/// Frames of kind data decoded from the packets a transport end received.
pub fn data_frames(packets: &[omp::stream::Packet]) -> Vec<omp::stream::Frame> {
    packets
        .iter()
        .filter(|p| p.kind == omp::stream::PacketKind::Data)
        .filter_map(|p| match omp::stream::codec::decode_any(&p.payload) {
            Ok(omp::stream::Message::Frame(f)) if f.kind == omp::stream::Kind::Data => Some(f),
            _ => None,
        })
        .collect()
}
