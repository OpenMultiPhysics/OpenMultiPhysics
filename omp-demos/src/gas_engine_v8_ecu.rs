#![allow(unused_imports)]
use super::engine_kit::{self as ek, Engine};
use super::*;
use omp_core::model::{FnSpec, Project, Value};

/// Cross-plane V8 with an ECU, two exhaust banks and a throttle blip: the uneven firing of each
/// bank gives the V8 burble.
pub fn build() -> Project {
    let mut b = B::new(
        "Cross-plane V8 with ECU - dual exhaust burble and throttle blip",
        "5.7 L 90° V8 (101.6 × 88.4 mm, compression ratio 10, cross-plane crank, firing order 1-8-4-3-6-5-7-2 every 90°) on methane with an engine control unit: 75 mm drive-by-wire throttle body, 5 L plenum, port fuel injectors (8 g/s) and spark plugs on all eight cylinders, speed-density fueling with closed-loop λ (left bank sensor), spark map, idle control at 700 rpm. Each bank (left 1-3-5-7, right 2-4-6-8) has its own 4-into-1 collector, muffler and tail pipe with a microphone. Within a bank the cylinders fire 90° / 180° / 270° apart — the uneven pulse train of each tail pipe is the characteristic V8 burble, and a blip of the pedal (0.3–0.55 s) revs it up, and the idle control brings it back to 700 rpm after the deceleration fuel cut. The crank drives a 0.35 kg·m² flywheel against a 25 N·m dynamometer (plus engine friction). The first cycles misfire (the runners start filled with air). The λ channel (left bank sensor) reads very lean during and after the fuel cut, because the sensor sees the air pumped through the engine; the closed loop waits until the exhaust is burned gas again, and at 3 s the engine idles at about 690 rpm (target 700; it drops to about 530 rpm after the cut) with λ ≈ 0.95 (the closed-loop trim is still unwinding the blip).",
    );
    let eng = Engine { bore: 0.1016, stroke: 0.0884, rod: 0.145, cr: 10.0, valves: [(0.050, 0.012), (0.040, 0.011)], runner: (0.35, 0.045), primary: (0.45, 0.040), inj_rate: 8e-3, fuel: "CH4", burn_dur: 45.0 };
    let (thr, plen) = ek::intake(&mut b, 60.0, 1320.0, 0.075, 5e-3);
    let pedal = FnSpec::Table { pts: vec![[0.0, 0.0], [0.3, 0.0], [0.35, 55.0], [0.5, 55.0], [0.55, 0.0], [3.0, 0.0]] };
    // the VE table is that of the big-valve V8 at idle and part load
    let ve = FnSpec::Table { pts: vec![[800.0, 0.88], [1500.0, 0.88], [2000.0, 0.85], [4000.0, 0.92], [6500.0, 0.87]] };
    let ecu = ek::ecu(&mut b, 520.0, 120.0, thr, plen, pedal, &[("idle_rpm", n(700.0)), ("idle_base", n(3.0)), ("ve", f(ve))]);
    let shaft = ek::flywheel(&mut b, 900.0, 2900.0, 0.35, 750.0, FnSpec::Const { v: -25.0 });
    // firing angles of cylinders 1..8 (order 1-8-4-3-6-5-7-2)
    let fire: [f64; 8] = [0.0, 630.0, 270.0, 180.0, 450.0, 360.0, 540.0, 90.0];
    let (mut left, mut right) = (vec![], vec![]);
    // a cylinder is at firing TDC when the crank angle is −(its offset): offset = −(firing angle)
    for (k, ph) in fire.iter().map(|a| (720.0 - a) % 720.0).enumerate() {
        let ph = &ph;
        let n_ = k + 1;
        let bank_right = n_ % 2 == 0;
        let row = (k / 2) as f32;
        let y = if bank_right { 1500.0 + 320.0 * row } else { 180.0 + 320.0 * row };
        let (_, p) = ek::cylinder(&mut b, &eng, n_, *ph, 560.0, y, plen, ecu, Some(shaft));
        if bank_right { right.push(p) } else { left.push(p) }
    }
    ek::exhaust(&mut b, "L", 1100.0, 660.0, &left, Some(ecu), 0.055, eng.fuel);
    ek::exhaust(&mut b, "R", 1100.0, 1980.0, &right, None, 0.055, eng.fuel);
    ek::finish(&mut b, 3.0, 5e-4);
    // coarse pipe grid (half the run time); the manifold starts at its idle pressure
    for c in b.p.components.iter_mut() {
        if c.kind == "gas_pipe" {
            c.params.insert("dx".into(), n(0.05));
        }
        if c.kind == "gas_muffler" {
            c.params.insert("dx".into(), n(0.025));
        }
        if c.name == "Plenum" || c.name.starts_with("Runner") {
            c.params.insert("p0".into(), n(0.3e5));
        }
    }
    b.p
}
