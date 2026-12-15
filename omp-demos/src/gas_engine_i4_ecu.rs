#![allow(unused_imports)]
use super::engine_kit::{self as ek, Engine};
use super::*;
use omp_core::model::{FnSpec, Project, Value};

/// Inline-four SI engine with drive-by-wire throttle, port fuel injection, spark plugs and an ECU:
/// idle → tip-in → rev → lift-off with deceleration fuel cut-off → idle.
/// The pipes use a coarse 50 mm grid (half the run time).
pub fn build() -> Project {
    let mut b = B::new(
        "Inline-four with ECU - throttle, port injection, spark plugs (tip-in and rev)",
        "2.0 L four-cylinder spark-ignition engine (86 × 86 mm, compression ratio 10.5, firing order 1-3-4-2) on methane, controlled by an engine control unit. Intake: air → filter pipe → 55 mm drive-by-wire throttle body → 2.5 L plenum (MAP sensor) → four 0.3 m runners, each with a port fuel injector (4 g/s, wall film X = 0.25, τ = 80 ms) ending its pulse on closed valves at 300° (exhaust stroke). Each cylinder has a spark plug; combustion starts after the ignition delay and burns by a Wiebe law whose duration follows mixture and speed (knock integral of the end gas reported). The ECU runs speed-density fueling at λ = 1 with closed-loop λ trim from the downpipe sensor, a speed / load spark-advance map, idle-speed PI control (850 rpm), a 6500 rpm rev limiter and deceleration fuel cut-off. Pedal: idle, 0.25 s tip-in to 70 %, held, lift-off at 0.85 s, then idle again until 5.5 s: the speed falls through the fuel cut (the idle control opens the throttle as the speed nears the target and the fuel returns early enough for the measured deceleration) and returns to the 850 rpm target. Exhaust: four primaries → 4-into-1 collector → downpipe → muffler → tail pipe, with a microphone 0.5 m from the mouth (listen in the Audio tab; the engine speed, MAP, spark advance, fuel per cycle and λ are ECU channels). The crank drives a 0.2 kg·m² flywheel against a 20 N·m dynamometer (plus engine friction). The first cycles misfire (the runners start filled with air). The λ channel reads very lean during and after the fuel cut, because its sensor sees the air pumped through the engine: the closed loop waits until the exhaust is burned gas again, and at 5.5 s the engine idles at about 840 rpm (target 850; the lowest speed after the cut is about 690 rpm) with λ = 1.0 ± 0.05.",
    );
    let eng = Engine { bore: 0.086, stroke: 0.086, rod: 0.145, cr: 10.5, valves: [(0.032, 0.009), (0.028, 0.0085)], runner: (0.3, 0.034), primary: (0.4, 0.032), inj_rate: 4e-3, fuel: "CH4", burn_dur: 42.0 };
    let (thr, plen) = ek::intake(&mut b, 60.0, 660.0, 0.055, 2.5e-3);
    let pedal = FnSpec::Table { pts: vec![[0.0, 0.0], [0.25, 0.0], [0.35, 70.0], [0.85, 70.0], [0.9, 0.0], [5.5, 0.0]] };
    let ecu = ek::ecu(&mut b, 520.0, 120.0, thr, plen, pedal, &[("idle_base", n(2.8)), ("cl_gain", n(1.5))]);
    let shaft = ek::flywheel(&mut b, 900.0, 1500.0, 0.2, 900.0, FnSpec::Const { v: -20.0 });
    // crank offsets for the firing order 1-3-4-2
    let mut prim = vec![];
    for (k, ph) in [0.0, 180.0, 540.0, 360.0].iter().enumerate() {
        let (_, p) = ek::cylinder(&mut b, &eng, k + 1, *ph, 560.0, 180.0 + 320.0 * k as f32, plen, ecu, Some(shaft));
        prim.push(p);
    }
    ek::exhaust(&mut b, "", 1100.0, 660.0, &prim, Some(ecu), 0.048, eng.fuel);
    ek::finish(&mut b, 5.5, 2e-4);
    // coarse pipe grid; the manifold starts at its idle pressure
    for c in b.p.components.iter_mut() {
        if c.kind == "gas_pipe" {
            c.params.insert("dx".into(), n(0.05));
        }
        if c.name == "Plenum" || c.name.starts_with("Runner") {
            c.params.insert("p0".into(), n(0.3e5));
        }
    }
    b.p
}
