#![allow(unused_imports)]
use super::engine_kit::{self as ek, Engine};
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// A running single-cylinder engine exhausting through a hot exhaust line: downpipe, muffler,
/// Helmholtz and quarter-wave side branches, tail pipe and a microphone.
pub fn build() -> Project {
    let mut b = B::new(
        "Exhaust system - muffler, resonator, tail pipe noise",
        "A running 0.5 L single-cylinder spark-ignition engine (86 × 86 mm, compression ratio 10.5, methane, port fuel injection and a spark plug under ECU control, part throttle: pedal 15 % on a 30 mm throttle body) drives the exhaust line with its real blowdown pulses — burned gas at 800–1100 K from the combustion, not an idealized source: 40 mm downpipe (0.6 m, λ sensor) → expansion chamber muffler (140 mm × 0.35 m) → 0.35 m mid pipe → a Helmholtz resonator (5 L cavity, 60 mm × 30 mm neck with its end corrections, ≈ 105 Hz in hot gas) → 0.25 m mid pipe → a quarter-wave resonator (0.32 m, ≈ 400 Hz and odd multiples) → 0.8 m tail pipe → atmosphere, with a microphone 0.5 m from the mouth. The crank drives a 0.15 kg·m² flywheel against a 10 N·m dynamometer (plus Chen–Flynn engine friction) near 3000 rpm (firing frequency 25 Hz, so the radiated spectrum is a comb of engine orders shaped by the muffler and resonators: compare the FFT of the microphone, the x–t diagrams of the pipes in the Flow tab, and listen in the Audio tab). For the plane-wave transmission loss of a muffler see the 'Expansion chamber muffler' example.",
    );
    let eng = Engine { bore: 0.086, stroke: 0.086, rod: 0.145, cr: 10.5, valves: [(0.032, 0.009), (0.028, 0.0085)], runner: (0.3, 0.036), primary: (0.4, 0.034), inj_rate: 4e-3, fuel: "CH4", burn_dur: 42.0 };
    let (thr, plen) = ek::intake(&mut b, 60.0, 300.0, 0.03, 1.5e-3);
    let ecu = ek::ecu(&mut b, 520.0, 80.0, thr, plen, FnSpec::Const { v: 15.0 }, &[("cl_start", n(0.1))]);
    let shaft = ek::flywheel(&mut b, 760.0, 560.0, 0.15, 3000.0, FnSpec::Const { v: -10.0 });
    let (_, prim) = ek::cylinder(&mut b, &eng, 1, 0.0, 560.0, 300.0, plen, ecu, Some(shaft));
    let hot = |t: f64| -> Vec<(&str, Value)> { vec![("T0", n(t)), ("comp", ch("Burned fuel–air mixture")), ("fuel", txt("CH4")), ("phi", n(1.0))] };
    let pipe = |b: &mut B, name: &str, x: f32, y: f32, len: f64, t: f64| -> u32 {
        let mut p: Vec<(&str, Value)> = vec![("length", n(len)), ("d_a", n(0.04)), ("d_b", n(0.04)), ("dx", n(0.02))];
        p.extend(hot(t));
        b.add("gas_pipe", name, x, y, &p)
    };
    let dp = pipe(&mut b, "Downpipe", 1040.0, 300.0, 0.6, 850.0);
    let mu = b.add("gas_muffler", "Muffler", 1180.0, 300.0, &[("length", n(0.35)), ("d", n(0.14)), ("dx", n(0.01)), ("T0", n(750.0))]);
    let m1 = pipe(&mut b, "Mid1", 1320.0, 300.0, 0.35, 700.0);
    let hz = b.add("gas_helmholtz", "Resonator", 1380.0, 450.0, &[("v", n(5e-3)), ("neck_l", n(0.06)), ("neck_d", n(0.03)), ("ncells", i(6)), ("T0", n(650.0))]);
    let m2 = pipe(&mut b, "Mid2", 1460.0, 300.0, 0.25, 650.0);
    let qw = b.add("gas_quarter_wave", "QuarterWave", 1520.0, 450.0, &[("length", n(0.32)), ("d", n(0.03)), ("dx", n(0.01)), ("T0", n(650.0))]);
    let tail = pipe(&mut b, "Tail", 1620.0, 300.0, 0.8, 600.0);
    let amb = b.add("gas_ambient", "Atmosphere", 1760.0, 300.0, &[]);
    let mic = b.add("gas_mic", "Mic", 1760.0, 450.0, &[("r", n(0.5))]);
    b.con(prim, "b", dp, "a");
    b.con(ecu, "lambda", dp, "a");
    b.con(dp, "b", mu, "in");
    b.con(mu, "out", m1, "a");
    b.con(m1, "b", m2, "a");
    b.con(hz, "node", m1, "b");
    b.con(m2, "b", tail, "a");
    b.con(qw, "node", m2, "b");
    b.con(tail, "b", amb, "node");
    b.con(mic, "node", amb, "node");
    ek::finish(&mut b, 0.6, 1e-4);
    b.p
}
