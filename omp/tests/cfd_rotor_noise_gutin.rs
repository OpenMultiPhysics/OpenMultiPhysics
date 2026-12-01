//! Tonal rotor noise of the propeller example (10 × 4.5 in, two blades, 6000 rpm, actuator disk). The rotor's own
//! Gutin channel must equal Gutin's formula evaluated with the thrust and torque the run reports; the blade-element
//! FW-H model (loading + thickness, near field, rigid floor) must stay within a few dB of it at the first blade passing
//! harmonic (prototype: +0.7 dB free field, +0.9 dB with the floor 1 m below), fall steeply with the harmonic number
//! (tip Mach 0.23) and the static measures must be consistent: propulsive efficiency 0 at J = 0, power loading T/P.
//! Skipped without the FluidX3D helper or an OpenCL device.

mod common;
use common::*;

#[test]
fn rotor_noise_matches_gutin() {
    if omp::cfd::helper::locate("omp-fluidx3d-3d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut p = demo_id("cfd_propeller");
    let dom = p.components.iter().find(|c| c.kind == "cfd_domain").unwrap().id;
    p.set(dom, "frame_px", i(32));
    p.study.t_end = 0.12;
    let r = run(&p, 0);
    let t = last(&r, "Prop", "thrust");
    let q = last(&r, "Prop", "torque");
    let power = last(&r, "Prop", "power");
    let w = 6000.0 * std::f64::consts::PI / 30.0;
    // Gutin, 1 m, 100° from the thrust axis, loads at 0.8 R
    let g = omp::cfd::acoustic::gutin(2, w, 0.127, t, q, 1.0, 100f64.to_radians(), 343.0, 2);
    let gutin1 = last(&r, "Prop", "SPL BPF1 Gutin (far field, free)");
    assert!((gutin1 - omp::cfd::acoustic::spl(g[0])).abs() < 0.05, "Gutin channel {gutin1} dB vs {} dB", omp::cfd::acoustic::spl(g[0]));
    // T = 2.8 N, Q = 0.032 N·m give 57.6 dB
    assert!((55.0..60.0).contains(&gutin1), "Gutin BPF1 {gutin1} dB");
    let bpf1 = last(&r, "Prop", "SPL BPF1");
    let bpf2 = last(&r, "Prop", "SPL BPF2");
    assert!((bpf1 - gutin1).abs() < 3.0, "blade element model {bpf1} dB vs Gutin {gutin1} dB");
    assert!(bpf1 - bpf2 > 12.0, "harmonics fall slowly: {bpf1} dB, {bpf2} dB");
    assert!((last(&r, "Prop", "tonal OASPL") - bpf1).abs() < 0.5);
    // static thrust: η = T·V/P = 0 by definition, power loading T/P
    assert!(last(&r, "Prop", "propulsive efficiency").abs() < 1e-3);
    assert!(rel(last(&r, "Prop", "power loading"), t / power) < 1e-6);
}
