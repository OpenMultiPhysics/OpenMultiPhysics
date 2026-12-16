//! A PI controller written as a WebAssembly user-code module (`builtin:pi`, WAT text) against the native
//! gain-scheduled PID of the control palette (`ctl_pid_gs`, constant gains, no derivative term, no bias), and the
//! example `ctl_wasm_pi_thermal` against the analytic second-order closed-loop response.
//!
//! Both controllers run the same discrete algorithm (backward-looking integral with clamping anti-windup), so the
//! module reproduces the native block sample for sample, inside and outside saturation. The example must be
//! registered in `omp/src/demos/mod.rs` (`ctl_wasm_pi_thermal`) and the `ctl_wasm` block in `control_blocks.rs`.

use crate::common::*;
use omp::control_blocks::GainScheduledPid;
use omp::control_blocks::TableAsset;
use omp::usercode::{CtlWasmBlock, Limits};
use std::collections::BTreeMap;

/// Closed loop of a thermal mass (C, G, T_amb) with a heater driven by `controller(t, sp, T) -> P`, explicit Euler.
fn closed_loop(mut controller: impl FnMut(f64, f64, f64) -> f64, steps: usize, dt: f64) -> Vec<f64> {
    let (c, g, t_amb, sp) = (1000.0, 10.0, 293.15, 313.15);
    let mut temp = t_amb;
    let mut us = Vec::with_capacity(steps);
    for k in 0..steps {
        let t = k as f64 * dt;
        let u = controller(t, sp, temp);
        us.push(u);
        temp += dt * (u - g * (temp - t_amb)) / c;
    }
    us
}

fn compare(kp: f64, ki: f64, u_min: f64, u_max: f64) -> (f64, f64, f64) {
    let dt = 0.02;
    let steps = 30_000;
    let blk =
        CtlWasmBlock::new("builtin:pi", &format!("{kp}, {ki}, {u_min}, {u_max}"), 2, 1, &Limits::default()).unwrap();
    let mut pid =
        GainScheduledPid::new(vec![0.0, 1.0], vec![kp, kp], vec![ki, ki], vec![0.0, 0.0], 0.0, 0.0, u_min, u_max, true);
    let tables: BTreeMap<String, TableAsset> = BTreeMap::new();
    let wasm = closed_loop(|t, sp, temp| blk.step(t, dt, &[sp, temp])[0], steps, dt);
    let native = closed_loop(|_, sp, temp| pid.step(sp, temp, 0.0, dt, &tables), steps, dt);
    assert!(blk.take_error().is_none());
    let worst = wasm.iter().zip(&native).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let u_end = *wasm.last().unwrap();
    let u_peak = wasm.iter().cloned().fold(f64::MIN, f64::max);
    (worst, u_end, u_peak)
}

#[test]
fn wasm_pi_reproduces_the_native_pid_step_for_step() {
    let (worst, u_end, u_peak) = compare(40.0, 4.0, -5000.0, 5000.0);
    assert!(worst < 1e-9, "largest difference to the native PID {worst} W");
    // the loop works: the power starts at K_p * 20 K = 800 W, peaks near 1.06 kW while the integral builds up, and
    // settles at G * (T_sp - T_amb) = 200 W
    assert!((u_end - 200.0).abs() < 0.5, "settled power {u_end} W");
    assert!(u_peak > 800.0 && u_peak < 1100.0, "peak power {u_peak} W");
}

#[test]
fn wasm_pi_reproduces_the_native_pid_in_saturation_with_anti_windup() {
    // the limits 0 .. 500 W clip the first 40 s of the heat-up: the integral must be held while the output sits on a limit
    let (worst, u_end, u_peak) = compare(40.0, 4.0, 0.0, 500.0);
    assert!(worst < 1e-9, "largest difference to the native PID {worst} W");
    assert!((u_peak - 500.0).abs() < 1e-9, "the output reaches the limit: {u_peak} W");
    assert!((u_end - 200.0).abs() < 0.5, "settled power {u_end} W");
}

fn analytic(t: f64) -> f64 {
    let (c, g, ta, r, kp, ki): (f64, f64, f64, f64, f64, f64) = (1000.0, 10.0, 293.15, 20.0, 40.0, 4.0);
    let sigma = (kp + g) / (2.0 * c);
    let wd = (ki / c - sigma * sigma).sqrt();
    ta + r + (-sigma * t).exp() * (-r * (wd * t).cos() + (kp * r / c - sigma * r) / wd * (wd * t).sin())
}

#[test]
fn demo_follows_the_second_order_closed_loop_response() {
    let r = run(&demo_id("ctl_wasm_pi_thermal"), 0);
    let temp = channel(&r, "Plant", "temperature");
    let mut worst: f64 = 0.0;
    for (t, v) in r.time.iter().zip(&temp) {
        worst = worst.max((v - analytic(*t)).abs());
    }
    assert!(worst < 0.4, "largest deviation from the analytic response {worst} K (set-point step 20 K)");
    let peak = temp.iter().cloned().fold(0.0, f64::max) - 293.15;
    assert!(peak > 1.15 * 20.0, "an underdamped loop overshoots: peak {peak} K above ambient");
    assert!(
        (temp.last().unwrap() - 313.15).abs() < 0.01,
        "the integral action removes the error: {} K",
        temp.last().unwrap()
    );
    let u = last(&r, "HeaterPi", "out1");
    assert!((u - 200.0).abs() < 1.0, "the heater settles at G * 20 K = 200 W: {u} W");
}
