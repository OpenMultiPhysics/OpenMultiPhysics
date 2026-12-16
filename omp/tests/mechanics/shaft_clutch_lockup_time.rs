//! Lock-up of a friction clutch (example `shaft_clutch_lockup`): an engine inertia J₁ = 0.5 kg·m² at ω₀ = 100 rad/s
//! meets a resting load J₂ = 0.25 kg·m² through a clutch of capacity T_max = 20 N·m engaged at t = 0.1 s (1 ms ramp).
//! While it slips the clutch carries ±T_max, so the slip speed falls at T_max·(1/J₁ + 1/J₂) = 120 rad/s² and the clutch
//! locks at t = 0.1 + 100/120 = 0.933 s (the 1 ms engagement ramp delays it by about 0.5 ms), after which both inertias
//! turn at J₁ω₀/(J₁ + J₂) = 66.67 rad/s. Energy dissipated ½·J₁J₂/(J₁ + J₂)·ω₀² = 833.3 J. Tolerances: lock-up time to
//! 6 ms (three output intervals of 2 ms: the lock-up is detected from the sampled slip speed), speeds to 1e-3 (they are
//! exact in the locked state), energy to 1 % (rectangle sum over the 2 ms output samples of a power that drops to zero
//! at lock-up).

use crate::common::*;

#[test]
fn clutch_locks_up_at_the_analytic_time() {
    let p = demo_id("shaft_clutch_lockup");
    let r = run(&p, 0);
    let (j1, j2, w0, tmax, t_eng) = (0.5, 0.25, 100.0, 20.0, 0.1);
    let alpha = tmax * (1.0 / j1 + 1.0 / j2);
    let t_lock = t_eng + w0 / alpha;
    let slip = channel(&r, "Clutch", "slip speed");
    let k =
        (0..r.time.len()).find(|&k| r.time[k] > t_eng + 0.05 && slip[k].abs() < 0.01).expect("the clutch never locks");
    close(r.time[k], t_lock, 6e-3, "lock-up time");
    // phase of slip: the engine decelerates at T_max/J1, the load accelerates at T_max/J2
    let t_mid = t_eng + 0.4;
    let km = (0..r.time.len()).find(|&k| r.time[k] >= t_mid).unwrap();
    let we = channel(&r, "Engine", "speed");
    let wl = channel(&r, "Load", "speed");
    close(we[km], w0 - tmax / j1 * (r.time[km] - t_eng), 0.5, "engine speed while slipping");
    close(wl[km], tmax / j2 * (r.time[km] - t_eng), 0.5, "load speed while slipping");
    let w_lock = j1 * w0 / (j1 + j2);
    assert_rel_close(*we.last().unwrap(), w_lock, 1e-3, "engine speed after lock-up");
    assert_rel_close(*wl.last().unwrap(), w_lock, 1e-3, "load speed after lock-up");
    let pw = channel(&r, "Clutch", "dissipated power");
    let e: f64 = (1..r.time.len()).map(|k| 0.5 * (pw[k] + pw[k - 1]) * (r.time[k] - r.time[k - 1])).sum();
    let e_th = 0.5 * j1 * j2 / (j1 + j2) * w0 * w0;
    assert_rel_close(e, e_th, 0.01, "energy dissipated in the clutch");
}
