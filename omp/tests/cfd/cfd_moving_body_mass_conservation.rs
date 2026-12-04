//! Mass and momentum balance of a re-voxelized moving body in a closed box (2D lattice, FluidX3D helper driven
//! directly over its protocol): a cylinder of 16 cells across moves at 0.1 cells per LBM step (Re = 40) through fluid
//! at rest in a box that is periodic on all faces, re-voxelized every 1 and every 4 steps, over 18.75 diameters; and the
//! same cylinder crossing the periodic x faces of a smaller box 1.5 times (it is placed as its periodic images).
//!
//! BUDGET reports the fluid cells' mass and momentum and the lattice's "pool" (the fluid cells plus the distribution
//! functions on their way through solid cells, counted as reflected), which the re-placements keep exactly: measured
//! pool mass changes ≤ 0.002 (the body's cell count changes by whole cells, the swept volume at density 1 each) and pool
//! momentum = −Σ force impulse to 0.002 %. The fluid cells alone may differ by the DDFs inside the solid cells: measured
//! ≤ 0.002 mass per cell travelled and ≤ 0.7 % momentum. Before the conservative re-voxelization: −0.08 (revox 1) and
//! +0.14 (revox 4) mass per cell travelled and 5.5 % / 1.4 % momentum (it also lowered the drag of moving bodies by up to
//! 15 %); a body crossing a periodic face was cut off by the face and gained +1.3 mass per cell travelled.
//! Tolerances: pool mass 0.02 and pool momentum 1e-3 of the impulse (margins over the measured 0.002 and 2e-5), fluid
//! mass 0.01 per cell travelled and fluid momentum 1 % of the impulse (margins over the DDFs inside the solid cells,
//! measured 0.002 and 0.7 %). Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;
use omp::cfd::helper::{self, Helper};
use std::time::Duration;

const T: Duration = Duration::from_secs(60);

struct Balance {
    /// fluid-cell mass change per cell travelled
    dm_fluid: f64,
    /// fluid-cell momentum + force impulse, relative to the impulse
    dp_fluid: f64,
    /// pool mass change
    dm_pool: f64,
    /// pool momentum + force impulse, relative to the impulse
    dp_pool: f64,
}

fn balance(nx: u32, ny: u32, x0: f64, revox: u32, calls: u32) -> Balance {
    let (r, u) = (8.0f64, 0.1f64);
    let nu = u * 2.0 * r / (0.06 * 0.01 / 1.516e-5);
    let mut h = Helper::spawn("omp-fluidx3d-2d").unwrap();
    h.call("HELLO", None, T).unwrap();
    h.call(&format!("INIT {nx} {ny} 1 {nu:e} 0 0 0 0 0 -1"), None, T).unwrap();
    let poly: Vec<f32> = (0..96)
        .flat_map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / 96.0;
            [(r * a.cos()) as f32, (r * a.sin()) as f32]
        })
        .collect();
    h.send("OBJECT 1 poly 1", None).unwrap();
    h.call("POLY 96", Some(&poly), T).unwrap();
    h.call(&format!("POSE 1 {x0:e} {:e} 0.5 1 0 0 0 {:e} 0 0 0 0 0", 0.5 * ny as f64, -u), None, T).unwrap();
    h.call("START", None, T).unwrap();
    let b0 = cfd_budget(&mut h);
    let n = 8u32;
    let mut impulse = 0.0;
    for _ in 0..calls {
        let rep = h.call(&format!("STEP {n} {revox} 0"), None, T).unwrap();
        let f = rep.first("F").expect("F reply");
        impulse += f[1].parse::<f64>().unwrap() * n as f64;
    }
    let b1 = cfd_budget(&mut h);
    let travelled = u * (n * calls) as f64;
    Balance {
        dm_fluid: (b1[0] - b0[0]) / travelled,
        dp_fluid: (b1[1] - b0[1] + impulse) / impulse.abs(),
        dm_pool: b1[4] - b0[4],
        dp_pool: (b1[5] - b0[5] + impulse) / impulse.abs(),
    }
}

#[test]
fn moving_body_keeps_mass_and_momentum_in_a_closed_box() {
    if helper::locate("omp-fluidx3d-2d").is_none() || helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    // (label, nx, ny, start x, revox, STEP calls of 8 LBM steps)
    let cases = [("interior, revox 1", 480, 256, 432.0, 1, 375), ("interior, revox 4", 480, 256, 432.0, 4, 375), ("crossing a periodic face, revox 4", 160, 128, 30.0, 4, 300)];
    for (label, nx, ny, x0, revox, calls) in cases {
        let b = balance(nx, ny, x0, revox, calls);
        eprintln!("{label}: fluid mass {:+.5} per cell travelled, fluid momentum residual {:+.3} %, pool mass {:+.5}, pool momentum residual {:+.4} %", b.dm_fluid, 100.0 * b.dp_fluid, b.dm_pool, 100.0 * b.dp_pool);
        assert!(b.dm_pool.abs() < 0.02, "{label}: pool mass changed by {}", b.dm_pool);
        assert!(b.dp_pool.abs() < 1e-3, "{label}: pool momentum vs force impulse residual {}", b.dp_pool);
        assert!(b.dm_fluid.abs() < 0.01, "{label}: fluid mass changed by {} per cell travelled", b.dm_fluid);
        assert!(b.dp_fluid.abs() < 0.01, "{label}: fluid momentum vs force impulse residual {}", b.dp_fluid);
    }
}
