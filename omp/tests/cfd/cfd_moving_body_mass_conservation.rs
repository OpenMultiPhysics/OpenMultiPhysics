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
//!
//! A body that overlaps a no-slip wall face while it moves along it must leave the wall intact (the voxelizer turns the
//! wall cells it covers into its own cells and the cells it leaves into fluid; before, the body below left 120 holes in
//! the wall, one per column it passed: 818 → 698 solid cells; now 818 → 818). Skipped without the FluidX3D helper or an OpenCL device.

use omp::cfd::helper::{self, Helper};
use std::time::Duration;

const T: Duration = Duration::from_secs(60);

fn budget(h: &mut Helper) -> Vec<f64> {
    let r = h.call("BUDGET", None, T).unwrap();
    let b = r.first("BUDGET").expect("BUDGET reply");
    assert!(b.len() >= 6, "BUDGET without the pool (rebuild the helpers): {b:?}");
    b.iter().map(|x| x.parse().unwrap()).collect()
}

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
    let b0 = budget(&mut h);
    let n = 8u32;
    let mut impulse = 0.0;
    for _ in 0..calls {
        let rep = h.call(&format!("STEP {n} {revox} 0"), None, T).unwrap();
        let f = rep.first("F").expect("F reply");
        impulse += f[1].parse::<f64>().unwrap() * n as f64;
    }
    let b1 = budget(&mut h);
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

#[test]
fn moving_body_along_a_wall_leaves_the_wall_intact() {
    if helper::locate("omp-fluidx3d-2d").is_none() || helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let (nx, ny, r, u) = (200u32, 128u32, 8.0f64, 0.1f64);
    let nu = u * 2.0 * r / (0.06 * 0.01 / 1.516e-5);
    let mut h = Helper::spawn("omp-fluidx3d-2d").unwrap();
    h.call("HELLO", None, T).unwrap();
    h.call(&format!("INIT {nx} {ny} 1 {nu:e} 0 0 0 0 0 -1"), None, T).unwrap();
    for f in ["x0", "x1", "y0", "y1"] {
        h.call(&format!("BOUNDARY {f} wall 0 0 0 1 1"), None, T).unwrap();
    }
    h.call(&format!("SLICE z 0 {nx} {ny}"), None, T).unwrap();
    let poly: Vec<f32> = (0..96)
        .flat_map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / 96.0;
            [(r * a.cos()) as f32, (r * a.sin()) as f32]
        })
        .collect();
    h.send("OBJECT 1 poly 1", None).unwrap();
    h.call("POLY 96", Some(&poly), T).unwrap();
    // the cylinder (y 5 ± 8) overlaps the wall layer y = 0 and moves along it
    h.call(&format!("POSE 1 160 5 0.5 1 0 0 0 {:e} 0 0 0 0 0", -u), None, T).unwrap();
    h.call("START", None, T).unwrap();
    let solid = |h: &mut Helper| -> f64 {
        let rep = h.call("STEP 0 4 1", None, T).unwrap();
        let v = helper::f32s(rep.payload.as_ref().expect("FIELD payload"));
        let n = (nx * ny) as usize;
        v[5 * n..6 * n].iter().map(|x| *x as f64).sum()
    };
    let walls = (2 * nx + 2 * ny - 4) as f64;
    let s0 = solid(&mut h);
    assert!(s0 > walls, "the body is not placed: {s0} solid cells");
    for _ in 0..150 {
        h.call("STEP 8 4 0", None, T).unwrap();
    }
    // the body moved 120 cells: it is still inside the box, its cells and the wall cells
    let s1 = solid(&mut h);
    let body = s0 - walls;
    eprintln!("solid cells {s0} → {s1} (walls {walls}, body {body})");
    assert!((s1 - s0).abs() < 0.1 * body, "solid cells {s0} → {s1}: the wall lost cells or the body changed");
}

/// Heat of a closed periodic box (2D thermal lattice) through which an adiabatic cylinder moves: it first heats the
/// fluid around it as a fixed-temperature wall (TWALL 1.5, 1500 steps at rest), is then switched to adiabatic and moves
/// 20 cells per 200 steps across the warm fluid and through the periodic x faces. The heat pool (temperature of the fluid
/// cells plus the temperature DDFs on their way through solid cells) must stay (measured +0.003 of 26 000), the fluid
/// cells' heat Σ(T − 1) change only by the DDFs inside the solid cells (measured +0.4 % of the 596 the wall gave), and
/// the temperature must stay between the fluid's 1 and the wall's 1.5 (measured 0.98 … 1.11). Without the moving-wall
/// term of the temperature DDFs the temperature field of a body moving through fluid at a uniform temperature grew
/// without bound.
#[test]
fn adiabatic_moving_body_keeps_the_heat_in_a_closed_box() {
    if helper::locate("omp-fluidx3d-2d-thermal").is_none() || helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let (nx, ny, r, u) = (200u32, 128u32, 8.0f64, 0.1f64);
    let mut h = Helper::spawn("omp-fluidx3d-2d-thermal").unwrap();
    h.call("HELLO", None, T).unwrap();
    h.call(&format!("INIT {nx} {ny} 1 4e-2 0 0 0 0.2 0 -1"), None, T).unwrap();
    h.call(&format!("SLICE z 0 {nx} {ny}"), None, T).unwrap();
    let poly: Vec<f32> = (0..96)
        .flat_map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / 96.0;
            [(r * a.cos()) as f32, (r * a.sin()) as f32]
        })
        .collect();
    h.send("OBJECT 2 poly 2", None).unwrap();
    h.call("POLY 96", Some(&poly), T).unwrap();
    h.call("POSE 2 170 64 0.5 1 0 0 0 0 0 0 0 0 0", None, T).unwrap();
    h.call("TWALL 2 1.5", None, T).unwrap();
    h.call("START", None, T).unwrap();
    h.call("STEP 1500 4 0", None, T).unwrap();
    h.call("TWALL 2 -1", None, T).unwrap();
    let b0 = budget(&mut h);
    assert!(b0.len() >= 10, "BUDGET without the heat (rebuild the helpers): {b0:?}");
    let fluid_cells = |h: &mut Helper| -> (f64, f64, f64) {
        let rep = h.call("STEP 0 4 1", None, T).unwrap();
        let v = helper::f32s(rep.payload.as_ref().expect("FIELD payload"));
        let n = (nx * ny) as usize;
        let (t, s) = (&v[4 * n..5 * n], &v[5 * n..6 * n]);
        let fluid: Vec<f64> = t.iter().zip(s).filter(|(_, s)| **s < 0.5).map(|(t, _)| *t as f64).collect();
        (fluid.iter().map(|t| t - 1.0).sum(), fluid.iter().cloned().fold(f64::MAX, f64::min), fluid.iter().cloned().fold(f64::MIN, f64::max))
    };
    let (e0, _, _) = fluid_cells(&mut h);
    h.call(&format!("POSE 2 170 64 0.5 1 0 0 0 {:e} 0 0 0 0 0", -u), None, T).unwrap();
    for _ in 0..250 {
        h.call("STEP 8 4 0", None, T).unwrap();
    }
    let b1 = budget(&mut h);
    let (e1, tmin, tmax) = fluid_cells(&mut h);
    eprintln!("heat pool {:+.4}, fluid heat {e0:.3} → {e1:.3}, T {tmin:.4} … {tmax:.4}", b1[9] - b0[9]);
    assert!(e0 > 100.0, "the wall did not heat the fluid: {e0}");
    assert!((b1[9] - b0[9]).abs() < 0.05, "heat pool changed by {}", b1[9] - b0[9]);
    assert!((e1 - e0).abs() < 0.02 * e0, "fluid heat {e0} → {e1}");
    assert!(tmin > 0.95 && tmax < 1.5, "temperature {tmin} … {tmax} outside the fluid's 1 and the wall's 1.5");
}

/// Five moving bodies in one closed periodic box; bodies 1 and 5 share a marker (FluidX3D's voxelizer keeps 4 markers
/// apart and releases the cells of the marker whose velocity matches) and a velocity, and their bounding boxes overlap
/// (centers 12 cells apart in x and y, the circles do not touch). The helper owns every solid cell per object, so no body
/// releases or counts another one's cells: the solid cells equal, at every sample, the staircase of the five circles at
/// their current positions (cells whose center is inside the 96-gon, with the helper's vertex jitter): measured exactly
/// (0 cells off; 1002 … 1040 cells as the staircases change with the sub-cell positions), pool mass −0.0004, pool
/// momentum −Σ force impulse to 0.0014 %. Before: 24 cells missing at the start (the second body released corner cells of
/// the first) and a +61 % momentum residual (the overlapping bodies counted each other's boundary cells).
#[test]
fn five_moving_bodies_sharing_a_marker_keep_their_cells() {
    if helper::locate("omp-fluidx3d-2d").is_none() || helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let (nx, ny, r) = (480u32, 256u32, 8.0f64);
    let mut h = Helper::spawn("omp-fluidx3d-2d").unwrap();
    h.call("HELLO", None, T).unwrap();
    h.call(&format!("INIT {nx} {ny} 1 4e-2 0 0 0 0 0 -1"), None, T).unwrap();
    h.call(&format!("SLICE z 0 {nx} {ny}"), None, T).unwrap();
    let poly: Vec<f32> = (0..96)
        .flat_map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / 96.0;
            [(r * a.cos()) as f32, (r * a.sin()) as f32]
        })
        .collect();
    // (id, x, y, velocity x): marker = id % 4 as OpenMultiPhysics assigns it
    let bodies = [(1, 400.0, 120.0, -0.1), (5, 412.0, 132.0, -0.1), (2, 300.0, 60.0, -0.08), (3, 100.0, 200.0, 0.05), (4, 250.0, 30.0, -0.1)];
    for (id, x, y, u) in bodies {
        h.send(&format!("OBJECT {id} poly {}", id % 4), None).unwrap();
        h.call("POLY 96", Some(&poly), T).unwrap();
        h.call(&format!("POSE {id} {x:e} {y:e} 0.5 1 0 0 0 {u:e} 0 0 0 0 0"), None, T).unwrap();
    }
    h.call("START", None, T).unwrap();
    let solid = |h: &mut Helper| -> f64 {
        let rep = h.call("STEP 0 4 1", None, T).unwrap();
        let v = helper::f32s(rep.payload.as_ref().expect("FIELD payload"));
        let n = (nx * ny) as usize;
        v[5 * n..6 * n].iter().map(|x| *x as f64).sum()
    };
    // the staircase of the five circles at time step t: cells whose center is inside the polygon (as the helper
    // voxelizes it: the float32 vertices, shifted by its jitter of the mesh vertices)
    let (jx, jy) = (0.00314159f64, 0.00271828f64);
    let pv: Vec<(f64, f64)> = poly.chunks(2).map(|c| (c[0] as f64 + jx, c[1] as f64 + jy)).collect();
    let staircase = |t: f64| -> f64 {
        let mut cells = 0usize;
        for (_, x, y, u) in bodies {
            let cx = x + u * t;
            for i in (cx - 10.0) as i64..(cx + 11.0) as i64 {
                for j in (y - 10.0) as i64..(y + 11.0) as i64 {
                    let (px, py) = (i as f64 + 0.5 - cx, j as f64 + 0.5 - y);
                    let mut inside = false;
                    for k in 0..pv.len() {
                        let ((x1, y1), (x2, y2)) = (pv[k], pv[(k + 1) % pv.len()]);
                        if (y1 > py) != (y2 > py) && px < x1 + (py - y1) * (x2 - x1) / (y2 - y1) {
                            inside = !inside;
                        }
                    }
                    cells += inside as usize;
                }
            }
        }
        cells as f64
    };
    let b0 = budget(&mut h);
    let mut impulse = 0.0;
    let (mut lo, mut hi, mut off) = (f64::MAX, f64::MIN, 0.0f64);
    for k in 0..250 {
        let rep = h.call("STEP 8 4 0", None, T).unwrap();
        impulse += rep.all("F").iter().map(|f| f[1].parse::<f64>().unwrap()).sum::<f64>() * 8.0;
        if k % 5 == 0 {
            let s = solid(&mut h);
            lo = lo.min(s);
            hi = hi.max(s);
            off = off.max((s - staircase(8.0 * (k + 1) as f64)).abs());
        }
    }
    let b1 = budget(&mut h);
    let (dm, dp) = (b1[4] - b0[4], (b1[5] - b0[5] + impulse) / impulse.abs());
    eprintln!("solid cells {lo} … {hi}, at most {off} off the staircase of the five circles, pool mass {dm:+.5}, pool momentum residual {:+.4} %", 100.0 * dp);
    assert!(off <= 2.0, "solid cells differ by up to {off} from the staircase of the five circles (cells released or lost)");
    assert!(dm.abs() < 0.02, "pool mass changed by {dm}");
    assert!(dp.abs() < 1e-3, "pool momentum vs force impulse residual {dp}");
}
