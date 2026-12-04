//! Five moving bodies in one closed periodic box (2D lattice, FluidX3D helper driven directly over its protocol);
//! bodies 1 and 5 share a marker (FluidX3D's voxelizer keeps 4 markers apart and releases the cells of the marker whose
//! velocity matches) and a velocity, and their bounding boxes overlap (centers 12 cells apart in x and y, the circles do
//! not touch). The helper owns every solid cell per object, so no body releases or counts another one's cells: the solid
//! cells equal, at every sample, the staircase of the five circles at their current positions (cells whose center is
//! inside the 96-gon, with the helper's vertex jitter): measured exactly (0 cells off; 1002 … 1040 cells as the
//! staircases change with the sub-cell positions), pool mass −0.0004, pool momentum −Σ force impulse to 0.0014 %.
//! Before: 24 cells missing at the start (the second body released corner cells of the first) and a +61 % momentum
//! residual (the overlapping bodies counted each other's boundary cells). Tolerances: at most 2 cells off the
//! staircase, pool mass change < 0.02 and pool momentum residual < 1e-3 of the impulse (margins over the measured
//! values). Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;
use omp::cfd::helper::{self, Helper};
use std::time::Duration;

const T: Duration = Duration::from_secs(60);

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
    let b0 = cfd_budget(&mut h);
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
    let b1 = cfd_budget(&mut h);
    let (dm, dp) = (b1[4] - b0[4], (b1[5] - b0[5] + impulse) / impulse.abs());
    eprintln!("solid cells {lo} … {hi}, at most {off} off the staircase of the five circles, pool mass {dm:+.5}, pool momentum residual {:+.4} %", 100.0 * dp);
    assert!(off <= 2.0, "solid cells differ by up to {off} from the staircase of the five circles (cells released or lost)");
    assert!(dm.abs() < 0.02, "pool mass changed by {dm}");
    assert!(dp.abs() < 1e-3, "pool momentum vs force impulse residual {dp}");
}
