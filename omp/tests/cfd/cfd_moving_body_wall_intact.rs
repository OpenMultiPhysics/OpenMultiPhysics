//! A body that overlaps a no-slip wall face while it moves along it must leave the wall intact (2D lattice, FluidX3D
//! helper driven directly over its protocol): the voxelizer turns the wall cells the body covers into its own cells
//! and the cells it leaves into fluid. A cylinder of 16 cells across (y = 5 ± 8) overlaps the wall layer y = 0 of a
//! 200 × 128 box with no-slip walls on all faces and moves 120 cells along it at 0.1 cells per LBM step; the solid
//! cell count (walls 2·200 + 2·128 − 4 = 652 plus the body) must stay the same. Before, the body left 120 holes in
//! the wall, one per column it passed: 818 → 698 solid cells; now 818 → 818. Tolerance: the count may change by 10 %
//! of the body's cells (the staircase of the body changes with its sub-cell position). Skipped without the FluidX3D
//! helper or an OpenCL device.

use omp::cfd::helper::{self, Helper};
use std::time::Duration;

const T: Duration = Duration::from_secs(60);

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
