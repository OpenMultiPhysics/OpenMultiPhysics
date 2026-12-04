//! Heat of a closed periodic box (2D thermal lattice) through which an adiabatic cylinder moves: it first heats the
//! fluid around it as a fixed-temperature wall (TWALL 1.5, 1500 steps at rest), is then switched to adiabatic and moves
//! 20 cells per 200 steps across the warm fluid and through the periodic x faces. The heat pool (temperature of the fluid
//! cells plus the temperature DDFs on their way through solid cells) must stay (measured +0.003 of 26 000), the fluid
//! cells' heat Σ(T − 1) change only by the DDFs inside the solid cells (measured +0.4 % of the 596 the wall gave), and
//! the temperature must stay between the fluid's 1 and the wall's 1.5 (measured 0.98 … 1.11). Without the moving-wall
//! term of the temperature DDFs the temperature field of a body moving through fluid at a uniform temperature grew
//! without bound. Tolerances: pool change < 0.05 (margin over the measured 0.003), fluid heat change < 2 % (measured
//! 0.4 %), temperature within 0.95 … 1.5. Skipped without the FluidX3D thermal helper or an OpenCL device.

use crate::common::*;
use omp::cfd::helper::{self, Helper};
use std::time::Duration;

const T: Duration = Duration::from_secs(60);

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
    let b0 = cfd_budget(&mut h);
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
    let b1 = cfd_budget(&mut h);
    let (e1, tmin, tmax) = fluid_cells(&mut h);
    eprintln!("heat pool {:+.4}, fluid heat {e0:.3} → {e1:.3}, T {tmin:.4} … {tmax:.4}", b1[9] - b0[9]);
    assert!(e0 > 100.0, "the wall did not heat the fluid: {e0}");
    assert!((b1[9] - b0[9]).abs() < 0.05, "heat pool changed by {}", b1[9] - b0[9]);
    assert!((e1 - e0).abs() < 0.02 * e0, "fluid heat {e0} → {e1}");
    assert!(tmin > 0.95 && tmax < 1.5, "temperature {tmin} … {tmax} outside the fluid's 1 and the wall's 1.5");
}
