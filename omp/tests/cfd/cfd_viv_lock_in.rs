//! Vortex-induced vibration of an elastically mounted cylinder (the `cfd_viv_2d` example: 2D lattice, `omp-lbm`, Re = 100,
//! mass ratio m* = 10, damping ratio ζ = 0.01, natural frequency 2.5 Hz, reduced velocity U* = U∞/(f_n·D) = 6, inside the
//! lock-in range): the cylinder locks in, oscillating at its natural frequency (f/f_n ≈ 1) with a large amplitude.
//! 2D laminar computations at Re ≈ 100 with m* = O(10) and low damping give peak amplitudes of about A/D ≈ 0.5–0.6 and
//! lock-in f/f_n ≈ 1 (Prasanth & Mittal 2008, "Vortex-induced vibrations of a circular cylinder at low Reynolds numbers";
//! Placzek, Sigrist & Hamdouni 2009, "Numerical simulation of an oscillating cylinder in a cross-flow at low Reynolds
//! number: forced and free oscillations"; the range quoted here is approximate), somewhat less with the mass-damping
//! m*·ζ = 0.1 here and away from the peak of the response.
//!
//! Reference. No published value exists for exactly this case (6 % blockage, m*·ζ = 0.1, U* = 6), so the amplitude is
//! compared with the grid-converged value of the model itself. With interpolated walls (the default) the amplitude is
//!   cells/D        16       24       32
//!   A/D          0.3965   0.4049   0.4079      (f/f_n 0.994 / 0.997 / 0.998, mean C_d 1.94 / 1.80 / 1.84)
//! which converges at second order (the two differences have the ratio 2.8, as h² gives) to A/D = 0.412 (Richardson).
//! With staircase walls the same runs give 0.452 / 0.436 / 0.440, without a trend: the staircase cylinder is wider by a
//! fraction of a cell and its moving-wall force is less accurate, and the amplitude of a locked-in cylinder responds
//! strongly to both. Re-voxelizing the body every 1, 2 or 4 lattice steps gives the same amplitude to four digits.
//! History: 0.38 D before the moving-body re-placements were made conservative, 0.437 D with staircase walls after it.
//! The table is of lattices without grid refinement. The example runs with its default refinement box (32 cells/D
//! around the cylinder; the cylinder moves on the level and the box follows it by whole cells): A/D 0.3963,
//! f/f_n 0.997, mean C_d 1.91 (a fixed box with one diameter of travel on every side gave 0.3948 and 1.90). The box brings the forces to those of the 32-cell lattice (half range of the lift
//! coefficient 0.28, against 0.31 there and 0.76 on the 16-cell lattice alone, whose re-voxelized cylinder gives a
//! force that jumps from step to step; the mean drag lies between the two) and leaves the amplitude where the
//! 16-cell lattice has it (0.3969 without the box): the wake outside the box stays on the base cells.
//! Limits: A/D within 6 % of 0.412 at the 16 cells/D of the example (observed -3.8 %) and inside the approximate
//! literature range widened downwards, 0.35 to 0.62; f/f_n within 2 % (observed -0.3 %); the mean drag amplified above
//! 1.8 (fixed cylinder 1.42). Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn spring_mounted_cylinder_locks_in() {
    if !crate::common::require_lbm() {
        return;
    }
    let r = run(&demo_id("cfd_viv_2d"), 0);
    let y = channel(&r, "Cylinder", "position y");
    let cd = channel(&r, "Cylinder flow", "drag coefficient C_d");
    // steady oscillation: the last 4 s (≈ 10 cycles)
    let k0 = r.time.iter().position(|t| *t >= 4.0).unwrap();
    let (t, y, cd) = (&r.time[k0..], &y[k0..], &cd[k0..]);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let amp = 0.5 * (y.iter().cloned().fold(f64::MIN, f64::max) - y.iter().cloned().fold(f64::MAX, f64::min));
    let ups: Vec<f64> = (1..y.len())
        .filter(|&k| y[k - 1] < mean && y[k] >= mean)
        .map(|k| t[k - 1] + (t[k] - t[k - 1]) * (mean - y[k - 1]) / (y[k] - y[k - 1]))
        .collect();
    assert!(ups.len() >= 5, "no steady oscillation: {} upward crossings", ups.len());
    let f = (ups.len() - 1) as f64 / (ups[ups.len() - 1] - ups[0]);
    let cd_mean = cd.iter().sum::<f64>() / cd.len() as f64;
    let (d, f_n) = (0.01, 2.5);
    eprintln!("A/D {:.3}, f/f_n {:.3}, mean C_d {cd_mean:.3}", amp / d, f / f_n);
    measure("viv_amplitude_over_d", amp / d, 0.55);
    measure("viv_frequency_ratio", f / f_n, 1.0);
    measure("viv_mean_cd", cd_mean, 2.2);
    measure("viv_amplitude_over_d_vs_grid_converged", amp / d, 0.412);
    assert_rel_below(amp / d, 0.412, 0.06, "amplitude A/D vs the grid-converged value of this model");
    assert!((0.35..0.62).contains(&(amp / d)), "amplitude A/D = {} outside the literature range", amp / d);
    assert_rel_below(f, f_n, 0.02, "oscillation frequency vs natural frequency");
    assert!(cd_mean > 1.8, "mean drag coefficient {cd_mean} (fixed cylinder ≈ 1.42)");
}
