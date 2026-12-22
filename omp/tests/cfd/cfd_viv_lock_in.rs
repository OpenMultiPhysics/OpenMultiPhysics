//! Vortex-induced vibration of an elastically mounted cylinder (the `cfd_viv_2d` example: 2D lattice, `omp-lbm`, Re = 100,
//! mass ratio m* = 10, damping ratio ζ = 0.01, natural frequency 2.5 Hz, reduced velocity U* = U∞/(f_n·D) = 6, inside the
//! lock-in range): the cylinder locks in, oscillating at its natural frequency (f/f_n ≈ 1) with a large amplitude.
//! 2D laminar computations at Re ≈ 100 with m* = O(10) and low damping give peak amplitudes of about A/D ≈ 0.5–0.6 and
//! lock-in f/f_n ≈ 1 (Prasanth & Mittal 2008, "Vortex-induced vibrations of a circular cylinder at low Reynolds numbers";
//! Placzek, Sigrist & Hamdouni 2009, "Numerical simulation of an oscillating cylinder in a cross-flow at low Reynolds
//! number: forced and free oscillations"; the range quoted here is approximate), somewhat less with the mass-damping
//! m*·ζ = 0.1 here. Measured (16 cells across, 6 % blockage): A/D = 0.437,
//! f/f_n = 0.990, mean C_d = 2.09 (fixed cylinder 1.45). Before the moving-body re-placements were made conservative the
//! amplitude was 0.38 D (a spurious damping of the momentum the fluid got without the body paying for it). Bands: A/D
//! 0.40–0.62 (the literature range, kept; the measured amplitude sits in its lower part, as expected for the larger
//! mass-damping product), f/f_n within 2 % (observed -1.0 %), the mean drag amplified above 1.8. Skipped without `omp-lbm` or a compute device.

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
    assert!((0.40..0.62).contains(&(amp / d)), "amplitude A/D = {}", amp / d);
    assert!(rel(f, f_n) < 0.02, "oscillation frequency {f} Hz vs natural frequency {f_n} Hz");
    assert!(cd_mean > 1.8, "mean drag coefficient {cd_mean} (fixed cylinder ≈ 1.45)");
}
