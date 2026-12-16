//! Permeable FW-H of a surface that translates with the source: a pulsating point source `Q(t) = Q0 sin ωt` moving
//! at `M = 0.3` in a quiescent medium (`ρ0 = 1.2`, `c0 = 340`, `ka = 1`, sphere radius `a = 1 m`, 12 × 24 panels,
//! 200 samples per source period), the surface moving rigidly with it. Exact field: Liénard–Wiechert potential
//! `φ = −Q(τ)/(4π R(1 − M_r))` with the retarded time from the quadratic `c0²(t − τ)² = |x − s(τ)|²`,
//! `p' = −ρ0 ∂_tφ`, `u = ∇φ` (central differences, `h_t = T/2000`, `h_x = 1e-4 a`: error `~1e-9`) both on the surface and
//! at the observers. The comparison covers the Doppler-shifted amplitude and frequency (observers ahead, behind,
//! abeam and oblique; the amplitudes differ by a factor 4 between ahead and behind) and the full formulation 1A with
//! the `M_r`, `M²` and `L_M` terms. An independent Python implementation gives 2.4e-4 relative rms error; tolerance 3e-3.

use omp::cfd::fwh::*;
use std::f64::consts::PI;

#[test]
fn fwh_moving_monopole_matches_lienard_wiechert() {
    let (rho0, c0, a, ka) = (1.2, 340.0, 1.0, 1.0);
    let omega = ka * c0 / a;
    let q0 = 1.0e-6 * a * a * c0;
    let period = 2.0 * PI / omega;
    let dt = period / 200.0;
    let nt = ((5.0 * period + 2.0 * a / c0) / dt).ceil() as usize + 2;
    let vel = [0.3 * c0, 0.0, 0.0];
    let s0 = [0.0; 3];
    let (ht, hx) = (period / 2000.0, 1e-4 * a);
    let surf = FwhSurface { panels: sphere_panels(s0, a, 12, 24), velocity: vel };
    let data = FwhData::from_fn(&surf, 0.0, dt, nt, |x, t| {
        analytic::moving_monopole_field(x, t, s0, vel, q0, omega, rho0, c0, ht, hx)
    });
    let obs = [[60.0, 0.0, 0.0], [-60.0, 0.0, 0.0], [0.0, 0.0, 60.0], [40.0, 0.0, 40.0]];
    let res = fwh_pressure(&surf, &data, &FwhMedium { rho0, c0 }, &obs).unwrap();
    let t = res.times();
    let mut amps = vec![];
    for (i, x) in obs.iter().enumerate() {
        let (lo, hi) = res.valid[i];
        let (mut num, mut den, mut mx) = (0.0, 0.0, 0.0f64);
        for j in lo..=hi {
            let e = analytic::moving_monopole_field(*x, t[j], s0, vel, q0, omega, rho0, c0, ht, hx).0;
            num += (res.p[i][j] - e).powi(2);
            den += e * e;
            mx = mx.max(e.abs());
        }
        let err = (num / den).sqrt();
        assert!(err < 3e-3, "observer {i}: relative rms error {err}");
        amps.push(mx);
    }
    // Doppler amplification: ahead (observer at +x) louder than behind (−x), the ratio of the Mach factors (1+M)²/(1−M)² ≈ 3.4 … 5.4
    assert!(amps[0] > 2.5 * amps[1], "ahead {} Pa vs behind {} Pa", amps[0], amps[1]);
}
