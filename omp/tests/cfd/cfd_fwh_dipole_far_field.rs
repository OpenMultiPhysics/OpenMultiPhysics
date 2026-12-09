//! Permeable FW-H of a compact point force (dipole) `F(t) = F0 sin ωt` along +z sampled exactly on a sphere:
//! `p = −∂_z[F(t − r/c0)/(4π r)] = (z/r)[Ḟ/(4π c0 r) + F/(4π r²)]` and the velocity
//! `u_i = ρ0⁻¹ ∂_i∂_z[∫F dt (t − r/c0)/(4π r)]` (closed form; it satisfies `ρ0 ∂_t u = −∇p` to 1e-13). Loading
//! sources are carried by the `L_i = p' n_i` terms of the formulation, the other tests by `U_n`: this test checks the
//! dipole directivity `cos θ` and the near-field `1/r²` term of `L_r`.
//!
//! Observer at 50 m, direction (30, 0, 40) (θ = 53°), `ka = 1.5` (non-compact surface), `ρ0 = 1.2`, `c0 = 340`, `a = 1 m`,
//! `F0 = 1e-3 N`. 200 samples per period, 16 × 32 panels. An independent Python implementation gives 2.5e-4; tolerance 3e-3. The observer on the
//! equator (z = 0) must hear nothing (a dipole has a node there): the amplitude is below 1e-3 of the on-axis one
//! (limited by the quadrature of the surface).

use omp::cfd::fwh::*;
use std::f64::consts::PI;

#[test]
fn fwh_dipole_far_field_matches_exact_solution() {
    let (rho0, c0, a, ka) = (1.2, 340.0, 1.0, 1.5);
    let omega = ka * c0 / a;
    let f0 = 1.0e-3;
    let period = 2.0 * PI / omega;
    let dt = period / 200.0;
    let nt = ((4.0 * period + 2.0 * a / c0) / dt).ceil() as usize + 1;
    let surf = FwhSurface { panels: sphere_panels([0.0; 3], a, 16, 32), velocity: [0.0; 3] };
    let data = FwhData::from_fn(&surf, 0.0, dt, nt, |x, t| analytic::dipole_field(x, t, f0, omega, rho0, c0));
    let obs = [[30.0, 0.0, 40.0], [50.0, 0.0, 0.0], [0.0, 0.0, 50.0]];
    let res = fwh_pressure(&surf, &data, &FwhMedium { rho0, c0 }, &obs).unwrap();
    let t = res.times();
    let mut amp = vec![];
    for (i, x) in obs.iter().enumerate() {
        let (lo, hi) = res.valid[i];
        let (mut num, mut den, mut mx) = (0.0, 0.0, 0.0f64);
        for j in lo..=hi {
            let e = analytic::dipole_field(*x, t[j], f0, omega, rho0, c0).0;
            num += (res.p[i][j] - e).powi(2);
            den += e * e;
            mx = mx.max(res.p[i][j].abs());
        }
        amp.push(mx);
        if i != 1 {
            assert!((num / den).sqrt() < 3e-3, "observer {i}: relative rms error {}", (num / den).sqrt());
        }
    }
    assert!(amp[1] < 1e-3 * amp[2], "equatorial observer should be silent: {} vs on-axis {}", amp[1], amp[2]);
    // on-axis amplitude: |p| = F0 ω/(4π c0 r) (far field, r ≫ λ would be exact; here the 1/r² term adds ≈ 1/(kr))
    let far = f0 * omega / (4.0 * PI * c0 * 50.0);
    assert!((amp[2] - far).abs() < 0.2 * far, "on-axis amplitude {} vs far-field estimate {far}", amp[2]);
}
