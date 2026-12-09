//! Permeable-surface FW-H (Farassat 1A, source-time dominant) of a pulsating point source `Q(t) = Q0 sin ωt`
//! sampled exactly on a Gauss–Legendre sphere of radius `a`: far-field pressure against the free-field solution
//! `p' = ρ0 Q̇(t − r/c0)/(4π r) = ρ0 ω Q0 cos(ω(t − r/c0))/(4π r)`.
//!
//! `ρ0 = 1.2 kg/m³`, `c0 = 340 m/s`, `a = 1 m`, observer 50 m away; `ka = ωa/c0` = 0.3 (compact), 1 (the surface is as
//! big as the wavelength divided by 2π) and 2.5 (non-compact, the surface sees phase differences of several radians).
//! The surface carries `ρ'`, `u` and `p'` of the exact field, so the surface integral reproduces the exterior field
//! exactly apart from the discretization: 200 samples per period (central differences `(ωdt)²/6 = 1.6e-4`, linear
//! interpolation to the observer grid `(ωdt)²/8 = 1.2e-4`) and 16 × 32 panels (spectral). An independent Python implementation of the
//! same algorithm gives 2.3e-4 relative rms error; the tolerance is 3e-3. The nonlinear terms `ρ'u` are of order
//! `u/c0 ≈ 1e-7` (the source amplitude is `Q0 = 1e-6 a² c0`).

use omp::cfd::fwh::*;

#[test]
fn fwh_monopole_far_field_matches_exact_solution() {
    for (ka, dir) in [(0.3, [0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 0.0]), (2.5, [1.0, -1.0, 2.0])] {
        let err = verify_monopole(1.2, 340.0, 1.0, ka, 50.0, dir).unwrap();
        assert!(err < 3e-3, "ka = {ka}: relative rms error {err}");
    }
}
