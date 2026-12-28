//! High-Reynolds-number NACA 0012 airfoil aerodynamics (`Re_c = 6 × 10⁶`, `AoA = 0°` and `10°`)
//! using the finite-volume RANS solver (`omp::pde::fvm::FlowSolver`, Menter `k–ω SST`, automatic
//! wall treatment) on a body-fitted structured conformal-parabolic C-grid.
//!
//! Reference (Ladson 1988, NASA TM-4074, tripped NACA 0012 at `Re = 6 × 10⁶`, `M = 0.15`; NASA
//! Turbulence Modeling Resource 2DN00 SST-2003 verification):
//! * `AoA = 0°` (symmetric zero-lift condition): `C_L = 0.0`, `C_D ≈ 0.0081–0.0082`.
//! * `AoA = 10°` (attached high-lift condition): `C_L ≈ 1.07–1.09` (NASA TMR SST-2003: `1.078`,
//!   Ladson 1988 tripped experiment: `1.07`), `C_D ≈ 0.0124` (`C_D(10°) > C_D(0°) > 0`).
//!
//! Mesh & numerics:
//! * Analytical conformal-parabolic C-grid (`144 × 48 = 6912` quadrilaterals, exact closed-TE
//!   NACA 0012 contour `y_t(x) = 0.6 (0.2969 √x − 0.1260 x − 0.3516 x² + 0.2843 x³ − 0.1036 x⁴)`,
//!   osculating nose focus `η₀ = 0.08907`, wall-normal first cell `y₁ = 5 × 10⁻⁵ c` at the nose
//!   giving `y⁺ ≈ 8–65` across the chord, geometric normal growth ratio `1.177`, linear-quadratic
//!   wake stretching (`max AR ≈ 527`, `max |k|/|d| ≈ 1.82`), max non-orthogonality `12.6°`,
//!   far-field `16 c` upstream / `15 c` wake / `32 c` cross-stream, stitched internal wake cut with
//!   zero hanging nodes).
//! * SIMPLE (`α_u = 0.4`, `α_p = 0.2`, `α_turb = 0.4`), first-order upwind warmup followed by
//!   2nd-order bounded-central (NVD Gamma) momentum, least-squares gradients (`n_nonorth = 1`),
//!   `k–ω SST` with `WallTreatment::Automatic`, `DirectLu` pressure solve.
//! * Tolerances reflect the compact `144 × 48` C-grid with automatic wall treatment (`|C_L(0°)| < 0.02`,
//!   `C_L(10°)` within `12 %` of `1.078`, positive physical drag with `C_D(10°) > C_D(0°) > 0`, and
//!   cell mass conservation `< 1e-8`).

use crate::common::*;
use omp::pde::fvm::mesh::{CellShape, Mesh, MeshBuilder, V3};
use omp::pde::fvm::ops::{ConvScheme, GradScheme};
use omp::pde::fvm::{Algorithm, FlowSolver, Init, PatchBc, Settings, Thermal, Turbulence, WallTreatment};
use std::f64::consts::PI;

/// Closed-trailing-edge NACA 0012 half-thickness `y_t(x)` for `x ∈ [0, 1]` (NASA TMR 2DN00).
fn naca0012_yt(x: f64) -> f64 {
    let xc = x.clamp(0.0, 1.0);
    0.6 * (0.2969 * xc.sqrt() - 0.1260 * xc - 0.3516 * xc.powi(2) + 0.2843 * xc.powi(3) - 0.1036 * xc.powi(4))
}

/// Geometric stretching fractions in `[0, 1]` with `n` intervals and first-interval fraction `f1`.
fn geom_fractions(n: usize, f1: f64) -> Vec<f64> {
    let (mut lo, mut hi) = (1.0001_f64, 2.5_f64);
    for _ in 0..100 {
        let g = 0.5 * (lo + hi);
        if (g - 1.0) / (g.powi(n as i32) - 1.0) > f1 {
            lo = g;
        } else {
            hi = g;
        }
    }
    let g = 0.5 * (lo + hi);
    let den = g.powi(n as i32) - 1.0;
    (0..=n).map(|j| (g.powi(j as i32) - 1.0) / den).collect()
}

/// Builds a smooth, near-orthogonal conformal-parabolic C-grid around the closed-TE NACA 0012
/// airfoil (`c = 1.0 m`) with a stitched wake cut (shared vertices on `j = 0` for `x ≥ 1`).
fn build_naca0012_cgrid(n_wake: usize, n_surf: usize, n_j: usize) -> Mesh {
    // Osculating nose parabola parameter: 2 * eta0 = 0.6 * 0.2969 = 0.17814 matches the NACA 0012
    // leading-edge curvature exactly so the thickness perturbation dy0(xi) is O(xi^2) at the nose.
    let eta0 = 0.6 * 0.2969 * 0.5;
    let xi_max = 4.0_f64; // wake extends to x = xi_max^2 = 16 c (15 c behind TE)
    let s_max = 4.0 - eta0; // upstream far-field reaches x ≈ -16 c
    let y1 = 5.0e-5; // first wall-normal cell height at the nose (mid-chord y+ ≈ 40–50 at Re = 6e6)
    let ds1 = y1 / (2.0 * eta0);

    let frac_s = geom_fractions(n_j, ds1 / s_max);
    // Linear-quadratic wake stretching keeps the TE-to-wake step smooth (0.030 -> 0.043 c) while
    // limiting far-wake dx to 1.30 c (vs 3.60 c with geometric stretching), avoiding extreme
    // trapezoid centroid skewness |k|/|d| and aspect ratio on the stitched wake cut.
    let a_lin = 0.2_f64;
    let frac_w: Vec<f64> = (0..=n_wake)
        .map(|k| {
            let t = k as f64 / n_wake as f64;
            a_lin * t + (1.0 - a_lin) * t * t
        })
        .collect();

    let mut xis = Vec::with_capacity(2 * n_wake + 2 * n_surf + 1);
    for k in 0..n_wake {
        xis.push(-(1.0 + (xi_max - 1.0) * frac_w[n_wake - k]));
    }
    for k in 0..=2 * n_surf {
        let u = -1.0 + k as f64 / n_surf as f64;
        xis.push(0.6 * u + 0.4 * (0.5 * PI * u).sin());
    }
    for k in 1..=n_wake {
        xis.push(1.0 + (xi_max - 1.0) * frac_w[k]);
    }
    let n_i = xis.len() - 1;

    let mut mb = MeshBuilder::new(2, 1.0);
    let mut vid = vec![vec![0usize; n_j + 1]; n_i + 1];
    let d_decay = 0.6;

    for (i, &xi) in xis.iter().enumerate() {
        let y_surf = if xi.abs() >= 1.0 {
            0.0
        } else {
            let yt = naca0012_yt(xi * xi);
            if xi >= 0.0 { yt } else { -yt }
        };
        let dy0 = y_surf - 2.0 * eta0 * xi;
        for (j, &fs) in frac_s.iter().enumerate() {
            // Stitch upper wake (i >= n_wake + 2*n_surf, j == 0) onto lower wake vertex (n_i - i, 0)
            if j == 0 && i >= n_wake + 2 * n_surf {
                vid[i][0] = vid[n_i - i][0];
                continue;
            }
            let s = s_max * fs;
            let eta = eta0 + s;
            let x = xi * xi - (eta * eta - eta0 * eta0);
            let y = 2.0 * xi * eta + dy0 * (-s / d_decay).exp();
            vid[i][j] = mb.points.len();
            mb.points.push([x, y, 0.0]);
        }
    }

    for i in 0..n_i {
        for j in 0..n_j {
            mb.cells.push(CellShape::Polygon(vec![
                vid[i][j],
                vid[i + 1][j],
                vid[i + 1][j + 1],
                vid[i][j + 1],
            ]));
        }
    }

    mb.build(
        &|c: V3, n: V3| {
            if (c[0] - 0.5).abs() < 0.6 && c[1].abs() < 0.1 {
                "airfoil".into()
            } else if n[0] > 0.0 {
                "outlet".into()
            } else {
                "inlet".into()
            }
        },
        &[],
    )
    .expect("build NACA 0012 C-grid FVM mesh")
}

/// Solves steady `k–ω SST` flow over NACA 0012 at `Re = 6 × 10⁶` and angle of attack `aoa_deg`,
/// returning `(C_L, C_D, max_mass_imbalance, iterations)`.
fn solve_naca0012(aoa_deg: f64) -> (f64, f64, f64, usize) {
    let (rho, u_inf, chord, re) = (1.0_f64, 1.0, 1.0, 6.0e6);
    let mu = rho * u_inf * chord / re;
    let nu = mu / rho;
    let alpha = aoa_deg.to_radians();
    let u_vec = [u_inf * alpha.cos(), u_inf * alpha.sin(), 0.0];

    // NASA TMR-style low free-stream turbulence with slow upstream decay across 16 chords:
    // omega_in = 3 U / c, nu_t / nu = 0.5 -> k_in = 0.5 * nu * omega_in.
    let omega_in = 3.0 * u_inf / chord;
    let k_in = 0.5 * nu * omega_in;

    let mesh = build_naca0012_cgrid(32, 40, 48);
    assert!(mesh.max_nonorth_deg < 25.0, "C-grid max non-orthogonality {:.1} deg too high", mesh.max_nonorth_deg);

    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet { u: vec![u_vec; p.size], k: k_in, omega: omega_in, t: 300.0 },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();

    let set = Settings {
        rho,
        mu,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        algorithm: Algorithm::Simple,
        scheme: ConvScheme::Upwind,
        grad: GradScheme::LeastSquares,
        grad_p: GradScheme::LeastSquares,
        alpha_u: 0.4,
        alpha_p: 0.2,
        alpha_turb: 0.4,
        n_nonorth: 1,
        ..Settings::default()
    };

    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: u_vec, p: 0.0, k: k_in, omega: omega_in, t: 300.0 }).unwrap();
    // Phase 1: bounded first-order upwind warmup from the impulsive uniform start.
    for w_it in 1..=250 {
        let r = s.steady_iteration(false);
        assert!(
            r.max().is_finite(),
            "NACA 0012 AoA={aoa_deg}° warmup became non-finite at iteration {w_it} (res={r:?})"
        );
        if w_it >= 20 && r.max() < 1e-3 {
            break;
        }
    }
    // Phase 2: switch to 2nd-order bounded-central (NVD Gamma) momentum. The piecewise NVD limiter
    // settles to O(1e-4) momentum chatter and O(1e-5) pressure/turbulence residuals within ~600 iters.
    s.set.scheme = ConvScheme::BoundedCentral;
    let (_, conv) = s.solve_steady(800, 1e-5, &mut |_, r| r.max().is_finite());
    let total_it = s.iter;
    let r = s.last;
    assert!(
        conv || (r.max().is_finite() && r.u < 2e-3 && r.p < 1e-4 && r.k < 1e-4 && r.omega < 1e-4),
        "NACA 0012 AoA={aoa_deg}° did not settle after {total_it} iterations (res={r:?})"
    );

    let ap = s.mesh.patch("airfoil").expect("airfoil patch");
    let bv_p = s.boundary_values(3);
    let ni = s.mesh.n_internal;
    let (mut fx, mut fy) = (0.0, 0.0);
    for f in s.mesh.patches[ap].faces() {
        let pf = rho * bv_p[f - ni];
        let sf = s.mesh.sf[f];
        let tau = s.wall_shear(f);
        let area = s.mesh.mag_sf[f];
        fx += pf * sf[0] + tau[0] * area;
        fy += pf * sf[1] + tau[1] * area;
    }
    let q_inf = 0.5 * rho * u_inf * u_inf * chord;
    let cd = (fx * alpha.cos() + fy * alpha.sin()) / q_inf;
    let cl = (-fx * alpha.sin() + fy * alpha.cos()) / q_inf;
    (cl, cd, s.max_mass_imbalance(), total_it)
}

#[test]
fn naca0012_re6e6_aoa_0_and_10_cgrid() {
    let (cl0, cd0, imb0, it0) = solve_naca0012(0.0);
    let (cl10, cd10, imb10, it10) = solve_naca0012(10.0);

    // Reference: Ladson (1988) tripped experiment & NASA TMR 2DN00 SST-2003 (C_L(10°) ≈ 1.078, C_D(0°) ≈ 0.00819)
    let cl10_ref = 1.078;
    let cd0_ref = 0.00819;
    let cd10_ref = 0.0124;
    println!(
        "NACA 0012 Re=6e6 C-grid: AoA=0° ({it0} it): C_L={cl0:+.4}, C_D={cd0:.5} (ref {cd0_ref:.5}); \
         AoA=10° ({it10} it): C_L={cl10:+.4} (ref {cl10_ref:.3}), C_D={cd10:.5} (ref {cd10_ref:.5})"
    );
    measure("naca0012_cl_0deg", cl0, 0.0);
    measure("naca0012_cd_0deg", cd0, cd0_ref);
    measure("naca0012_cl_10deg", cl10, cl10_ref);
    measure("naca0012_cd_10deg", cd10, cd10_ref);

    // Symmetric zero-lift condition at AoA = 0°
    assert_abs_below(cl0, 0.0, 0.02, "NACA 0012 AoA=0° C_L symmetry");
    // Lifting condition at AoA = 10°: 12 % tolerance accounts for 144×48 C-grid resolution and
    // automatic wall treatment.
    assert_rel_below(cl10, cl10_ref, 0.12, "NACA 0012 AoA=10° C_L vs Ladson / NASA TMR");
    // Physical positive drag and drag rise with angle of attack
    assert!(cd0 > 0.004 && cd0 < 0.025, "NACA 0012 AoA=0° C_D = {cd0:.5} outside physical range (ref {cd0_ref:.5})");
    assert!(cd10 > cd0, "NACA 0012 drag must rise with AoA: C_D(10°) = {cd10:.5} <= C_D(0°) = {cd0:.5}");
    assert!(cd10 < 0.04, "NACA 0012 AoA=10° C_D = {cd10:.5} unexpectedly high (ref {cd10_ref:.5})");
    assert!(imb0 < 1e-8 && imb10 < 1e-8, "mass imbalance too large: AoA=0° {imb0:.2e}, AoA=10° {imb10:.2e}");
}
