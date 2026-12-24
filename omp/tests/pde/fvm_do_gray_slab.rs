//! Discrete-ordinates radiation (`omp::pde::fvm::radiation_do`): isothermal gray slab between cold
//! black walls, the 1D benchmark with the exact solution in exponential integrals (Modest 2013,
//! *Radiative Heat Transfer*, 3rd ed., §14.3): wall flux q = σT⁴ (1 − 2 E₃(τ_L)), τ_L = κ L = 1
//! (q/σT⁴ = 0.780616).
//!
//! The slab is a 2D mesh one cell high with specular symmetry planes at top and bottom (infinite in
//! y and z). Two error sources, both quantified by the Python prototype:
//! * angular: the semi-discrete S₈ solution q_N = Σ_{s_x>0} w s_x (1 − e^{−τ/s_x}) σT⁴/π is 0.778540
//!   (−0.27 % from exact);
//! * spatial: the step scheme converges to q_N at first order (prototype q − q_N = −2.16·10⁻³ at 100
//!   cells, −1.08·10⁻³ at 200 cells).
//!
//! Asserted: observed order 0.9–1.1 between 100 and 200 cells, |q − q_N| < 1.3·10⁻³ at 200 cells,
//! |q/q_exact − 1| < 0.6 % at 200 cells, and the discrete energy balance Σ ∇·q V = Σ q_w A to 10⁻⁹.
//! Non-gray machinery: a weighted sum of gray gases (constant weights 0.3 at κ = 0.5, 0.4 at κ = 2,
//! transparent remainder) must equal the weighted superposition of the gray solutions exactly (the
//! RTE is linear), and the blackbody fraction must give the known F(2898 μm·K) = 0.2501.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{Mesh, V3, graded, structured_2d};
use omp::pde::fvm::radiation_do::{DoSolver, Quadrature, RadBc, SIGMA_SB, Spectral, blackbody_fraction, directions};

fn slab(nx: usize) -> Mesh {
    let xs = graded(nx, 1.0, 1.0);
    let e = 1e-9;
    structured_2d(&xs, &[0.0, 0.05], 1.0, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < e {
                    "left".into()
                } else if c[0] > 1.0 - e {
                    "right".into()
                } else {
                    "sym".into()
                }
            },
            &[],
        )
        .unwrap()
}

fn right_flux(nx: usize, spectral: Spectral) -> (f64, f64) {
    let mesh = slab(nx);
    let bc: Vec<RadBc> = mesh
        .patches
        .iter()
        .map(|p| if p.name == "sym" { RadBc::Symmetry } else { RadBc::Wall { t: 0.0, emissivity: 1.0 } })
        .collect();
    let mut s = DoSolver::new(&mesh, Quadrature::LevelSymmetric(8), spectral, 0.0, bc).unwrap();
    s.tol = 1e-13;
    let t = (1.0 / SIGMA_SB).powf(0.25); // σT⁴ = 1 W/m²
    let r = s.solve(&mesh, &vec![t; mesh.n_cells()]).unwrap();
    assert!(r.converged);
    let pr = mesh.patch("right").unwrap();
    let f = mesh.patches[pr].start;
    let bal = (r.power_medium - r.power_boundary).abs() / r.power_medium.abs();
    (r.wall_flux[f - mesh.n_internal], bal)
}

fn e3(x: f64) -> f64 {
    // E₃(x) = ∫₀¹ μ e^{−x/μ} dμ, midpoint rule
    let n = 200_000;
    (0..n)
        .map(|i| {
            let mu = (i as f64 + 0.5) / n as f64;
            mu * (-x / mu).exp()
        })
        .sum::<f64>()
        / n as f64
}

#[test]
fn fvm_do_gray_slab() {
    let exact = 1.0 - 2.0 * e3(1.0);
    let d = directions(Quadrature::LevelSymmetric(8), 2).unwrap();
    let qn: f64 =
        d.s.iter()
            .zip(&d.w)
            .filter(|(s, _)| s[0] > 0.0)
            .map(|(s, w)| w * s[0] * (1.0 - (-1.0 / s[0]).exp()))
            .sum::<f64>()
            / std::f64::consts::PI;
    let (q100, b100) = right_flux(100, Spectral::Gray { kappa: 1.0 });
    let (q200, b200) = right_flux(200, Spectral::Gray { kappa: 1.0 });
    let order = ((q100 - qn) / (q200 - qn)).abs().log2();
    println!(
        "exact {exact:.6}, S8 limit {qn:.6}; q(100) = {q100:.6}, q(200) = {q200:.6}, order {order:.3}, balance {b100:.1e} {b200:.1e}"
    );
    assert_abs_below(qn, 0.778540, 2e-6, "semi-discrete S8 value");
    assert!(order > 0.9 && order < 1.1, "spatial order {order}");
    assert_abs_below(q200, qn, 1.3e-3, "q200 vs qn");
    assert_abs_below(q200 / exact, 1.0, 6e-3, "q200 / exact");
    assert!(b100 < 1e-9 && b200 < 1e-9, "energy balance");

    // WSGG superposition
    let wsgg = Spectral::Wsgg {
        kappa: vec![0.5, 2.0],
        b: vec![[0.3, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0]],
        t_range: (0.0, 1e9),
    };
    let (qw, bw) = right_flux(60, wsgg);
    let (qa, _) = right_flux(60, Spectral::Gray { kappa: 0.5 });
    let (qb, _) = right_flux(60, Spectral::Gray { kappa: 2.0 });
    println!("WSGG {qw:.12} vs superposition {:.12}", 0.3 * qa + 0.4 * qb);
    assert_abs_below(qw, 0.3 * qa + 0.4 * qb, 1e-11, "qw vs 0.3 * qa + 0.4 * qb");
    assert!(bw < 1e-9);
    let f = blackbody_fraction(2897.77e-6);
    assert_abs_below(f, 0.25005, 2e-4, "F(λT_max)");
    assert!((blackbody_fraction(1e-2) - 0.9142).abs() < 1e-3 && blackbody_fraction(1e-4) < 1e-20);
}
