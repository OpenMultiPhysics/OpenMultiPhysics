//! SIMP topology optimization of an axially loaded bar: the optimum has a closed form (library level, `omp::pde::topopt`).
//!
//! A bar of 10 four-node plane-stress elements (ν = 0, one element across, h = 0.1 × 0.05 × 0.02 m, cross-section A = 1e-3 m², E₀ = 70 GPa,
//! E_min = 70 Pa) is clamped at x = 0 and pulled by F = 1000 N at x = L = 1 m. The bar is statically determinate, so every element carries the
//! stress σ = F/A whatever the design, and the elements are springs in series: with the SIMP modulus E_i = E_min + x_i^p (E₀ − E_min) (p = 3)
//!     C(x) = F² Σ h_x / (A E_i),    ∂C/∂x_i = −p x_i^(p−1) (E₀ − E_min) F² h_x / (A E_i²).
//! The filter radius of 1 element makes the density filter the identity (the neighbours' weights r − d vanish). Checks:
//!   * compliance at a non-uniform design and its sensitivities equal the closed forms (1e-8 and 1e-6 relative; both are exact for the bilinear
//!     element in uniaxial stress, only roundoff of the sparse solve remains);
//!   * at the uniform design all sensitivities are equal, which is the optimality condition of the volume-constrained problem (the volume
//!     derivative is the same for every element), and every volume-preserving perturbation raises the compliance (the compliance is convex in x
//!     for x³ ≥ E_min/(2 ΔE), Jensen's inequality);
//!   * `solve_topopt` keeps the uniform design x = V_f = 0.4 (to 1e-4, the tolerance of the optimality-criteria bisection) and reports the
//!     compliance F² L/(A (E_min + V_f^p ΔE)) (1e-3) with the same initial compliance (1e-8).

use omp::pde::topopt::{
    TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, eval_compliance_and_sensitivity, solve_topopt,
};

const NX: usize = 10;
const F: f64 = 1000.0;
const HX: f64 = 0.1;
const AREA: f64 = 0.05 * 0.02;
const E0: f64 = 70.0e9;
const EMIN: f64 = 70.0;
const P: f64 = 3.0;

fn bar(vol_frac: f64) -> TopOptProblem {
    let mut p = TopOptProblem::cantilever_2d(NX, 1, vol_frac, 1.0);
    p.h = [HX, 0.05, 0.02];
    p.e0 = E0;
    p.e_min = EMIN;
    p.nu = 0.0;
    p.penal = P;
    p.filter = TopOptFilter::ConeDensity;
    p.updater = TopOptUpdater::Oc;
    p.solver = TopOptSolver::SparseCholesky;
    p.max_iter = 20;
    p.loads.iter_mut().for_each(|v| *v = 0.0);
    // axial load shared by the two end nodes (node index = ix (ny + 1) + iy, x displacement = DOF 2 node)
    for iy in 0..2 {
        p.loads[2 * (NX * 2 + iy)] = F / 2.0;
    }
    p
}

fn modulus(x: f64) -> f64 {
    EMIN + x.powf(P) * (E0 - EMIN)
}

fn compliance(x: &[f64]) -> f64 {
    F * F * x.iter().map(|&xi| HX / (AREA * modulus(xi))).sum::<f64>()
}

#[test]
fn uniform_density_is_the_compliance_optimum_of_the_axial_bar() {
    let p = bar(0.4);
    // closed forms at a non-uniform design
    let x: Vec<f64> = (0..NX).map(|i| 0.3 + 0.5 * i as f64 / (NX as f64 - 1.0)).collect();
    let (c, dc) = eval_compliance_and_sensitivity(&p, &x).expect("evaluation");
    assert!((c / compliance(&x) - 1.0).abs() < 1e-8, "compliance {c} vs {}", compliance(&x));
    for (i, (&xi, &g)) in x.iter().zip(&dc).enumerate() {
        let exact = -P * xi.powf(P - 1.0) * (E0 - EMIN) * F * F * HX / (AREA * modulus(xi).powi(2));
        assert!((g / exact - 1.0).abs() < 1e-6, "element {i}: dC/dx {g} vs {exact}");
    }

    // uniform design: equal sensitivities
    let xu = vec![0.4; NX];
    let (cu, du) = eval_compliance_and_sensitivity(&p, &xu).expect("evaluation");
    assert!((cu / compliance(&xu) - 1.0).abs() < 1e-8, "uniform compliance {cu}");
    let mean = du.iter().sum::<f64>() / NX as f64;
    assert!(du.iter().all(|g| (g / mean - 1.0).abs() < 1e-8), "sensitivities of the uniform bar {du:?}");

    // volume-preserving perturbations raise the compliance
    for (amp, shift) in [(0.05, 0), (0.1, 1), (0.2, 3)] {
        let xp: Vec<f64> = (0..NX).map(|i| 0.4 + if (i + shift) % 2 == 0 { amp } else { -amp }).collect();
        assert!((xp.iter().sum::<f64>() / NX as f64 - 0.4).abs() < 1e-12, "volume preserved");
        let (cp, _) = eval_compliance_and_sensitivity(&p, &xp).expect("evaluation");
        assert!(cp > cu, "perturbation ±{amp}: compliance {cp} not above {cu}");
    }

    // the optimizer stays at the uniform design
    let res = solve_topopt(&p).expect("optimization");
    let exact = F * F * NX as f64 * HX / (AREA * modulus(0.4));
    assert!(
        (res.initial_compliance / exact - 1.0).abs() < 1e-8,
        "initial compliance {} vs {exact}",
        res.initial_compliance
    );
    assert!((res.compliance / exact - 1.0).abs() < 1e-3, "final compliance {} vs {exact}", res.compliance);
    assert!(res.x_phys.iter().all(|&v| (v - 0.4).abs() < 1e-4), "design {:?}", res.x_phys);
    assert!((res.volume_fraction - 0.4).abs() < 1e-4, "volume fraction {}", res.volume_fraction);
}
