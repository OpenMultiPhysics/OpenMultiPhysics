//! Stiff finite-rate kinetics of the finite-volume nozzle solver for a mechanism of more than 64 species (the
//! Rosenbrock integrator must keep the species Jacobian; with the old 64-species work array it was zeroed and the
//! scheme behaved like an explicit one).
//!
//! Test mechanism: a chain of N = 70 isomers S0 ⇔ S1 ⇔ … ⇔ S69 (identical thermodynamics and molar mass, so every
//! reversible reaction has K_c = 1 and equal forward and reverse rate constants k), written to a temporary Cantera
//! YAML file. The rates are linear, dY_i/dt = k (Y_{i−1} − 2 Y_i + Y_{i+1}) with reflecting ends: the graph Laplacian
//! of a path, whose eigenpairs are known in closed form (λ_m = −2k(1 − cos(mπ/N)), φ_m(i) = cos(mπ(i + ½)/N),
//! m = 0 … N − 1). Starting from Y_i = 1/20 for i < 20, the exact solution is
//!     Y_i(t) = 1/N + Σ_{m≥1} a_m φ_m(i) exp(λ_m t),  a_m = (2/N) Σ_j Y_j(0) φ_m(j).
//! k is chosen so that the slowest mode decays by e^{−3} within dt = 1 ms (λ_1 dt = −3, k = 1.9e6 1/s), which makes
//! the system stiff: the fastest eigenvalue is 2600 times the slowest, 4 k dt = 7800 per step. An L-stable implicit
//! method integrates it in about 750 steps of error control; an explicit scheme is limited to h < 1/(2k) and
//! needs more than 3900 steps, so the step guard of `react` (2000 steps) fires with "too many steps".
//!
//! Tolerances: error control uses rtol 1e-3 and atol 1e-7 on every step; a replica of the integrator in numpy gives a
//! maximum error of 8.8e-6 in the mass fractions (the mean fraction is 0.0143, the decaying part 1.2e-3 at the
//! first species); 3e-5 leaves a factor 3 over that. Mass is conserved to round-off (the fractions are normalized).

use crate::common::assert_abs_below;
use omp::gas::nozzle_fv::kinetics::{Kinetics, Scratch};

const N: usize = 70;
const BLOCK: usize = 20;
const DT: f64 = 1e-3;

fn write_mechanism(k: f64) -> std::path::PathBuf {
    let mut y = String::from(
        "units: {length: m, quantity: kmol, activation-energy: J/kmol}\nphases:\n- name: chain\n  thermo: ideal-gas\n  elements: [N]\n  species: [",
    );
    y += &(0..N).map(|i| format!("S{i}")).collect::<Vec<_>>().join(", ");
    y += "]\nspecies:\n";
    for i in 0..N {
        y += &format!("- name: S{i}\n  composition: {{N: 2}}\n  thermo: {{model: constant-cp, cp0: 29.1}}\n");
    }
    y += "reactions:\n";
    for i in 0..N - 1 {
        y += &format!("- equation: S{i} <=> S{}\n  rate-constant: {{A: {k:.3}, b: 0, Ea: 0}}\n", i + 1);
    }
    let path = std::env::temp_dir().join(format!("omp_isomer_chain_{}_{}.yaml", N, std::process::id()));
    std::fs::write(&path, y).unwrap();
    path
}

#[test]
fn species_jacobian_is_kept_for_mechanisms_above_64_species() {
    let k = 3.0 / (DT * 2.0 * (1.0 - (std::f64::consts::PI / N as f64).cos()));
    let path = write_mechanism(k);
    let mech = omp::gas::thermo::load(path.to_str().unwrap(), "").unwrap();
    assert_eq!(mech.n(), N);
    let kin = Kinetics::load(&mech).unwrap();
    assert_eq!(kin.n_reactions(), N - 1);

    let mut y = vec![0.0; N];
    for v in y.iter_mut().take(BLOCK) {
        *v = 1.0 / BLOCK as f64;
    }
    let y0 = y.clone();
    let mut scratch = Scratch::new(N);
    let mut h = 0.0;
    let steps =
        kin.react(&mech, 1.0, 300.0, &mut y, DT, &mut h, &mut scratch).unwrap_or_else(|e| panic!("react failed: {e}"));
    let _ = std::fs::remove_file(&path);

    // exact solution from the eigen-decomposition of the path Laplacian
    let pi = std::f64::consts::PI;
    let phi = |m: usize, i: usize| (m as f64 * pi * (i as f64 + 0.5) / N as f64).cos();
    let mut exact = vec![1.0 / N as f64; N];
    for m in 1..N {
        let lam = -2.0 * k * (1.0 - (m as f64 * pi / N as f64).cos());
        let a = 2.0 / N as f64 * (0..N).map(|j| y0[j] * phi(m, j)).sum::<f64>();
        for (i, e) in exact.iter_mut().enumerate() {
            *e += a * phi(m, i) * (lam * DT).exp();
        }
    }
    let err = y.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(
        err < 3e-5,
        "largest mass-fraction error {err:e} after {steps} steps (first species {} vs exact {})",
        y[0],
        exact[0]
    );
    let sum: f64 = y.iter().sum();
    assert_abs_below(sum, 1.0, 1e-12, "mass fractions sum to");
    assert!(y.iter().all(|v| *v >= 0.0), "negative mass fraction");
    assert!(steps < 1500, "{steps} steps: the species Jacobian is not used (an explicit scheme needs > 3900)");
}
