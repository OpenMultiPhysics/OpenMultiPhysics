//! POD of a 1D heat-equation snapshot set (Fourier series solution of u_t = α u_xx on [0, L], u = 0 at
//! both ends, seven sine modes with amplitudes 1/k): the rank-r projection error equals the discarded
//! energy Σ_{k≥r} σ_k² (Eckart–Young–Mirsky), the data has rank 7, the energy criterion picks the
//! smallest sufficient rank and a weighted POD basis is W-orthonormal.

use crate::common::measure;
use omp::rom::{Pod, PodOptions};
use std::f64::consts::PI;

const ALPHA: f64 = 1e-2; // m²/s
const L: f64 = 1.0; // m

fn snapshots() -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = 201;
    let x: Vec<f64> = (0..n).map(|i| L * i as f64 / (n - 1) as f64).collect();
    let snaps = (0..=100)
        .map(|j| {
            let t = 0.1 * j as f64;
            x.iter()
                .map(|&xi| {
                    (1..=7)
                        .map(|k| {
                            (1.0 / k as f64)
                                * (-ALPHA * (k as f64 * PI / L).powi(2) * t).exp()
                                * (k as f64 * PI * xi / L).sin()
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    (x, snaps)
}

#[test]
fn pod_projection_error_equals_discarded_energy() {
    let (_, snaps) = snapshots();
    let full = Pod::fit(&snaps, &PodOptions { energy: 1.0, max_rank: 0, center: false, weights: None }).unwrap();
    assert_eq!(full.rank, 7, "the snapshot set has exactly seven independent sine modes");
    // The sine modes sin(k pi x_i / L) are discretely orthogonal on the 201 grid points (sum over i of
    // sin^2 = (n - 1) / 2 = 100 for k < 200), so the total energy of the uncentered snapshot matrix follows from the
    // modal amplitudes a_k(t_j) = e^{-alpha (k pi / L)^2 t_j} / k alone: sum sigma^2 = ||X||_F^2 = 100 sum a_k^2.
    let mut total = 0.0;
    for j in 0..=100 {
        let t = 0.1 * j as f64;
        for k in 1..=7 {
            let a = (-ALPHA * (k as f64 * PI / L).powi(2) * t).exp() / k as f64;
            total += 100.0 * a * a;
        }
    }
    let sigma_sq: f64 = full.sigma.iter().map(|s| s * s).sum();
    measure("pod_heat_total_energy", sigma_sq, total);
    assert!((sigma_sq - total).abs() < 1e-9 * total, "sum sigma^2 = {sigma_sq} vs modal energy {total}");
    for r in [1usize, 2, 3, 5] {
        let pod = Pod::fit(&snaps, &PodOptions { energy: 1.0, max_rank: r, center: false, weights: None }).unwrap();
        assert_eq!(pod.rank, r);
        let err2: f64 = snaps
            .iter()
            .map(|s| s.iter().zip(pod.reconstruct(&pod.project(s))).map(|(a, b)| (a - b) * (a - b)).sum::<f64>())
            .sum();
        let tail = pod.discarded_energy();
        let rel = (err2 - tail).abs() / tail;
        println!("r = {r}: ||X - X_r||_F^2 = {err2:.6e}, sum of discarded sigma^2 = {tail:.6e}, rel. diff {rel:.1e}");
        assert!(rel < 1e-8, "r = {r}: projection error {err2} vs discarded energy {tail}");
    }
}

#[test]
fn energy_criterion_picks_smallest_sufficient_rank() {
    let (_, snaps) = snapshots();
    for eps in [0.9, 0.99, 0.9999, 0.999999] {
        let pod = Pod::fit(&snaps, &PodOptions { energy: eps, max_rank: 0, center: true, weights: None }).unwrap();
        assert!(pod.energy_fraction(pod.rank) >= eps * (1.0 - 1e-12));
        assert!(
            pod.rank == 1 || pod.energy_fraction(pod.rank - 1) < eps,
            "energy {eps}: rank {} is not minimal",
            pod.rank
        );
        println!("energy {eps}: rank {}", pod.rank);
    }
}

#[test]
fn weighted_pod_basis_is_w_orthonormal() {
    let (x, snaps) = snapshots();
    let n = x.len();
    let h = x[1] - x[0];
    // trapezoidal quadrature weights [m]
    let w: Vec<f64> = (0..n).map(|i| if i == 0 || i == n - 1 { 0.5 * h } else { h }).collect();
    let pod =
        Pod::fit(&snaps, &PodOptions { energy: 1.0, max_rank: 0, center: true, weights: Some(w.clone()) }).unwrap();
    for a in 0..pod.rank {
        for b in 0..pod.rank {
            let (pa, pb) = (pod.mode(a), pod.mode(b));
            let ip: f64 = (0..n).map(|i| pa[i] * w[i] * pb[i]).sum();
            let expect = if a == b { 1.0 } else { 0.0 };
            assert!((ip - expect).abs() < 1e-10, "<phi_{a}, phi_{b}>_W = {ip}");
        }
    }
    for s in &snaps {
        assert!(pod.relative_error(s) < 1e-10);
    }
}
