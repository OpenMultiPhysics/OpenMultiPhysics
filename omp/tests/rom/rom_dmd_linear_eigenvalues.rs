//! Exact DMD recovers the eigenvalues of a linear map: a 4-state discrete system with eigenvalues
//! 0.95 e^{±0.3i}, 0.8, 0.5 observed through a fixed 50 × 4 linear lift. DMD of 31 snapshots must return
//! the four eigenvalues to round-off, the continuous exponents ln(λ)/Δt, and reproduce the sequence.

use omp::rom::linalg::{DMat, inverse};
use omp::rom::{Dmd, DmdOptions};

fn system() -> (Vec<Vec<f64>>, f64) {
    let (r, th) = (0.95_f64, 0.3_f64);
    let d = DMat::from_rows(&[
        vec![r * th.cos(), -r * th.sin(), 0.0, 0.0],
        vec![r * th.sin(), r * th.cos(), 0.0, 0.0],
        vec![0.0, 0.0, 0.8, 0.0],
        vec![0.0, 0.0, 0.0, 0.5],
    ])
    .unwrap();
    let q = DMat::from_fn(4, 4, |i, j| if i == j { 1.0 } else { 0.3 * ((i * 4 + j) as f64 * 1.7).sin() });
    let a = q.matmul(&d).matmul(&inverse(&q).unwrap());
    let lift = DMat::from_fn(50, 4, |i, j| ((i * 7 + j * 13) as f64 * 0.37).sin() + if i % 4 == j { 1.0 } else { 0.0 });
    let mut z = vec![1.0, -0.4, 0.7, 0.2];
    let mut snaps = vec![lift.matvec(&z)];
    for _ in 0..30 {
        z = a.matvec(&z);
        snaps.push(lift.matvec(&z));
    }
    (snaps, 0.01)
}

#[test]
fn dmd_recovers_eigenvalues_of_linear_map() {
    let (snaps, dt) = system();
    let dmd = Dmd::fit(&snaps, dt, &DmdOptions::default()).unwrap();
    assert_eq!(dmd.rank, 4, "the lifted data has rank 4");
    let mut got = dmd.eigenvalues();
    got.sort_by(|a, b| (a.re, a.im).partial_cmp(&(b.re, b.im)).unwrap());
    let r = 0.95_f64;
    let mut want =
        vec![(0.5, 0.0), (0.8, 0.0), (r * 0.3_f64.cos(), -r * 0.3_f64.sin()), (r * 0.3_f64.cos(), r * 0.3_f64.sin())];
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (g, w) in got.iter().zip(&want) {
        println!("lambda: DMD {:.12} {:+.12}i, exact {:.12} {:+.12}i", g.re, g.im, w.0, w.1);
        assert!((g.re - w.0).abs() < 1e-9 && (g.im - w.1).abs() < 1e-9);
    }
    // continuous exponents: growth ln|λ|/Δt, frequency arg(λ)/(2π Δt)
    let rates = dmd.rates_and_frequencies();
    assert!(rates.iter().any(|(g, f)| (g - 0.8_f64.ln() / dt).abs() < 1e-6 && f.abs() < 1e-6));
    assert!(rates.iter().any(|(g, f)| (g - r.ln() / dt).abs() < 1e-6 && (f.abs() - 0.3 / (std::f64::consts::TAU * dt)).abs() < 1e-6));
    // reconstruction of the whole sequence with the optimal amplitudes
    for k in [0usize, 10, 30] {
        let x = dmd.predict(k as f64 * dt);
        let num: f64 = x.iter().zip(&snaps[k]).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
        let den: f64 = snaps[k].iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(num / den < 1e-8, "snapshot {k}: relative error {}", num / den);
    }
    // the DMD operator as a discrete reduced system reproduces the sequence too
    let sys = dmd.to_reduced_system(&snaps[0]);
    let traj = sys.simulate(&sys.x0, &vec![vec![]; 30], dt);
    let x30 = sys.reconstruct(&traj[30]).unwrap();
    let num: f64 = x30.iter().zip(&snaps[30]).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
    let den: f64 = snaps[30].iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!(num / den < 1e-8);
}
