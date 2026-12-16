//! Two-way structural–acoustic coupling of a simply supported plate backed by a closed rectangular cavity (the
//! classical problem of Pretlove 1965, *J. Sound Vib.* 2:197–209, and Dowell, Gorman & Smith 1977, *J. Sound Vib.*
//! 52:519–542).
//!
//! Aluminium plate 0.5 × 0.4 m, h = 1 mm (E = 70 GPa, ν = 0.3, ρ = 2700 kg/m³) on an air cavity 0.1 m deep
//! (ρ = 1.21 kg/m³, c = 343 m/s). In vacuo the plate modes are ω_mn = π²√(D/ρh)((m/a)² + (n/b)²): 24.81, 53.85,
//! 70.19, 99.23, 102.26 Hz, ...; modal mass ρhab/4. The thin panel is strongly stiffened by the trapped air: the
//! (1,1) mode is pushed from 25 Hz to the 80-115 Hz range. Pretlove's single-mode air spring, f² = f₁₁² + ρc²(∫φ)²/(V m)/(2π)²
//! (96.90 Hz), is the diagonal entry of the air-spring stiffness matrix for the (1,1) shape. The air spring also couples
//! (1,1) to the other odd-odd plate modes ((3,1) at 102 Hz in vacuo, (1,3), ...), which are close in frequency, so the
//! (1,1) motion splits over two coupled modes (a two-line hand check with the plate modes and the uniform-compression
//! air spring only: 84.09 Hz with 84 % of the (1,1) amplitude and 113.46 Hz with 49 %). The diagonal entry is the
//! participation-weighted mean-square frequency of those modes, so it lies between them rather than at either one;
//! the mode at 97.3 Hz is the (2,2) mode, which has no net volume change and is hardly shifted by the air.
//!
//! Reference: Dowell's modal-interaction solution with the analytic rigid-wall cavity modes
//! cos(iπx/a)cos(jπy/b)cos(kπz/d) and the 12 lowest plate modes (numpy prototype): 51.676, 68.143, 82.861, 97.323,
//! 112.170, 145.605 Hz with 16³ cavity modes (8³: 51.691 … 145.653, converged to 0.04 %). A P1 FE cavity
//! (20 × 16 × 4 Kuhn cubes) with the same formulation as `pde::vibroacoustic` gave 51.683 / 68.156 / 82.873 / 97.354 /
//! 112.192 / 145.671 Hz with 30 cavity modes and the residual correction.
//! Here: P2 tetrahedra on 10 × 8 × 2 Kuhn cubes, 12 cavity modes + residual correction; asserted within 0.3 % of the
//! Dowell reference, and Pretlove's single-mode estimate between the coupled modes that carry the (1,1) motion.

use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::vibroacoustic::{Cavity, StructuralModes};
use std::f64::consts::PI;
use std::sync::Arc;

#[test]
fn pde_vibroacoustic_plate_cavity() {
    let (e, nu, rp, h): (f64, f64, f64, f64) = (70e9, 0.3, 2700.0, 1e-3);
    let (a, b, d) = (0.5, 0.4, 0.1);
    let (rho, c) = (1.21, 343.0);
    let dflex = e * h * h * h / (12.0 * (1.0 - nu * nu));
    let mut sm: Vec<(usize, usize, f64)> = Vec::new();
    for m in 1..8 {
        for n in 1..8 {
            let w = PI * PI * (dflex / (rp * h)).sqrt() * ((m as f64 / a).powi(2) + (n as f64 / b).powi(2));
            sm.push((m, n, w));
        }
    }
    sm.sort_by(|x, y| x.2.total_cmp(&y.2));
    sm.truncate(12);
    let mm = rp * h * a * b / 4.0;
    let mn: Vec<(usize, usize)> = sm.iter().map(|s| (s.0, s.1)).collect();
    let modes = StructuralModes {
        omega: sm.iter().map(|s| s.2).collect(),
        mass: vec![mm; 12],
        shape: Arc::new(move |k: usize, x: [f64; 3]| {
            (mn[k].0 as f64 * PI * x[0] / a).sin() * (mn[k].1 as f64 * PI * x[1] / b).sin()
        }),
    };
    let mesh = SimplexMesh::brick([0.0; 3], [a, b, d], [10, 8, 2]).unwrap();
    let space = Space::new(&mesh, SpaceKind::P2);
    let cav = Cavity::new(&mesh, &space, rho, c, &[5], &modes, 8).unwrap(); // tag 5: z = d
    let r = cav.coupled_modes(&modes, 12, true).unwrap();
    let f = r.frequencies_hz();
    println!("coupled [Hz] {:?}", &f[..6]);
    let dowell = [51.676, 68.143, 82.861, 97.323, 112.170, 145.605];
    for (x, y) in f.iter().zip(dowell) {
        assert!((x / y - 1.0).abs() < 3e-3, "{x} Hz vs Dowell {y} Hz");
    }
    let phi_int = 4.0 * a * b / (PI * PI);
    let pretlove = (sm[0].2.powi(2) + rho * c * c * phi_int * phi_int / (a * b * d) / mm).sqrt() / (2.0 * PI);
    // coupled modes (among the lowest 8) that carry the (1,1) motion: at least 10 % of the largest participation q²
    let qmax = (0..f.len().min(8)).map(|i| r.q[i][0].powi(2)).fold(0.0, f64::max);
    let share: Vec<usize> = (0..f.len().min(8)).filter(|&i| r.q[i][0].powi(2) >= 0.1 * qmax).collect();
    let (lo, hi) =
        (share.iter().map(|&i| f[i]).fold(f64::INFINITY, f64::min), share.iter().map(|&i| f[i]).fold(0.0, f64::max));
    println!(
        "(1,1) motion in coupled modes {:?} Hz, Pretlove {pretlove} Hz",
        share.iter().map(|&i| f[i]).collect::<Vec<_>>()
    );
    assert!(share.len() >= 2, "the (1,1) motion must split over interacting odd-odd modes");
    assert!(lo < pretlove && pretlove < hi, "Pretlove {pretlove} Hz not between the (1,1) modes {lo} .. {hi} Hz");
    // the air spring pushes the (1,1) mode from 24.8 Hz far up (hand check above: 84.09 Hz, uniform-compression only)
    assert!(lo > 3.0 * sm[0].2 / (2.0 * PI) && (lo / 84.09 - 1.0).abs() < 0.03, "lowest (1,1) mode {lo} Hz");
    assert!(f[0] < sm[1].2 / (2.0 * PI), "the cavity loads the (2,1) mode with mass, lowering it");
}
