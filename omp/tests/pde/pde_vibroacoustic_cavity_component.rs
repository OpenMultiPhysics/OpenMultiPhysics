//! The analysis of the `vibroacoustic_cavity` component (`omp::pde::vibroacoustic_cavity::analyse`) on a modal
//! surface built from the analytic simply supported plate modes, as the Modal study would export them: surface
//! vertices, generalized masses and vertex displacements (no Chrono run needed).
//!
//! Aluminium plate 0.5 × 0.4 m, h = 1 mm, on an air cavity 0.1 m deep (same problem as
//! `pde_vibroacoustic_plate_cavity`). The 12 lowest modes are sampled on a 40 × 32 vertex grid of the plane z = 0
//! (displacement along −z, i.e. into the cavity below; scaled to a largest value of 1, modal mass ρhab/4); the
//! component interpolates them linearly over the surface triangles onto the face quadrature points
//! (interpolation error (πΔx/L)²/8 ≈ 3·10⁻⁴ for the (3,1) mode).
//! Expected: Dowell, Gorman & Smith (1977) modal solution 51.676, 68.143, 82.861, 97.323, 112.170 Hz; asserted
//! within 0.5 %. Power balance of the point-force response (force input = structural loss + interface power,
//! rigid walls: interface power ≈ 0 in the mean) and of the source response with absorbing walls
//! (wall power = interface power + source power) to 1e-8 relative (both are algebraic identities of the
//! discrete system). The part covers the whole interface face: coverage 1.

use crate::common::assert_abs_below;
use omp::pde::sparse::C64;
use omp::pde::vibroacoustic_cavity::{Config, analyse};
use omp::wbm_link::ModalSurface;
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

fn plate_surface() -> ModalSurface {
    let (e, nu, rp, h): (f64, f64, f64, f64) = (70e9, 0.3, 2700.0, 1e-3);
    let (a, b) = (0.5, 0.4);
    let dflex = e * h * h * h / (12.0 * (1.0 - nu * nu));
    let mut sm: Vec<(usize, usize, f64)> = Vec::new();
    for m in 1..8 {
        for n in 1..8 {
            sm.push((m, n, PI / 2.0 * (dflex / (rp * h)).sqrt() * ((m as f64 / a).powi(2) + (n as f64 / b).powi(2))));
        }
    }
    sm.sort_by(|x, y| x.2.total_cmp(&y.2));
    sm.truncate(12);
    let (nx, ny) = (40usize, 32usize);
    let mut verts = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            verts.push([a * i as f64 / nx as f64, b * j as f64 / ny as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut tris = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let shapes: Vec<Vec<[f64; 3]>> = sm
        .iter()
        .map(|&(m, n, _)| {
            verts
                .iter()
                .map(|v| [0.0, 0.0, -(m as f64 * PI * v[0] / a).sin() * (n as f64 * PI * v[1] / b).sin()])
                .collect()
        })
        .collect();
    ModalSurface {
        name: "plate".into(),
        verts,
        tris,
        freqs: sm.iter().map(|s| s.2).collect(),
        mass: vec![rp * h * a * b / 4.0; 12],
        shapes,
    }
}

fn config() -> Config {
    Config {
        name: "cavity".into(),
        size: [0.5, 0.4, 0.1],
        origin: [0.0, 0.0, -0.1],
        face: 0,
        order: 2,
        h: 0.05,
        n_cavity_modes: 12,
        residual: true,
        rho: 1.21,
        c: 343.0,
        zeta: None,
        eta: 0.01,
        f_rigid: 0.1,
        excitation: 1,
        force: 1.0,
        force_point: [0.1, 0.1, 0.0],
        force_dir: [0.0, 0.0, -1.0],
        q_src: 1e-4,
        src_point: [0.12, 0.17, -0.03],
        freqs: (0..29).map(|i| 20.0 + 5.0 * i as f64).collect(),
        probes: vec![[0.25, 0.2, -0.05]],
    }
}

#[test]
fn pde_vibroacoustic_cavity_component() {
    let surf = plate_surface();
    let stop = AtomicBool::new(false);
    let out = analyse(&config(), &surf, &stop, &mut |s| println!("{s}")).unwrap();
    println!("in vacuo {:?}\ncoupled {:?}\ncoverage {}", &out.f_vacuo[..5], &out.f_coupled[..6], out.coverage);
    assert_abs_below(out.coverage, 1.0, 1e-9, "coverage");
    let dowell = [51.676, 68.143, 82.861, 97.323, 112.170];
    for (x, y) in out.f_coupled.iter().zip(dowell) {
        assert_abs_below(x / y, 1.0, 5e-3, &format!("{x} Hz vs Dowell {y} Hz"));
    }
    assert!(out.n_valid >= 5);
    assert!(out.balance_error < 1e-8, "force response power balance {}", out.balance_error);
    assert!(out.spectra.iter().any(|s| s.name == "SPL at probe 1" && s.data.iter().all(|v| v.is_finite())));

    // volume-velocity source with absorbing side walls (ζ = 2)
    let mut cfg = config();
    cfg.excitation = 2;
    cfg.zeta = Some(C64::new(2.0, 0.0));
    let out = analyse(&cfg, &surf, &stop, &mut |_| {}).unwrap();
    assert!(out.balance_error < 1e-8, "source response power balance {}", out.balance_error);
    let src = out.spectra.iter().find(|s| s.name == "source power").expect("source power");
    let wall = out.spectra.iter().find(|s| s.name == "power absorbed by the walls").expect("wall power");
    assert!(
        src.data.iter().all(|&p| p > 0.0) && wall.data.iter().all(|&p| p > 0.0),
        "a monopole in an absorbing cavity delivers and the walls absorb power"
    );
}


// Merged from pde/pde_vibroacoustic_plate_cavity.rs
mod merged_pde_vibroacoustic_plate_cavity {
    // Two-way structural–acoustic coupling of a simply supported plate backed by a closed rectangular cavity (the
    // classical problem of Pretlove 1965, *J. Sound Vib.* 2:197–209, and Dowell, Gorman & Smith 1977, *J. Sound Vib.*
    // 52:519–542).
    //
    // Aluminium plate 0.5 × 0.4 m, h = 1 mm (E = 70 GPa, ν = 0.3, ρ = 2700 kg/m³) on an air cavity 0.1 m deep
    // (ρ = 1.21 kg/m³, c = 343 m/s). In vacuo the plate modes are ω_mn = π²√(D/ρh)((m/a)² + (n/b)²): 24.81, 53.85,
    // 70.19, 99.23, 102.26 Hz, ...; modal mass ρhab/4. The thin panel is strongly stiffened by the trapped air: the
    // (1,1) mode is pushed from 25 Hz to the 80-115 Hz range. Pretlove's single-mode air spring, f² = f₁₁² + ρc²(∫φ)²/(V m)/(2π)²
    // (96.90 Hz), is the diagonal entry of the air-spring stiffness matrix for the (1,1) shape. The air spring also couples
    // (1,1) to the other odd-odd plate modes ((3,1) at 102 Hz in vacuo, (1,3), ...), which are close in frequency, so the
    // (1,1) motion splits over two coupled modes (a two-line hand check with the plate modes and the uniform-compression
    // air spring only: 84.09 Hz with 84 % of the (1,1) amplitude and 113.46 Hz with 49 %). The diagonal entry is the
    // participation-weighted mean-square frequency of those modes, so it lies between them rather than at either one;
    // the mode at 97.3 Hz is the (2,2) mode, which has no net volume change and is hardly shifted by the air.
    //
    // Reference (computed, not tabulated in the paper): Dowell's modal-interaction solution with the analytic rigid-wall
    // cavity modes cos(iπx/a)cos(jπy/b)cos(kπz/d) and the 12 lowest plate modes, evaluated with a separate numpy script
    // (generalised eigenproblem K x = ω² M x in the plate amplitudes q_s and cavity pressure amplitudes A_n with
    // M_s(ω_s² − ω²) q_s = Σ_n C_ns A_n, Λ_n(ω_n² − ω²) A_n = ρc²ω² Σ_s C_ns q_s, C_ns = ∫ψ_n φ_s dS): 51.676, 68.143,
    // 82.861, 97.323, 112.170, 145.605 Hz with 16³ cavity modes (8³: 51.691 … 145.653, 12³: 51.681 … 145.619, converged
    // to 0.04 %). The values were re-derived from the equations above in a second, independent evaluation; they are
    // regression values of this formulation, not numbers published by Dowell et al. A P1 FE cavity
    // (20 × 16 × 4 Kuhn cubes) with the same formulation as `pde::vibroacoustic` gave 51.683 / 68.156 / 82.873 / 97.354 /
    // 112.192 / 145.671 Hz with 30 cavity modes and the residual correction.
    // Here: P2 tetrahedra on 10 × 8 × 2 Kuhn cubes, 12 cavity modes + residual correction; asserted within 0.3 % of the
    // modal-interaction reference, and Pretlove's single-mode estimate between the coupled modes that carry the (1,1) motion.

    use crate::common::assert_abs_below;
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
            assert_abs_below(x / y, 1.0, 3e-3, &format!("{x} Hz vs Dowell {y} Hz"));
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
}
