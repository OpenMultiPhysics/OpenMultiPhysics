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
    assert!((out.coverage - 1.0).abs() < 1e-9, "coverage {}", out.coverage);
    let dowell = [51.676, 68.143, 82.861, 97.323, 112.170];
    for (x, y) in out.f_coupled.iter().zip(dowell) {
        assert!((x / y - 1.0).abs() < 5e-3, "{x} Hz vs Dowell {y} Hz");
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
