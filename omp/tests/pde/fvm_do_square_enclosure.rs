//! Discrete-ordinates radiation (`omp::pde::fvm::radiation_do`): isothermal absorbing–emitting gray
//! medium (κL = 1) in a square enclosure with cold black walls (Modest 2013, *Radiative Heat
//! Transfer*, 3rd ed., §15 benchmark of the 2D enclosure; Kim & Lee 1988, Int. J. Heat Mass
//! Transfer 31:1711).
//!
//! Reference: exact wall flux of the infinitely long square duct, integrated in the test with the
//! Bickley function Ki₃ (path length r(φ) to the opposite boundary in the cross-section):
//! q(x)/σT⁴ = 1 − (2/π) ∫_{−π/2}^{π/2} cos φ Ki₃(κ r(φ)) dφ, which reduces to 1 − 2E₃(κL) for a
//! slab. Prototype values: 0.635935 at the wall centre, 0.595808 at x = L/4.
//!
//! The step scheme with S₈ carries ray effects and first-order smearing: prototype errors −2.9 % /
//! −0.95 % (centre / quarter) on 40 × 40 cells. A product quadrature (8 polar × 32 azimuthal angles)
//! removes most of the ray effect: −0.74 % / −0.53 % on 40 × 40, −0.24 % / −0.15 % on 80 × 80.
//! Asserted: S₈ 40 × 40 within 4 %, product 8 × 32 on 60 × 60 within 1.5 %, energy balance 10⁻⁹.

use omp::pde::fvm::mesh::{V3, graded, structured_2d};
use omp::pde::fvm::radiation_do::{DoSolver, Quadrature, RadBc, SIGMA_SB, Spectral};

fn ki3(x: f64) -> f64 {
    let n = 400;
    let h = std::f64::consts::FRAC_PI_2 / n as f64;
    (0..n)
        .map(|i| {
            let t = (i as f64 + 0.5) * h;
            t.cos().powi(2) * (-x / t.cos()).exp()
        })
        .sum::<f64>()
        * h
}

fn exact(xp: f64, l: f64, kap: f64) -> f64 {
    let n = 4000;
    let h = std::f64::consts::PI / n as f64;
    let mut s = 0.0;
    for i in 0..n {
        let p = -std::f64::consts::FRAC_PI_2 + (i as f64 + 0.5) * h;
        let (dx, dy) = (p.sin(), p.cos());
        let mut r = l / dy;
        if dx > 0.0 {
            r = r.min((l - xp) / dx);
        }
        if dx < 0.0 {
            r = r.min(-xp / dx);
        }
        s += p.cos() * ki3(kap * r);
    }
    1.0 - 2.0 / std::f64::consts::PI * s * h
}

fn run(n: usize, q: Quadrature) -> (f64, f64, f64) {
    let xs = graded(n, 1.0, 1.0);
    let e = 1e-9;
    let mesh = structured_2d(&xs, &xs, 1.0, &|_, _| true)
        .build(&|c: V3, _n: V3| if c[1] < e { "bottom".into() } else { "walls".into() }, &[])
        .unwrap();
    let bc = vec![RadBc::Wall { t: 0.0, emissivity: 1.0 }; mesh.patches.len()];
    let mut s = DoSolver::new(&mesh, q, Spectral::Gray { kappa: 1.0 }, 0.0, bc).unwrap();
    s.tol = 1e-13;
    let t = (1.0 / SIGMA_SB).powf(0.25);
    let r = s.solve(&mesh, &vec![t; mesh.n_cells()]).unwrap();
    assert!(r.converged);
    let pb = mesh.patch("bottom").unwrap();
    let mut prof: Vec<(f64, f64)> =
        mesh.patches[pb].faces().map(|f| (mesh.face_center[f][0], r.wall_flux[f - mesh.n_internal])).collect();
    prof.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let at = |x: f64| {
        let k = prof.iter().position(|p| p.0 >= x).unwrap().max(1);
        let (a, b) = (prof[k - 1], prof[k]);
        a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
    };
    (at(0.5), at(0.25), (r.power_medium - r.power_boundary).abs() / r.power_medium)
}

#[test]
fn fvm_do_square_enclosure() {
    let (r50, r25) = (exact(0.5, 1.0, 1.0), exact(0.25, 1.0, 1.0));
    println!("exact q/σT⁴: centre {r50:.6}, quarter {r25:.6}");
    assert!((r50 - 0.635935).abs() < 2e-5 && (r25 - 0.595808).abs() < 2e-5);
    let (c, q, bal) = run(40, Quadrature::LevelSymmetric(8));
    println!(
        "S8 40x40: centre {c:.5} ({:+.2e}), quarter {q:.5} ({:+.2e}), balance {bal:.1e}",
        c / r50 - 1.0,
        q / r25 - 1.0
    );
    assert!((c / r50 - 1.0).abs() < 0.04 && (q / r25 - 1.0).abs() < 0.04);
    assert!(bal < 1e-9);
    let (c, q, bal) = run(60, Quadrature::Product { n_polar: 8, n_azimuth: 32 });
    println!(
        "P8x32 60x60: centre {c:.5} ({:+.2e}), quarter {q:.5} ({:+.2e}), balance {bal:.1e}",
        c / r50 - 1.0,
        q / r25 - 1.0
    );
    assert!((c / r50 - 1.0).abs() < 0.015 && (q / r25 - 1.0).abs() < 0.015);
    assert!(bal < 1e-9);
}
