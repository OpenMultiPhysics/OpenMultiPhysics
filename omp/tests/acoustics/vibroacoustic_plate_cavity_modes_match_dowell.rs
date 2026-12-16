//! Vibroacoustic Cavity component (`vibroacoustic_cavity`) of the example `vac_plate_cavity`: an aluminium panel 0.5 × 0.4 m, 1 mm thick
//! (E = 70 GPa, ν = 0.3, ρ = 2700 kg/m³), simply supported on all edges, closes an air-filled box 0.1 m deep (ρ = 1.21 kg/m³, c = 343 m/s).
//!
//! * In vacuo plate modes (Leissa, Vibration of Plates; Dowell, Gorman and Smith 1977): f_mn = (π/2) sqrt(D/(ρ h)) ((m/a)² + (n/b)²),
//!   D = E h³/(12 (1 − ν²)): 24.81 (1,1), 53.85 (2,1), 70.19 (1,2), 99.23 (2,2), 102.26 Hz (3,1). Tolerance 1.2 %: the 20 × 16 shell mesh
//!   is a little too soft at the higher modes (largest deviation 0.8 % at (2,2)).
//! * Coupled modes (Dowell, Gorman and Smith 1977, modal solution with 12 plate modes and rigid-wall cavity modes): 51.68, 68.14, 82.86, 97.32,
//!   112.17, 145.61 Hz; the trapped air stiffens the volume-displacing (1,1) mode from 24.8 to about 97 Hz. Tolerance 1.5 % (largest
//!   deviation 1.1 % at the sixth mode, a combination of the finite element mesh and the 12 mode truncation of the reference).
//! * Rigid-wall cavity modes of the box: f = c/2 sqrt((i/0.5)² + (j/0.4)² + (k/0.1)²) = 343.0 (1,0,0), 428.75 (0,1,0), 549.1 (1,1,0), 686.0
//!   (2,0,0), 809.0 (2,1,0), 857.5 (0,2,0), 923.5 (1,2,0), 1029 (3,0,0), 1098 Hz (2,2,0) after the constant mode at 0 Hz. Tolerance 0.5 %
//!   (P2 finite elements, largest deviation 0.05 %).
//! * The interface between plate and air is fully covered, and the power balance of the response (force input = structural loss + power into
//!   the air) closes to round-off (< 1e-8).
//! The run takes about 11 s.

use crate::common::*;

fn metric(r: &CaseResult, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == "Air cavity" && m.1 == name)
        .unwrap_or_else(|| {
            panic!(
                "metric {name} (have {:?})",
                r.metrics.iter().filter(|m| m.0 == "Air cavity").map(|m| m.1.clone()).collect::<Vec<_>>()
            )
        })
        .2
}

#[test]
fn plate_backed_cavity_modes_match_the_closed_forms_and_dowell() {
    let r = run(&demo_id("vac_plate_cavity"), 0);
    let check = |label: &str, got: f64, expected: f64, tol: f64| {
        let err = (got - expected).abs() / expected;
        assert!(err < tol, "{label}: {got:.3} Hz vs {expected:.3} Hz ({:.2} % > {:.2} %)", 100.0 * err, 100.0 * tol);
    };

    // in vacuo plate modes
    let (e, nu, rho, h, a, b): (f64, f64, f64, f64, f64, f64) = (7.0e10, 0.3, 2700.0, 0.001, 0.5, 0.4);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let f_mn =
        |m: f64, n: f64| 0.5 * std::f64::consts::PI * (d / (rho * h)).sqrt() * ((m / a).powi(2) + (n / b).powi(2));
    let in_vacuo = [f_mn(1.0, 1.0), f_mn(2.0, 1.0), f_mn(1.0, 2.0), f_mn(2.0, 2.0), f_mn(3.0, 1.0)];
    for (k, f) in in_vacuo.iter().enumerate() {
        check(&format!("in vacuo f {}", k + 1), metric(&r, &format!("in vacuo f {}", k + 1)), *f, 0.012);
    }

    // coupled modes (Dowell et al. 1977)
    for (k, f) in [51.68, 68.14, 82.86, 97.32, 112.17, 145.61].iter().enumerate() {
        check(&format!("coupled f {}", k + 1), metric(&r, &format!("coupled f {}", k + 1)), *f, 0.015);
    }
    // the air spring stiffens the (1,1) mode far above its in vacuo value
    assert!(metric(&r, "coupled f 4") > 3.5 * metric(&r, "in vacuo f 1"), "air spring on the (1,1) mode");

    // rigid-wall cavity modes
    let c = 343.0;
    let f_ijk = |i: f64, j: f64, k: f64| 0.5 * c * ((i / 0.5).powi(2) + (j / 0.4).powi(2) + (k / 0.1).powi(2)).sqrt();
    let cavity = [
        f_ijk(1.0, 0.0, 0.0),
        f_ijk(0.0, 1.0, 0.0),
        f_ijk(1.0, 1.0, 0.0),
        f_ijk(2.0, 0.0, 0.0),
        f_ijk(2.0, 1.0, 0.0),
        f_ijk(0.0, 2.0, 0.0),
        f_ijk(1.0, 2.0, 0.0),
        f_ijk(3.0, 0.0, 0.0),
        f_ijk(2.0, 2.0, 0.0),
    ];
    assert!(metric(&r, "cavity f 1 (rigid walls)").abs() < 1.0, "constant pressure mode at 0 Hz");
    for (k, f) in cavity.iter().enumerate() {
        check(
            &format!("cavity f {} (rigid walls)", k + 2),
            metric(&r, &format!("cavity f {} (rigid walls)", k + 2)),
            *f,
            0.005,
        );
    }

    assert!((metric(&r, "interface coverage") - 1.0).abs() < 1e-9, "the panel covers the whole cavity opening");
    assert!(
        metric(&r, "power balance error (relative)").abs() < 1e-8,
        "power balance {}",
        metric(&r, "power balance error (relative)")
    );
}
