//! Two-way structural–acoustic coupling, 1D-exact case: a rigid piston (mass M = 0.05 kg on a spring K = 2·10⁴ N/m)
//! closes one end of a rigid tube of length L = 1 m and cross-section A = 0.1 × 0.1 m² filled with air
//! (ρ = 1.2 kg/m³, c = 340 m/s). The cavity is meshed in 3D (P2 tetrahedra, 40 × 1 × 1 Kuhn cubes); the piston is one
//! structural mode with uniform normal displacement into the fluid.
//!
//! 1. Closed tube: plane waves p = P cos k(L − x) give the exact frequency equation
//!        K − ω² M + ρ c A ω cot(ωL/c) = 0
//!    (piston force balance with the momentum equation at x = 0; Kinsler et al., *Fundamentals of Acoustics*, §10.?;
//!    the low-frequency limit is the air spring ρc²A/L). Roots 98.9597, 175.9159, 342.2465, 511.4292 Hz (numpy
//!    bisection). The coupled modal solution with 10 cavity modes and the residual-flexibility correction must match
//!    to 2·10⁻⁴ relative (prototype with a 1D FE tube: 98.9600 / 175.9179 / 342.2610 / 511.4770 Hz at 200 P1
//!    elements; without the correction 99.18 Hz, i.e. +0.2 % — asserted worse).
//! 2. Tube with an anechoic end (impedance wall Z = ρc at x = L): the fluid reacts as the plane-wave impedance ρcA,
//!    so the monolithic harmonic response is X = F / (K(1 + jη) − ω²M + jωρcA) at every frequency (< 10⁻³ relative
//!    on the mesh), and the discrete power balance closes to round-off: ½Re(F v*) = structural loss + power into
//!    the fluid, and the power into the fluid = power absorbed at the wall (both < 10⁻⁹ relative).

use crate::common::assert_abs_below;
use num_complex::Complex64 as C;
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::vibroacoustic::{Cavity, StructuralModes};
use std::f64::consts::PI;
use std::sync::Arc;

#[test]
fn pde_vibroacoustic_piston_tube() {
    let (rho, c, l, w_side) = (1.2, 340.0, 1.0, 0.1);
    let area = w_side * w_side;
    let (mp, kp): (f64, f64) = (0.05, 2.0e4);
    let mesh = SimplexMesh::brick([0.0; 3], [l, w_side, w_side], [40, 1, 1]).unwrap();
    let space = Space::new(&mesh, SpaceKind::P2);
    let modes =
        StructuralModes { omega: vec![(kp / mp).sqrt()], mass: vec![mp], shape: Arc::new(|_: usize, _: [f64; 3]| 1.0) };
    let mut cav = Cavity::new(&mesh, &space, rho, c, &[0], &modes, 4).unwrap(); // tag 0: x = 0
    let csum: f64 = cav.coupling[0].iter().sum();
    assert_abs_below(csum, area, 1e-12, "∫ N_j over the piston vs area");

    // 1. coupled modes of the closed tube
    let exact = [98.9597, 175.9159, 342.2465, 511.4292];
    let r = cav.coupled_modes(&modes, 10, true).unwrap();
    let f = r.frequencies_hz();
    println!("coupled (residual) {:?}", &f[..5]);
    for (a, e) in f.iter().zip(exact) {
        assert_abs_below(a / e, 1.0, 2e-4, &format!("{a} Hz vs exact {e} Hz"));
    }
    assert!(r.structural_fraction[0] > 0.5, "the first mode is piston dominated");
    let r0 = cav.coupled_modes(&modes, 10, false).unwrap();
    let f0 = r0.frequencies_hz()[0];
    assert!(
        (f0 / exact[0] - 1.0).abs() > 5.0 * (f[0] / exact[0] - 1.0).abs(),
        "residual correction does not help: {f0} vs {}",
        f[0]
    );

    // 2. anechoic termination at x = L (tag 1)
    cav.add_wall(&mesh, &space, &[1], C::new(rho * c, 0.0)).unwrap();
    let eta = 0.02;
    for fhz in [40.0, 100.7, 250.0, 600.0] {
        let w = 2.0 * PI * fhz;
        let resp = cav.harmonic_response(&modes, &[C::new(1.0, 0.0)], w, eta).unwrap();
        let x_exact =
            C::new(1.0, 0.0) / (C::new(kp, kp * eta) - C::new(w * w * mp, 0.0) + C::new(0.0, w * rho * c * area));
        let err = (resp.q[0] - x_exact).norm() / x_exact.norm();
        println!(
            "f = {fhz} Hz: X = {} vs {x_exact} (rel. error {err:.2e}); P_in {:.6e} = P_s {:.6e} + P_f {:.6e}, P_wall {:.6e}",
            resp.q[0], resp.power_in, resp.power_structure, resp.power_to_fluid, resp.power_walls
        );
        assert!(err < 1e-3, "f = {fhz} Hz: response error {err}");
        let scale = resp.power_in.abs();
        assert_abs_below(
            resp.power_in - resp.power_structure,
            resp.power_to_fluid,
            1e-9 * scale,
            "structure power balance",
        );
        assert_abs_below(resp.power_to_fluid, resp.power_walls, 1e-9 * scale, "interface / wall power balance");
        assert!(resp.power_walls > 0.0);
    }
}
