//! Generalized modal masses (`Sim::modal_generalized_mass`, shapes scaled so that the largest velocity-level
//! coordinate is 1) of a clamped-free Euler-Bernoulli beam, L = 1 m, 20 mm x 10 mm section, E = 2e11 Pa,
//! rho = 7800 kg/m^3, 20 elements, no gravity.
//!
//! References (closed forms, derived independently of the code):
//! * Axial mode (the one with the largest effective mass along x, found at c/(4L) = sqrt(E/rho)/(4L) = 1266 Hz):
//!   u(x) = sin(pi x / 2L), its largest coordinate is 1 (the rotations are zero), so
//!   M = rho A * int_0^L sin^2(pi x/2L) dx = rho A L / 2 = 1.56 kg. The axial mode carries 8/pi^2 of the beam mass
//!   in effective mass. A uniform-density finite-element discretisation changes the mass by far less than 1 %,
//!   tolerance 1.5 %.
//! * First bending mode (the lowest mode, 8.18 Hz = 3.5160 sqrt(EI/(rho A))/(2 pi L^2) about the weak axis; the other
//!   axis is a factor 2 higher): phi(x) = cosh(bx) - cos(bx) - s (sinh(bx) - sin(bx)), bL = 1.875104, s = 0.734096,
//!   with int phi^2 dx = L (quadrature of the closed form), max phi = phi(L) = 2.0000 and max |phi'| = 2.7530/L
//!   (at the tip, where the rotation coordinates of the beam nodes are the slopes). The bridge scales the shape by the
//!   largest of ALL velocity-level coordinates (displacements and rotations), here the tip rotation 2.7530 for L = 1 m, so
//!   M = rho A L / 2.7530^2 = 0.13194 rho A L = 0.2058 kg. (Normalised by the displacement alone it would be
//!   rho A L / 4 = 0.39 kg: the two conventions are 90 % apart, so the check tells them apart.) Tolerance 2 %
//!   for the 20-element slope and the quadrature of the nodal mass matrix.
//!
//! The section is not square so that the two bending directions are not degenerate and the first mode is a pure
//! bending mode rather than an arbitrary mix of the two directions.

use crate::common::*;
use omp::assemble::assemble;

#[test]
fn cantilever_generalized_modal_masses() {
    let (l, wy, wz, e, rho) = (1.0f64, 0.01f64, 0.02f64, 2.0e11f64, 7800.0f64);
    let area = wy * wz;
    let mass = rho * area * l;

    let mut bld = B::new("cantilever", "");
    let bm = bld.add("fe_line", "Beam", 300.0, 100.0, &[("element", ch("Euler beam")), ("size", n(0.05)), ("min_size", n(0.05)), ("wy", n(wy)), ("wz", n(wz)), ("E", n(e)), ("nu", n(0.3)), ("rho", n(rho)), ("gravity", b(false))]);
    bld.set_fe(bm, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let mut p = bld.p;
    p.study.kind = StudyKind::Modal;
    p.study.gravity = [0.0; 3];

    let mut built = assemble(&p, 0).expect("assembly");
    built.sim.initialize().expect("initialize");
    // modes below the axial one: 7 + 4 bending modes about the two axes, 1 torsion mode
    let nmodes = 18;
    let modes = built.sim.modal_solve(nmodes, false).expect("modal solve");
    assert!(modes.len() >= 14, "{} modes", modes.len());
    let (_, eff) = built.sim.modal_effective_mass(modes.len()).expect("effective masses");
    let gm = built.sim.modal_generalized_mass(modes.len()).expect("generalized masses");
    assert_eq!(gm.len(), modes.len());

    // first bending mode about the weak axis
    let i_weak = wz * wy.powi(3) / 12.0;
    let f1 = 1.875104f64.powi(2) / (2.0 * std::f64::consts::PI * l * l) * (e * i_weak / (rho * area)).sqrt();
    // Chrono's Euler beam has a lumped mass and, to keep the mass matrix regular, an artificial rotary inertia of rho A / 500
    // per unit length about the bending axes (ChBeamSectionEuler: JzzJyy_factor = 1/500). Together they lower the first
    // frequency of this cantilever by 0.58 % at 20 elements (generalized eigenproblem of the Hermite stiffness with that
    // mass: -0.915 %, -0.577 %, -0.492 %, -0.471 % at 10, 20, 40, 80 elements; the limit -0.46 % is the rotary inertia, the
    // rest the lumping, which scales with 1/N^2). The run gives -0.577 %; the tolerance is 1 %.
    assert!(rel(modes[0].0, f1) < 1e-2 && rel(modes[0].0, f1 * (1.0 - 0.00577)) < 2e-4, "first bending frequency {} Hz vs {} Hz", modes[0].0, f1);
    let slope_max = 2.753008;
    let m_bend = mass / (slope_max * slope_max);
    assert!(
        rel(gm[0], m_bend) < 0.02,
        "bending mode generalized mass {:.4} kg vs {:.4} kg (shape scaled by the largest coordinate including rotations; {:.4} kg would be a displacement-only scaling)",
        gm[0],
        m_bend,
        mass / 4.0
    );

    // axial mode: the mode with the largest effective mass along x
    let k = (0..eff.len()).max_by(|&a, &b| eff[a][0].total_cmp(&eff[b][0])).unwrap();
    let f_ax = (e / rho).sqrt() / (4.0 * l);
    assert!(rel(modes[k].0, f_ax) < 0.01, "axial mode {} Hz vs {} Hz", modes[k].0, f_ax);
    assert!(rel(eff[k][0], 8.0 / std::f64::consts::PI.powi(2) * mass) < 0.02, "axial effective mass {} kg", eff[k][0]);
    assert!(rel(gm[k], mass / 2.0) < 0.015, "axial mode generalized mass {:.4} kg vs {:.4} kg", gm[k], mass / 2.0);
}
