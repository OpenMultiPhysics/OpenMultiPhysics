//! VBD soft column on a frictionless floor, compressed by its own weight.
//!
//! Source: uniaxial small-strain elasticity. With free sides and no floor friction the axial stress is
//! `sigma = rho g (h - z)`, so the point at height `z` moves down by `u(z) = rho g (h z - z^2 / 2) / E`:
//! the top by `rho g h^2 / (2E)` and the centre of mass by `rho g h^2 / (3E)`. Example
//! `vbd_soft_column_self_weight` (`rho = 1000 kg/m^3`, `h = 0.20 m`): `E = 100 kPa` gives 1.962 mm
//! (top) and 1.308 mm (centre of mass); `E = 200 kPa` halves both.
//!
//! Tolerance 3 %: the base strain is `rho g h / E = 2 %`, so the nonlinear (Neo-Hookean) stiffening and the
//! geometry change are percent-level effects, and the mesh has 2 x 2 x 8 cells.

use crate::common::*;

#[test]
fn vbd_soft_column_compresses_by_rho_g_h2_over_3e() {
    const RHO: f64 = 1000.0;
    const G: f64 = 9.81;
    const H: f64 = 0.20;
    let mut drops = Vec::new();
    for young in [1.0e5_f64, 2.0e5] {
        let mut p = demo_id("vbd_soft_column_self_weight");
        set_attr(&mut p, "vbd_body", "young", n(young));
        let r = run(&p, 0);
        assert!(last(&r, "Column", "kinetic_energy") < 1e-9, "E = {young}: column not at rest");
        let drop = 0.10 - last(&r, "Column", "com_z");
        let top = last(&r, "Column", "max_disp");
        let (drop_ref, top_ref) = (RHO * G * H * H / (3.0 * young), RHO * G * H * H / (2.0 * young));
        assert!(
            rel(drop, drop_ref) < 0.03,
            "E = {young:.0e}: centre-of-mass drop {drop:.6} m vs rho g h^2 / 3E = {drop_ref:.6} m"
        );
        assert!(
            rel(top, top_ref) < 0.03,
            "E = {young:.0e}: top displacement {top:.6} m vs rho g h^2 / 2E = {top_ref:.6} m"
        );
        drops.push(drop);
    }
    assert_rel_close(drops[0] / drops[1], 2.0, 0.03, "doubling E halves the compression");
}
