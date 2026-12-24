//! A simply supported plate mode (1,1), v(x,y) = v0 sin(πx/Lx) sin(πy/Ly), is a baffled source of volume velocity
//! Q = 4 Lx Ly v0/π² and radiates, for kL << 1, like a monopole in a half space: W = ω²ρQ²/(4πc). Plate 0.3 m × 0.2 m,
//! 24 × 16 cells, v0 = 1 m/s, 30 / 50 / 100 Hz: ratio 1.0025, 1.0014, 0.9962 (|error| < 1 % allowed). The (2,2) mode has
//! zero volume velocity and the dipole and quadrupole moments, so its radiation efficiency is smaller than that of the
//! (1,1) mode by many orders at 50 Hz (σ22 ≈ 3.5e-9 against σ11 ≈ 5.3e-3).

use crate::common::assert_abs_below;
use omp::acoustics1d::rayleigh as ry;
use std::f64::consts::PI;

#[test]
fn plate_mode_11_is_monopole_and_mode_22_is_an_inefficient_radiator() {
    let (rho, c) = (1.204, 343.2);
    let (lx, ly) = (0.3, 0.2);
    let (verts, tris) = ry::plate_mesh(lx, ly, 24, 16);
    let panels = ry::panels(&verts, &tris);
    let v11 = ry::plate_mode_velocity(&panels, lx, ly, 1, 1, 1.0);
    let q = 4.0 * lx * ly / (PI * PI);
    for f in [30.0, 50.0, 100.0] {
        let w = 2.0 * PI * f;
        let mono = w * w * rho * q * q / (4.0 * PI * c);
        let p = ry::power(&panels, &v11, w, rho, c, ry::Quad::Mid3);
        assert_abs_below(p / mono, 1.0, 0.01, &format!("{f} Hz: W = {p} vs monopole {mono}"));
    }
    let w = 2.0 * PI * 50.0;
    let v22 = ry::plate_mode_velocity(&panels, lx, ly, 2, 2, 1.0);
    let s11 = ry::efficiency(&panels, &v11, ry::power(&panels, &v11, w, rho, c, ry::Quad::Mid3), rho, c);
    let s22 = ry::efficiency(&panels, &v22, ry::power(&panels, &v22, w, rho, c, ry::Quad::Mid3), rho, c);
    assert!(s22 < 1e-5 * s11, "σ22 = {s22}, σ11 = {s11}");
}
