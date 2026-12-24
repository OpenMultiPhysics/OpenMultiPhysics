//! Energy balance of the Rayleigh integral: the sound power W from the surface double integral (velocity-velocity
//! form) must equal the flux of the far-field intensity |p|²/(2ρc) of the pressure from the same Rayleigh integral
//! through a hemisphere in front of the baffle. Baffled piston a = 50 mm, ka = 1, hemisphere radius 100 a (the
//! near-field correction is O(1/(kr)²) = 1e-4), 90 polar steps (midpoint rule): the ratio is 1.00002.

use crate::common::assert_abs_below;
use num_complex::Complex64 as C;
use omp::acoustics1d::rayleigh as ry;
use std::f64::consts::PI;

#[test]
fn radiated_power_equals_far_field_intensity_flux() {
    let (rho, c, a) = (1.204, 343.2, 0.05);
    let (verts, tris) = ry::disc_mesh(a, 16);
    let panels = ry::panels(&verts, &tris);
    let vn = vec![C::new(1.0, 0.0); panels.len()];
    let k = 1.0 / a;
    let w = k * c;
    let power = ry::power(&panels, &vn, w, rho, c, ry::Quad::Mid3);
    let (r, n) = (100.0 * a, 90);
    let dth = PI / 2.0 / n as f64;
    let mut flux = 0.0;
    for i in 0..n {
        let th = (i as f64 + 0.5) * dth;
        let p = ry::pressure(&panels, &vn, w, rho, c, [r * th.sin(), 0.0, r * th.cos()]);
        flux += p.norm_sqr() / (2.0 * rho * c) * 2.0 * PI * r * r * th.sin() * dth;
    }
    assert_abs_below(flux / power, 1.0, 2e-3, &format!("flux {flux} vs power {power}"));
}
