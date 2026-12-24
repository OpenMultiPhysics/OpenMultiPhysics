//! Rayleigh integral of a baffled circular piston (radius a = 50 mm, v = 1 m/s, air ρ = 1.204 kg/m³, c = 343.2 m/s) on
//! a 16-ring triangle mesh against the closed forms
//!     W = ½ρc·πa²v²·R1(2ka),   R1(x) = 1 − 2J1(x)/x,     σ = R1(2ka),
//!     p(z) = ρcv·(e^{−jkz} − e^{−jk·sqrt(z² + a²)})  on the axis.
//! The triangulated disc is slightly smaller than the circle (area deficit 0.14 % for 16 rings), which sets the power
//! error to about −0.14 % (|error| < 0.5 % allowed with either quadrature, at ka = 0.1 … 6) and the pressure error to
//! about 7e-4 (|error| < 3e-3 relative).

use crate::common::assert_abs_below;
use num_complex::Complex64 as C;
use omp::acoustics1d::rayleigh as ry;

#[test]
fn piston_power_efficiency_and_axis_pressure_match_closed_forms() {
    let (rho, c, a) = (1.204, 343.2, 0.05);
    let (verts, tris) = ry::disc_mesh(a, 16);
    let panels = ry::panels(&verts, &tris);
    let vn = vec![C::new(1.0, 0.0); panels.len()];
    let area: f64 = panels.iter().map(|p| p.area).sum();
    assert_abs_below(area / (std::f64::consts::PI * a * a), 1.0, 3e-3, &format!("mesh area {area}"));
    for ka in [0.1, 0.3, 1.0, 3.0, 6.0] {
        let k = ka / a;
        let w = k * c;
        let exact = ry::piston_power(rho, c, a, 1.0, k);
        for quad in [ry::Quad::Mid3, ry::Quad::Centroid] {
            let p = ry::power(&panels, &vn, w, rho, c, quad);
            assert_abs_below(p / exact, 1.0, 5e-3, &format!("ka = {ka} {quad:?}: W = {p} vs {exact}"));
        }
        let wp = ry::power(&panels, &vn, w, rho, c, ry::Quad::Mid3);
        let sigma = ry::efficiency(&panels, &vn, wp, rho, c);
        assert_abs_below(sigma / ry::piston_efficiency(k, a), 1.0, 5e-3, &format!("ka = {ka}: σ vs piston efficiency"));
        for z in [0.5, 0.1, 0.02] {
            let p = ry::pressure(&panels, &vn, w, rho, c, [0.0, 0.0, z]);
            let e = ry::piston_axis_pressure(rho, c, a, 1.0, k, z);
            assert!((p - e).norm() / e.norm() < 3e-3, "ka = {ka}, z = {z}: p = {p} vs {e}");
        }
    }
    // the known value at ka = 1: σ = 1 − J1(2)/1 = 0.4233 and W = ½ρc πa² R1
    assert_abs_below(ry::piston_efficiency(1.0 / a, a), 0.4232751922, 1e-8, "ry::piston_efficiency(1.0 / a, a)");
    // mean square velocity of the uniform piston with unit amplitude is ½
    let (ms, s) = ry::mean_square_velocity(&panels, &vn);
    assert!((ms - 0.5).abs() < 1e-12 && (s - area).abs() < 1e-15);
}
