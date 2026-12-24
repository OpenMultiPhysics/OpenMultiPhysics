//! Thermoviscous (LNS, Zwikker-Kosten / Stinson) wave propagation in a circular duct against the Kirchhoff wide-duct
//! solution. For a shear wavenumber s = a·sqrt(ω/ν) >> 1 the boundary layers are thin and the complex wavenumber of the
//! plane wave tends to
//!     k = ω/c + α (1 − j),     α = (1/(a c))·sqrt(νω/2)·(1 + (γ − 1)/sqrt(Pr))        (e^{+jωt}, a = hydraulic radius).
//! The relative difference of the attenuation −Im k from α is O(1/s): 3.3 % at s = 32, 1.0 % at s = 102 and 0.45 % at
//! s = 228 in air at 20 °C (a = 10 mm), and it must shrink monotonically with s. The phase-speed shift Re k − ω/c equals
//! α to a much better accuracy (below 0.1 % for s >= 32).

use crate::common::assert_abs_below;
use omp::acoustics1d::lns;
use omp::acoustics1d::tmm::*;

#[test]
fn lns_attenuation_tends_to_kirchhoff_with_shear_wavenumber() {
    let gas = Gas::air(293.15, 101325.0);
    let a = 0.01;
    let sec = Section::Circle { d: 2.0 * a };
    let mut last = f64::INFINITY;
    for (s, tol) in [(32.0, 0.040), (102.0, 0.014), (228.0, 0.006)] {
        let w = s * s * gas.nu() / (a * a);
        let wave = lns::wave(&gas, &sec, w);
        let alpha = lns::kirchhoff_alpha(&gas, a, w);
        let err = (-wave.k.im / alpha - 1.0).abs();
        assert!(wave.k.im < 0.0, "s = {s}: passive medium needs Im k < 0 for e^(+jωt), got {}", wave.k.im);
        assert!(err < tol, "s = {s}: LNS attenuation {} vs Kirchhoff {alpha}: relative difference {err}", -wave.k.im);
        assert!(err < last, "s = {s}: the difference must shrink with s ({err} after {last})");
        last = err;
        let dphase = ((wave.k.re - w / gas.c) / alpha - 1.0).abs();
        assert!(dphase < 2e-3, "s = {s}: phase shift {} vs α = {alpha}", wave.k.re - w / gas.c);
        // the explicit Kirchhoff wave is the limit as well
        let kw = lns::wave_kirchhoff(&gas, &sec, w);
        assert!((kw.k.im + alpha).abs() < 1e-12 * alpha && (kw.k.re - w / gas.c - alpha).abs() < 1e-12 * alpha);
        // characteristic impedance close to ρc (to a few per cent at s >= 32 given the sign of the loss terms)
        assert_abs_below(wave.zc.norm() / (gas.rho * gas.c), 1.0, 0.05, &format!("s = {s}: |Zc| = {}", wave.zc.norm()));
    }
}
