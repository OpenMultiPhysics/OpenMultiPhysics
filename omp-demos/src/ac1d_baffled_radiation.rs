#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Rayleigh integral of a baffled circular piston and of a baffled simply supported plate mode.
///
/// Piston a = 50 mm, v0 = 1 m/s: radiation efficiency R1(2ka) = 1 − 2 J1(2ka)/(2ka) (0.423 at ka = 1, f = 1.09 kHz;
/// W = ½ρc·πa²·v0²·R1 = 0.687 W there); on-axis p(z) = ρc·v0·(e^{−jkz} − e^{−jk·sqrt(z² + a²)}).
pub fn build() -> Project {
    let mut b = B::new(
        "Baffled piston and plate - Rayleigh integral radiation (analytic checks)",
        "Sound radiation of surfaces in an infinite rigid baffle by the Rayleigh integral p = (jwrho/2pi)·integral(v_n·e^{-jkR}/R dS): a circular piston of radius 50 mm with uniform velocity 1 m/s and the (1, 1) mode of a simply supported 0.3 m × 0.2 m plate (velocity amplitude 1 m/s), air at 20 °C. Results over 50–5000 Hz: radiated power and level, radiation efficiency, rms velocity and the SPL on the axis (0, 0, 0.5 m) of the piston and above the plate centre. Analytic checks for the piston: radiation efficiency sigma = 1 − 2 J1(2ka)/(2ka) (0.423 at ka = 1, i.e. 1.09 kHz, where W = 0.687 W), on-axis pressure p(z) = rho c v0 (e^{-jkz} − e^{-jk sqrt(z^2 + a^2)}) (both given as 'closed form' spectra for comparison); for the plate at low frequency a monopole of volume velocity Q = 4 Lx Ly v0/pi^2: W = w^2 rho Q^2/(4 pi c).",
    );
    let pis = b.add(
        "rayl_radiator",
        "Piston",
        200.0,
        120.0,
        &[("source", ch("Baffled circular piston (uniform velocity)")), ("radius", n(0.05)), ("rings", i(12)), ("v0", n(1.0)), ("obs", txt("0 0 0.5")), ("f_min", n(50.0)), ("f_max", n(5000.0)), ("n_freq", i(40))],
    );
    let plate = b.add(
        "rayl_radiator",
        "Plate (1,1)",
        200.0,
        320.0,
        &[("source", ch("Simply supported plate mode (m, n)")), ("lx", n(0.3)), ("ly", n(0.2)), ("m", i(1)), ("n", i(1)), ("nx", i(24)), ("ny", i(16)), ("v0", n(1.0)), ("obs", txt("0.15 0.1 0.5")), ("f_min", n(50.0)), ("f_max", n(5000.0)), ("n_freq", i(40))],
    );
    let _ = (pis, plate);
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 50.0;
    s.f_max = 5000.0;
    s.n_freq = 40;
    s.freq_log = false;
    b.p
}
