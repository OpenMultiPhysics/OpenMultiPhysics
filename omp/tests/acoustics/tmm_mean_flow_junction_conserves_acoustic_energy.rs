//! Area change with a mean flow of the 1D duct acoustics: continuity of the perturbation mass flux
//! m' = ρ0 u + M p/c (per unit area, times S) and of the stagnation enthalpy h' = p/ρ0 + U u across the junction.
//! Together they make the junction lossless in the sense of Myers' acoustic energy flux
//!     E = ½ Re[ S h' (m')* ],   h' = p/ρ0 + U u,   m' = ρ0 u + (M/c) p.
//! For a random acoustic state the flux through the junction matrix is the same on both sides (to round-off), for
//! the abrupt change and for the conical staircase, and the junction reduces to the identity (p and Q continuous)
//! when there is no flow. Air at 20 °C, S1 = 13 cm², S2 = 113 cm², M1 = 0.12 (M2 = M1 S1/S2 by continuity of the mean flow).

use crate::common::close;
use num_complex::Complex64 as C;
use omp::acoustics1d::tmm::*;

fn flux(g: &Gas, x: [C; 2], s: f64, m: f64) -> f64 {
    let u = x[1] / s;
    let big_u = m * g.c;
    let h = x[0] / g.rho + big_u * u;
    let mf = g.rho * u + x[0] * (m / g.c);
    0.5 * s * (h * mf.conj()).re
}

#[test]
fn junction_conserves_the_myers_energy_flux() {
    let g = Gas::air(293.15, 101325.0);
    let (s1, s2) = (1.3e-3, 1.13e-2);
    let m1 = 0.12;
    let m2 = m1 * s1 / s2;
    let t = area_change(&g, s1, s2, m1, m2);
    // an arbitrary state [p; Q] on the downstream side (amplitudes of the order of 100 Pa, 1e-3 m³/s)
    for x2 in [
        [C::new(100.0, 30.0), C::new(2.0e-3, -1.0e-3)],
        [C::new(-40.0, 75.0), C::new(-5.0e-4, 3.0e-3)],
        [C::new(1.0, 0.0), C::new(0.0, 0.0)],
    ] {
        let x1 = [t[0] * x2[0] + t[1] * x2[1], t[2] * x2[0] + t[3] * x2[1]];
        let (e1, e2) = (flux(&g, x1, s1, m1), flux(&g, x2, s2, m2));
        close(e1, e2, 1e-10 * e1.abs().max(e2.abs()).max(1e-30), "acoustic energy flux E1 vs E2");
    }
    // M = 0: the identity
    let t0 = area_change(&g, s1, s2, 0.0, 0.0);
    for (a, b) in t0.iter().zip(IDENTITY.iter()) {
        assert!((a - b).norm() < 1e-15);
    }
    // the conical staircase of a Transition with flow is also lossless (det of the junctions: (1 − M2²)/(1 − M1²))
    let cx = Ctx { gas: g, w: 2.0 * std::f64::consts::PI * 300.0, q_mean: m1 * g.c * s1 };
    let e = Element::Transition { d1: 0.04, d2: 0.12, len: 0.2, loss: Loss::None };
    let t = e.matrix(&cx).unwrap();
    let (sa, sb) = (e.s_in().unwrap(), e.s_out().unwrap());
    let (ma, mb) = (cx.mach(sa), cx.mach(sb));
    let x2 = [C::new(120.0, -20.0), C::new(1.0e-3, 2.0e-3)];
    let x1 = [t[0] * x2[0] + t[1] * x2[1], t[2] * x2[0] + t[3] * x2[1]];
    let (e1, e2) = (flux(&g, x1, sa, ma), flux(&g, x2, sb, mb));
    close(e1, e2, 1e-8 * e1.abs().max(e2.abs()), "staircase: acoustic energy flux E1 vs E2");
}
