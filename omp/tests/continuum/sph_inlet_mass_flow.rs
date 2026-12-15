//! SPH emitter (`sph_inlet`): injected mass flow `m_dot = rho * u * A` and jet speed.
//!
//! Source: mass conservation across a nozzle. Example `sph_inlet_mass_flow`: `rho = 998.2 kg/m^3`,
//! `u = 1.0 m/s`, nozzle width `a = 0.040 m`, out-of-plane depth `d = 0.020 m` give
//! `m_dot = rho u a d = 0.7986 kg/s`; at `u = 2 m/s` the flow doubles. The emitted jet moves with the
//! nozzle speed, so the probe at `x = 0.15 m` (nozzle at `x = 0.04 m`) is reached after
//! `0.11 m / u = 0.11 s` and reads `u`.
//!
//! Tolerances: the emitter releases whole layers (4 particles of 2.0 g every `dx / u = 10 ms`), so the
//! mass is a staircase; the slope of the least-squares line over 0.05..0.30 s (25 layers) is exact to
//! about 1 %, tolerance 2 %. The front arrival is read from the fill fraction (kernel radius
//! 2h = 26 mm), tolerance 2 dx = 20 mm of travel.

use crate::common::*;

/// Least-squares slope of `y(t)` over the samples with `t >= t0`.
fn slope_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(t, y)| (*t, *y)).collect();
    let n = pts.len() as f64;
    let (tb, yb) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    pts.iter().map(|p| (p.0 - tb) * (p.1 - yb)).sum::<f64>() / pts.iter().map(|p| (p.0 - tb) * (p.0 - tb)).sum::<f64>()
}

#[test]
fn sph_inlet_mass_flow_matches_rho_u_a() {
    const RHO: f64 = 998.2;
    const A: f64 = 0.040;
    const D: f64 = 0.020;
    const DX: f64 = 0.010;

    let mut slopes = Vec::new();
    for (speed, t_end) in [(1.0_f64, 0.30), (2.0, 0.15)] {
        let mut p = demo_id("sph_inlet_mass_flow");
        p.study.t_end = t_end;
        let nozzle = p.components.iter_mut().find(|c| c.name == "Nozzle").expect("Nozzle");
        nozzle.params.insert("speed".into(), f(FnSpec::Const { v: speed }));
        let r = run(&p, 0);

        let mass = channel(&r, "Open box", "liquid mass");
        let m_dot = RHO * speed * A * D;
        let t0 = if speed > 1.5 { 0.025 } else { 0.05 };
        let s = slope_after(&r.time, &mass, t0);
        assert!(rel(s, m_dot) < 0.02, "u = {speed} m/s: mass flow {s:.4} kg/s vs rho u a d = {m_dot:.4} kg/s");
        slopes.push(s);

        // Every emitted particle carries rho * dx^2 * d.
        let n_part = last(&r, "Open box", "active particles");
        assert_rel_close(*mass.last().unwrap(), n_part * RHO * DX * DX * D, 1e-6, "mass = particles x particle mass");

        // The jet leaves the nozzle at the commanded speed.
        let vx = channel(&r, "Jet probe", "velocity x");
        assert_rel_close(*vx.last().unwrap(), speed, 0.05, "jet speed at the probe");
        let phi = channel(&r, "Jet probe", "fill fraction φ");
        let t_arrival = (1..phi.len())
            .find(|&i| phi[i - 1] < 0.5 && phi[i] >= 0.5)
            .map(|i| r.time[i - 1] + (r.time[i] - r.time[i - 1]) * (0.5 - phi[i - 1]) / (phi[i] - phi[i - 1]))
            .expect("jet front reaches the probe");
        let t_ref = (0.15 - 0.04) / speed;
        assert!(
            (t_arrival - t_ref).abs() * speed < 2.0 * DX,
            "u = {speed} m/s: front arrival {t_arrival:.4} s vs {t_ref:.4} s (tolerance 2 dx of travel)"
        );
    }
    assert_rel_close(slopes[1] / slopes[0], 2.0, 0.03, "doubling the nozzle speed doubles the mass flow");
}
