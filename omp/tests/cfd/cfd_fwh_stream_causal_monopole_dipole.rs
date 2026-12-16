//! Causal FW-H evaluation while the data are still coming in (`FwhStream`, the evaluator behind the `cfd_probe`
//! mode "FW-H surface"): a pulsating point source `Q(t) = Q0 sin ωt` and a point force `F(t) = F0 sin ωt` are
//! sampled exactly on a Gauss–Legendre sphere of radius `a = 1 m` (16 × 32 panels, `ρ0 = 1.2`, `c0 = 340`,
//! `ka = ωa/c0 = 1.5`, non-compact), the samples are pushed one by one and the observer pressure at 50 m is read at
//! every sample time, against the closed-form free-field solutions `p = ρ0 Q̇(t − r/c0)/(4π r)` and
//! `p = −∂_z[F(t − r/c0)/(4π r)]`. 80 samples per period (central differences `(ωdt)²/6 = 1.0e-3`, linear
//! interpolation to the retarded time `(ωdt)²/8 = 0.8e-3`): tolerance 6e-3 of the rms over the last 10 periods, after
//! the transient of the first arrival (12 periods of travel time) has passed. Second part: the same monopole on top
//! of a hydrostatic-like pressure gradient `p0 = 5000·z` Pa/m and a uniform drift of the fluid (steady loading that
//! must not radiate), with the running means removed (`tau = 10` periods): the amplitude of the signal and the
//! observer series agree with the closed form to 4 % (the high-pass filter of the mean removal costs
//! a vector error `1/(ωτ) = 1.6 %`, its start-up transient decays as `e^{−t/τ}`; the last 10 periods of 60 are used).

use omp::cfd::fwh::*;
use std::f64::consts::PI;

fn run_stream(tau: f64, offset: bool, dipole: bool, n_per: usize, periods: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let (rho0, c0, a, ka) = (1.2, 340.0, 1.0, 1.5);
    let omega = ka * c0 / a;
    let period = 2.0 * PI / omega;
    let dt = period / n_per as f64;
    let panels = sphere_panels([0.0; 3], a, 16, 32);
    let mut stream = FwhStream::new(panels.clone(), FwhMedium { rho0, c0 }, tau);
    let obs = [30.0, 0.0, 40.0];
    let (q0, f0) = (1e-6 * a * a * c0, 1e-3);
    let nt = n_per * periods;
    let (mut sim, mut exact) = (vec![], vec![]);
    for k in 0..nt {
        let t = (k + 1) as f64 * dt;
        let mut p = vec![];
        let mut u = vec![];
        for pan in &panels {
            let (pp, _, uu) = if dipole {
                analytic::dipole_field(pan.pos, t, f0, omega, rho0, c0)
            } else {
                analytic::monopole_field(pan.pos, t, q0, omega, rho0, c0)
            };
            // steady loading: hydrostatic-like gradient and a uniform drift of the fluid
            let off = if offset { 5000.0 * pan.pos[2] } else { 0.0 };
            let drift = if offset { [0.3, 0.1, 0.0] } else { [0.0; 3] };
            p.push(pp + off);
            u.push([uu[0] + drift[0], uu[1] + drift[1], uu[2] + drift[2]]);
        }
        stream.push(t, &p, &u).unwrap();
        sim.push(stream.pressure_at(obs, t));
        exact.push(if dipole {
            analytic::dipole_field(obs, t, f0, omega, rho0, c0).0
        } else {
            analytic::monopole_p(norm3(obs), t, q0, omega, rho0, c0)
        });
    }
    (sim, exact, period / dt)
}

fn norm3(x: [f64; 3]) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

fn rel_rms(sim: &[f64], exact: &[f64], from: usize) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for k in from..sim.len() {
        num += (sim[k] - exact[k]).powi(2);
        den += exact[k] * exact[k];
    }
    (num / den).sqrt()
}

#[test]
fn fwh_stream_causal_matches_free_field() {
    let n_per = 80;
    for dipole in [false, true] {
        let (sim, exact, _) = run_stream(0.0, false, dipole, n_per, 40);
        let e = rel_rms(&sim, &exact, 30 * n_per);
        assert!(e < 6e-3, "{}: relative rms error {e}", if dipole { "dipole" } else { "monopole" });
    }
    // steady loading with the running means removed
    let (sim, exact, _) = run_stream(10.0 * 2.0 * PI / (1.5 * 340.0), true, false, n_per, 60);
    let e = rel_rms(&sim, &exact, 50 * n_per);
    assert!(e < 4e-2, "monopole with steady loading and mean removal: relative rms error {e}");
}
