//! Plane Poiseuille flow with halfway bounce-back walls at two relaxation times: the discrete profile and the
//! effective wall condition.
//!
//! Reference: the body-force driven channel between walls at y = 0 and y = H has the continuum profile
//! u(y) = g / (2 nu) * y (H - y). For the D2Q9 BGK scheme with Guo forcing and halfway bounce-back the steady-state
//! recurrence of the populations has a closed-form solution which is again a parabola of the same curvature, shifted
//! by a constant slip that depends on the relaxation time through Lambda = (tau - 1/2)^2:
//!
//!   u(y) = g / (2 nu) * [ y (H - y) + c ],   c = (4/3) Lambda - 1/4,   nu = (tau - 1/2) / 3
//!
//! (He, Zou, Luo and Dembo, J. Stat. Phys. 87, 1997; Ginzburg and d'Humieres, Phys. Rev. E 68, 066614, 2003: the
//! wall sits exactly on the half link only for the "magic" value Lambda = 3/16, tau = 1/2 + sqrt(3)/4 = 0.933, where
//! c = 0). The cell rows are centered at y = j + 1/2 above the wall at the half link. The two relaxation times are
//! tau = 0.6 (Lambda = 0.01, c = -0.2367) and tau = 1.4 (Lambda = 0.81, c = +0.83): the slip is a uniform offset of
//! the profile, c / (H^2 / 4) = -0.4 % and +1.3 % of the centerline value for H = 16, the equivalent wall shift
//! is c / H = -0.015 and +0.052 cells. Both effects are far above the FP32 round-off of the populations.
//!
//! Setup: periodic in x (8 cells), `wall` faces in y; the engine keeps the first and last row as solid, so the fluid
//! occupies the rows 1..=16 (H = 16) and the walls lie on the half links at y = 1 and y = 17. The force g is chosen
//! for a centerline velocity of 0.01 (Ma ~ 0.017). The run lasts 25 diffusion times H^2 / (pi^2 nu), after which the
//! slowest mode has decayed by exp(-25).
//!
//! Tolerances: the curvature (the viscosity nu) from the mean second difference of the 16 profile points within 0.05 %
//! (the exact discrete solution is a parabola; the observed scatter is below 0.01 %), and the constant offset c within
//! 0.02 cells^2 (0.03 % of the centerline value 64: float rounding and the O(Ma^2) nonlinearity of the equilibrium).
//! A plain parabola with the wall on the half link (c = 0) would miss the offsets by 0.24 and 0.83 cells^2.
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 3 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

const H: usize = 16;
const W: usize = 8;

/// Mean offset `c` and mean second-difference ratio of the steady profile at relaxation time `tau`.
fn profile_offset(tau: f64) -> (f64, f64, f64) {
    let nu = (tau - 0.5) / 3.0;
    let g = 0.01 * 8.0 * nu / (H * H) as f64;

    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {W} {} 1 {nu} {g} 0 0 0 0 0", H + 2));
    cli.send("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    let mut pts = Vec::with_capacity(3 * H);
    for j in 0..H {
        // fluid row j has its center at y = j + 1/2 above the wall, i.e. at j + 1.5 in the box with the wall rows
        pts.extend_from_slice(&[W as f32 / 2.0 + 0.5, j as f32 + 1.5, 0.5]);
    }
    cli.send_payload(&format!("PROBES {H}"), &pts);
    cli.send("START");
    let steps = (25.0 * (H * H) as f64 / (PI * PI * nu)).ceil() as u64;
    let reply = cli.send(&format!("STEP {steps} 1 0"));
    cli.quit();

    let u: Vec<f64> = (0..H).map(|j| probe(&reply, j)[1]).collect();
    let uy_max = (0..H).map(|j| probe(&reply, j)[2].abs()).fold(0.0, f64::max);
    assert!(uy_max < 1e-6, "tau = {tau}: transverse velocity {uy_max:.3e} in a unidirectional channel flow");

    let scale = g / (2.0 * nu);
    let c =
        u.iter().enumerate().map(|(j, uj)| uj / scale - (j as f64 + 0.5) * (H as f64 - j as f64 - 0.5)).sum::<f64>()
            / H as f64;
    // u'' = -g / nu: the mean second difference over the interior rows
    let d2 = (1..H - 1).map(|j| (u[j + 1] - 2.0 * u[j] + u[j - 1]) / (-g / nu)).sum::<f64>() / (H - 2) as f64;
    let umax = u.iter().cloned().fold(0.0, f64::max);
    (c, d2, umax)
}

#[test]
fn poiseuille_halfway_bounce_back_slip_depends_on_relaxation_time() {
    if !require_device("poiseuille_halfway_bounce_back_slip_depends_on_relaxation_time") {
        return;
    }
    let mut offsets = Vec::new();
    for tau in [0.6, 1.4] {
        let lambda = (tau - 0.5) * (tau - 0.5);
        let c_exact = 4.0 / 3.0 * lambda - 0.25;
        let (c, d2, umax) = profile_offset(tau);
        assert!(
            (d2 - 1.0).abs() < 5e-4,
            "tau = {tau}: curvature of the profile is {d2:.6} times the viscous value g / nu (max u = {umax:.5})"
        );
        assert!(
            (c - c_exact).abs() < 0.02,
            "tau = {tau}: profile offset c = {c:.4} cells^2 vs {c_exact:.4} from the discrete Poiseuille solution (max u = {umax:.5})"
        );
        offsets.push(c);
    }
    // the slip changes with tau: the two walls are not at a fixed place for every relaxation time
    let dc = offsets[1] - offsets[0];
    let dc_exact = 4.0 / 3.0 * (0.81 - 0.01);
    assert!(
        (dc - dc_exact).abs() < 0.03,
        "offset change between tau = 0.6 and 1.4 is {dc:.4} vs {dc_exact:.4} cells^2"
    );
}
