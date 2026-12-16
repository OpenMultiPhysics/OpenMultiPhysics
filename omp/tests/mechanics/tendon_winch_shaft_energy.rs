//! Tendon winch on a shaft: a Torque Source tau0 drives a drum (inertia J, radius r) that reels a stiff Spatial Tendon whose far end
//! lifts a mass m on a vertical guide. The winch shortens the rest length by r theta and the cable pulls back on the drum with
//! r T, so for a taut cable
//!   alpha = (tau0 - m g r)/(J + m r^2) = 10.95 rad/s^2,  a = r alpha = 1.095 m/s^2,
//!   T = m (g + a) = 54.5 N,  r T = tau0 - J alpha = 5.45 N m,
//! and the work of the motor tau0 theta equals the kinetic energy of drum and load, plus m g dz, plus the spring energy change
//! (T^2 - T0^2)/(2 k) with T0 = m g (the start is the static equilibrium). All constants come from the example. The start excites
//! the axial mode (omega_n = 141 rad/s, zeta = 0.71, settled in 30 ms), so the slope and tension checks use the window
//! 0.3 s ... 0.9 s; tolerance 1 % for the slopes and the mean tension (the regression of a noise-free quadratic has no bias, the
//! residual is the axial ripple, below 0.1 %), 1 % for the energy balance at the end (the damper dissipates under 0.01 J). The
//! monitors read the tendon's tension and length signal outputs: each value equals the recorded channel at the same or the
//! neighbouring sample (a lag-insensitive check), and the length equals minus the load height.

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

/// Least-squares slope of `y` over the samples with `t0 <= t <= t1`.
fn slope(t: &[f64], y: &[f64], t0: f64, t1: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().cloned().zip(y.iter().cloned()).filter(|(t, _)| *t >= t0 && *t <= t1).collect();
    let n = pts.len() as f64;
    let (mt, my) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    pts.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum::<f64>() / pts.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>()
}

#[test]
fn winch_hoist_follows_the_rigid_body_balance_and_conserves_energy() {
    let p = demo_id("tendon_winch_shaft_hoist");
    let (m, j, rad, k) = (
        num_of(&p, "Load", "mass"),
        num_of(&p, "Drum", "inertia"),
        num_of(&p, "Cable", "winch_radius"),
        num_of(&p, "Cable", "stiffness"),
    );
    let tau0 = match p.components.iter().find(|c| c.name == "Motor").unwrap().params.get("torque") {
        Some(Value::Func(FnSpec::Const { v })) => *v,
        other => panic!("torque = {other:?}"),
    };
    let g = -p.study.gravity[2];
    let alpha = (tau0 - m * g * rad) / (j + m * rad * rad);
    let a = rad * alpha;
    let ten = m * (g + a);
    assert!((alpha - 10.95).abs() < 1e-9 && (ten - 54.525).abs() < 1e-9, "example constants changed: {alpha} {ten}");
    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 0.999);
    let (wd, vz) = (channel(&r, "Drum", "speed"), channel(&r, "Load", "velocity z"));
    assert_rel_close(slope(&t, &wd, 0.3, 0.9), alpha, 0.01, "drum angular acceleration");
    assert_rel_close(slope(&t, &vz, 0.3, 0.9), a, 0.01, "load acceleration");
    // tension and winch torque
    let (ts, tq) = (channel(&r, "Cable", "tension_start"), channel(&r, "Cable", "winch_torque"));
    let win: Vec<usize> = (0..t.len()).filter(|&i| t[i] >= 0.3 && t[i] <= 0.9).collect();
    let t_mean = win.iter().map(|&i| ts[i]).sum::<f64>() / win.len() as f64;
    assert_rel_close(t_mean, ten, 0.01, "mean cable tension m (g + a)");
    for i in 0..t.len() {
        assert_rel_close(tq[i], rad * ts[i], 1e-6, &format!("winch torque r T at t = {}", t[i]));
    }
    let tq_mean = win.iter().map(|&i| tq[i]).sum::<f64>() / win.len() as f64;
    assert_rel_close(
        tq_mean,
        tau0 - j * slope(&t, &wd, 0.3, 0.9),
        0.01,
        "reaction torque on the drum = tau0 - J alpha",
    );
    // energy balance at the end
    let (ang, z) = (channel(&r, "Drum", "angle"), channel(&r, "Load", "position z"));
    let e = t.len() - 1;
    let theta = ang[e] - ang[0];
    let work = tau0 * theta;
    let ke = 0.5 * j * wd[e] * wd[e] + 0.5 * m * vz[e] * vz[e];
    let pe = m * g * (z[e] - z[0]);
    let spring = 0.5 * (ts[e] * ts[e] - ts[0] * ts[0]) / k;
    assert!(work > 30.0 && work < 36.0, "motor work {work} J (expected about 32.9 J)");
    assert_rel_close(ke + pe + spring, work, 0.01, "energy balance: motor work = kinetic + potential + spring");
    // the load rises by r theta minus the small increase in cable stretch (L = L0 - r theta + T/k)
    close(z[e] - z[0], rad * theta - (ts[e] - ts[0]) / k, 1e-4, "load rise = r theta - stretch change");
    // monitors on the tendon's signal outputs; length = minus the load height
    let (tm, lm, len) =
        (channel(&r, "TensionMon", "out"), channel(&r, "LengthMon", "out"), channel(&r, "Cable", "length"));
    for i in 1..t.len() - 1 {
        let tol_t = (ts[i] - ts[i - 1]).abs().max((ts[i + 1] - ts[i]).abs()) + 1e-6;
        let tol_l = (len[i] - len[i - 1]).abs().max((len[i + 1] - len[i]).abs()) + 1e-9;
        close(tm[i], ts[i], tol_t, &format!("tension monitor at t = {}", t[i]));
        close(lm[i], len[i], tol_l, &format!("length monitor at t = {}", t[i]));
    }
    for i in 0..t.len() {
        close(len[i], -z[i], 1e-5, &format!("cable length = minus load height at t = {}", t[i]));
    }
}
