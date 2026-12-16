//! Slack tendon on a winch shaft: the hoist example with a reversed motor torque (-10 N m) pays the cable out faster than the load
//! can fall, so the cable goes slack. A unilateral cable then carries no tension, so
//!   tension = 0 and winch torque = 0 (exactly: T = max(0, k stretch + c rate)),
//!   the load falls freely, a = -g, so its speed has slope -g and the kinetic energy equals m g (fall height),
//!   the drum is driven by the motor alone: alpha = tau0/J = -200 rad/s^2.
//! The cable is taut only for the first few milliseconds (the drum has to unwind the static stretch m g/k = 0.5 mm: 7 ms at
//! 200 rad/s^2), so the checks start at 0.05 s; the payout (r theta = 10 t^2 m) exceeds the fall (4.9 t^2 m), so the cable stays slack
//! to the end of the run (0.5 s). Tolerances: tension below 1e-6 N (it is exactly zero), slopes and the energy 1 % (the free fall is
//! exact; the fit window 0.1 ... 0.4 s excludes the release transient, whose spring energy is 0.012 J against 59 J).

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

fn slope(t: &[f64], y: &[f64], t0: f64, t1: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().cloned().zip(y.iter().cloned()).filter(|(t, _)| *t >= t0 && *t <= t1).collect();
    let n = pts.len() as f64;
    let (mt, my) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    pts.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum::<f64>() / pts.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>()
}

#[test]
fn slack_cable_carries_no_load_and_the_mass_falls_freely() {
    let mut p = demo_id("tendon_winch_shaft_hoist");
    let tau0 = -10.0;
    let motor = p.components.iter().find(|c| c.name == "Motor").unwrap().id;
    p.set(motor, "torque", f(FnSpec::Const { v: tau0 }));
    p.study.t_end = 0.5;
    let (m, j, rad) = (num_of(&p, "Load", "mass"), num_of(&p, "Drum", "inertia"), num_of(&p, "Cable", "winch_radius"));
    let g = -p.study.gravity[2];
    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] >= 0.499);
    let (ts, tq) = (channel(&r, "Cable", "tension_start"), channel(&r, "Cable", "winch_torque"));
    for i in 0..t.len() {
        if t[i] >= 0.05 {
            assert!(
                ts[i].abs() < 1e-6 && tq[i].abs() < 1e-6,
                "tension {} N, winch torque {} N m at t = {}",
                ts[i],
                tq[i],
                t[i]
            );
        }
    }
    let (vz, z, wd) =
        (channel(&r, "Load", "velocity z"), channel(&r, "Load", "position z"), channel(&r, "Drum", "speed"));
    assert_rel_close(slope(&t, &vz, 0.1, 0.4), -g, 0.01, "free-fall acceleration");
    assert_rel_close(slope(&t, &wd, 0.1, 0.4), tau0 / j, 0.01, "drum acceleration tau0/J");
    // the cable stays slack: the payout r theta exceeds the fall of the load
    let ang = channel(&r, "Drum", "angle");
    let e = t.len() - 1;
    let fall = z[0] - z[e];
    assert!(rad * (ang[0] - ang[e]) > fall, "payout {} m does not exceed the fall {fall} m", rad * (ang[0] - ang[e]));
    // energy of the free fall
    let ke = 0.5 * m * vz[e] * vz[e];
    assert_rel_close(ke, m * g * fall, 0.01, "kinetic energy = m g (fall height)");
    assert!(fall > 1.0, "the load fell only {fall} m");
}
