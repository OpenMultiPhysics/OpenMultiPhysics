//! PID Controller driving the active payout of a Spatial Tendon (`ctl_pid` -> `spatial_tendon | payout`). A mass m hangs on a stiff
//! cable (k = 100 kN/m, c = 1 kN s/m, zeta = 0.71, omega_n = 141 rad/s) 1.0 m below the anchor, resting in static equilibrium. The
//! payout p shortens the rest length, so the static cable length is L = L0 - p (L0 = 1.0 m; the stretch m g/k stays constant at
//! equilibrium). A reverse-acting integral controller with set-point r reads L: p' = K_i (L - r). With L = L0 - p
//!   p(t) = A (1 - exp(-K_i t)),  A = L0 - r = 0.05 m,  L(t) = L0 - p(t) -> r,  tension -> m g = 49.05 N,
//! and the mass height is minus the cable length. The axial mode follows the equilibrium with a lag of about 2 zeta/omega_n = 10 ms,
//! which slows the loop by K_i * 10 ms = 3 % and moves p(t) by at most 1.1 % of A (0.55 mm): the trajectory tolerance is 2 % of A.
//! At the end (9 time constants) the length is within 0.5 mm of r. The tension while the load accelerates differs from m g by
//! m p'' (at most 2.3 N at the start, 4.6 %), so the tension is checked at rest (1 %) and at the start (static, 1 %).

use crate::common::*;

fn num_of(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("no component {comp}")).params.get(key)
    {
        Some(Value::Num(v)) => *v,
        other => panic!("{comp}.{key} = {other:?}"),
    }
}

#[test]
fn length_pid_on_the_tendon_payout_follows_the_first_order_payout_law() {
    let p = demo_id("ctl_pid_tendon_payout_length");
    let (m, ki) = (num_of(&p, "Mass", "mass"), num_of(&p, "LengthPID", "ki"));
    let g = -p.study.gravity[2];
    let r_set = match p.components.iter().find(|c| c.name == "LengthPID").unwrap().params.get("sp") {
        Some(Value::Func(FnSpec::Const { v })) => *v,
        other => panic!("sp = {other:?}"),
    };
    let l0 = match p.components.iter().find(|c| c.name == "Mass").unwrap().params.get("pos") {
        Some(Value::Vec3(v)) => -v[2],
        other => panic!("pos = {other:?}"),
    };
    let a = l0 - r_set;
    assert!((a - 0.05).abs() < 1e-12 && (ki - 3.0).abs() < 1e-12, "example constants changed");
    let r = run(&p, 0);
    let t = r.time.clone();
    assert!(t[t.len() - 1] > 8.0 / ki, "run too short");
    let pay = channel(&r, "LengthPID", "output");
    let mut worst = 0.0_f64;
    for i in 0..t.len() {
        worst = worst.max((pay[i] - a * (1.0 - (-ki * t[i]).exp())).abs());
    }
    assert!(worst < 0.02 * a, "worst payout deviation {worst} m (2 % of A = {} m)", 0.02 * a);
    // the cable follows L = L0 - p and ends at the set-point
    let len = channel(&r, "Cable", "length");
    let z = channel(&r, "Mass", "position z");
    for i in 0..t.len() {
        close(z[i], -len[i], 1e-5, &format!("mass height = minus the cable length at t = {}", t[i]));
        close(len[i], l0 - pay[i], 3e-3, &format!("static length law at t = {}", t[i]));
    }
    close(*len.last().unwrap(), r_set, 5e-4, "final cable length");
    // tension: static at the start and at the end
    let ten = channel(&r, "Cable", "tension_start");
    assert_rel_close(ten[0], m * g, 0.01, "initial tension");
    assert_rel_close(*ten.last().unwrap(), m * g, 0.01, "final tension");
    assert!(ten.iter().all(|&x| x >= 0.0), "negative tension");
    // payout is monotone and inside the output limits
    assert!(pay.windows(2).all(|w| w[1] >= w[0] - 1e-9), "payout not monotone");
    assert!(pay.iter().all(|&x| (0.0..=0.2 + 1e-12).contains(&x)));
}
