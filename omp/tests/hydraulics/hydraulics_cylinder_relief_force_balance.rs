//! Hydraulic cylinder on a flow source with a relief valve (example hyd_cylinder_relief): speed, force balance and
//! relief.
//!
//! Piston area A_A = pi/4 0.05^2 = 19.63 cm2, rod side A_B = A_A - pi/4 0.028^2 = 13.48 cm2.
//!   speed v = Q/A_A = 10 L/min / A_A = 0.0849 m/s, the 200 mm stroke takes 2.356 s,
//!   force balance while moving: (p_A - p_atm) A_A = F_load + c v + F_coulomb + (p_B - p_atm) A_B, p_B = 1 bar
//!   (the rod-side term is -1.8 N, negligible),
//!   at the end stop all the flow passes the relief valve: Q = Cd pi d x sqrt(2 dp/rho) with the poppet balance
//!   dp = 80 bar + 20 bar x/3 mm, which gives dp = 80.4 bar for x = 0.056 mm (rho 870 kg/m3).
//! Tolerances: 1 % on the speed, 0.5 % on the pressure while moving, 0.6 bar on the relief pressure.

use crate::common::*;

#[test]
fn cylinder_relief_force_balance() {
    let p = demo_id("hyd_cylinder_relief");
    let r = run(&p, 0);
    let a_a = std::f64::consts::PI / 4.0 * 0.05_f64.powi(2);
    let q = 10.0 / 60000.0;
    let v = q / a_a;
    let idx = |t: f64| r.time.iter().position(|&x| x >= t).unwrap();
    let k = idx(1.0);
    let vm = channel(&r, "Cylinder", "speed")[k];
    assert!(rel(vm, v) < 0.01, "speed {vm} vs {v} m/s");
    let x = channel(&r, "Cylinder", "position")[k];
    assert!(rel(x, 1000.0 * v * r.time[k]) < 0.01, "position {x} mm vs {} mm", 1000.0 * v * r.time[k]);
    let pa = channel(&r, "Cylinder", "pressure A")[k];
    let expected = 101_325.0 + (10000.0 + 500.0 * v + 50.0) / a_a;
    assert!(rel(pa, expected) < 0.005, "pressure A {pa} Pa vs {expected} Pa");
    assert!(channel(&r, "Relief", "lift")[k] < 1e-3, "the relief valve is closed while the piston moves");
    let t_stroke = 0.2 / v;
    let end = idx(t_stroke + 1.0);
    let pe = channel(&r, "Cylinder", "pressure A")[end];
    assert!((pe - 81.4e5).abs() < 0.6e5, "relief pressure {pe} Pa");
    let qr = channel(&r, "Relief", "flow")[end];
    assert!(rel(qr, 10.0) < 0.02, "relief flow {qr} L/min");
    let lift = channel(&r, "Relief", "lift")[end];
    assert!(lift > 0.03 && lift < 0.09, "lift {lift} mm");
    let xe = channel(&r, "Cylinder", "position")[end];
    assert!((xe - 200.0).abs() < 0.5, "end position {xe} mm");
}
