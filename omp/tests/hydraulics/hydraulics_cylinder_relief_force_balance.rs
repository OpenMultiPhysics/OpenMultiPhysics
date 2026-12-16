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
    // Steady poppet-orifice balance at full pump flow Q = Cd·π·d_seat·x·√(2·Δp/ρ), Δp = p_crack + (p_full − p_crack)·x/x_max
    let (cd, d_seat, p_crack, p_full, x_max, rho, p_tank) = (0.7_f64, 0.01, 80e5, 100e5, 3e-3, 870.0, 1e5);
    let mut x_eq = 0.0_f64;
    for _ in 0..30 {
        let dp = p_crack + (p_full - p_crack) * x_eq / x_max;
        x_eq = q / (cd * std::f64::consts::PI * d_seat * (2.0 * dp / rho).sqrt());
    }
    let p_relief_eq = p_tank + p_crack + (p_full - p_crack) * x_eq / x_max;
    let pe = channel(&r, "Cylinder", "pressure A")[end];
    assert!((pe - p_relief_eq).abs() < 0.6e5, "relief pressure {pe} Pa vs poppet balance {p_relief_eq:.0} Pa");
    let qr = channel(&r, "Relief", "flow")[end];
    assert!(rel(qr, 10.0) < 0.02, "relief flow {qr} L/min");
    let lift = channel(&r, "Relief", "lift")[end];
    assert!(rel(lift, x_eq * 1e3) < 0.15, "lift {lift} mm vs poppet balance {:.4} mm", x_eq * 1e3);
    let xe = channel(&r, "Cylinder", "position")[end];
    assert!((xe - 200.0).abs() < 0.5, "end position {xe} mm");
}

fn build_body_coupled_cylinder_flow_source(use_junction: bool, with_housing: bool, dt: f64) -> Project {
    let mut mb = B::new("body-coupled cylinder on flow source", "");
    let pump = mb.add(
        "hyd_ambient",
        "Pump",
        0.0,
        0.0,
        &[
            ("mode", ch("Flow source")),
            ("q", f(FnSpec::Const { v: 10.0 })),
            ("T", f(FnSpec::Const { v: 300.0 })),
            ("fluid", ch("Hydraulic oil ISO VG 46")),
        ],
    );
    let cyl = mb.add(
        "hyd_cylinder",
        "Cylinder",
        250.0,
        0.0,
        &[
            ("bore", n(50.0)),
            ("rod_d", n(28.0)),
            ("stroke", n(200.0)),
            ("v_dead", n(200.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
        ],
    );
    let tank = mb.add("hyd_tank", "Tank", 500.0, 0.0, &[("T0", n(300.0)), ("fluid", ch("Hydraulic oil ISO VG 46"))]);
    let rod = mb.add(
        "body",
        "RodBody",
        250.0,
        150.0,
        &[("mass_mode", ch("Given mass and inertia")), ("mass", n(20.0)), ("inertia", v3(0.1, 0.1, 0.1))],
    );
    mb.set_geom(rod, box_asset("RodBody", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let guide = mb.add("prismatic", "Guide", 120.0, 150.0, &[("axis", v3(1.0, 0.0, 0.0))]);
    let damp = mb.add(
        "tsda",
        "Damper",
        380.0,
        150.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(1.0, 0.0, 0.0)), ("k", n(0.0)), ("c", n(4000.0))],
    );
    if use_junction {
        let j = mb.add("hyd_junction", "LineA", 125.0, 0.0, &[("vol", n(0.01))]);
        mb.con(pump, "node", j, "node");
        mb.con(j, "node", cyl, "a");
    } else {
        mb.con(pump, "node", cyl, "a");
    }
    mb.con(cyl, "b", tank, "node");
    mb.con(cyl, "rod", rod, "frame");
    mb.con(guide, "B", rod, "frame");
    mb.con(damp, "A", rod, "frame");
    if with_housing {
        let hs = mb.add(
            "body",
            "Housing",
            250.0,
            -150.0,
            &[
                ("fixed", b(true)),
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(50.0)),
                ("inertia", v3(1.0, 1.0, 1.0)),
                ("pos", v3(-0.5, 0.0, 0.0)),
            ],
        );
        mb.set_geom(hs, box_asset("Housing", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        mb.con(cyl, "housing", hs, "frame");
    }
    let s = &mut mb.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    // Hydraulic stiffness with V_dead = 200 cm³ and m = 20 kg: w = sqrt(B A^2/(V m)) ~ 1240 rad/s;
    // dt = 1e-4 s keeps dt * w ~ 0.12 << 0.5 for stable explicit body-hydraulics exchange.
    s.t_end = 0.25;
    s.dt = dt;
    s.out_dt = 2e-3;
    mb.p
}

#[test]
fn body_coupled_cylinder_with_direct_flow_source_enforces_continuity() {
    // Verifies body-coupled hyd_cylinder driven by a 10 L/min Flow source across direct wiring,
    // junction wiring, and rod+housing wiring:
    //   continuity: dp_A/dt = (B/V_A)*(Q_src - A_A*v) -> steady v = Q_src / A_A = 0.084883 m/s,
    //   source flow: Pump | flow into the network = 10.0 L/min,
    //   force balance: F_hyd = (p_A - p_atm)*A_A - (p_B - p_atm)*A_B = c*v = 339.53 N.
    let a_a = std::f64::consts::PI / 4.0 * 0.05_f64.powi(2);
    let q_lpm = 10.0;
    let v_ref = (q_lpm / 60_000.0) / a_a;
    let f_ref = 4000.0 * v_ref;

    for (label, use_junction, with_housing) in
        [("direct", false, false), ("junction", true, false), ("direct+housing", false, true)]
    {
        let p = build_body_coupled_cylinder_flow_source(use_junction, with_housing, 1e-4);
        let r = run(&p, 0);
        let v_rod = last(&r, "RodBody", "velocity x");
        let v_cyl = last(&r, "Cylinder", "speed");
        let f_hyd = last(&r, "Cylinder", "hydraulic force");
        let q_pump = last(&r, "Pump", "flow into the network");
        assert!(rel(v_rod, v_ref) < 1e-3, "{label}: rod body velocity {v_rod} m/s vs Q/A_A = {v_ref} m/s");
        assert!(rel(v_cyl, v_ref) < 1e-3, "{label}: cylinder speed {v_cyl} m/s vs Q/A_A = {v_ref} m/s");
        assert!(rel(q_pump, q_lpm) < 1e-3, "{label}: pump flow {q_pump} L/min vs {q_lpm} L/min");
        assert!(rel(f_hyd, f_ref) < 1e-3, "{label}: hydraulic force {f_hyd} N vs damper load c*v = {f_ref} N");
    }
}

#[test]
fn flow_source_channel_excludes_cavitation_floor_residual() {
    // Regression: when a transient pulls a Flow source node down to the vapour-pressure floor
    // (10 Pa for ISO VG 46 oil), the complementarity clamp leaves a negative mass residual
    // last_r = nd.src - rho*A_A*v < 0 at that node. The Flow source's "flow into the network"
    // channel must report its imposed delivery nd.src / rho (10 L/min), not (nd.src - last_r) / rho
    // which previously inflated the reading above 10 L/min during pressure-floor clamping.
    let p = build_body_coupled_cylinder_flow_source(false, false, 1e-3);
    let r = run(&p, 0);
    let p_a = channel(&r, "Pump", "pressure");
    let q_in = channel(&r, "Pump", "flow into the network");
    assert!(
        p_a.iter().copied().fold(f64::INFINITY, f64::min) <= 100.0,
        "expected transient pressure dip to vapour floor to exercise clamping (min p = {})",
        p_a.iter().copied().fold(f64::INFINITY, f64::min)
    );
    for (k, (&t, &q)) in r.time.iter().zip(&q_in).enumerate() {
        if t > 0.0 {
            assert!(rel(q, 10.0) < 1e-3, "frame {k} (t = {t} s): flow source reported {q} L/min vs 10.0 L/min");
        }
    }
    let a_a = std::f64::consts::PI / 4.0 * 0.05_f64.powi(2);
    let v_ref = (10.0 / 60_000.0) / a_a;
    let v_rod = last(&r, "RodBody", "velocity x");
    assert!(rel(v_rod, v_ref) < 1e-3, "steady rod velocity {v_rod} m/s vs Q/A_A = {v_ref} m/s");
}
