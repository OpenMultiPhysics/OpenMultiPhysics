//! Heat crosses the lumped network ↔ FE thermal part interface without loss: lumped flux = FE boundary flux.
//!
//! A heat source P = 4 W feeds a Thermal Mass (C = 5 J/K), which is joined by a Conduction G = 0.5 W/K to the painted
//! end face x = 0 of a bar (multiphysics thermal part, Hexa 8; L = 0.2 m, 0.02 × 0.02 m, k = 50 W/(m·K), ρ = 1000 kg/m³,
//! c_p = 100 J/(kg·K), other faces insulated). The far end x = L is held at 300 K by a Fixed Temperature wired directly
//! to the painted face. In steady state the whole power flows through the link and the bar (1D, linear elements are
//! exact for the linear profile): with A = 4e-4 m²,
//!   ΔT_bar = P·L/(k·A) = 4 · 0.2 / (50 · 4e-4) = 40 K → T(x = 0) = 340 K, ΔT_link = P/G = 8 K → T_mass = 348 K.
//! The flux seen from the network (the Conduction's heat flow, 4 W) equals the flux in the FE part, computed from its own
//! face temperatures: k·A·(T(0) − T(L))/L = 4 W (conservation across the interface). The run is transient (the network
//! couples to FE parts in the Transient study only), 2000 s ≈ 17 times the slowest time constant (Elmore bound ≈ 100 s),
//! implicit Euler at dt = 10 s. Tolerances: 0.05 K on the temperatures and 0.5 % on the heat flows (the remaining
//! transient is below 1e-5 K; at a stationary state the staggered exchange and its energy debt vanish).

use crate::common::*;

#[test]
fn thermal_fe_lumped_link_flux_conservation() {
    let (l, side, k, pw, g) = (0.2f64, 0.02f64, 50.0f64, 4.0f64, 0.5f64);
    let a = side * side;
    let mut b = B::new("lumped to FE bar", "");
    let q = b.add("th_heat_source", "Heater", 0.0, 0.0, &[("P", f(FnSpec::Const { v: pw }))]);
    let m = b.add("th_mass", "Node", 150.0, 0.0, &[("c", n(5.0)), ("T0", n(300.0))]);
    let link = b.add("th_conduction", "Link", 300.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(g))]);
    let bar = b.add(
        "fe_solid",
        "Bar",
        450.0,
        0.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.01)),
            ("min_size", n(0.01)),
            ("rho", n(1000.0)),
            ("k", n(k)),
            ("cp", n(100.0)),
            ("T0", n(300.0)),
        ],
    );
    b.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, side, side],
            vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    let cold = b.add("th_temperature", "Cold", 600.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(q, "node", m, "node");
    b.con(link, "a", m, "node");
    b.con(link, "b", bar, "x0");
    b.con(cold, "node", bar, "x1");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2000.0;
    s.dt = 10.0;
    s.out_dt = 50.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    let r = run(&b.p, 0);
    let (t_node, t_face, t_cold) = (
        last(&r, "Node", "temperature"),
        last(&r, "Bar", "x0 temperature mean"),
        last(&r, "Bar", "x1 temperature mean"),
    );
    let t_exact_face = 300.0 + pw * l / (k * a);
    assert!((t_cold - 300.0).abs() < 1e-6, "fixed face {t_cold} K");
    assert!((t_face - t_exact_face).abs() < 0.05, "FE face next to the link {t_face} K vs {t_exact_face} K");
    assert!((t_node - (t_exact_face + pw / g)).abs() < 0.05, "lumped node {t_node} K vs {} K", t_exact_face + pw / g);
    assert!(
        (last(&r, "Link", "temperature b") - t_face).abs() < 0.05,
        "network end of the link {} K vs FE face {t_face} K",
        last(&r, "Link", "temperature b")
    );
    let q_net = last(&r, "Link", "heat flow");
    let q_fe = k * a * (t_face - t_cold) / l;
    assert!(rel(q_net, pw) < 5e-3, "network flux {q_net} W vs {pw} W");
    assert!(rel(q_fe, pw) < 5e-3, "FE flux {q_fe} W vs {pw} W");
    assert!(rel(q_net, q_fe) < 5e-3, "flux across the interface: network {q_net} W, FE {q_fe} W");
}
