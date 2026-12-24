//! Heat link of a CFD body in the convection-correlation mode: the heat that leaves the thermal node is the enthalpy
//! the fluid gains (first law, steady cross-flow).
//!
//! A cylinder (D = 18 mm, 65 mm long, the correlation of Churchill and Bernstein at the film coefficient of its local
//! approach flow) is wired to a thermal mass (C = 0.3 J/K, 293.15 K at the start) that a heat source feeds with
//! P = 2 W, in a 2D channel of air (0.3 m/s, far-field faces in and out, no-slip walls, adiabatic for the passive
//! temperature field the correlation heat goes into). The node warms until the film heat flow equals the source; the
//! time constant C / (h A) is about 6 s, and the run lasts 40 s so that the last 10 s are steady to 0.1 %.
//!   * node balance (exact bookkeeping of the interface): over the window, P dt - C dT = integral of the 'heat flow' of
//!     the body, to 1 % of the heat of the window;
//!   * fluid side: the net enthalpy flow through the far-field faces, rho c_p integral (T - T0) u dA = m_dot c_p dT_mixed
//!     (channel 'heat flow out of the box'), equals the mean heat flow of the body to 5 % (the plume reaches the outlet
//!     after about 1 s and shedding at Re ~ 350 makes the instantaneous values oscillate, so both are time means over
//!     the window; the passive scalar scheme and the time lag of the one-step coupling cost a few percent);
//!   * the mixed-mean temperature rise implied by the outlet heat, P / (m_dot c_p) = 1.4 K, is far below the film
//!     temperature difference of the cylinder, so the node ends at about 40 K above the air: its temperature follows
//!     P / (h A) with the film coefficient h reported by the body (5 %).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn correlation_body_heat_equals_enthalpy_gained_by_the_fluid() {
    if !crate::common::require_lbm() {
        return;
    }
    let (c_node, p_src, t0) = (0.3_f64, 2.0_f64, 293.15_f64);
    let (d_cyl, depth) = (0.018, 0.065);
    let mut b = B::new("Correlation body heat balance", "");
    let dom = b.add(
        "cfd_domain",
        "Duct",
        420.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(depth)),
            ("cells", i(150)),
            ("u_lat", n(0.15)),
            ("u_inf", f(FnSpec::Const { v: 0.3 })),
            ("bc_y", ch("No-slip walls")),
            ("T0", n(t0)),
            ("passive_t", Value::Bool(true)),
            ("frame_px", i(120)),
        ],
    );
    b.set_geom(dom, rect_asset("Duct", [0.0, 0.0], [0.3, 0.06], 0.0));
    let cyl = b.add(
        "cfd_body",
        "Cylinder",
        120.0,
        120.0,
        &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)"))],
    );
    b.set_geom(cyl, circle_asset("Cylinder", [-0.06, 0.0], 0.5 * d_cyl));
    b.con(cyl, "domain", dom, "objects");
    let node = b.add("th_mass", "Node", 120.0, 300.0, &[("c", n(c_node)), ("T0", n(t0))]);
    let src = b.add("th_heat_source", "Heater", 40.0, 420.0, &[("P", f(FnSpec::Const { v: p_src }))]);
    b.con(cyl, "heat", node, "node");
    b.con(src, "node", node, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 40.0;
    p.study.dt = 0.02;
    p.study.out_dt = 0.1;
    let r = run(&p, 0);
    let t = &r.time;
    let t_node = channel(&r, "Node", "temperature");
    let q = channel(&r, "Cylinder", "heat flow");
    let h_film = channel(&r, "Cylinder", "film coefficient h");
    let q_out = channel(&r, "Duct", "heat flow out of the box");
    let (k0, k1) = (t.iter().position(|x| *x >= 30.0).unwrap(), t.len() - 1);
    let span = t[k1] - t[k0];
    let mean = |v: &[f64]| v[k0..=k1].iter().sum::<f64>() / (k1 - k0 + 1) as f64;
    // the node warms and the heat goes into the fluid
    assert!(t_node[k1] > t0 + 10.0, "the node barely warmed: {} K", t_node[k1]);
    // node side: P dt - C dT = integral of the heat flow over the window
    let mut e_q = 0.0;
    for k in k0 + 1..=k1 {
        e_q += 0.5 * (q[k] + q[k - 1]) * (t[k] - t[k - 1]);
    }
    let e_node = p_src * span - c_node * (t_node[k1] - t_node[k0]);
    assert_rel_below(e_q, e_node, 0.01, &format!("integral of the heat flow vs P dt - C dT over {span} s"));
    // fluid side: enthalpy gained by the air
    let (q_mean, out_mean) = (mean(&q), mean(&q_out));
    measure("heat_flow_integral_vs_node_balance", e_q, e_node);
    measure("heat_out_of_the_box_vs_body_heat_flow", out_mean, q_mean);
    measure("body_heat_flow_vs_source", q_mean, p_src);
    let k_mid = t.iter().position(|x| *x >= 35.0).unwrap();
    let sub = |v: &[f64], a: usize, b: usize| v[a..=b].iter().sum::<f64>() / (b - a + 1) as f64;
    measure("heat_out_of_the_box_30_to_35_s", sub(&q_out, k0, k_mid), p_src);
    measure("heat_out_of_the_box_35_to_40_s", sub(&q_out, k_mid, k1), p_src);
    let k20 = t.iter().position(|x| *x >= 20.0).unwrap();
    measure("heat_out_of_the_box_20_to_30_s", sub(&q_out, k20, k0), p_src);
    assert_rel_below(out_mean, q_mean, 0.05, "heat flow out of the box vs heat flow of the body");
    assert_rel_below(q_mean, p_src, 0.03, "steady heat flow vs the source");
    // film coefficient and node temperature: T_node - T0 = P / (h A), A = pi D depth
    let area = std::f64::consts::PI * d_cyl * depth;
    let dt_film = mean(&t_node) - t0;
    let want = p_src / (mean(&h_film) * area);
    assert_rel_below(dt_film, want, 0.05, &format!("node excess vs P / (h A) (h = {} W/(m²·K))", mean(&h_film)));
}
