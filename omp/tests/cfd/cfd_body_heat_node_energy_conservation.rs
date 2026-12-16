//! Heat link of an immersed body with the thermal network (`heat` interface of a CFD Immersed Body in the 'Resolved
//! (LBM temperature field)' mode): a thermal mass (C = 100 J/K, 310 K) is wired to a cylinder (D = 20 mm) in a closed
//! periodic 2D box (0.1 × 0.1 m, depth 1 m) of a fictitious fluid at rest and 300 K (ρ = 1, c_p = 1000 J/(kg·K),
//! k = 1 W/(m·K), as in `cfd_conduction_shape_factor`; heat stored by the fluid ρ c_p A ≈ 9.7 J/K). The box has no heat
//! exchange with its surroundings, so the energy of node and fluid is conserved and
//!   heat leaves the node and enters the fluid: the node cools, the 'heat flow' of the body is positive,
//!   the fluid's heat content H (Σ ρ c_p (T − T0) dV over the fluid cells, the channel of the domain) equals the
//!   energy the node has paid plus the energy still in transit between them,
//!       H(t) = C (T_node(0) − T_node(t)) + E_pending(t)        ('coupling energy pending': taken by the fluid, not yet
//!                                                              paid by the node),
//!   and the time integral of the body's heat flow gives the same energy, ∫Q dt = H(t_end).
//! (The design of the coupling: the heat of the resolved wall is the energy the fixed-temperature cells give the lattice
//! per LBM step, the node gets it with an implicit correction and pays the difference in the next step.)
//! Tolerances: 3 % of the heat transferred in the run for the conservation at every output (the node temperature is
//! sampled at the step, the heat content at the frame of the same step, and the coupling lags by up to one study step
//! of the node, 0.01 s ≈ 0.4 J at the initial power), 4 % for the time integral of the heat flow (trapezoid on 0.02 s
//! samples of a power that decays over ≈ 1 s).
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn heat_link_conserves_energy_between_node_and_fluid() {
    if !crate::common::require_lbm() {
        return;
    }
    let (c_node, t_node0) = (100.0f64, 310.0f64);
    let mut b = B::new("Heat link energy conservation", "");
    let dom = b.add(
        "cfd_domain",
        "Box",
        0.0,
        100.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(100)),
            ("fluid", ch("Custom")),
            ("rho", n(1.0)),
            ("nu", n(1e-3)),
            ("k", n(1.0)),
            ("cp", n(1000.0)),
            ("beta", n(0.0)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", Value::Bool(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("Periodic")),
            ("thermal", Value::Bool(true)),
            ("T0", n(300.0)),
            ("t_span", n(10.0)),
            ("u_ref", n(1.0)),
            ("frame_px", i(16)),
        ],
    );
    b.set_geom(dom, rect_asset("Box", [0.0, 0.0], [0.1, 0.1], 0.0));
    let cyl = b.add(
        "cfd_body",
        "Cylinder",
        0.0,
        0.0,
        &[("source", ch("Geometry asset")), ("heat", ch("Resolved (LBM temperature field)"))],
    );
    b.set_geom(cyl, circle_asset("Cylinder", [0.0, 0.0], 0.01));
    b.con(cyl, "domain", dom, "objects");
    let node = b.add("th_mass", "Node", 200.0, 0.0, &[("c", n(c_node)), ("T0", n(t_node0))]);
    b.con(cyl, "heat", node, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 4.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let t_node = channel(&r, "Node", "temperature");
    let q = channel(&r, "Cylinder", "heat flow");
    let pend = channel(&r, "Cylinder", "coupling energy pending");
    let h = channel(&r, "Box", "heat content of the fluid");
    let k_end = r.time.len() - 1;
    let paid_end = c_node * (t_node0 - t_node[k_end]);
    assert!(paid_end > 20.0, "the node barely cooled: {paid_end} J transferred, T_node = {} K", t_node[k_end]);
    let n1 = r.time.iter().position(|t| *t >= 1.0).unwrap();
    assert!(t_node[n1] < t_node0 - 0.05, "the node did not cool in the first second: {} K", t_node[n1]);
    assert!(
        t_node[k_end] < t_node[n1] + 1e-6,
        "the node must keep cooling towards the fluid: {} K at 1 s, {} K at the end",
        t_node[n1],
        t_node[k_end]
    );
    assert!(
        q[..=n1].iter().all(|x| *x > -1e-3),
        "heat must flow from the warm body into the fluid: min {} W",
        q[..=n1].iter().cloned().fold(f64::MAX, f64::min)
    );
    // energy conservation of the link at every output after the first 0.1 s
    let n0 = r.time.iter().position(|t| *t >= 0.1).unwrap();
    for k in n0..=k_end {
        let paid = c_node * (t_node0 - t_node[k]);
        let booked = paid + pend[k];
        assert!(
            (h[k] - booked).abs() < 0.03 * paid_end,
            "t = {} s: fluid heat content {} J vs node paid {paid} J + pending {} J = {booked} J",
            r.time[k],
            h[k],
            pend[k]
        );
    }
    // time integral of the heat flow
    let mut e_q = 0.0;
    for k in 1..=k_end {
        e_q += 0.5 * (q[k] + q[k - 1]) * (r.time[k] - r.time[k - 1]);
    }
    assert!(rel(e_q, h[k_end]) < 0.04, "∫Q dt = {e_q} J vs heat content of the fluid {} J", h[k_end]);
    assert!(
        rel(e_q, paid_end + pend[k_end]) < 0.04,
        "∫Q dt = {e_q} J vs node paid + pending = {} J",
        paid_end + pend[k_end]
    );
}
