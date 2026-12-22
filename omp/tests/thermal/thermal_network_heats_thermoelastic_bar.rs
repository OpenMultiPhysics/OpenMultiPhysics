//! A heat network that drives a thermo-elastic FE part over time: free expansion, clamped thermal stress, both directions.
//!
//! Example `th_fe_thermoelastic_bars_network_heated`: two aluminium bars (L = 0.4 m, 20 mm x 20 mm, E = 70 GPa, nu = 0,
//! alpha = 23e-6 /K, heat capacity C = rho c_p V = 388.8 J/K) are joined through a Conduction G = 2 W/K to the painted
//! top face by a lumped Thermal Mass of the same capacity. One bar is clamped at x = 0, the other at both ends. Case 0
//! starts the node at 400 K and the bar at 300 K ('Node hotter'), case 1 starts the node at 200 K ('Part hotter': the
//! heat flows from the part into the node). The pair settles at the energy-weighted mean T_f = 300 K +/- 50 K with the
//! time constant 1 / (G (1/C + 1/C)) = 97.2 s; the run covers eight of them.
//!
//! With nu = 0 and a bar slender enough that the through-thickness gradient is only a few kelvin (diffusion time 2 s,
//! far below the steps), the axial strain is one-dimensional, so at every output time
//! * free end of the clamped-free bar: u = alpha * integral(T - T0) dx = alpha L (T_mean - T0) (any profile, also during the
//!   transient; bending adds nothing to the face mean),
//! * clamped-clamped bar: eps_total = 0, sigma = -E alpha (T - T0), N = -E A alpha (T_mean - T0): each support carries
//!   |F_x| = E A alpha dT = 32.2 kN at dT = 50 K, compression when heated (the support at x = 0 pushes in +x), tension when cooled.
//! * energy across the heat interface: C_node (T_node - T_node,0) + C_bar (T_mean - 300 K) = 0 once the open energy debt of
//!   the last staggered step is repaid (the FE load uses the node temperature of the start of the step, so a coarse step
//!   leaves G dT dt / C of it open mid-transient; at t = 8 tau it is below 0.02 K).
//! Tolerances: 1 % of the full-scale value at every sample for the displacement and the reaction (the part temperature
//! mean is volume weighted, the mean the axial strain follows; the through-thickness gradient is still there at early
//! times), 0.5 % at the end, 0.1 K for the energy balance, 0.2 % between the two step sizes (40 s, 10 s).
//! Without the thermal expansion chain the displacement or force would stay zero; a wrong sign of the debt term or of
//! the thermal strain shows as the wrong sign in the mirrored case.

use crate::common::*;

const L: f64 = 0.4;
const ALPHA: f64 = 23e-6;
const E: f64 = 70e9;
const AREA: f64 = 0.02 * 0.02;
const T0: f64 = 300.0;

fn solve(dt: f64, case: usize) -> CaseResult {
    let mut p = demo_id("th_fe_thermoelastic_bars_network_heated");
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    p.study.dt = dt;
    p.study.out_dt = dt;
    run(&p, case)
}

#[test]
fn thermal_network_heats_thermoelastic_bar() {
    let mut finals = vec![];
    for (case, t_node0) in [(0usize, 400.0f64), (1, 200.0)] {
        let d_exact = 0.5 * (t_node0 - T0); // equal capacities: the pair settles at the mean
        let s = d_exact.signum();
        let u_full = ALPHA * L * d_exact.abs();
        let f_full = E * AREA * ALPHA * d_exact.abs();
        for dt in [40.0, 10.0] {
            let label = format!("case {case}, dt = {dt} s");
            let r = solve(dt, case);
            let n = r.time.len();
            let ux = channel(&r, "FreeBar", "x1 mean displacement x");
            let tm = channel(&r, "FreeBar", "part temperature mean");
            let tm_c = channel(&r, "ClampedBar", "part temperature mean");
            let fa = channel(&r, "ClampA", "reaction Fx");
            let fb = channel(&r, "ClampB", "reaction Fx");
            // the two bars are thermally identical
            for i in 0..n {
                assert!(
                    (tm[i] - tm_c[i]).abs() < 1e-6,
                    "{label}: bar mean temperatures {} vs {} K at t = {} s",
                    tm[i],
                    tm_c[i],
                    r.time[i]
                );
            }
            // every sample: displacement and reaction follow the mean temperature rise of the part
            let (mut worst_u, mut worst_f) = (0.0_f64, 0.0_f64);
            for i in 0..n {
                let d = tm[i] - T0;
                let u_exact = ALPHA * L * d;
                assert!(
                    (ux[i] - u_exact).abs() < 0.01 * u_full,
                    "{label}, t = {} s: free end {} m vs alpha L dT = {u_exact} m",
                    r.time[i],
                    ux[i]
                );
                let f_exact = E * AREA * ALPHA * d; // compression when heated: the support at x = 0 pushes the bar in +x
                worst_u = worst_u.max((ux[i] - u_exact).abs() / u_full);
                worst_f = worst_f.max((fa[i] - f_exact).abs() / f_full);
                assert!(
                    (fa[i] - f_exact).abs() < 0.01 * f_full,
                    "{label}, t = {} s: support at x = 0 {} N vs E A alpha dT = {f_exact} N",
                    r.time[i],
                    fa[i]
                );
                assert!(
                    (fa[i] + fb[i]).abs() < 1e-5 * f_full,
                    "{label}, t = {} s: reactions {} N and {} N do not balance",
                    r.time[i],
                    fa[i],
                    fb[i]
                );
            }
            measure(&format!("bar_worst_displacement_error_over_full_case{case}_dt{dt}"), worst_u, 0.0);
            measure(&format!("bar_worst_reaction_error_over_full_case{case}_dt{dt}"), worst_f, 0.0);
            // end state: settled temperature, expansion, thermal stress, sign
            let (tn, tb) = (last(&r, "FreeNode", "temperature"), *tm.last().unwrap());
            assert!((tb - (T0 + d_exact)).abs() < 0.1, "{label}: part settles at {tb} K vs {} K", T0 + d_exact);
            assert!((tn - (T0 + d_exact)).abs() < 0.1, "{label}: node settles at {tn} K vs {} K", T0 + d_exact);
            // energy: what the node lost is what the part gained (equal capacities), and matches the link heat transferred
            assert!(
                ((tn - t_node0) + (tb - T0)).abs() < 0.1,
                "{label}: node changed {} K, part {} K",
                tn - t_node0,
                tb - T0
            );
            let c_bar = 2700.0 * 900.0 * L * AREA;
            let e_bar = c_bar * (tb - T0);
            let e_link = last(&r, "FreeLink", "heat transferred");
            assert!(
                (e_link - e_bar).abs() < 0.1 * c_bar,
                "{label}: FreeLink heat transferred {e_link} J vs bar energy change {e_bar} J"
            );
            let u_end = *ux.last().unwrap();
            measure(&format!("bar_end_displacement_case{case}_dt{dt}"), u_end, ALPHA * L * d_exact);
            measure(&format!("bar_end_reaction_case{case}_dt{dt}"), *fa.last().unwrap(), E * AREA * ALPHA * d_exact);
            measure(&format!("bar_settled_temperature_case{case}_dt{dt}"), tb, T0 + d_exact);
            assert!(
                u_end * s > 0.0,
                "{label}: the bar must {} (free end {u_end} m)",
                if s > 0.0 { "expand" } else { "shorten" }
            );
            assert!(
                rel(u_end, ALPHA * L * d_exact) < 5e-3,
                "{label}: end displacement {u_end} m vs alpha L dT = {} m",
                ALPHA * L * d_exact
            );
            let f_end = *fa.last().unwrap();
            assert!(
                rel(f_end, E * AREA * ALPHA * d_exact) < 5e-3,
                "{label}: reaction {f_end} N vs E A alpha dT = {} N",
                E * AREA * ALPHA * d_exact
            );
            assert!(
                f_end * s > 0.0 && fb.last().unwrap() * s < 0.0,
                "{label}: heated bar is in compression (A pushes +x, B pushes -x), cooled bar in tension"
            );
            // the free bar carries no axial force
            assert!(
                last(&r, "FreeClamp", "reaction Fx").abs() < 1e-5 * f_full,
                "{label}: free bar reaction {} N",
                last(&r, "FreeClamp", "reaction Fx")
            );
            finals.push((case, dt, u_end, f_end));
        }
    }
    // step size: staggered coupling lag of the 4x coarser step stays below 0.2 % of the end values
    for case in 0..2 {
        let pick = |dt: f64| finals.iter().find(|x| x.0 == case && x.1 == dt).map(|x| (x.2, x.3)).unwrap();
        let (u_c, f_c) = pick(40.0);
        let (u_f, f_f) = pick(10.0);
        assert!(
            rel(u_c, u_f) < 2e-3 && rel(f_c, f_f) < 2e-3,
            "case {case}: dt 40 s -> {u_c} m, {f_c} N; dt 10 s -> {u_f} m, {f_f} N"
        );
    }
    // mirrored direction: same magnitude, opposite sign (linear thermo-elasticity)
    let (u_hot, f_hot) = finals.iter().find(|x| x.0 == 0 && x.1 == 10.0).map(|x| (x.2, x.3)).unwrap();
    let (u_cold, f_cold) = finals.iter().find(|x| x.0 == 1 && x.1 == 10.0).map(|x| (x.2, x.3)).unwrap();
    assert!(
        (u_hot + u_cold).abs() < 2e-3 * u_hot.abs() && (f_hot + f_cold).abs() < 2e-3 * f_hot.abs(),
        "heating {u_hot} m, {f_hot} N vs cooling {u_cold} m, {f_cold} N"
    );
}
