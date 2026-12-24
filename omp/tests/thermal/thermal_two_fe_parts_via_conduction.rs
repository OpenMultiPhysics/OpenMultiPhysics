//! Two thermal FE parts on one heat network: heat conducted between them through a `th_conduction` closes the energy balance.
//!
//! Example `th_two_fe_parts_via_conduction`: two aluminium blocks (rho = 2700 kg/m^3, c_p = 900 J/(kg K), k = 200 W/(m K), 100 mm x
//! 100 mm) of thickness 40 mm (C_A = rho c_p V = 972 J/K) and 20 mm (C_B = 486 J/K) are joined only by a Conduction G = 0.5 W/K
//! between their painted top faces. Case 0: the thick block starts at 400 K, the thin one at 300 K; case 1 swaps them. The
//! exchange G (T_A - T_B) conserves C_A T_A + C_B T_B, so both settle at
//! T_f = (C_A T_A,0 + C_B T_B,0) / (C_A + C_B) = 366.67 K (case 0) and 333.33 K (case 1), with the time constant
//! 1 / (G (1/C_A + 1/C_B)) = 648 s; the run covers eleven of them, so the transient left is below 0.01 K.
//! The staggered exchange (the FE face loads take the network temperature of the start of the step) mis-books G dT dt of
//! energy per step; the energy debt settles it in the next step, so only the last open debt remains, which is nil at the
//! end of the run. Tolerances as for the lumped-to-FE pair: dt = 100 s (tau / 6.5): 0.01 K; dt = 600 s (about tau): 0.15 K.
//! The final state and the energy sum C_A (T_A - T_A,0) + C_B (T_B - T_B,0) = 0 must hold for both steps and both directions
//! (a loss or gain of energy proportional to the step shows as an offset of the settled temperature). At the fine step the
//! temperature difference also decays monotonically without changing sign.

use crate::common::*;

const C_A: f64 = 2700.0 * 900.0 * 0.1 * 0.1 * 0.04;
const C_B: f64 = 2700.0 * 900.0 * 0.1 * 0.1 * 0.02;

#[test]
fn thermal_two_fe_parts_via_conduction() {
    for (case, (ta0, tb0)) in [(0usize, (400.0f64, 300.0f64)), (1, (300.0, 400.0))] {
        let t_f = (C_A * ta0 + C_B * tb0) / (C_A + C_B);
        for (dt, tol) in [(100.0, 0.01), (600.0, 0.15)] {
            let mut p = demo_id("th_two_fe_parts_via_conduction");
            assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
            p.study.dt = dt;
            p.study.out_dt = dt;
            p.study.t_end = 7200.0;
            let r = run(&p, case);
            let ta = channel(&r, "PartA", "part temperature mean");
            let tb = channel(&r, "PartB", "part temperature mean");
            let (ea, eb) = (*ta.last().unwrap(), *tb.last().unwrap());
            let label = format!("case {case}, dt = {dt} s");
            assert!(
                (ta[0] - ta0).abs() < 1e-9 && (tb[0] - tb0).abs() < 1e-9,
                "{label}: initial temperatures {} K, {} K",
                ta[0],
                tb[0]
            );
            assert!(
                (ea - t_f).abs() < tol && (eb - t_f).abs() < tol,
                "{label}: settled at {ea} K and {eb} K vs energy-weighted mean {t_f} K (tolerance {tol} K)"
            );
            let energy = (C_A * (ea - ta0) + C_B * (eb - tb0)) / (C_A + C_B);
            measure(&format!("pair_settled_error_k_case{case}_dt{dt}"), (ea - t_f).abs().max((eb - t_f).abs()), 0.0);
            measure(&format!("pair_energy_change_k_case{case}_dt{dt}"), energy, 0.0);
            assert_abs_below(
                energy,
                0.0,
                tol,
                &format!("{label}: change of the weighted-mean temperature of the pair [K]"),
            );
            // heat lost by one part = heat gained by the other, to the same tolerance
            let (lost, gained) =
                if ta0 > tb0 { (C_A * (ta0 - ea), C_B * (eb - tb0)) } else { (C_B * (tb0 - eb), C_A * (ea - ta0)) };
            assert!(
                (lost - gained).abs() < tol * (C_A + C_B),
                "{label}: hot part lost {lost} J, cold part gained {gained} J"
            );
            // link "heat transferred" integral matches the actual energy exchanged between the two FE parts
            let e_link = last(&r, "Link", "heat transferred");
            let e_signed = C_A * (ta0 - ea);
            assert_abs_below(
                e_link,
                e_signed,
                tol * (C_A + C_B),
                &format!("{label}: link heat transferred vs PartA energy change"),
            );
            if dt == 100.0 {
                let s = (ta0 - tb0).signum();
                let mut prev = (ta0 - tb0).abs();
                for i in 1..ta.len() {
                    let d = s * (ta[i] - tb[i]);
                    assert!(
                        d > -1e-6 && d <= prev + 1e-6,
                        "{label}: temperature difference {d} K after {prev} K at t = {} s",
                        r.time[i]
                    );
                    prev = d;
                }
                // sign: the hot part cools, the cold part warms, whichever block is which
                assert!(
                    s * (ta0 - ea) > 0.0 && s * (eb - tb0) > 0.0,
                    "{label}: heat must flow from the hot part to the cold part"
                );
            }
        }
    }
}
