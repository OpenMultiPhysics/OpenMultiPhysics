//! Oversized air-cooled condenser (cross flow, UA = 4 kW/K against 0.25 kg/s of air: NTU = UA/C_air ≈ 16)
//! with the subcooling closure, Static study, for R-134a, R-454B and R-410A at 15, 35 and 45 °C air and
//! 2 / 5 K subcooling. At this NTU every segment heats its share of the air almost to the refrigerant
//! temperature, so a segment in which the refrigerant crosses a saturation line must give each part of its
//! area only that part's share of the air stream (the air passes a cross-flow coil once, in parallel).
//! Charging each part with the whole segment's stream counted the air twice: the duty of the segment
//! jumped by up to C_air/n·(T_r − T_air) as the liquid line moved across a segment boundary, the subcooling
//! residual had no root and the cycle Newton iteration stalled (17 of these 18 cases did not converge).
//!
//! Checks per case, with their tolerances:
//! * the run converges (the Static study fails on a cycle residual above 1e-3);
//! * the subcooling at the valve inlet equals the closure within 0.01 K (the Newton iteration stops at a
//!   residual of 1e-8, i.e. 1e-7 K, and the channel is evaluated from the same property table);
//! * first law of the loop, Q_cond = Q_evap + P_shaft (no shell loss), within 1e-4 (the loop enthalpy residual
//!   is converged to about 1e-3 J/kg against a duty of about 200 kJ/kg);
//! * the condenser duty equals the air-side balance C_air·(T_air,out − T_air,in) within 1e-3 (the mixed
//!   outlet of the segments' air shares);
//! * second law: the air leaves colder than the discharge gas and the liquid leaves no colder than the air
//!   entering; and the air of the area where the refrigerant condenses or is subcooled leaves no warmer than
//!   the condensing (dew) temperature T_c, so the duty beyond the desuperheating ṁ·(h_dis − h_v) is at most
//!   C_air·(T_c − T_air) (slack 1e-3 for the property-table round trip of h_dis; counting the air twice
//!   broke this bound by 1.7–4 %, even in the one case that converged).

use crate::common::*;
use omp::refrig::fluid::fluid as refrigerant;

#[test]
fn oversized_crossflow_condenser_reaches_the_subcooling_setpoint() {
    let c_air = 0.25 * 1006.0;
    let mut failures = Vec::new();
    for fluid in ["R-134a (Tillner-Roth EOS)", "R-454B (R-32/R-1234yf blend)", "R-410A (pseudo-pure)"] {
        let fl = refrigerant(fluid).unwrap();
        for t_air in [288.15, 308.15, 318.15] {
            for sc in [2.0, 5.0] {
                let mut b = B::new("oversized condenser", "");
                let comp = b.add(
                    "ref_compressor",
                    "Compressor",
                    0.0,
                    0.0,
                    &[
                        ("fluid", ch(fluid)),
                        ("disp", n(8.0)),
                        ("eta_is", n(0.7)),
                        ("f_loss", n(0.0)),
                        ("eta_motor", n(1.0)),
                        ("subcool", n(sc)),
                        ("rpm", f(FnSpec::Const { v: 3000.0 })),
                    ],
                );
                let cond = b.add(
                    "ref_condenser",
                    "Condenser",
                    200.0,
                    0.0,
                    &[
                        ("ua", n(4000.0)),
                        ("ua1", n(0.4)),
                        ("flow", n(0.25)),
                        ("cp", n(1006.0)),
                        ("arrangement", ch("Cross flow (coil)")),
                        ("T_in", f(FnSpec::Const { v: t_air })),
                    ],
                );
                let valve = b.add(
                    "ref_valve",
                    "Valve",
                    400.0,
                    0.0,
                    &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
                );
                let evap = b.add(
                    "ref_evaporator",
                    "Evaporator",
                    200.0,
                    200.0,
                    &[
                        ("ua", n(300.0)),
                        ("ua1", n(0.4)),
                        ("flow", n(0.3)),
                        ("cp", n(1006.0)),
                        ("T_in", f(FnSpec::Const { v: 300.0 })),
                    ],
                );
                b.con(comp, "out", cond, "in");
                b.con(cond, "out", valve, "in");
                b.con(valve, "out", evap, "in");
                b.con(evap, "out", comp, "in");
                b.p.study.kind = StudyKind::Static;
                b.p.study.gravity = [0.0; 3];
                let tag = format!("{fluid}, air {:.0} °C, subcooling {sc} K", t_air - 273.15);
                let r = run_case(&b.p, 0, &AtomicBool::new(false), &mut |_| {});
                if let Some(e) = &r.error {
                    failures.push(format!("{tag}: {e}"));
                    continue;
                }
                let c = |n: &str| last(&r, "Compressor", n);
                let (qe, qh, pw) = (c("cooling capacity"), c("heating capacity"), c("shaft power"));
                let qcond = last(&r, "Condenser", "heat rejected");
                let t_out = last(&r, "Condenser", "secondary outlet temperature");
                let sub = last(&r, "Valve", "inlet subcooling");
                let t_liq = last(&r, "Valve", "inlet temperature");
                let t_dis = c("discharge temperature");
                let (pd, md) = (c("discharge pressure"), c("mass flow"));
                let sat = fl.sat(pd);
                let q_latent = qcond - md * (fl.h_pt(pd, t_dis) - sat.hv);
                if q_latent > (1.0 + 1e-3) * c_air * (sat.t - t_air) {
                    failures.push(format!(
                        "{tag}: condensing and subcooling duty {q_latent} W above C_air·(T_c − T_air) = {} W",
                        c_air * (sat.t - t_air)
                    ));
                }
                if (sub - sc).abs() > 0.01 {
                    failures.push(format!("{tag}: subcooling {sub} K"));
                }
                if rel(qh, qe + pw) > 1e-4 {
                    failures.push(format!("{tag}: Q_cond {qh} W vs Q_evap + P {} W", qe + pw));
                }
                if rel(qcond, c_air * (t_out - t_air)) > 1e-3 {
                    failures.push(format!("{tag}: condenser {qcond} W vs air {} W", c_air * (t_out - t_air)));
                }
                if !(t_out < t_dis && t_liq >= t_air - 1e-6) {
                    failures.push(format!(
                        "{tag}: air out {t_out} K, discharge {t_dis} K, liquid {t_liq} K, air in {t_air} K"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} case(s) failed:\n{}", failures.len(), failures.join("\n"));
}
