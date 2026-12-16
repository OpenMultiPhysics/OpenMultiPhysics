//! Internal (suction-line) heat exchanger of a transcritical CO2 cycle: the heat the hot stream gives up equals the heat
//! the suction stream takes, it is the effectiveness ε times the largest heat the exchanger could move, and it raises the
//! heating COP.
//!
//! Example `ref_co2_heat_pump` (Static study, case "90 bar": gas cooler pressure 9 MPa, suction line saturated vapor from
//! the accumulator) with the IHX effectiveness set to ε = 0, 0.5 and 0.8. With ṁ the compressor mass flow, and the states
//! taken from the channels and the refrigerant property table (Cantera R-744 fluid):
//! * hot side: Q_hot = ṁ·(h(p_h, T_gas cooler out) − h(p_h, T_valve in)),
//! * cold side: Q_cold = ṁ·(h(p_l, T_suction) − h_v,sat(p_l)) (the accumulator delivers saturated vapor),
//! * both equal the channel 'heat flow' of the IHX (first law of the exchanger, the energy of one stream is the energy
//!   of the other);
//! * the definition of the effectiveness (Incropera & DeWitt, heat exchangers): Q = ε·Q_max with
//!   Q_max = ṁ·min(h(p_h, T_hot,in) − h(p_h, T_cold,in), h(p_l, T_hot,in) − h(p_l, T_cold,in)), the heat that would
//!   bring one stream to the inlet temperature of the other (the smaller of the two possible limits, the capacity rates
//!   being unequal near the pseudo-critical point);
//! * second law: the hot stream leaves above the cold inlet temperature and the cold stream below the hot inlet
//!   temperature;
//! * ε = 0 exchanges nothing;
//! * the COP of an IHX in a CO2 cycle with an accumulator rises with ε (Kim, Pettersen & Bullard, Prog. Energy Combust.
//!   Sci. 30 (2004): the IHX lowers the valve inlet enthalpy and its benefit grows with the effectiveness), here COP
//!   heating 2.54 (ε = 0), 2.82 (0.5), 2.91 (0.8) in a run of the model.
//! Tolerance: the enthalpies come from the table the solver uses (state ↔ h(p, T) round trip within a few J/kg), the
//! cycle solve is converged to better than 1e-4, so 5e-3 of Q leaves room for both.

use crate::common::*;
use omp::refrig::fluid::fluid;

fn run_with_eps(eps: f64) -> CaseResult {
    let mut p = demo_id("ref_co2_heat_pump");
    crate::set_comp_fluid(&mut p, "R-744 (Span-Wagner EOS)");
    let id = p.components.iter().find(|c| c.name == "InternalHX").expect("InternalHX").id;
    p.set(id, "eps", n(eps));
    run(&p, 2) // 90 bar
}

#[test]
fn ihx_balances_both_streams_and_follows_the_effectiveness() {
    let fl = fluid("R-744 (Span-Wagner EOS)").unwrap();
    let mut cop = vec![];
    for eps in [0.0, 0.5, 0.8] {
        let r = run_with_eps(eps);
        let c = |n: &str| last(&r, "Compressor", n);
        let (md, ph, pl) = (c("mass flow"), c("discharge pressure"), c("suction pressure"));
        let q = last(&r, "InternalHX", "heat flow");
        cop.push(c("COP heating"));
        if eps == 0.0 {
            assert!(q.abs() < 1.0, "ε = 0: IHX heat flow {q} W");
            continue;
        }
        let t_hot_in = last(&r, "GasCooler", "refrigerant outlet temperature");
        let t_hot_out = last(&r, "HighPressureValve", "inlet temperature");
        let t_suction = c("suction temperature");
        let hv_in = fl.sat(pl).hv; // accumulator outlet: saturated vapor at the suction pressure
        let t_cold_in = fl.tsat(pl);
        assert!(
            rel(last(&r, "Accumulator", "temperature"), t_cold_in) < 1e-4,
            "accumulator {} K vs T_sat {t_cold_in} K",
            last(&r, "Accumulator", "temperature")
        );
        // first law of the exchanger
        let q_hot = md * (fl.h_pt(ph, t_hot_in) - fl.h_pt(ph, t_hot_out));
        let q_cold = md * (fl.h_pt(pl, t_suction) - hv_in);
        assert!(q > 100.0, "ε = {eps}: IHX heat flow {q} W");
        assert!(rel(q_hot, q) < 5e-3, "ε = {eps}: hot side ṁ·Δh {q_hot} W vs heat flow {q} W");
        assert!(rel(q_cold, q) < 5e-3, "ε = {eps}: cold side ṁ·Δh {q_cold} W vs heat flow {q} W");
        // effectiveness: Q = ε·Q_max
        let dh_hot = fl.h_pt(ph, t_hot_in) - fl.h_pt(ph, t_cold_in);
        let dh_cold = fl.h_pt(pl, t_hot_in) - hv_in;
        let q_max = md * dh_hot.min(dh_cold);
        assert!(rel(q, eps * q_max) < 5e-3, "ε = {eps}: heat flow {q} W vs ε·Q_max = {} W", eps * q_max);
        // second law
        assert!(
            t_hot_out > t_cold_in && t_suction < t_hot_in,
            "temperatures: hot {t_hot_in} → {t_hot_out} K, cold {t_cold_in} → {t_suction} K"
        );
    }
    assert!(cop[0] < cop[1] && cop[1] < cop[2], "COP heating does not rise with ε: {cop:?}");
}
