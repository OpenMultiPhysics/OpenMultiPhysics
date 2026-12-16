//! Transcritical CO2 heat pump (R-744, Static study): the refrigerant-side energy change of every component equals the
//! heat it exchanges with its secondary stream, the high-pressure valve is isenthalpic, the suction accumulator delivers
//! saturated vapor, and the first law of the whole loop closes with the shell loss.
//!
//! Example `ref_co2_heat_pump`, case "90 bar" (gas cooler pressure 9 MPa; compressor 7 cm³ at 3000 rpm, η_is = 0.7,
//! f_loss = 0.1; gas cooler water flow 0.02 kg/s at c_p = 4180 J/(kg·K); evaporator air flow 0.5 kg/s at 1006 J/(kg·K)).
//! The states come from the channels (pressures and temperatures), the enthalpies from the property table of the solver
//! (Cantera R-744):
//! * compressor: ṁ = η_v·ρ_suction·V_d·n; the shaft power is ṁ·(h2s − h1)/η_is, and the refrigerant takes the part
//!   (1 − f_loss) of it, ṁ·(h2 − h1) with h2 at the discharge temperature;
//! * gas cooler (no phase change above the critical pressure, a single-phase cooler): ṁ·(h2 − h3) = Q_rejected channel =
//!   ṁ_w·c_p·(T_w,out − T_w,in) of the water side;
//! * valve (isenthalpic expansion): h(p_h, T_valve in) = h_l(p_l) + x·(h_v − h_l)(p_l) with the outlet quality x;
//! * accumulator: saturated vapor at the suction pressure, so the evaporator leaves at quality 1 and zero superheat;
//! * evaporator: Q_absorbed = ṁ·(h_v(p_l) − h_valve out) = ṁ_a·c_p·(T_a,in − T_a,out);
//! * loop: Q_gas cooler = Q_evaporator + (1 − f_loss)·P_shaft.
//! Tolerances: 5e-3 of the duty for the table lookups and the 1e-4 convergence of the cycle solve (the table round trip
//! state ↔ h(p, T) agrees within a few J/kg; the secondary streams use the printed example values).

use crate::common::*;
use omp::refrig::fluid::fluid;

fn param(p: &Project, comp: &str, key: &str) -> f64 {
    match p.components.iter().find(|c| c.name == comp).and_then(|c| c.params.get(key)) {
        Some(Value::Num(x)) => *x,
        other => panic!("{comp}.{key}: {other:?}"),
    }
}

#[test]
fn co2_components_balance_their_refrigerant_and_secondary_sides() {
    let mut p = demo_id("ref_co2_heat_pump");
    crate::set_comp_fluid(&mut p, "R-744 (Span-Wagner EOS)");
    let (disp, eta_is, f_loss) =
        (param(&p, "Compressor", "disp") * 1e-6, param(&p, "Compressor", "eta_is"), param(&p, "Compressor", "f_loss"));
    let (flow_gc, cp_gc) = (param(&p, "GasCooler", "flow"), param(&p, "GasCooler", "cp"));
    let (flow_ev, cp_ev) = (param(&p, "Evaporator", "flow"), param(&p, "Evaporator", "cp"));
    let r = run(&p, 2); // 90 bar
    let fl = fluid("R-744 (Span-Wagner EOS)").unwrap();
    let c = |n: &str| last(&r, "Compressor", n);
    let (md, ph, pl) = (c("mass flow"), c("discharge pressure"), c("suction pressure"));
    let rpm = c("speed");
    assert!(rel(ph, 9.0e6) < 1e-4 && md > 1e-3, "pressure {ph} Pa, ṁ {md} kg/s");

    // compressor
    let h1 = fl.h_pt(pl, c("suction temperature"));
    let s1 = fl.state(pl, h1);
    let md_th = c("volumetric efficiency") * s1.rho() * disp * rpm / 60.0;
    assert!(rel(md, md_th) < 5e-3, "ṁ {md} vs η_v·ρ·V_d·n {md_th} kg/s");
    let h2s = fl.h_ps(ph, s1.s);
    let pw = c("shaft power");
    assert!(
        rel(pw, md * (h2s - h1) / eta_is) < 5e-3,
        "shaft power {pw} W vs ṁ(h2s − h1)/η_is {} W",
        md * (h2s - h1) / eta_is
    );
    let h2 = fl.h_pt(ph, c("discharge temperature"));
    assert!(
        rel(md * (h2 - h1), (1.0 - f_loss) * pw) < 5e-3,
        "ṁ(h2 − h1) {} W vs (1 − f_loss)·P {} W",
        md * (h2 - h1),
        (1.0 - f_loss) * pw
    );

    // gas cooler, refrigerant side and water side
    let q_gc = last(&r, "GasCooler", "heat rejected");
    let h3 = fl.h_pt(ph, last(&r, "GasCooler", "refrigerant outlet temperature"));
    assert!(rel(md * (h2 - h3), q_gc) < 5e-3, "gas cooler ṁ·Δh {} W vs {q_gc} W", md * (h2 - h3));
    let dt_w =
        last(&r, "GasCooler", "secondary outlet temperature") - last(&r, "GasCooler", "secondary inlet temperature");
    assert!(rel(flow_gc * cp_gc * dt_w, q_gc) < 5e-3, "gas cooler water {} W vs {q_gc} W", flow_gc * cp_gc * dt_w);

    // valve: isenthalpic
    let t_v = last(&r, "HighPressureValve", "inlet temperature");
    let h_in = fl.h_pt(ph, t_v);
    let sat = fl.sat(pl);
    let x = last(&r, "HighPressureValve", "outlet quality");
    let h_out = sat.hl + x * (sat.hv - sat.hl);
    assert!(x > 0.05 && x < 0.95, "valve outlet quality {x}");
    assert!((h_in - h_out).abs() < 1e-3 * (sat.hv - sat.hl), "valve h_in {h_in} vs h_out {h_out} J/kg");
    assert!(rel(last(&r, "HighPressureValve", "mass flow"), md) < 1e-6);

    // accumulator: saturated vapor at the suction pressure
    assert!(rel(last(&r, "Accumulator", "pressure"), pl) < 1e-6);
    assert!(
        rel(last(&r, "Accumulator", "temperature"), fl.tsat(pl)) < 1e-4,
        "accumulator {} K vs T_sat {} K",
        last(&r, "Accumulator", "temperature"),
        fl.tsat(pl)
    );
    assert!(last(&r, "Evaporator", "outlet quality") > 0.999 && last(&r, "Evaporator", "outlet superheat") < 0.01);

    // evaporator
    let q_ev = last(&r, "Evaporator", "heat absorbed");
    assert!(rel(md * (sat.hv - h_out), q_ev) < 5e-3, "evaporator ṁ·Δh {} W vs {q_ev} W", md * (sat.hv - h_out));
    let dt_a =
        last(&r, "Evaporator", "secondary inlet temperature") - last(&r, "Evaporator", "secondary outlet temperature");
    assert!(rel(flow_ev * cp_ev * dt_a, q_ev) < 5e-3, "evaporator air {} W vs {q_ev} W", flow_ev * cp_ev * dt_a);

    // first law of the loop
    assert!(
        rel(q_gc, q_ev + (1.0 - f_loss) * pw) < 5e-3,
        "Q_gc {q_gc} W vs Q_evap + (1 − f_loss)·P {} W",
        q_ev + (1.0 - f_loss) * pw
    );
}
