//! Heat pump first and second law on two example cycles: a transcritical CO2 heat pump (steady) and an R-134a air-source
//! heat pump with frosting and defrost (transient, compressor cycling).
//!
//! Reference (textbook thermodynamics). With `Qh` the heat delivered, `Qc` the heat absorbed and `P_sh` the shaft power,
//! a compressor that loses the fraction `f_loss` of its shaft power to the surroundings satisfies, for the refrigerant,
//!   first law:   `Qh - Qc = (1 - f_loss) P_sh`,   and `P_sh <= P_el` (a motor only adds losses);
//!   definition:  `COP_heating = Qh / P_el`;
//!   second law:  a cycle that takes heat at temperatures `>= T_evap` and rejects it at temperatures `<= T_dis` (the
//!   coldest and warmest states of the working fluid) cannot beat the Carnot machine between these two temperatures:
//!   `Qh / (Qh - Qc) <= T_dis / (T_dis - T_evap)`. Since `P_el >= Qh - Qc`, the same bound holds for `COP_heating`,
//!   and `COP_cooling = Qc / P_el <= T_evap / (T_dis - T_evap)`.
//! Samples with the compressor off or below 50 W shaft power are skipped (no cycle to bound). The first-law identity
//! is algebraic in the model (checked to 1e-4 relative; the samples are printed values of one time step), the bounds
//! hold with margin: on the examples the COP is 70 to 85 % of the Carnot bound.

use crate::common::*;

fn first_param(p: &Project, kind: &str, key: &str) -> f64 {
    let c = p.components.iter().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no {kind}"));
    match c.params.get(key) {
        Some(Value::Num(x)) => *x,
        other => panic!("{kind}.{key} is not a number: {other:?}"),
    }
}

#[test]
fn heat_pump_cycles_obey_first_and_second_law() {
    for id in ["ref_co2_heat_pump", "ref_ashp_frost_defrost"] {
        let p = demo_id(id);
        let f_loss = first_param(&p, "ref_compressor", "f_loss");
        let r = run(&p, 0);
        let ch = |name: &str| channel(&r, "Compressor", name);
        let (qh, qc, psh, pel) = (ch("heating capacity"), ch("cooling capacity"), ch("shaft power"), ch("electrical power"));
        let (te, td, running) = (ch("evaporating temperature"), ch("discharge temperature"), ch("running"));
        let (cop_h, cop_c) = (ch("COP heating"), ch("COP cooling"));

        let mut n_checked = 0;
        let mut min_margin = f64::INFINITY;
        for i in 0..r.time.len() {
            if running[i] < 0.5 || psh[i] < 50.0 || td[i] - te[i] < 5.0 {
                continue;
            }
            n_checked += 1;
            let t = r.time[i];
            // first law
            let w_fluid = qh[i] - qc[i];
            assert!(
                (w_fluid - (1.0 - f_loss) * psh[i]).abs() <= 1e-4 * psh[i],
                "{id} t = {t}: Qh - Qc = {w_fluid:.3} W vs (1 - f_loss) P_shaft = {:.3} W",
                (1.0 - f_loss) * psh[i]
            );
            assert!(psh[i] <= pel[i] * (1.0 + 1e-9), "{id} t = {t}: shaft power {:.3} W above electrical {:.3} W", psh[i], pel[i]);
            assert!((cop_h[i] - qh[i] / pel[i]).abs() <= 1e-4 * cop_h[i], "{id} t = {t}: COP heating {} vs Qh / P_el = {}", cop_h[i], qh[i] / pel[i]);
            // second law
            let carnot_h = td[i] / (td[i] - te[i]);
            let carnot_c = te[i] / (td[i] - te[i]);
            assert!(qh[i] / w_fluid <= carnot_h, "{id} t = {t}: Qh / (Qh - Qc) = {:.3} above the Carnot bound {carnot_h:.3}", qh[i] / w_fluid);
            assert!(cop_h[i] <= carnot_h, "{id} t = {t}: COP heating {:.3} above the Carnot bound {carnot_h:.3}", cop_h[i]);
            assert!(cop_c[i] <= carnot_c, "{id} t = {t}: COP cooling {:.3} above the Carnot bound {carnot_c:.3}", cop_c[i]);
            min_margin = min_margin.min(carnot_h - cop_h[i]);
        }
        assert!(n_checked >= 5, "{id}: only {n_checked} running samples were checked");
        assert!(min_margin > 0.0, "{id}: no margin to the Carnot bound");
    }
}
