//! Heat pump first and second law on two example cycles: a transcritical CO2 heat pump (steady) and an R-134a air-source
//! heat pump with frosting and defrost (transient, compressor cycling).
//!
//! Reference (textbook thermodynamics — Clausius inequality & Lorenz 1894 gliding-temperature bound). With `Qh` the
//! heat delivered, `Qc` the heat absorbed and `P_sh` the shaft power, a compressor that loses the fraction `f_loss` of
//! its shaft power to the surroundings satisfies, for the refrigerant:
//!   first law:   `Qh - Qc = (1 - f_loss) P_sh`,   and `P_sh <= P_el` (a motor only adds losses);
//!   definition:  `COP_heating = Qh / P_el`;
//!   second law (Clausius inequality for a closed cycle absorbing `Qc` at `T <= T_abs_max` and rejecting `Qh` at
//!   `T >= T_rej_min`):
//!     `Qh / T_rej_min >= int(dQh / T_rej) >= int(dQc / T_abs) >= Qc / T_abs_max`
//!   so `Qh / (Qh - Qc) <= T_rej_min / (T_rej_min - T_abs_max)` whenever `T_rej_min > T_abs_max`.
//!   (Note: using `T_dis` — the hottest rejection state — reverses the inequality direction and is not an upper bound
//!   for transcritical CO2 cycles whose gas cooler glides from ~115 C down to ~34 C.)
//!   Additionally, when secondary stream inlet/outlet temperatures are available, the system-level Lorenz bound
//!   `T_h_lm / (T_h_lm - T_c_lm)` (with log-mean stream temperatures `T_lm = (T_out - T_in) / ln(T_out / T_in)`)
//!   bounds the reversible COP of the entire heat pump including heat-exchanger pinch irreversibilities.

use crate::common::*;

fn first_param(p: &Project, kind: &str, key: &str) -> f64 {
    let c = p.components.iter().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no {kind}"));
    match c.params.get(key) {
        Some(Value::Num(x)) => *x,
        other => panic!("{kind}.{key} is not a number: {other:?}"),
    }
}

fn first_name(p: &Project, kind: &str) -> String {
    p.components.iter().find(|c| c.kind == kind).unwrap_or_else(|| panic!("no {kind}")).name.clone()
}

fn log_mean_temp(t1: f64, t2: f64) -> f64 {
    if (t1 - t2).abs() <= 1e-6 * t1.max(t2).max(1.0) { 0.5 * (t1 + t2) } else { (t1 - t2) / (t1 / t2).ln() }
}

#[test]
fn heat_pump_cycles_obey_first_and_second_law() {
    for id in ["ref_co2_heat_pump", "ref_ashp_frost_defrost"] {
        let p = demo_id(id);
        let f_loss = first_param(&p, "ref_compressor", "f_loss");
        let cond_name = first_name(&p, "ref_condenser");
        let evap_name = first_name(&p, "ref_evaporator");
        // Static studies record 2 samples per case (initial + equilibrium), so sweep all cases
        // (e.g. 80–120 bar for ref_co2_heat_pump) to check every operating point; transient
        // studies already record hundreds of samples on case 0.
        let n_cases = if p.study.kind == StudyKind::Static { p.cases.cases.len().max(1) } else { 1 };
        let mut n_checked = 0;
        let mut min_margin = f64::INFINITY;
        for case in 0..n_cases {
            let r = run(&p, case);
            let ch = |comp: &str, name: &str| channel(&r, comp, name);
            let (qh, qc, psh, pel) = (
                ch("Compressor", "heating capacity"),
                ch("Compressor", "cooling capacity"),
                ch("Compressor", "shaft power"),
                ch("Compressor", "electrical power"),
            );
            let running = ch("Compressor", "running");
            let (cop_h, cop_c) = (ch("Compressor", "COP heating"), ch("Compressor", "COP cooling"));
            let t_cond_out = ch(&cond_name, "refrigerant outlet temperature");
            let t_evap_out = ch(&evap_name, "refrigerant outlet temperature");
            let t_h_in = ch(&cond_name, "secondary inlet temperature");
            let t_h_out = ch(&cond_name, "secondary outlet temperature");
            let t_c_in = ch(&evap_name, "secondary inlet temperature");
            let t_c_out = ch(&evap_name, "secondary outlet temperature");

            for i in 0..r.time.len() {
                if running[i] < 0.5 || psh[i] < 50.0 || t_cond_out[i] - t_evap_out[i] < 5.0 {
                    continue;
                }
                n_checked += 1;
                let t = r.time[i];
                // first law
                let w_fluid = qh[i] - qc[i];
                assert!(
                    (w_fluid - (1.0 - f_loss) * psh[i]).abs() <= 1e-4 * psh[i],
                    "{id} case {case} t = {t}: Qh - Qc = {w_fluid:.3} W vs (1 - f_loss) P_shaft = {:.3} W",
                    (1.0 - f_loss) * psh[i]
                );
                assert!(
                    psh[i] <= pel[i] * (1.0 + 1e-9),
                    "{id} case {case} t = {t}: shaft power {:.3} W above electrical {:.3} W",
                    psh[i],
                    pel[i]
                );
                assert!(
                    (cop_h[i] - qh[i] / pel[i]).abs() <= 1e-4 * cop_h[i],
                    "{id} case {case} t = {t}: COP heating {} vs Qh / P_el = {}",
                    cop_h[i],
                    qh[i] / pel[i]
                );
                // second law: refrigerant-side Clausius bound (T_rej >= t_cond_out, T_abs <= t_evap_out)
                let th_min = t_cond_out[i];
                let tc_max = t_evap_out[i];
                let clausius_h = th_min / (th_min - tc_max);
                let clausius_c = tc_max / (th_min - tc_max);
                assert!(
                    qh[i] / w_fluid <= clausius_h,
                    "{id} case {case} t = {t}: Qh / (Qh - Qc) = {:.3} above refrigerant Clausius bound {clausius_h:.3}",
                    qh[i] / w_fluid
                );
                assert!(
                    cop_h[i] <= clausius_h,
                    "{id} case {case} t = {t}: COP heating {:.3} above refrigerant Clausius bound {clausius_h:.3}",
                    cop_h[i]
                );
                assert!(
                    cop_c[i] <= clausius_c,
                    "{id} case {case} t = {t}: COP cooling {:.3} above refrigerant Clausius bound {clausius_c:.3}",
                    cop_c[i]
                );
                // second law: system-level Lorenz bound across the secondary heat-exchanger streams
                let th_lm = log_mean_temp(t_h_in[i], t_h_out[i]);
                let tc_lm = log_mean_temp(t_c_in[i], t_c_out[i]);
                if th_lm - tc_lm > 5.0 {
                    let lorenz_h = th_lm / (th_lm - tc_lm);
                    let lorenz_c = tc_lm / (th_lm - tc_lm);
                    assert!(
                        qh[i] / w_fluid <= lorenz_h,
                        "{id} case {case} t = {t}: Qh / (Qh - Qc) = {:.3} above Lorenz bound {lorenz_h:.3}",
                        qh[i] / w_fluid
                    );
                    assert!(
                        cop_h[i] <= lorenz_h,
                        "{id} case {case} t = {t}: COP heating {:.3} above Lorenz bound {lorenz_h:.3}",
                        cop_h[i]
                    );
                    assert!(
                        cop_c[i] <= lorenz_c,
                        "{id} case {case} t = {t}: COP cooling {:.3} above Lorenz bound {lorenz_c:.3}",
                        cop_c[i]
                    );
                    min_margin = min_margin.min(lorenz_h - cop_h[i]);
                }
                min_margin = min_margin.min(clausius_h - cop_h[i]);
            }
        }
        assert!(n_checked >= 5, "{id}: only {n_checked} running samples were checked");
        assert!(min_margin > 0.0, "{id}: no margin to the Carnot / Lorenz bound");
    }
}
