//! Household refrigerator example (R-134a, capillary tube, thermostat cycling, dynamic loop) against an independent
//! calculation of the vapor-compression cycle.
//!
//! 1. Property anchor: the cycle at the example's operating point, −19 °C evaporating, 44.5 °C condensing, 7 K
//!    superheat, 2 K subcooling, η_is = 0.65, η_motor = 0.85 and 30 % of the shaft power lost through the shell,
//!    from CoolProp 8.1 (Tillner-Roth & Baehr equation of state, enthalpy differences do not depend on the reference
//!    state): p_e = 1.3857 bar, p_c = 11.449 bar, q_L = h1 − h3 = 132.76 kJ/kg, w_s = h2s − h1 = 45.73 kJ/kg,
//!    COP = q_L·η_is·η_motor/w_s = 1.604, T2 = 63.0 °C (h2 = h1 + 0.7·w_s/η_is), throttling quality 0.401 and
//!    suction density 6.835 kg/m³; Carnot 4.00.
//! 2. Run: first-law closure of the loop over the 5 h run, ∫Q_cond = ∫Q_evap + (1 − f_loss)·∫P_shaft (the rest is
//!    the energy the loop stores between its warm start and the end); at every on-period frame at full speed with a
//!    superheated suction, the same flow through the capillary as through the compressor and at least 5 min after the
//!    start the shaft power ṁ·(h2s − h1)/η_is, the discharge temperature and the COP (h1 − h3)·η_is·η_motor/(h2s − h1)
//!    are recomputed from the channel pressures and temperatures (the COP channel is the evaporator duty per
//!    electrical input, so the heat stored in the evaporator wall while the cabinet cools makes up the tolerance);
//!    and the Carnot bound.
//! 3. The cycle is that of a real domestic refrigerator: evaporating −16 … −24 °C, condensing 38 … 48 °C, superheat
//!    2 … 15 K in the steady part of an on-period, mean COP 1.4 … 1.7 with the cycling losses, first thermostat stop
//!    after 30 … 90 min, cabinet 1.5 … 6 °C after the pull-down.

use crate::common::*;
use omp::refrig::fluid::{Fluid, fluid};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// Suction enthalpy and entropy from pressure and temperature (superheated vapor).
fn hs_pt(f: &Fluid, p: f64, t: f64) -> (f64, f64) {
    let h = f.h_pt(p, t);
    (h, f.state(p, h).s)
}

/// Enthalpy at the capillary inlet from the condenser outlet pressure, subcooling and quality.
fn h_liquid(f: &Fluid, p: f64, sub: f64, x: f64) -> f64 {
    if sub > 1e-6 {
        f.h_pt(p, f.tsat(p) - sub)
    } else {
        let s = f.sat(p);
        s.hl + x.clamp(0.0, 1.0) * (s.hv - s.hl)
    }
}

#[test]
fn fridge_cycle_matches_the_independent_cycle_calculation() {
    let f = fluid("R-134a (Tillner-Roth EOS)").unwrap();
    let (eta_is, eta_m, f_loss) = (0.65, 0.85, 0.3);

    // ---------------------------------------------------------------- 1. property anchor (CoolProp 8.1)
    let (te, tc) = (273.15 - 19.0, 273.15 + 44.5);
    let (pe, pc) = (f.psat(te), f.psat(tc));
    assert!(rel(pe, 1.38568e5) < 0.01, "p_e = {pe} Pa vs 1.3857 bar");
    assert!(rel(pc, 1.14495e6) < 0.01, "p_c = {pc} Pa vs 11.449 bar");
    let (h1, s1) = hs_pt(&f, pe, te + 7.0);
    let h3 = f.h_pt(pc, tc - 2.0);
    let ws = f.h_ps(pc, s1) - h1;
    let cop = (h1 - h3) * eta_is * eta_m / ws;
    assert!(rel(h1 - h3, 132.76e3) < 0.01, "q_L = {} J/kg vs 132.76 kJ/kg", h1 - h3);
    assert!(rel(ws, 45.73e3) < 0.015, "w_s = {ws} J/kg vs 45.73 kJ/kg");
    assert!(rel(cop, 1.604) < 0.015, "COP = {cop} vs 1.604");
    let t2 = f.state(pc, h1 + (1.0 - f_loss) * ws / eta_is).t;
    assert!((t2 - (273.15 + 63.03)).abs() < 1.0, "T2 = {} °C vs 63.0 °C", t2 - 273.15);
    assert!((f.state(pe, h3).x - 0.4015).abs() < 0.01, "throttling quality {}", f.state(pe, h3).x);
    assert!(rel(f.state(pe, h1).rho(), 6.8354) < 0.01, "suction density {}", f.state(pe, h1).rho());

    // ---------------------------------------------------------------- 2. the example run
    let mut p = demo_id("ref_fridge_r134a");
    crate::set_comp_fluid(&mut p, "R-134a (Tillner-Roth EOS)");
    let r = run(&p, 0);
    let t = &r.time;
    let c = |comp: &str, name: &str| channel(&r, comp, name);
    let (qe, qc, ps_) =
        (c("Evaporator", "heat absorbed"), c("Condenser", "heat rejected"), c("Compressor", "shaft power"));
    let integ = |y: &[f64]| (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum::<f64>();
    let (eqe, eqc, ews) = (integ(&qe), integ(&qc), integ(&ps_));
    assert!(
        rel(eqc, eqe + (1.0 - f_loss) * ews) < 0.01,
        "∫Q_cond {eqc} J vs ∫Q_evap + (1 − f)·∫P_shaft {} J",
        eqe + (1.0 - f_loss) * ews
    );

    let on = c("Compressor", "running");
    let speed = c("Compressor", "speed");
    let (p_s, p_d, t_s) = (
        c("Compressor", "suction pressure"),
        c("Compressor", "discharge pressure"),
        c("Compressor", "suction temperature"),
    );
    let (md, md_cap) = (c("Compressor", "mass flow"), c("CapillaryTube", "mass flow"));
    let (sh, t_d, cop_ch) = (
        c("Compressor", "suction superheat"),
        c("Compressor", "discharge temperature"),
        c("Compressor", "COP cooling"),
    );
    let (te_ch, tc_ch) = (c("Compressor", "evaporating temperature"), c("Compressor", "condensing temperature"));
    let (p_co, sub, x_co) =
        (c("Condenser", "outlet pressure"), c("Condenser", "outlet subcooling"), c("Condenser", "outlet quality"));
    let cab = c("CabinetAir", "temperature");
    let k_stop = (1..t.len()).find(|&k| on[k] < 0.5 && on[k - 1] > 0.5).expect("the thermostat stops the compressor");
    let (mut t_start, mut n, mut steady) = (0.0, 0, Vec::new());
    for k in 1..t.len() {
        if on[k] > 0.5 && on[k - 1] < 0.5 {
            t_start = t[k];
        }
        if on[k] < 0.99
            || speed[k] < 0.99 * 2900.0
            || sh[k] < 2.0
            || (md_cap[k] - md[k]).abs() > 0.01 * md[k]
            || t[k] - t_start < 300.0
        {
            continue;
        }
        n += 1;
        let (h1, s1) = hs_pt(&f, p_s[k], t_s[k]);
        let w = (f.h_ps(p_d[k], s1) - h1) / eta_is;
        assert!(
            rel(md[k] * w, ps_[k]) < 0.005,
            "t = {} s: shaft power {} W vs ṁ·(h2s − h1)/η_is {} W",
            t[k],
            ps_[k],
            md[k] * w
        );
        let t2 = f.state(p_d[k], h1 + (1.0 - f_loss) * w).t;
        assert!((t2 - t_d[k]).abs() < 0.2, "t = {} s: discharge {} K vs {t2} K", t[k], t_d[k]);
        let cop = (h1 - h_liquid(&f, p_co[k], sub[k], x_co[k])) * eta_m / w;
        assert!(rel(cop_ch[k], cop) < 0.015, "t = {} s: COP {} vs cycle calculation {cop}", t[k], cop_ch[k]);
        assert!(cop_ch[k] < te_ch[k] / (tc_ch[k] - te_ch[k]), "t = {} s: COP {} above Carnot", t[k], cop_ch[k]);
        if k > k_stop {
            steady.push(k);
        }
    }
    assert!(n > 300 && steady.len() > 200, "{n} quasi-steady frames, {} after the pull-down", steady.len());

    // ---------------------------------------------------------------- 3. a realistic domestic refrigerator
    let mean = |y: &[f64]| steady.iter().map(|&k| y[k]).sum::<f64>() / steady.len() as f64;
    let (te_m, tc_m, sh_m) = (mean(&te_ch) - 273.15, mean(&tc_ch) - 273.15, mean(&sh));
    let metric = |name: &str| r.metrics.iter().find(|m| m.0 == "Compressor" && m.1 == name).unwrap().2;
    let (cop_mean, duty) = (metric("mean COP cooling"), metric("duty cycle"));
    let cab_after = &cab[k_stop..];
    let (cab_min, cab_max) = cab_after.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    eprintln!(
        "fridge: first stop after {:.0} min; on-period evaporating {te_m:.1} °C, condensing {tc_m:.1} °C, superheat {sh_m:.1} K, COP {:.2}; mean COP {cop_mean:.2}, duty {duty:.0} %, cabinet {:.1} … {:.1} °C",
        t[k_stop] / 60.0,
        mean(&cop_ch),
        cab_min - 273.15,
        cab_max - 273.15
    );
    assert!((-24.0..=-16.0).contains(&te_m), "evaporating {te_m} °C");
    assert!((38.0..=48.0).contains(&tc_m), "condensing {tc_m} °C");
    assert!((2.0..=15.0).contains(&sh_m), "superheat {sh_m} K");
    assert!((1.4..=1.7).contains(&cop_mean), "mean COP {cop_mean}");
    assert!((40.0..=75.0).contains(&duty), "duty cycle {duty} %");
    assert!((1800.0..=5400.0).contains(&t[k_stop]), "first thermostat stop after {} s", t[k_stop]);
    assert!(cab_min > 274.65 && cab_max < 279.15, "cabinet {cab_min} … {cab_max} K after the pull-down");
}
