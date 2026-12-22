//! Extreme thermal radiation, Arrhenius thermal-runaway fold continuation, battery SOC bounds,
//! and oversized cross-flow multi-fluid refrigerant condenser first-law checks.
//!
//! References:
//! - Stefan-Boltzmann radiative equilibrium: `P = eps * F * sigma * A * (T_eq^4 - T_env^4)` with
//!   CODATA 2018 `sigma = 5.670374419e-8 W/(m²·K⁴)`. Exact steady temperature is `T_eq` for both
//!   Static and relaxed Transient studies; linearized radiative time constant is
//!   `tau_rad = C / (4 * eps * F * sigma * A * T_eq^3)`.
//! - Arrhenius battery thermal runaway (`el_battery_runaway_propagation`): 1st-order exothermic kinetics
//!   `dX/dt = A * exp(-E_a / (R T)) * (1 - X)` with `E_a = 150 kJ/mol`, `A = 6.3e12 1/s`, `Q = 20 kJ`.
//!   State of charge of any battery cell is physically bounded to `[0, 1]` (`[0, 100]%`).
//! - Vapor-compression first law of thermodynamics (zero shell loss `f_loss = 0`, `eta_motor = 1`):
//!   `Q_cond = Q_evap + W_shaft` across all pure refrigerants and zeotropic blends (`R-134a`, `R-454B`,
//!   `R-410A`, `R-290`) even at very high condenser NTU (`UA = 4000, 10000 W/K`) and tight subcooling
//!   (`0.2 K, 2.0 K`).

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, scale_param_keys};
use omp::model::SteppingMode;

const SIGMA_SB: f64 = 5.670374419e-8;

fn radiation_equilibrium_model(t_eq: f64, static_mode: bool) -> Project {
    let t_env: f64 = 300.0;
    let c_th = 100.0;
    let power = SIGMA_SB * (t_eq.powi(4) - t_env.powi(4));

    let mut bld = B::new("extreme_radiation", "Stefan-Boltzmann T^4 equilibrium");
    let m = bld.add("th_mass", "Mass", 200.0, 100.0, &[("c", n(c_th)), ("T0", n(t_env))]);
    let src = bld.add("th_heat_source", "Heater", 60.0, 100.0, &[("P", f(FnSpec::Const { v: power }))]);
    let rad = bld.add(
        "th_radiation",
        "Rad",
        340.0,
        100.0,
        &[("emissivity", n(1.0)), ("view", n(1.0)), ("area", n(1.0)), ("Tenv", f(FnSpec::Const { v: t_env }))],
    );
    bld.con(src, "node", m, "node");
    bld.con(rad, "surface", m, "node");

    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    if static_mode {
        p.study.kind = StudyKind::Static;
    } else {
        // Linearized radiative relaxation time near T_eq: tau = C / (4 * sigma * T_eq^3).
        // Simulate 40 * tau_rad (enough for > 1e-12 convergence to T_eq) in 200 implicit steps.
        let tau_rad = c_th / (4.0 * SIGMA_SB * t_eq.powi(3));
        let t_end = (40.0 * tau_rad).max(1.0e-5);
        p.study.kind = StudyKind::Transient;
        p.study.t_end = t_end;
        p.study.dt = t_end / 200.0;
        p.study.out_dt = t_end / 20.0;
    }
    p
}

/// Extreme `T^4` radiation (`th_mass` + `th_heat_source` + `th_radiation`):
/// Static and Transient solves at `T_eq = 1000, 6000, 20000, 50000 K` must converge to `T_eq`
/// within `1e-5` relative without Newton overshoot abort.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn extreme_t4_radiation_convergence() {
    for &t_eq in &[1_000.0_f64, 6_000.0, 20_000.0, 50_000.0] {
        for static_mode in [true, false] {
            let p = radiation_equilibrium_model(t_eq, static_mode);
            let r = run(&p, 0);
            let kind_str = if static_mode { "Static" } else { "Transient" };
            let label = format!("radiation_{kind_str}_T{t_eq:.0}K");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);

            let t_final = last(&r, "Mass", "temperature");
            assert!(
                rel(t_final, t_eq) < 1.0e-6,
                "{label}: converged T = {t_final:.6} K vs analytic T_eq = {t_eq:.6} K (rel {:.3e})",
                rel(t_final, t_eq)
            );
        }
    }
}

/// Physical capacity/load scaling FIRST (at nominal `dt`), checking `|dSOC| ~ I / C_Ah`, Joule heating,
/// and `[0, 100]%` SOC clamping, followed by Arrhenius fold continuation under non-commensurate
/// `CustomMultiRate` (`dt = 0.0095 s`, `thermal_dt = 0.01 s`) SECOND.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn battery_runaway_arrhenius_fold_and_soc_bounds() {
    // 1. Physical perturbations FIRST at nominal dt (baseline -> cap_x0.1, load_x10, cap_x10_load_x10).
    let sample_early_rate = |r: &CaseResult| -> (f64, f64, f64) {
        let soc = channel(r, "Cell1", "state of charge");
        let cur = channel(r, "Cell1", "current (discharge +)");
        let p_heat = channel(r, "Cell1", "heat generation");
        let idx = r.time.iter().position(|&t| t >= 5.0).unwrap_or(1).min(soc.len() - 1);
        let dsoc = (soc[0] - soc[idx]).abs();
        let i_mean = cur[..=idx].iter().sum::<f64>() / (idx + 1) as f64;
        let q_peak = p_heat.iter().copied().fold(0.0_f64, f64::max);
        (dsoc, i_mean, q_peak)
    };
    {
        let mut p_base = demo_id("el_battery_runaway_propagation");
        p_base.study.t_end = 400.0;
        let r_base = run(&p_base, 0);
        assert_all_finite("el_battery_runaway_propagation/base", &r_base);
        let (dsoc_base, i_base, q_base) = sample_early_rate(&r_base);

        for &(cap_scale, short_r_scale, tag) in
            &[(0.1_f64, 1.0_f64, "cap_x0.1"), (1.0, 0.1, "load_x10"), (10.0, 0.1, "cap_x10_load_x10")]
        {
            let mut p = demo_id("el_battery_runaway_propagation");
            p.study.t_end = 400.0;
            scale_param_keys(&mut p, &["capacity"], cap_scale);
            if let Some(c) = p.components.iter_mut().find(|c| c.name == "InternalShort") {
                if let Some(Value::Num(r_val)) = c.params.get_mut("r") {
                    *r_val *= short_r_scale;
                }
            }
            let r = run(&p, 0);
            let label = format!("el_battery_runaway_propagation/{tag}");
            assert_all_finite(&label, &r);
            assert_audit_not_fail(&label, &p, &r);

            for k in 1..=4 {
                let soc = channel(&r, &format!("Cell{k}"), "state of charge");
                let s_min = soc.iter().copied().fold(f64::INFINITY, f64::min);
                let s_max = soc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    s_min >= -1e-6 && s_max <= 100.0 + 1e-6,
                    "{label}: Cell{k} SOC [{s_min:.4}, {s_max:.4}] % outside physical [0, 100] %"
                );
            }

            let (dsoc, i_mean, q_peak) = sample_early_rate(&r);
            if tag == "cap_x0.1" {
                // Same R_short + R0 -> same I, 0.1x capacity -> ~10x faster |dSOC| before 0% clamp.
                let ratio = dsoc / dsoc_base.max(1e-9);
                assert!(
                    ratio > 5.0 && ratio < 12.0,
                    "{label}: expected ~10x faster |dSOC|, got {ratio:.2}x (dsoc={dsoc:.3} vs base={dsoc_base:.3}%)"
                );
            } else if tag == "load_x10" {
                // InternalShort drops 0.05 -> 0.005 Ohm in series with r0 = 0.02 Ohm (~2.8x higher I and >1.5x Joule heat).
                assert!(
                    q_peak > 1.5 * q_base,
                    "{label}: peak Joule heating {q_peak:.2} W must exceed 1.5 * base {q_base:.2} W"
                );
                assert!(
                    dsoc > 2.0 * dsoc_base,
                    "{label}: |dSOC| {dsoc:.3}% must exceed 2.0 * base {dsoc_base:.3}%"
                );
            } else if tag == "cap_x10_load_x10" {
                // Normalized Coulomb counting |dSOC| * C_Ah / I_mean must match baseline within 5%.
                let c_norm = (dsoc * cap_scale) / i_mean.max(1e-9);
                let c_norm_base = dsoc_base / i_base.max(1e-9);
                assert!(
                    rel(c_norm, c_norm_base) < 0.05,
                    "{label}: Coulomb scaling |dSOC|*C/I = {c_norm:.5} vs base {c_norm_base:.5} (>5% mismatch)"
                );
            }
        }
    }

    // 2. Numerical multi-rate step perturbation SECOND (dt = 0.0095 s, thermal_dt = 0.01 s).
    {
        let mut p = demo_id("el_battery_runaway_propagation");
        p.study.dt = 0.0095;
        p.study.out_dt = 1.0;
        p.study.substeps.mode = SteppingMode::CustomMultiRate;
        p.study.substeps.thermal_dt = 0.01;
        let r = run(&p, 0);
        let label = "el_battery_runaway_propagation/dt0.0095_thdt0.01";
        assert_all_finite(label, &r);
        assert_audit_not_fail(label, &p, &r);

        let x1_end = last(&r, "Cell1Decomposition", "conversion");
        assert!(x1_end > 0.95, "{label}: Cell1 decomposition conversion {x1_end:.4} did not complete runaway");
        for k in 1..=4 {
            let soc = channel(&r, &format!("Cell{k}"), "state of charge");
            let s_min = soc.iter().copied().fold(f64::INFINITY, f64::min);
            let s_max = soc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                s_min >= -1e-6 && s_max <= 100.0 + 1e-6,
                "{label}: Cell{k} SOC [{s_min:.4}, {s_max:.4}] % violated physical [0, 100] %"
            );
        }
    }
}

/// Multi-fluid oversized cross-flow refrigerant condenser (`R-134a`, `R-454B`, `R-410A`, `R-290`)
/// at high NTU (`UA = 4000, 10000 W/K`) and tight subcooling (`0.2 K, 2.0 K`) must converge and
/// satisfy the first-law energy balance `|Q_cond - (Q_evap + W_shaft)| / Q_cond < 1e-3`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn multifluid_oversized_crossflow_condenser_first_law() {
    let fluids = [
        ("R-134a", "R-134a (Tillner-Roth EOS)"),
        ("R-454B", "R-454B (R-32/R-1234yf blend)"),
        ("R-410A", "R-410A (pseudo-pure)"),
        ("R-290", "R-290 (propane)"),
    ];

    for &(tag, fluid_choice) in &fluids {
        for &subcool in &[0.2_f64, 2.0] {
            let mut at_4000: Option<(f64, f64, f64, f64)> = None;
            let mut at_10000: Option<(f64, f64, f64, f64)> = None;
            for &ua_cond in &[4_000.0_f64, 10_000.0] {
                let mut bld = B::new("oversized_crossflow_cond", "High-NTU cross-flow condenser");
                let comp = bld.add(
                    "ref_compressor",
                    "Comp",
                    100.0,
                    150.0,
                    &[
                        ("fluid", ch(fluid_choice)),
                        ("disp", n(20.0)),
                        ("eta_is", n(0.7)),
                        ("f_loss", n(0.0)),
                        ("eta_motor", n(1.0)),
                        ("closure", ch("Condenser subcooling")),
                        ("subcool", n(subcool)),
                        ("drive", ch("Speed over time")),
                        ("rpm", f(FnSpec::Const { v: 3000.0 })),
                    ],
                );
                let cond = bld.add(
                    "ref_condenser",
                    "Cond",
                    400.0,
                    0.0,
                    &[
                        ("ua", n(ua_cond)),
                        ("flow", n(0.15)),
                        ("cp", n(4180.0)),
                        ("arrangement", ch("Cross flow (coil)")),
                        ("T_in", f(FnSpec::Const { v: 303.15 })),
                    ],
                );
                let valve = bld.add(
                    "ref_valve",
                    "Valve",
                    700.0,
                    150.0,
                    &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
                );
                let evap = bld.add(
                    "ref_evaporator",
                    "Evap",
                    400.0,
                    300.0,
                    &[
                        ("ua", n(1200.0)),
                        ("flow", n(0.30)),
                        ("cp", n(4180.0)),
                        ("arrangement", ch("Counter flow")),
                        ("T_in", f(FnSpec::Const { v: 281.15 })),
                    ],
                );
                bld.con(comp, "out", cond, "in");
                bld.con(cond, "out", valve, "in");
                bld.con(valve, "out", evap, "in");
                bld.con(evap, "out", comp, "in");

                let mut p = bld.p;
                p.study.kind = StudyKind::Static;
                p.study.gravity = [0.0; 3];

                let r = run(&p, 0);
                let label = format!("refrig_{tag}_UA{ua_cond:.0}_SC{subcool}");
                assert_all_finite(&label, &r);
                assert_audit_pass(&label, &p, &r);

                let q_cond = last(&r, "Cond", "heat rejected");
                let q_evap = last(&r, "Evap", "heat absorbed");
                let w_shaft = last(&r, "Comp", "shaft power");
                let p_cond = last(&r, "Comp", "discharge pressure");
                let t_sat_cond = last(&r, "Cond", "saturation temperature");
                assert!(
                    q_cond > 100.0 && q_evap > 50.0 && w_shaft > 10.0,
                    "{label}: unphysical powers Q_cond={q_cond:.1} W, Q_evap={q_evap:.1} W, W={w_shaft:.1} W"
                );
                let first_law_err = (q_cond - (q_evap + w_shaft)).abs() / q_cond.abs();
                assert!(
                    first_law_err < 1.0e-3,
                    "{label}: first-law imbalance {first_law_err:.3e} >= 1e-3 (Q_cond={q_cond:.2}, Q_evap={q_evap:.2}, W={w_shaft:.2})"
                );
                let cop_heat = q_cond / w_shaft;
                if ua_cond == 4_000.0 {
                    at_4000 = Some((p_cond, t_sat_cond, w_shaft, cop_heat));
                } else {
                    at_10000 = Some((p_cond, t_sat_cond, w_shaft, cop_heat));
                }
            }
            let (p4, ts4, w4, cop4) = at_4000.unwrap();
            let (p10, ts10, w10, cop10) = at_10000.unwrap();
            assert!(
                p10 < p4 && ts10 < ts4 && w10 < w4 && cop10 > cop4,
                "refrig_{tag}_SC{subcool}: larger UA (10000 vs 4000) must reduce P_cond ({p10:.0} vs {p4:.0} Pa), T_sat ({ts10:.2} vs {ts4:.2} K) & W_comp ({w10:.1} vs {w4:.1} W) and raise COP ({cop10:.3} vs {cop4:.3})"
            );
        }
    }
}
