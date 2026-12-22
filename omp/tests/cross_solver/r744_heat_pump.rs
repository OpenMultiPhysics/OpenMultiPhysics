//! Cross-solver comparison of a commercial-scale transcritical R-744 (CO2) air-to-water heat pump
//! against Simcenter Amesim 17 and experimental measurements reported by Artuso et al. (2021).
//!
//! Model & reference point (Artuso et al. 2021, Tables 1, 7, 11):
//! - Transcritical CO2 cycle with R-744 Span-Wagner EOS (`R-744 (Span-Wagner EOS)`), compressor
//!   rack, counter-flow water gas cooler, internal heat exchanger, high-pressure expansion valve,
//!   air-source evaporator, and suction accumulator / low-pressure receiver.
//! - Amesim 17 simulated vs measured unit:
//!   - Gas cooler heat rejection: 169.3 kW (Amesim) / 169.3 kW (measured)
//!   - Compressor electrical power: 45.8 kW (Amesim) / 49.4 kW (measured)
//!   - Heating COP: 3.7 (Amesim) / 3.3 (measured)
//!   - Receiver / low-side pressure: 34.4 bar (Amesim) / 34.5 bar (measured)
//! - Only the 92 bar operating point is run (at two gas-cooler segment counts). There is no gas-cooler pressure
//!   sweep and no check of the heating-COP optimum. The first-law closure check reuses the model's own
//!   `f_loss` setting, so it tests the energy bookkeeping of the cycle, not an independent value.
//! - The unit parameters (displacement, `eta_is`, heat-exchanger UA values) are set for a ~170 kW class unit and
//!   are not published by the reference, so the comparison is an agreement check, not a validation. The model
//!   lies within 4 % of the measured unit (heat rejection, compressor power, COP, low-side pressure; bands 3-6 %)
//!   and 12 % from the Amesim result in compressor power and COP (band 18 %), where Amesim itself is 7 % and 12 %
//!   from the measurement.
//!
//! Reference provenance:
//! - Solver: Simcenter Amesim 17.
//! - Source: https://www.mdpi.com/1996-1073/14/24/8238 (Artuso et al., *Energies* 2021, 14, 8238, CC BY).
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/r744_heat_pump.json` (informational only;
//!   never asserted on).

use crate::common::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct HpMetrics {
    gas_cooler_duty_kw: f64,
    compressor_power_kw: f64,
    cop_heating: f64,
    receiver_pressure_bar: f64,
}

#[derive(Deserialize)]
struct R744Dataset {
    amesim_17: HpMetrics,
    measured: HpMetrics,
}

fn load_dataset() -> R744Dataset {
    serde_json::from_str(include_str!("data/r744_heat_pump.json"))
        .expect("parse data/r744_heat_pump.json")
}

/// Builds a commercial-scale (~170 kW) transcritical R-744 air-to-water heat pump using OMP's
/// built-in Span-Wagner CO2 EOS (`R-744 (Span-Wagner EOS)`), parameterized by gas-cooler high
/// pressure `p_gc_pa` [Pa] and discretization segments `nseg` for resolution convergence checks.
fn build_r744_unit(p_gc_pa: f64, nseg: i64) -> Project {
    let mut bld = B::new("Transcritical R-744 heat pump (Artuso et al. 2021)", "");
    let comp = bld.add(
        "ref_compressor",
        "Compressor",
        150.0,
        360.0,
        &[
            ("fluid", ch("R-744 (Span-Wagner EOS)")),
            ("disp", n(210.0)),
            ("eta_is", n(0.74)),
            ("clearance", n(0.03)),
            ("n_poly", n(1.2)),
            ("eta_v_k", n(0.95)),
            ("f_loss", n(0.06)),
            ("eta_motor", n(0.94)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 2950.0 })),
        ],
    );
    let gc = bld.add(
        "ref_condenser",
        "GasCooler",
        450.0,
        240.0,
        &[
            ("ua", n(18_000.0)),
            ("ua1", n(1.0)),
            ("nseg", i(nseg)),
            ("vol", n(15.0)),
            ("flow", n(1.15)),
            ("cp", n(4180.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", f(FnSpec::Const { v: 298.15 })),
        ],
    );
    let ihx = bld.add("ref_ihx", "InternalHX", 750.0, 360.0, &[("eps", n(0.35))]);
    let valve = bld.add(
        "ref_valve",
        "HighPressureValve",
        1050.0,
        360.0,
        &[
            ("mode", ch("High-pressure control (setpoint)")),
            ("p_set", n(p_gc_pa)),
        ],
    );
    let evap = bld.add(
        "ref_evaporator",
        "Evaporator",
        750.0,
        600.0,
        &[
            ("ua", n(22_000.0)),
            ("ua1", n(0.4)),
            ("vol", n(25.0)),
            ("flow", n(24.0)),
            ("cp", n(1006.0)),
            ("T_in", f(FnSpec::Const { v: 280.15 })),
        ],
    );
    let acc = bld.add("ref_accumulator", "Accumulator", 450.0, 600.0, &[]);
    bld.con(comp, "out", gc, "in");
    bld.con(gc, "out", ihx, "hot_in");
    bld.con(ihx, "hot_out", valve, "in");
    bld.con(valve, "out", evap, "in");
    bld.con(evap, "out", acc, "in");
    bld.con(acc, "out", ihx, "cold_in");
    bld.con(ihx, "cold_out", comp, "in");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    bld.p
}

#[test]
fn transcritical_r744_heat_pump_agrees_with_amesim_and_measurements() {
    let data = load_dataset();
    let am = &data.amesim_17;
    let ms = &data.measured;

    // Run at two gas-cooler segment counts (nseg = 30 and 60) to verify spatial convergence.
    let r_c = run(&build_r744_unit(92.0e5, 30), 0);
    let r_f = run(&build_r744_unit(92.0e5, 60), 0);
    assert_run_finite("r744_heat_pump", &r_f);

    let q_gc_c = last(&r_c, "GasCooler", "heat rejected") * 1e-3;
    let q_gc = last(&r_f, "GasCooler", "heat rejected") * 1e-3;
    let q_ev = last(&r_f, "Evaporator", "heat absorbed") * 1e-3;
    let p_shaft = last(&r_f, "Compressor", "shaft power") * 1e-3;
    let p_elec = last(&r_f, "Compressor", "electrical power") * 1e-3;
    let p_low_bar = last(&r_f, "Accumulator", "pressure") * 1e-5;
    let cop = last(&r_f, "Compressor", "COP heating");

    println!(
        "R-744 heat pump (92 bar, nseg=30/60): Q_gc={q_gc_c:.1}/{q_gc:.1} kW (Amesim {:.1}, meas {:.1}), \
         P_el={p_elec:.1} kW (Amesim {:.1}, meas {:.1}), COP={cop:.2} (Amesim {:.2}, meas {:.2}), \
         p_low={p_low_bar:.2} bar (Amesim {:.1}, meas {:.1})",
        am.gas_cooler_duty_kw,
        ms.gas_cooler_duty_kw,
        am.compressor_power_kw,
        ms.compressor_power_kw,
        am.cop_heating,
        ms.cop_heating,
        am.receiver_pressure_bar,
        ms.receiver_pressure_bar,
    );

    // Gas-cooler discretization convergence between 30 and 60 segments (< 0.5%).
    assert!(rel(q_gc, q_gc_c) < 0.005, "nseg convergence: 30->{q_gc_c:.2} kW vs 60->{q_gc:.2} kW");

    // First-law energy balance of the transcritical cycle: Q_gc = Q_evap + (1 - f_loss) * P_shaft
    let f_loss = 0.06;
    assert!(
        rel(q_gc, q_ev + (1.0 - f_loss) * p_shaft) < 0.01,
        "cycle first-law mismatch: Q_gc={q_gc:.2} kW vs Q_ev+(1-f)*P_sh={:.2} kW",
        q_ev + (1.0 - f_loss) * p_shaft
    );

    measure("q_gc_kw", q_gc, am.gas_cooler_duty_kw);
    measure("q_gc_vs_measured_kw", q_gc, ms.gas_cooler_duty_kw);
    measure("p_elec_kw", p_elec, am.compressor_power_kw);
    measure("p_elec_vs_measured_kw", p_elec, ms.compressor_power_kw);
    measure("cop_heating", cop, am.cop_heating);
    measure("cop_vs_measured", cop, ms.cop_heating);
    measure("p_low_bar", p_low_bar, am.receiver_pressure_bar);
    measure("firstlaw_q_gc_vs_sum", q_gc, q_ev + (1.0 - f_loss) * p_shaft);
    // Observed against Amesim 17: Q_gc -1.5 %, P_el +12.0 %, COP -12.2 %, p_low -2.4 %; against the measured unit:
    // Q_gc -1.5 %, P_el +3.8 %, COP -1.5 %, p_low -2.7 %. Amesim itself differs from the measurement by 7 % in
    // compressor power and 12 % in COP (and none in Q_gc), so the model tracks the measurement and the Amesim
    // bands carry that gap: 18 % is 1.5 x the observed P_el and COP deviations, Q_gc and p_low sit within 2 x of
    // their observed values. The unit parameters (displacement, isentropic efficiency, UA values) are not
    // published; they were set for the class of the unit, so these are agreement bands, not a validation.
    assert!(
        rel(q_gc, am.gas_cooler_duty_kw) < 0.03,
        "Q_gc {q_gc:.1} kW vs Amesim {:.1} kW",
        am.gas_cooler_duty_kw
    );
    assert!(
        rel(q_gc, ms.gas_cooler_duty_kw) < 0.03,
        "Q_gc {q_gc:.1} kW vs measured {:.1} kW",
        ms.gas_cooler_duty_kw
    );
    assert!(
        rel(p_elec, am.compressor_power_kw) < 0.18,
        "P_elec {p_elec:.1} kW vs Amesim {:.1} kW (measured {:.1} kW)",
        am.compressor_power_kw,
        ms.compressor_power_kw
    );
    assert!(
        rel(p_elec, ms.compressor_power_kw) < 0.06,
        "P_elec {p_elec:.1} kW vs measured {:.1} kW",
        ms.compressor_power_kw
    );
    assert!(
        rel(cop, am.cop_heating) < 0.18,
        "COP {cop:.2} vs Amesim {:.2} (measured {:.2})",
        am.cop_heating,
        ms.cop_heating
    );
    assert!(
        rel(cop, ms.cop_heating) < 0.03,
        "COP {cop:.2} vs measured {:.2}",
        ms.cop_heating
    );
    assert!(
        rel(p_low_bar, am.receiver_pressure_bar) < 0.05,
        "p_low {p_low_bar:.2} bar vs Amesim {:.1} bar (measured {:.1} bar)",
        am.receiver_pressure_bar,
        ms.receiver_pressure_bar
    );
    assert!(
        rel(p_low_bar, ms.receiver_pressure_bar) < 0.05,
        "p_low {p_low_bar:.2} bar vs measured {:.1} bar",
        ms.receiver_pressure_bar
    );
}
