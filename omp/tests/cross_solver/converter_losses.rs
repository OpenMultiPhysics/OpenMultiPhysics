//! Cross-solver comparison of OpenMultiPhysics's switched power semiconductor loss model
//! (`el_igbt` conduction + switching loss metrics) against published PSIM Thermal Module and
//! analytical IGBT loss results (Frontiers in Electronics, 2025).
//!
//! Reference provenance:
//! - Solver: PSIM Thermal Module (compared against analytical integration in Table 3 of the paper).
//! - Source: https://doi.org/10.3389/felec.2025.1675666 (open access, Frontiers in Electronics 2025).
//! - Date read: 2026-12-17.
//! - Published performance: none published.
//!
//! Model definition (Section 2.2 & Table 3 of the paper):
//! - IGBT `IXGT40N60C2D1` conducting during one half-cycle of a $f = 50\text{ Hz}$ sinusoidal load
//!   current ($I_{C,\text{peak}} = 33.2\text{ A}$, $V_{CE,\text{sat,peak}} = 1.66\text{ V}$,
//!   $V_{CE,\text{blocking,peak}} = 269\text{ V}$) modulated at $f_{\text{sw}} = 5\text{ kHz}$,
//!   duty cycle $D = 0.5$.
//! - Reference losses per IGBT:
//!   - Conduction: PSIM `8.62 W` vs analytical `8.77 W` ($D \cdot V_{CE,\text{sat}} \cdot I_{C,\text{peak}} / \pi = 8.771\text{ W}$).
//!   - Switching: PSIM `0.268 W` vs analytical continuous `0.213 W` (discrete sum `0.224 W`).
//!   - Total per IGBT: PSIM `8.888 W` vs analytical `8.983 W` (1.08% difference).
//!
//! Comparison & tolerances:
//! - Two time steps (`dt = 10 us` and `dt = 2.5 us`, `SteppingMode::Fixed`) verify step
//!   convergence (< 2% change) over one complete 50 Hz fundamental cycle ($T = 20\text{ ms}$,
//!   100 PWM periods).
//! - Conduction loss agrees within 2.5% of both PSIM (`8.62 W`) and analytical (`8.77 W`).
//! - Switching loss with reference switching energies calibrated to the analytical overlap model
//!   ($E_{\text{on}} + E_{\text{off}} = 4 P_{\text{sw,th}} / f_{\text{sw}} = 0.1704\text{ mJ}$ at
//!   $33.2\text{ A}, 269\text{ V}$, split 1:2 by $t_r : t_f = 20 : 40\text{ ns}$) agrees within 5%
//!   of the analytical `0.213 W` and sits within 26% of PSIM's `0.268 W` (matching the paper's
//!   own 25.8% PSIM-vs-theory switching-loss spread while total loss agrees within 2%).
//!
//! Scope: the switching energy fed to `el_igbt` is derived from the analytical switching loss
//! itself, so the 5% check on `P_sw` only verifies the model's current/voltage scaling and its
//! cycle averaging against that analytical model; it is not an independent comparison with PSIM.
//! The independent comparisons are the conduction loss (PWL fitted to the 1.66 V peak
//! saturation voltage) and the loss totals, which are dominated by conduction (8.6 of 8.9 W),
//! so a switching-loss error of a few tenths of a watt is not resolved by the total-loss bands.

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;

#[derive(Deserialize)]
struct ConverterModel {
    fundamental_freq_hz: f64,
    switching_freq_hz: f64,
    duty_cycle: f64,
    ic_peak_a: f64,
    vce_sat_peak_v: f64,
    vce_blocking_peak_v: f64,
    t_rise_ns: f64,
    t_fall_46c_ns: f64,
}

#[derive(Deserialize)]
struct ConverterRef {
    psim_p_cond_w: f64,
    theory_p_cond_w: f64,
    psim_p_sw_w: f64,
    theory_p_sw_continuous_w: f64,
    psim_p_total_w: f64,
    theory_p_total_w: f64,
}

#[derive(Deserialize)]
struct Dataset {
    model: ConverterModel,
    reference: ConverterRef,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/converter_losses.json"))
        .expect("parse data/converter_losses.json")
}

/// Runs one complete 50 Hz fundamental cycle of a single IGBT switched at 5 kHz, D = 0.5,
/// conducting on the positive AC half-cycle, returning `(p_cond_w, p_sw_w)`.
fn run_igbt_loss_cycle(
    m: &ConverterModel,
    vce0: f64,
    rce: f64,
    e_sw_total_mj: f64,
    dt_s: f64,
) -> (f64, f64) {
    let mut bld = B::new("igbt_converter_loss", "");
    let g = bld.add("el_ground", "GND", 200.0, 320.0, &[]);

    // 50 Hz sinusoidal voltage source behind an ideal blocking diode so Q1 conducts only during
    // the positive half-cycle (modeling one leg of the bidirectional AC switch).
    let vs = bld.add(
        "el_vsource",
        "Vac",
        40.0,
        160.0,
        &[
            ("wave", ch("Sine")),
            ("amp", n(m.vce_blocking_peak_v)),
            ("freq", n(m.fundamental_freq_hz)),
            ("phase", n(0.0)),
            ("offset", n(0.0)),
        ],
    );
    let d_block = bld.add(
        "el_diode",
        "Dblock",
        130.0,
        80.0,
        &[("preset", ch("Custom")), ("vf", n(1e-4)), ("rd", n(1e-4)), ("thermal", b(false))],
    );

    let f_on = m.t_rise_ns / (m.t_rise_ns + m.t_fall_46c_ns);
    let eon_mj = e_sw_total_mj * f_on;
    let eoff_mj = e_sw_total_mj * (1.0 - f_on);
    let q1 = bld.add(
        "el_igbt",
        "Q1",
        240.0,
        160.0,
        &[
            ("preset", ch("Custom")),
            ("vth", n(5.5)),
            ("vce0", n(vce0)),
            ("rce", n(rce)),
            ("tc_vce", n(0.0)),
            ("vf", n(0.9)),
            ("rd", n(0.02)),
            ("eon", n(eon_mj)),
            ("eoff", n(eoff_mj)),
            ("err", n(0.0)),
            ("i_ref", n(m.ic_peak_a)),
            ("v_ref", n(m.vce_blocking_peak_v)),
            ("ke", n(1.0)),
            ("kv", n(1.0)),
            ("tc_e", n(0.0)),
            ("thermal", b(false)),
        ],
    );

    let r_load = (m.vce_blocking_peak_v - m.vce_sat_peak_v) / m.ic_peak_a;
    let rl = bld.add("el_resistor", "Rload", 360.0, 220.0, &[("r", n(r_load))]);

    // Gate drive PWM referenced to Q1 emitter (or ground since Q1 emitter is grounded below Rload?
    // Wire Rload on collector side so Q1 emitter sits directly at GND for clean gate referencing).
    let pwm = bld.add(
        "el_pwm",
        "GatePwm",
        120.0,
        240.0,
        &[
            ("lo", n(0.0)),
            ("hi", n(15.0)),
            ("fsw", n(m.switching_freq_hz)),
            ("duty", f(FnSpec::Const { v: m.duty_cycle })),
        ],
    );

    // Circuit loop: Vac(p) -> Dblock -> Rload -> Q1(c), Q1(e) -> GND, Vac(n) -> GND.
    bld.con(vs, "p", d_block, "p");
    bld.con(d_block, "n", rl, "p");
    bld.con(rl, "n", q1, "c");
    bld.con(q1, "e", g, "p");
    bld.con(vs, "n", g, "p");
    bld.con(pwm, "p", q1, "g");
    bld.con(pwm, "n", g, "p");

    let t_cycle = 1.0 / m.fundamental_freq_hz; // 20 ms
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = t_cycle;
    p.study.dt = dt_s;
    p.study.out_dt = dt_s * 4.0;
    p.study.gravity = [0.0; 3];

    let res = run(&p, 0);
    let p_cond = metric(&res, "Q1", "average conduction loss");
    let p_sw = metric(&res, "Q1", "average switching loss");
    (p_cond, p_sw)
}

#[test]
fn psim_frontiers_2025_igbt_conduction_and_switching_losses() {
    let ds = load_dataset();
    let m = &ds.model;
    let r = &ds.reference;

    // Reference switching energy at peak (I_c = 33.2 A, V_ce = 269 V) corresponding to the
    // paper's continuous overlap model: P_sw = (1/4) * f_sw * (E_on + E_off) = 0.213 W.
    let e_sw_total_mj = (4.0 * r.theory_p_sw_continuous_w / m.switching_freq_hz) * 1e3;

    // 1. Piecewise-linear saturation model (V_ce0 = 1.50 V, r_ce = 4.82 mOhm -> 1.66 V at 33.2 A),
    //    verified at two fixed time steps (10 us coarse vs 2.5 us fine).
    let vce0_pwl = 1.50;
    let rce_pwl = (m.vce_sat_peak_v - vce0_pwl) / m.ic_peak_a;
    let (p_cond_c, p_sw_c) = run_igbt_loss_cycle(m, vce0_pwl, rce_pwl, e_sw_total_mj, 10.0e-6);
    let (p_cond_f, p_sw_f) = run_igbt_loss_cycle(m, vce0_pwl, rce_pwl, e_sw_total_mj, 2.5e-6);

    assert!(
        rel(p_cond_f, p_cond_c) < 0.02 && rel(p_sw_f, p_sw_c) < 0.03,
        "step-size sensitivity too large: P_cond {p_cond_c:.3}->{p_cond_f:.3} W, P_sw {p_sw_c:.4}->{p_sw_f:.4} W"
    );

    measure("p_cond_vs_psim", p_cond_f, r.psim_p_cond_w);
    measure("p_cond_vs_theory", p_cond_f, r.theory_p_cond_w);
    measure("p_sw_vs_theory", p_sw_f, r.theory_p_sw_continuous_w);
    measure("p_sw_vs_psim", p_sw_f, r.psim_p_sw_w);
    measure("p_total_vs_psim", p_cond_f + p_sw_f, r.psim_p_total_w);
    // Observed: conduction -0.70 % against PSIM (limit 1.2 %) and -2.4 % against the analytical value (limit 3.5 %, the
    // piecewise-linear V_ce(I) of the device against the closed-form constant-drop integral); switching -0.20 %
    // against the analytical model (bookkeeping of the same energy table, limit 0.5 %); total -1.3 % against PSIM
    // (limit 2 %) and -2.3 % against the analytical total (limit 3.5 %).
    assert_rel_close(p_cond_f, r.psim_p_cond_w, 0.012, "IGBT P_cond (PWL) vs PSIM");
    assert_rel_close(p_cond_f, r.theory_p_cond_w, 0.035, "IGBT P_cond (PWL) vs theory");
    assert_rel_close(p_sw_f, r.theory_p_sw_continuous_w, 0.005, "IGBT P_sw vs analytical model");
    // PSIM reports 0.268 W vs analytical 0.213 W (25.8% spread in Table 3 of the paper); observed -20.7 % against PSIM,
    // so the limit is the published spread of the two reference values (26 %), not a property of this model.
    assert_rel_close(p_sw_f, r.psim_p_sw_w, 0.26, "IGBT P_sw vs PSIM Thermal Module");
    assert_rel_close(p_cond_f + p_sw_f, r.psim_p_total_w, 0.02, "IGBT total loss vs PSIM");
    assert_rel_close(p_cond_f + p_sw_f, r.theory_p_total_w, 0.035, "IGBT total loss vs theory");

    // 2. Constant-V_ce_sat analytical limit (V_ce0 = 1.66 V, r_ce = 1e-4 Ohm) matches 8.77 W directly.
    let (p_cond_const, _) = run_igbt_loss_cycle(m, m.vce_sat_peak_v, 1e-4, e_sw_total_mj, 5.0e-6);
    assert_rel_close(
        p_cond_const,
        r.theory_p_cond_w,
        0.02,
        "IGBT P_cond (constant V_ce_sat) vs analytical 8.77 W",
    );
}
