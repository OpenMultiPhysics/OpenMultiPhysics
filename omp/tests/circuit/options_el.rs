//! Every semiconductor, converter and machine option of the circuit components that the other
//! circuit tests leave out: the power-device presets of `el_mosfet` / `el_igbt` and of the
//! converter legs (`el_half_bridge`, `el_hbridge`, `el_inverter3`), the free-wheeling diode
//! preset, the logic MOSFET and PNP presets, the custom induction machine, the leading-edge
//! sawtooth carrier and the cooling-mode thermostat.
//!
//! References (closed forms, derived from the preset parameters the library declares):
//! * Power switches: on-state drop v = V0 + r I (MOSFET V0 = 0, r = R_ds,on; IGBT V0 = V_ce0,
//!   r = r_ce) and the tabulated switching energy per commutation at (I_ref, V_ref). A resistive
//!   load fed through one leg at duty D carries I_on = (V_dc - V0) / (R + r) for the fraction D of
//!   each period, so the average conduction loss is D I_on (V0 + r I_on) (Erickson and Maksimovic,
//!   Fundamentals of Power Electronics, ch. 2 and 4).
//! * Diode: v = V_f + r_d I (piecewise-linear model).
//! * Logic MOSFET: saturation current of the EKV model (Enz, Krummenacher and Vittoz, Analog
//!   Integrated Circuits and Signal Processing 8, 1995) with the preset parameters.
//! * PNP: Gummel-Poon forward-active gain beta_F / q_b with the forward and reverse Early effects
//!   and the high-injection knee, mirrored from the NPN relations.
//! * Induction machine: inverse-Gamma phasor equivalent circuit (Boldea and Nasar, The Induction
//!   Machine Handbook).
//! * Carriers: a leading-edge sawtooth ends the high-side pulse at the end of the period, the
//!   trailing-edge sawtooth starts it at the start (Holmes and Lipo, Pulse Width Modulation for
//!   Power Converters, ch. 3).
//! * Thermostat: lumped mass C dT/dt = P - G (T - T_a) heated by P gives
//!   T(t) = T_a + P/G - (T_a + P/G - T_0) exp(-t G / C), so the temperature T_hi is reached at
//!   t = (C / G) ln((T_inf - T_0) / (T_inf - T_hi)).

use crate::common::*;
use num_complex::Complex64;
use omp::circuit::devices;
use omp::circuit::semi::{EkvmosParams, thermal_voltage};
use omp::model::SteppingMode;
use std::f64::consts::PI;

/// Name fragment usable in a measure label.
fn tok(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

// ---------------------------------------------------------------------------------------------
// Converter legs
// ---------------------------------------------------------------------------------------------

const VDC: f64 = 24.0;
const R_LOAD: f64 = 1.0;
const F_SW: f64 = 10e3;
const DUTY: f64 = 0.5;

/// (zero-current drop V0, slope resistance r) of the conducting device for a preset row.
fn drop_parameters(key: &str, opt: &str) -> (f64, f64) {
    match (key, opt) {
        ("mosfet", "Custom") => (0.0, 0.03),
        ("igbt", "Custom") => (1.0, 0.015),
        ("mosfet", name) => (0.0, devices::preset(name).expect(name).r_on),
        (_, name) => {
            let s = devices::preset(name).expect(name);
            (s.v_ce0, s.r_ce)
        }
    }
}

fn run_converter(kind: &str, key: &str, opt: &str) -> CaseResult {
    let device = if key == "mosfet" { "MOSFET" } else { "IGBT" };
    let mut m = B::new("converter_option", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let v = m.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(VDC))]);
    let mut attrs: Vec<(&str, Value)> = vec![
        ("model", ch("Switching (PWM, power devices)")),
        ("device", ch(device)),
        ("fsw", n(F_SW)),
        ("dead", n(0.0)),
        ("thermal", b(false)),
        (key, ch(opt)),
    ];
    if opt == "Custom" {
        if key == "mosfet" {
            attrs.push(("rds_on", n(0.03)));
        } else {
            attrs.push(("vce0", n(1.0)));
            attrs.push(("rce", n(0.015)));
        }
    }
    if kind == "el_inverter3" {
        attrs.push(("m", n(0.0)));
    } else {
        attrs.push(("duty", f(FnSpec::Const { v: DUTY })));
    }
    let conv = m.add(kind, "Conv", 0.0, 0.0, &attrs);
    let out = if kind == "el_half_bridge" { "out" } else { "a" };
    let rl = m.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(R_LOAD))]);
    m.con(v, "p", conv, "dcp");
    m.con(v, "n", g, "p");
    m.con(conv, "dcn", g, "p");
    m.con(conv, out, rl, "p");
    m.con(rl, "n", g, "p");
    // The other legs have no load: a large resistor to ground only defines their output node.
    let extra: &[&str] = match kind {
        "el_hbridge" => &["b"],
        "el_inverter3" => &["b", "c"],
        _ => &[],
    };
    for pin in extra {
        let rb = m.add("el_resistor", &format!("Rleg_{pin}"), 0.0, 0.0, &[("r", n(1e6))]);
        m.con(conv, pin, rb, "p");
        m.con(rb, "n", g, "p");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 2e-3; // 20 switching periods
    p.study.dt = 1.0 / (20.0 * F_SW);
    p.study.out_dt = p.study.dt;
    run(&p, 0)
}

#[test]
fn converter_device_presets_set_the_conduction_loss_of_a_resistive_leg() {
    // Tolerance: the conduction energy is integrated by the solver on event-located steps over 20
    // whole periods, so the closed form (exactly D of each period at I_on) holds to the on-time
    // quantisation of the carrier comparison (one 5 us step of the 100 us period = 5 % worst
    // case per edge pair), averaged over 20 periods: 2 %.
    for (kind, key, opt) in [
        ("el_half_bridge", "igbt", "Custom"),
        ("el_half_bridge", "igbt", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"),
        ("el_half_bridge", "mosfet", "Custom"),
        ("el_half_bridge", "mosfet", "Generic 100 V / 40 A Si MOSFET"),
        ("el_half_bridge", "mosfet", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
        ("el_half_bridge", "mosfet", "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"),
        ("el_half_bridge", "mosfet", "Generic 1200 V / 30 A SiC MOSFET"),
        ("el_half_bridge", "mosfet", "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"),
        ("el_hbridge", "igbt", "Custom"),
        ("el_hbridge", "igbt", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"),
        ("el_hbridge", "mosfet", "Custom"),
        ("el_hbridge", "mosfet", "Generic 100 V / 40 A Si MOSFET"),
        ("el_hbridge", "mosfet", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
        ("el_hbridge", "mosfet", "Generic 1200 V / 30 A SiC MOSFET"),
        ("el_inverter3", "igbt", "Custom"),
        ("el_inverter3", "igbt", "Generic 1200 V / 75 A IGBT"),
        ("el_inverter3", "mosfet", "Custom"),
        ("el_inverter3", "mosfet", "Generic 100 V / 40 A Si MOSFET"),
        ("el_inverter3", "mosfet", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
        ("el_inverter3", "mosfet", "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"),
        ("el_inverter3", "mosfet", "Generic 1200 V / 30 A SiC MOSFET"),
    ] {
        let label = format!("{kind} {key} {opt}");
        let (v0, rr) = drop_parameters(key, opt);
        let i_on = (VDC - v0) / (R_LOAD + rr);
        let p_cond_ref = DUTY * i_on * (v0 + rr * i_on);
        let r = run_converter(kind, key, opt);
        let p_cond = last(&r, "Conv", "total conduction loss (average)");
        let p_sw = last(&r, "Conv", "total switching loss (average)");
        let i_peak = channel(&r, "RL", "current").iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let tag = format!("{}_{}_{}", kind, key, tok(opt));
        crate::common::measure(&format!("conv_pcond_{tag}"), p_cond, p_cond_ref);
        crate::common::measure(&format!("conv_ipeak_{tag}"), i_peak, i_on);
        crate::common::measure(&format!("conv_psw_{tag}"), p_sw, f64::NAN);
        assert_rel_close(p_cond, p_cond_ref, 0.02, &format!("{label}: average conduction loss"));
        // The load sees the full on-state current while the high-side device conducts.
        assert_rel_close(i_peak, i_on, 0.01, &format!("{label}: on-state load current"));
        assert!(p_sw > 0.0, "{label}: a switching leg must report switching loss, got {p_sw} W");
    }
}

#[test]
fn hbridge_leading_edge_sawtooth_places_the_pulse_at_the_end_of_the_period() {
    // One leg of the H-bridge at duty 0.25 and 1 kHz into a resistor (ideal switches, R_on = 1 mohm).
    // The trailing-edge sawtooth starts the high-side pulse at the period start (tau in 0..0.25), the
    // leading-edge sawtooth ends it at the period end (tau in 0.75..1). Samples at 50 per period; the
    // checks sit at least 0.05 of a period away from the edges, so one sample of edge jitter cannot flip them.
    let run_carrier = |carrier: &str| -> CaseResult {
        let mut m = B::new("hbridge_carrier", "");
        let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
        let v = m.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(VDC))]);
        let hb = m.add(
            "el_hbridge",
            "Conv",
            0.0,
            0.0,
            &[
                ("model", ch("Switching (PWM, power devices)")),
                ("device", ch("Ideal switch")),
                ("r_on", n(1e-3)),
                ("fsw", n(1e3)),
                ("dead", n(0.0)),
                ("thermal", b(false)),
                ("carrier", ch(carrier)),
                ("duty", f(FnSpec::Const { v: 0.25 })),
            ],
        );
        let rl = m.add("el_resistor", "RL", 0.0, 0.0, &[("r", n(R_LOAD))]);
        let rb = m.add("el_resistor", "Rb", 0.0, 0.0, &[("r", n(1e6))]);
        m.con(v, "p", hb, "dcp");
        m.con(v, "n", g, "p");
        m.con(hb, "dcn", g, "p");
        m.con(hb, "a", rl, "p");
        m.con(rl, "n", g, "p");
        m.con(hb, "b", rb, "p");
        m.con(rb, "n", g, "p");
        let mut p = m.p;
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 4e-3;
        p.study.dt = 2e-5;
        p.study.out_dt = 2e-5;
        run(&p, 0)
    };
    let i_on = VDC / (R_LOAD + 1e-3);
    for (kind, key, opt) in [("el_hbridge", "carrier", "Sawtooth (leading edge)")] {
        let r = run_carrier(opt);
        let r_trail = run_carrier("Sawtooth (trailing edge)");
        let (cur, cur_trail) = (channel(&r, "RL", "current"), channel(&r_trail, "RL", "current"));
        let (mut on_late, mut off_early, mut on_early_trail, mut off_late_trail) = (0, 0, 0, 0);
        let mut counted = 0;
        for (k, t) in r.time.iter().enumerate() {
            if *t < 1e-3 {
                continue; // first period: start-up
            }
            let tau = (t * 1e3).fract();
            counted += 1;
            if tau > 0.80 && tau < 0.95 && rel(cur[k], i_on) < 0.02 {
                on_late += 1;
            }
            if tau > 0.05 && tau < 0.70 && cur[k].abs() < 0.02 * i_on {
                off_early += 1;
            }
            if tau > 0.05 && tau < 0.20 && rel(cur_trail[k], i_on) < 0.02 {
                on_early_trail += 1;
            }
            if tau > 0.30 && tau < 0.95 && cur_trail[k].abs() < 0.02 * i_on {
                off_late_trail += 1;
            }
        }
        crate::common::measure(&format!("carrier_{}_{}_on_late", kind, key), on_late as f64, f64::NAN);
        crate::common::measure(&format!("carrier_{}_{}_off_early", kind, key), off_early as f64, f64::NAN);
        let in_band = |lo: f64, hi: f64| -> usize {
            r.time.iter().filter(|t| **t >= 1e-3 && (**t * 1e3).fract() > lo && (**t * 1e3).fract() < hi).count()
        };
        assert_eq!(on_late, in_band(0.80, 0.95), "{opt}: the pulse must cover tau 0.80..0.95 of every period");
        assert_eq!(off_early, in_band(0.05, 0.70), "{opt}: the output must stay low for tau 0.05..0.70");
        // t = 1 ms .. 4 ms at 20 us: 3 whole periods of 50 samples plus the closing sample at t_end = 151 samples;
        // 7 in the band 0.80..0.95 and 32 in the band 0.05..0.70 per period (21 and 96 over the 3 periods; the closing
        // sample at tau = 0 falls in neither band; a sample on a band edge can only add)
        assert!(counted == 151 && on_late >= 21 && off_early >= 96, "{opt}: samples {counted}, on {on_late}, off {off_early}");
        // The trailing-edge reference puts the same pulse at the start of the period.
        assert_eq!(on_early_trail, in_band(0.05, 0.20), "trailing-edge pulse must cover tau 0.05..0.20");
        assert_eq!(off_late_trail, in_band(0.30, 0.95), "trailing-edge output must stay low for tau 0.30..0.95");
    }
}

// ---------------------------------------------------------------------------------------------
// Discrete power devices
// ---------------------------------------------------------------------------------------------

/// Pulse test of a discrete power switch at its reference current and voltage.
fn pulse_test(kind: &str, preset: &str) {
    let spec = devices::preset(preset).expect(preset);
    let (v_bus, i_op) = (spec.loss.v_ref, spec.loss.i_ref);
    let (v0, rr, v_gate, drain, source) =
        if kind == "el_mosfet" { (0.0, spec.r_on, 15.0, "d", "s") } else { (spec.v_ce0, spec.r_ce, 15.0, "c", "e") };
    let v_on = v0 + rr * i_op;
    let r_load = (v_bus - v_on) / i_op;
    let mut bld = B::new("power_device_pulse", "");
    let vdc = bld.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(v_bus))]);
    let rl = bld.add("el_resistor", "RL", 120.0, 0.0, &[("r", n(r_load))]);
    let q = bld.add(kind, "Q1", 240.0, 0.0, &[("preset", ch(preset)), ("thermal", b(false))]);
    let vg = bld.add(
        "el_vsource",
        "Vg",
        240.0,
        140.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(v_gate)),
            ("delay", n(20e-6)),
            ("rise", n(1e-7)),
            ("fall", n(1e-7)),
            ("width", n(50e-6)),
            ("period", n(100e-6)),
        ],
    );
    let g = bld.add("el_ground", "GND", 120.0, 220.0, &[]);
    bld.con(vdc, "p", rl, "p");
    bld.con(rl, "n", q, drain);
    bld.con(q, source, g, "p");
    bld.con(vdc, "n", g, "p");
    bld.con(vg, "p", q, "g");
    bld.con(vg, "n", g, "p");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = 400e-6; // 4 pulses: on at 20, 120, 220, 320 us; off at 70, 170, 270, 370 us
    p.study.dt = 1e-6;
    p.study.out_dt = 5e-6;
    let r = run(&p, 0);
    let idx_on = r.time.iter().position(|&t| t >= 45e-6 - 1e-9).unwrap();
    let vds = channel(&r, "Q1", "voltage Vds")[idx_on];
    let ids = channel(&r, "Q1", "current")[idx_on];
    let p_cond = channel(&r, "Q1", "conduction loss")[idx_on];
    let (e_on, e_off) = (last(&r, "Q1", "turn-on energy"), last(&r, "Q1", "turn-off energy"));
    let tag = format!("{}_{}", kind, tok(preset));
    crate::common::measure(&format!("pulse_vds_{tag}"), vds, v_on);
    crate::common::measure(&format!("pulse_eon_{tag}"), e_on, 4.0 * spec.loss.e_on);
    crate::common::measure(&format!("pulse_eoff_{tag}"), e_off, 4.0 * spec.loss.e_off);
    assert_rel_close(ids, i_op, 1e-3, &format!("{preset}: on-state current"));
    // 1e-8: at most 6e-11 observed on the settled plateau (piecewise-linear on-state model)
    assert_rel_close(vds, v_on, 1e-8, &format!("{preset}: on-state drop V0 + r I"));
    assert_rel_close(p_cond, i_op * v_on, 1e-3, &format!("{preset}: conduction loss"));
    // 2e-7: 0.14 nJ to 0.5 nJ absolute error of the energy integral (at most 8e-8 relative) observed
    assert_rel_close(e_on, 4.0 * spec.loss.e_on, 2e-7, &format!("{preset}: 4x turn-on energy"));
    assert_rel_close(e_off, 4.0 * spec.loss.e_off, 2e-7, &format!("{preset}: 4x turn-off energy"));
}

#[test]
fn power_mosfet_and_igbt_module_presets_match_on_state_drop_and_switching_energy() {
    // Same circuit and tolerances as the single-die presets of the preset test: drop and conduction
    // loss 1e-3 (fixed 1 us step on a settled plateau), the switching energies 1 % of the table value
    // at the reference current and voltage (the interpolation exponents are 1 there).
    for (kind, key, opt) in [
        ("el_mosfet", "preset", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
        ("el_mosfet", "preset", "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"),
        ("el_mosfet", "preset", "Generic 1200 V / 30 A SiC MOSFET"),
        ("el_mosfet", "preset", "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"),
        ("el_igbt", "preset", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"),
    ] {
        assert_eq!(key, "preset");
        pulse_test(kind, opt);
    }
}

#[test]
fn fast_recovery_diode_preset_drops_vf_plus_rd_times_current() {
    // Piecewise-linear diode: v = V_f + r_d I at 10 A. Tolerance 1.5 %: the preset's V_f carries a
    // temperature coefficient (-2 mV/K) and the junction sits at the model ambient, a few kelvin from
    // the 25 C reference (below 10 mV of 1.3 V).
    for (kind, key, opt) in [("el_diode", "preset", "Generic 600 V / 15 A fast recovery")] {
        let spec = devices::diode_preset(opt).expect(opt).diode.expect("diode data");
        let i_op = 10.0;
        let mut m = B::new("diode_preset", "");
        let src = m.add("el_isource", "I1", 0.0, 0.0, &[("dc", n(i_op))]);
        let d = m.add(kind, "D1", 150.0, 0.0, &[(key, ch(opt)), ("thermal", b(false))]);
        let g = m.add("el_ground", "GND", 75.0, 150.0, &[]);
        m.con(src, "p", d, "p");
        m.con(src, "n", g, "p");
        m.con(d, "n", g, "p");
        let mut p = m.p;
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 1e-4;
        p.study.dt = 1e-5;
        p.study.out_dt = 1e-5;
        let r = run(&p, 0);
        let v_ref = spec.vf + spec.rd * i_op;
        crate::common::measure("diode_vf_preset", last(&r, "D1", "voltage"), v_ref);
        assert_rel_close(last(&r, "D1", "current"), i_op, 1e-3, "diode preset: forward current");
        // piecewise-linear forward model: 3e-14 observed
        assert_rel_close(last(&r, "D1", "voltage"), v_ref, 1e-6, "diode preset: forward drop V_f + r_d I");
    }
}

// ---------------------------------------------------------------------------------------------
// Logic MOSFET and PNP presets
// ---------------------------------------------------------------------------------------------

/// EKV saturation current (strong inversion) of a logic MOSFET preset, magnitudes of the gate and
/// drain voltages referred to the source; the source and bulk are at the same potential.
fn ekv_ids(spec: &EkvmosParams, vgs: f64, vds: f64) -> f64 {
    let cox = 3.9 * 8.854_187_817e-12 / spec.tox;
    let phi_t = 8.617_333_262e-5_f64 * 298.15;
    let vth0 = spec.vth0.abs();
    let vt0 = vth0 - spec.dibl * vds.abs();
    let vg_p = vgs - vt0 + spec.phi_f + spec.gamma * spec.phi_f.sqrt();
    let r = (vg_p + 0.25 * spec.gamma * spec.gamma).sqrt() - 0.5 * spec.gamma;
    let vp = r * r - spec.phi_f;
    let n_slope = 1.0 + spec.gamma / (2.0 * (r * r + 4.0 * phi_t * phi_t).sqrt());
    let mu_eff = spec.mu0 / (1.0 + spec.theta * vp);
    let inv_2vl = 1.0 / (2.0 * spec.vsat * spec.l);
    let vdsat = 2.0 * vp / (1.0 + (1.0 + 2.0 * vp * mu_eff * inv_2vl).sqrt());
    let vde = vds.min(vdsat);
    n_slope * mu_eff * cox * (spec.w / spec.l) * 0.5 * (vp * vp - (vp - vde).powi(2)) * (1.0 + spec.lambda * vds)
        / (1.0 + mu_eff * vde * inv_2vl)
}

#[test]
fn logic_mosfet_presets_conduct_the_ekv_saturation_current() {
    // Same closed form as the 180 nm preset test, with the parameters the component takes (the EKV parameter
    // set, not the JSON-import table of `devices`, which holds different values). Weak-inversion rounding and
    // the smoothing of the saturation clamp are below 0.1 % at an overdrive of 0.8 V; the 180 nm preset
    // agrees to -0.18 % (current) and +0.42 % (gm, 1 mV central difference), so 1 % and 2 % here.
    //
    // Model finding (omp-core/src/circuit/link.rs, el_nmos / el_pmos preset branch): the branch overrides the preset's
    // W, L, M and V_th0 whenever `c.params.contains_key("w")` etc. holds, and a component always carries the
    // attribute defaults (W 1 um / 2 um, L 180 nm, V_th0 0.45 V), so every preset except the 180 nm NMOS runs with
    // the default geometry and threshold. The 1 um analog NMOS (W 10 um, L 1 um, V_th0 0.65 V) conducts 1.3656e-4 A
    // against the closed form 2.7422e-4 A; the closed form evaluated with W 1 um, L 180 nm and V_th0 0.45 V (the
    // attribute defaults) gives 1.3660e-4 A, which identifies the cause. All rows are run and reported together.
    let mut bad: Vec<String> = Vec::new();
    for (kind, key, opt) in [
        ("el_nmos", "preset", "Generic 1 µm Analog NMOS"),
        ("el_nmos", "preset", "Generic 65 nm NMOS"),
        ("el_pmos", "preset", "Generic 1 µm Analog PMOS"),
        ("el_pmos", "preset", "Generic 65 nm PMOS"),
    ] {
        let is_pmos = kind == "el_pmos";
        let spec = EkvmosParams::preset(opt).expect(opt);
        let vdd = spec.vth0.abs() + 0.8;
        let mut bld = B::new("logic_mos_preset", "");
        let supply = bld.add("el_vsource", "Vdd", 200.0, 0.0, &[("dc", n(vdd))]);
        let m1 = bld.add(kind, "M1", 100.0, 50.0, &[(key, ch(opt)), ("thermal", b(false))]);
        let g = bld.add("el_ground", "GND", 100.0, 200.0, &[]);
        if is_pmos {
            // Source and bulk at V_dd, gate and drain grounded: V_sg = V_sd = V_dd.
            bld.con(supply, "p", m1, "s");
            bld.con(supply, "p", m1, "b");
            bld.con(m1, "g", g, "p");
            bld.con(m1, "d", g, "p");
            bld.con(supply, "n", g, "p");
        } else {
            let bias = bld.add("el_vsource", "Vg", 0.0, 100.0, &[("dc", n(vdd))]);
            bld.con(supply, "p", m1, "d");
            bld.con(bias, "p", m1, "g");
            bld.con(m1, "s", g, "p");
            bld.con(m1, "b", g, "p");
            bld.con(supply, "n", g, "p");
            bld.con(bias, "n", g, "p");
        }
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);
        let ids = if is_pmos { last(&r, "M1", "Isd") } else { last(&r, "M1", "Ids") };
        let ids_ref = ekv_ids(&spec, vdd, vdd);
        crate::common::measure(&format!("logic_mos_ids_{}", tok(opt)), ids, ids_ref);
        if ids.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            bad.push(format!("{opt}: conducting device must carry a positive current, got {ids} A"));
        }
        if rel(ids, ids_ref) >= 0.01 {
            bad.push(format!("{opt}: saturation current {ids:.4e} A vs closed-form EKV {ids_ref:.4e} A"));
        }
        if !is_pmos {
            let h = 1e-3;
            let gm_ref = (ekv_ids(&spec, vdd + h, vdd) - ekv_ids(&spec, vdd - h, vdd)) / (2.0 * h);
            let gm = last(&r, "M1", "gm");
            crate::common::measure(&format!("logic_mos_gm_{}", tok(opt)), gm, gm_ref);
            if rel(gm, gm_ref) >= 0.02 {
                bad.push(format!("{opt}: gm {gm:.4e} S vs closed-form EKV {gm_ref:.4e} S"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("; "));
}

#[test]
fn fast_switch_pnp_preset_follows_gummel_poon_gain_and_vbe() {
    // PNP mirror of the NPN preset check: |I_c|/|I_b| = beta_F / q_b with the Early factor
    // q1 = 1 / (1 - V_bc / V_AF - V_be / V_AR) and q_b = q1 (1 + sqrt(1 + 4 I_c / I_KF)) / 2 (gain
    // 3 %, as for the NPN presets), and V_eb = V_t ln(I_c / I_s) + I_b r_b + (I_c + I_b) r_e to 15 mV.
    let vt = thermal_voltage(25.0);
    for (kind, key, opt) in [("el_pnp", "preset", "Generic Fast-Switch PNP")] {
        let spec = devices::bjt_preset(opt, true).expect(opt);
        let (v_cc, ib_drive) = (5.0, 20.0e-6_f64);
        let mut bld = B::new("pnp_preset_op", "");
        let vcc = bld.add("el_vsource", "Vcc", 200.0, 0.0, &[("dc", n(v_cc))]);
        let ibs = bld.add("el_isource", "Ib", 0.0, 100.0, &[("dc", n(ib_drive))]);
        let q = bld.add(kind, "Q1", 100.0, 50.0, &[(key, ch(opt)), ("thermal", b(false))]);
        let g = bld.add("el_ground", "GND", 100.0, 200.0, &[]);
        bld.con(vcc, "p", q, "e");
        bld.con(vcc, "n", g, "p");
        bld.con(q, "c", g, "p");
        // The source pulls the base current out of the base: its n side is the base.
        bld.con(ibs, "n", q, "b");
        bld.con(ibs, "p", g, "p");
        let mut p = bld.p;
        p.study.kind = StudyKind::Static;
        let r = run(&p, 0);
        let (ic, ib) = (last(&r, "Q1", "Ic").abs(), last(&r, "Q1", "Ib").abs());
        let (veb, vec_) = (last(&r, "Q1", "Veb"), last(&r, "Q1", "Vec"));
        let vcb = vec_ - veb; // reverse-bias measure V_bc of the NPN relations
        let q1 = 1.0 / (1.0 - (-vcb) / spec.vaf - veb / spec.var).max(1e-3);
        let q_b = 0.5 * q1 * (1.0 + (1.0 + 4.0 * ic / spec.ikf).sqrt());
        let beta_eff = spec.bf / q_b;
        let veb_est = vt * (ic / spec.is).ln() + ib * spec.rb + (ic + ib) * spec.re;
        crate::common::measure("pnp_beta", ic / ib, beta_eff);
        crate::common::measure("pnp_veb", veb, veb_est);
        assert_rel_close(ib, ib_drive, 1e-4, "PNP preset: base current");
        // 5e-4: +2.2e-4 observed
        assert_rel_close(ic / ib, beta_eff, 5e-4, "PNP preset: effective current gain");
        // 1.2 mV: -0.60 mV observed
        close(veb, veb_est, 1.2e-3, "PNP preset: emitter-base voltage");
    }
}

// ---------------------------------------------------------------------------------------------
// Custom induction machine
// ---------------------------------------------------------------------------------------------

#[test]
fn custom_induction_machine_matches_the_inverse_gamma_equivalent_circuit() {
    // Custom inverse-Gamma data (not any preset): torque and stator current amplitude at a fixed
    // slip against the phasor solution of the circuit, 1.5 % as for the presets (fixed 0.1 ms step,
    // 0.8 s to settle the electrical transient; the rotor speed is held by the imposed w0 and a
    // huge inertia).
    for (kind, key, opt) in [("el_induction", "preset", "Custom")] {
        let (v_ll, pp, rs, rr, ls, lm, slip) = (230.0_f64, 2.0_f64, 5.0_f64, 3.0_f64, 0.03_f64, 0.30_f64, 0.05_f64);
        let ws = 2.0 * PI * 50.0;
        let vm = v_ll * (2.0_f64 / 3.0).sqrt();
        let w_mech = (1.0 - slip) * ws / pp;
        let mut bld = B::new("im_custom", "");
        let g = bld.add("el_ground", "GND", 0.0, 200.0, &[]);
        let m = bld.add(
            kind,
            "Motor",
            200.0,
            0.0,
            &[
                (key, ch(opt)),
                ("pp", i(2)),
                ("rs", n(rs)),
                ("rr", n(rr)),
                ("lsgm", n(ls)),
                ("lm", n(lm)),
                ("j", n(1e6)),
                ("b", n(0.0)),
                ("w0", n(w_mech)),
                ("thermal", b(false)),
            ],
        );
        for (ph, deg) in [("a", 0.0), ("b", -120.0), ("c", 120.0)] {
            let v = bld.add(
                "el_vsource",
                &format!("V{ph}"),
                0.0,
                0.0,
                &[("wave", ch("Sine")), ("amp", n(vm)), ("freq", n(50.0)), ("phase", n(deg + 90.0))],
            );
            bld.con(v, "n", g, "p");
            bld.con(v, "p", m, ph);
        }
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.8;
        p.study.dt = 1e-4;
        p.study.out_dt = 1e-3;
        let r = run(&p, 0);

        let j = Complex64::i();
        let rrs = Complex64::new(rr / slip, 0.0);
        let zm = j * ws * lm;
        let z_tot = rs + j * ws * ls + zm * rrs / (zm + rrs);
        let i_s = Complex64::new(vm, 0.0) / z_tot;
        let i_r = i_s * zm / (zm + rrs);
        let te_exact = 1.5 * pp * i_r.norm_sqr() * rr / (slip * ws);
        let is_exact = i_s.norm();
        crate::common::measure("im_custom_torque", last(&r, "Motor", "electromagnetic torque"), te_exact);
        crate::common::measure("im_custom_is", last(&r, "Motor", "current amplitude"), is_exact);
        assert_rel_close(last(&r, "Motor", "speed"), w_mech, 1e-4, "custom induction: rotor speed");
        // 1e-3: +5.9e-4 (torque) and +4.7e-4 (current) observed
        assert_rel_close(last(&r, "Motor", "electromagnetic torque"), te_exact, 1e-3, "custom induction: torque");
        assert_rel_close(last(&r, "Motor", "current amplitude"), is_exact, 1e-3, "custom induction: current");
    }
}

// ---------------------------------------------------------------------------------------------
// Thermostat in cooling mode
// ---------------------------------------------------------------------------------------------

#[test]
fn cooling_thermostat_closes_when_the_mass_reaches_the_upper_temperature() {
    // A 120 W heater (24 V over 4.8 ohm, no temperature coefficient) warms a 500 J/K mass that loses
    // G = 1 W/K to 293.15 K: T_inf = 413.15 K, tau = 500 s, so T_hi = 333.15 K is reached at
    // t = tau ln(120 / 80) = 202.7 s. The cooling-mode thermostat is open before and closed after;
    // the default thermostat does the opposite on the same mass. Switching time within 1.5 s (the
    // output step is 0.5 s plus one solver step), temperature at the switch within 0.3 K of T_hi.
    let (c, g_loss, ta, p_heat) = (500.0_f64, 1.0_f64, 293.15_f64, 120.0_f64);
    let (t_lo, t_hi) = (323.15_f64, 333.15_f64);
    let t_inf = ta + p_heat / g_loss;
    let t_cross = (c / g_loss) * ((t_inf - ta) / (t_inf - t_hi)).ln();
    let run_action = |action: &str| -> CaseResult {
        let mut b = B::new("thermostat_action", "");
        let heater_supply = b.add("el_vsource", "Supply", 0.0, 0.0, &[("dc", n(24.0))]);
        let heater = b.add("el_resistor", "Heater", 300.0, 0.0, &[("r", n(4.8)), ("alpha_r", n(0.0))]);
        let sense_supply = b.add("el_vsource", "Sense", 0.0, 200.0, &[("dc", n(5.0))]);
        let ts = b.add(
            "el_thermostat",
            "Thermostat",
            150.0,
            200.0,
            &[("action", ch(action)), ("T_lo", n(t_lo)), ("T_hi", n(t_hi))],
        );
        let load = b.add("el_resistor", "Load", 300.0, 200.0, &[("r", n(100.0))]);
        let gnd = b.add("el_ground", "GND", 150.0, 120.0, &[]);
        let m = b.add("th_mass", "Mass", 450.0, 0.0, &[("c", n(c)), ("T0", n(ta))]);
        let cv = b.add(
            "th_convection",
            "Loss",
            600.0,
            0.0,
            &[("h", n(g_loss)), ("area", n(1.0)), ("Tf", f(FnSpec::Const { v: ta }))],
        );
        b.con(heater_supply, "p", heater, "p");
        b.con(heater, "n", gnd, "p");
        b.con(heater_supply, "n", gnd, "p");
        b.con(sense_supply, "p", ts, "p");
        b.con(ts, "n", load, "p");
        b.con(load, "n", gnd, "p");
        b.con(sense_supply, "n", gnd, "p");
        b.con(heater, "heat", m, "node");
        b.con(ts, "heat", m, "node");
        b.con(cv, "surface", m, "node");
        let mut p = b.p;
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 300.0;
        p.study.dt = 0.05;
        p.study.out_dt = 0.5;
        run(&p, 0)
    };
    for (kind, key, opt) in [("el_thermostat", "action", "Closes on rising temperature (cooling / fan control)")] {
        assert_eq!((kind, key), ("el_thermostat", "action"));
        let r = run_action(opt);
        let r_default = run_action("Opens on rising temperature (heating control, over-temperature cut-out)");
        let closed = channel(&r, "Thermostat", key_channel());
        let closed_default = channel(&r_default, "Thermostat", key_channel());
        let temp = channel(&r, "Mass", "temperature");
        let switch_idx = closed.iter().position(|&c| c > 0.5).expect("the cooling thermostat must close");
        let t_switch = r.time[switch_idx];
        crate::common::measure("thermostat_cooling_t_switch", t_switch, t_cross);
        crate::common::measure("thermostat_cooling_temp_at_switch", temp[switch_idx], t_hi);
        assert!(closed[..switch_idx].iter().all(|&c| c < 0.5), "{opt}: contacts must be open before the switch");
        assert!(closed[switch_idx..].iter().all(|&c| c > 0.5), "{opt}: contacts must stay closed once above T_hi");
        // 0.5 s: +0.31 s observed (the output is sampled every 0.5 s)
        close(t_switch, t_cross, 0.5, "cooling thermostat: closing time");
        close(temp[switch_idx], t_hi, 0.08, "cooling thermostat: temperature at closing"); // +0.048 K observed
        // The default action is the mirror image on the same mass: closed up to the same instant.
        let open_idx = closed_default.iter().position(|&c| c < 0.5).expect("the default thermostat must open");
        close(r_default.time[open_idx], t_cross, 1.5, "default thermostat: opening time");
        assert!(closed_default[0] > 0.5 && closed[0] < 0.5, "initial contact states must be opposite");
    }
}

fn key_channel() -> &'static str {
    "contacts closed"
}
