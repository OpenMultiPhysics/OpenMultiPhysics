//! The solid-state-transformer (SST) EV DC fast-charger examples: registry entries, model check, case setup and
//! optimization setup against the numbers of their descriptions, and a transient run of the 800 V case.
//!
//! Registry: `el_ev_charger`, `opt_ev_charger_dab` and the four SST examples `el_sst_ev_dcfc`, `el_sst_ev_dcfc_load_step`,
//! `opt_sst_dab_design`, `opt_sst_afe_filter` are listed under "Applications" (the SST ones tagged Advanced).
//!
//! Reference (description of `el_sst_ev_dcfc`): the 4.16 kV grid is split over N = 9 series cells (462 V line-line per
//! cell); the DAB regulates the cell output to vset = vbat + R·I with R = 0.2 Ω seen by one cell, so
//! I = (vset − vbat) / (r_pack · n_cell) = 45, 50, 50, 40, 50 A in the five cases. Single-phase-shift law of the DAB
//! (Kheraluwala et al., 1992; loss-free): I₂ = n·V₁·D·(1 − D) / (2·f·L), n = 0.8, V₁ = 800 V, f = 20 kHz,
//! L = 50 µH, so n·V₁/(2fL) = 320 A and D(1 − D) = I₂ / 320; D = (1 − √(1 − 4 I₂/320)) / 2 and the phase shift is D·180°:
//! 30.5° (45 A), 34.9° (50 A), 26.4° (40 A). The maximum transferable power is V₁·n·V₂/(8fL) = 80 Ω⁻¹·V₂ (W).

use crate::common::*;
use omp::opt::schema::{OptGoal, VarKind};

const NEW_SST: [&str; 4] = ["el_sst_ev_dcfc", "el_sst_ev_dcfc_load_step", "opt_sst_dab_design", "opt_sst_afe_filter"];

fn registry_entry(id: &str) -> omp::demos::Demo {
    demos().into_iter().find(|d| d.id == id).unwrap_or_else(|| panic!("example {id} is not registered"))
}

fn case_values(p: &Project, name: &str) -> Vec<f64> {
    p.cases.params.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("case parameter {name}")).values.clone()
}

/// Time average of channel `comp`:`name` over [t0, t1] (trapezoidal rule on the output samples).
fn window_mean(r: &CaseResult, comp: &str, name: &str, t0: f64, t1: f64) -> f64 {
    let y = channel(r, comp, name);
    let (mut sum, mut span) = (0.0, 0.0);
    for k in 1..r.time.len() {
        let (a, b) = (r.time[k - 1].max(t0), r.time[k].min(t1));
        if b > a {
            sum += 0.5 * (y[k - 1] + y[k]) * (b - a);
            span += b - a;
        }
    }
    assert!(span > 0.0, "{comp}:{name}: no samples in [{t0}, {t1}]");
    sum / span
}

#[test]
fn charger_examples_are_listed_under_applications() {
    for id in ["el_ev_charger", "opt_ev_charger_dab"] {
        assert_eq!(registry_entry(id).topic, "Applications", "{id}");
    }
    for id in NEW_SST {
        let d = registry_entry(id);
        assert_eq!(d.topic, "Applications", "{id}");
        assert_eq!(d.complexity, omp::demos::Complexity::Advanced, "{id}");
        assert!(d.has_dim("0D"), "{id}: circuit models are 0D");
    }
}

#[test]
fn sst_examples_build_and_pass_the_model_check() {
    for id in NEW_SST {
        let p = demo_id(id);
        assert!(!p.components.is_empty(), "{id}: empty model");
        assert!(!p.description.is_empty(), "{id}: no description");
        let errs: Vec<String> = omp::validate::validate(&p).iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
        assert!(errs.is_empty(), "{id}: model check errors {errs:?}");
    }
}

#[test]
fn el_sst_ev_dcfc_has_five_cases_that_match_the_description() {
    let p = demo_id("el_sst_ev_dcfc");
    assert_eq!(p.cases.cases.len(), 5);
    assert!(p.cases.cases.iter().all(|c| c.active), "all five cases are active");
    for cp in &p.cases.params {
        assert_eq!(cp.values.len(), 5, "case parameter {} has one value per case", cp.name);
    }
    let (v_mv, n_cell) = (case_values(&p, "v_mv"), case_values(&p, "n_cell"));
    let (vbat, vset, r_pack) = (case_values(&p, "vbat"), case_values(&p, "vset"), case_values(&p, "r_pack"));

    // cell current of the five cases: I = (vset - vbat) / (r_pack · n_cell)
    let want_i = [45.0, 50.0, 50.0, 40.0, 50.0];
    for k in 0..5 {
        let i = (vset[k] - vbat[k]) / (r_pack[k] * n_cell[k]);
        assert!((i - want_i[k]).abs() < 1e-9 * want_i[k], "case {k}: cell current {i} A vs {} A", want_i[k]);
        // output voltage 200-1000 V battery
        assert!(vbat[k] >= 200.0 && vbat[k] <= 1000.0 && vset[k] > vbat[k]);
    }
    // 4160 V over 9 cells -> 462 V per cell; the fifth case has the grid 15 % low
    assert!((v_mv[0] / n_cell[0] - 462.2).abs() < 0.1, "{}", v_mv[0] / n_cell[0]);
    assert!((v_mv[4] / v_mv[2] - 0.85).abs() < 1e-12, "case 4 is the 800 V case with the MV grid at 85 %");
    assert_eq!(vbat[4], vbat[2]);
    // cabinet power = 9 cells · vset · I: 85 / 185 / 365 / 363 / 365 kW
    let want_kw = [85.0, 185.0, 365.0, 363.0, 365.0];
    for k in 0..5 {
        let kw = n_cell[k] * vset[k] * want_i[k] / 1e3;
        assert!((kw - want_kw[k]).abs() < 1.0, "case {k}: cabinet power {kw} kW vs {} kW", want_kw[k]);
    }
}

#[test]
fn dab_single_phase_shift_law_reproduces_the_description_numbers() {
    // pure arithmetic of the description: n V1 / (2 f L) = 0.8 · 800 / (2 · 20e3 · 50e-6) = 320 A
    let k: f64 = 0.8 * 800.0 / (2.0 * 20e3 * 50e-6);
    assert!((k - 320.0).abs() < 1e-9, "{k}");
    for (i2, deg) in [(45.0f64, 30.5f64), (50.0, 34.9), (40.0, 26.4)] {
        let x = i2 / k;
        let d = (1.0 - (1.0 - 4.0 * x).sqrt()) / 2.0;
        assert!((d * (1.0 - d) - x).abs() < 1e-12, "D(1-D) = I2/320 for {i2} A");
        assert!((d * 180.0 - deg).abs() < 0.1, "I2 = {i2} A: phase shift {} deg vs {deg} deg", d * 180.0);
    }
    // maximum transferable power V1 n V2 / (8 f L)
    for (v2, kw) in [(209.0f64, 16.7f64), (410.0, 32.8), (810.0, 64.8)] {
        let pmax = 800.0 * 0.8 * v2 / (8.0 * 20e3 * 50e-6) / 1e3;
        assert!((pmax - kw).abs() < 0.1, "V2 = {v2} V: {pmax} kW vs {kw} kW");
    }
}

#[test]
fn opt_sst_examples_define_the_documented_design_variables_and_bounds() {
    // (example id, [(parameter, lo, hi, baseline)], objective goals)
    let specs: [(&str, Vec<(&str, f64, f64, f64)>, Vec<OptGoal>); 2] = [
        (
            "opt_sst_dab_design",
            vec![("n_hft", 0.8, 2.4, 0.8), ("l_dab", 30e-6, 160e-6, 50e-6), ("f_dab", 12e3, 40e3, 20e3)],
            vec![OptGoal::Maximize],
        ),
        (
            "opt_sst_afe_filter",
            vec![("f_afe", 8e3, 20e3, 10e3), ("l_boost", 0.5e-3, 2e-3, 1e-3)],
            vec![OptGoal::Minimize, OptGoal::Minimize],
        ),
    ];
    for (id, vars, goals) in specs {
        let p = demo_id(id);
        let o = p.opt.as_ref().unwrap_or_else(|| panic!("{id}: no optimization setup"));
        assert_eq!(o.vars.len(), vars.len(), "{id}: design variables");
        for (v, (name, lo, hi, base)) in o.vars.iter().zip(&vars) {
            assert_eq!(v.param, *name, "{id}");
            match &v.kind {
                VarKind::Continuous { lo: l, hi: h, .. } => {
                    assert!(
                        (l - lo).abs() <= 1e-12 * lo.abs() && (h - hi).abs() <= 1e-12 * hi.abs(),
                        "{id}.{name}: bounds [{l}, {h}] vs [{lo}, {hi}]"
                    );
                }
                other => panic!("{id}.{name}: expected a continuous variable, got {other:?}"),
            }
            assert_eq!(v.initial, Some(*base), "{id}.{name}: baseline");
            // the variable is a case parameter and its baseline lies inside the bounds
            let cv = case_values(&p, name);
            assert!(
                cv.len() == 1 && (cv[0] - base).abs() <= 1e-12 * base.abs() && cv[0] >= *lo && cv[0] <= *hi,
                "{id}.{name}: case value {cv:?}"
            );
        }
        let got: Vec<OptGoal> = o.objectives.iter().map(|x| x.goal).collect();
        assert_eq!(got, goals, "{id}: objectives");
        assert!(!o.constraints.is_empty(), "{id}: constraints");
        assert!(o.settings.max_evals >= o.settings.doe_samples, "{id}: evaluation budget");
    }
}

#[test]
fn el_sst_ev_dcfc_800v_case_runs_to_the_dab_phase_shift_and_the_dc_link_setpoint() {
    let p = demo_id("el_sst_ev_dcfc");
    let r = run(&p, 2); // 800 V / 450 A: vset = 810 V, cell current 50 A
    let notes: Vec<&str> = r.log.iter().flat_map(|l| l.lines()).filter(|l| l.contains("exceeds the rat")).collect();
    assert!(notes.is_empty(), "devices beyond their ratings: {notes:?}");

    // steady state: DC link at its 800 V reference (the opt example constrains it to within 3 V)
    let vlink = window_mean(&r, "Vlink", "voltage", 0.03, 0.05);
    assert!((vlink - 800.0).abs() < 3.0, "DC link {vlink} V vs 800 V");

    // DAB phase shift: loss-free single-phase-shift law at 50 A gives 34.9 deg; the 480 V twin reads ≈ 34 deg, and losses
    // can push it a few degrees above
    let x: f64 = 50.0 / 320.0;
    let loss_free = (1.0 - (1.0 - 4.0 * x).sqrt()) / 2.0 * 180.0;
    let ps = window_mean(&r, "DAB_Ctrl", "phase shift", 0.04, 0.05);
    assert!(
        ps > loss_free - 2.0 && ps < loss_free + 3.0,
        "DAB phase shift {ps} deg vs loss-free {loss_free} deg (description: within a few degrees)"
    );

    // output power ≈ vset · I_cell = 810 V · 50 A = 40.5 kW; the output voltage is regulated to within about a volt of
    // 810 V, which moves the 0.2 Ω battery current by 5 A per volt, hence 10 %
    let pout_ref = 810.0 * 50.0;
    let pout = window_mean(&r, "Iout", "power (V·I to ground)", 0.04, 0.05);
    assert!(rel(pout, pout_ref) < 0.10, "output power {pout} W vs vset·I = {pout_ref} W");

    // energy balance: the grid delivers more than the output takes; efficiency 97.5 % in the twin example
    let pgrid: f64 =
        ["GridA", "GridB", "GridC"].iter().map(|g| window_mean(&r, g, "power delivered", 0.04, 0.05)).sum();
    let eff = pout / pgrid;
    assert!(eff > 0.95 && eff < 0.995, "cell efficiency {eff} (grid {pgrid} W, output {pout} W)");
}
