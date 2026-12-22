//! Validation of study-level stepping, parallelism, and random-vibration settings:
//!
//! 1. **Adaptive stepping (`SteppingMode::AutoAdaptive` vs fine `SteppingMode::Fixed`)**:
//!    - Verifies `SteppingMode::AutoAdaptive` is the default `Study` stepping mode.
//!    - **Piecewise-analytic thermal RC step pulse:** lumped mass $C = 100\text{ J/K}$ ($T_0 = 400\text{ K}$)
//!      connected via $G = 10\text{ W/K}$ ($\tau = 10\text{ s}$) to $T_\infty = 300\text{ K}$ with a sharp
//!      $500\text{ W}$ heat step at $t = 5\text{ s}$ has exact closed form
//!      $T(5) = 300 + 100 e^{-0.5} = 360.6531\text{ K}$ and
//!      $T(15) = 350 + (T(5) - 350) e^{-1} = 353.9190\text{ K}$. Verifies `AutoAdaptive` agrees with
//!      both the analytic solution and a fine fixed-step run within the requested `AccuracyPreset`
//!      tolerance (`Tight` 0.5 K, `Standard` 2.0 K, `Draft` 5.0 K).
//!    - **Thermostat switching event localization (`th_room_thermostat`, 3 h window):** verifies
//!      `AutoAdaptive` with coarse `dt = 15 s` localizes thermostat switching events (`events localized > 0`),
//!      shrinks the minimum thermal step size (`multi-rate summary`) below macro `dt`, and agrees with fine fixed-step
//!      (`dt = 0.25 s`) mean room temperature within 0.25 K and peak room temperature within 0.05 K for every preset
//!      (both far below the 1 K thermostat band; the bounds follow from the latency of the thermostat, see the test).
//!    - **Sharp contact impact refinement:** free-falling rigid sphere ($r = 0.05\text{ m}, z_0 = 0.25\text{ m}$,
//!      impact speed $v_{\text{imp}} = \sqrt{2 g (z_0 - r)} = 1.981\text{ m/s}$ at $t = 0.202\text{ s}$)
//!      rebounding off a fixed floor. Verifies `AutoAdaptive` dynamically drops its mechanical substep
//!      at impact (`dt_min < dt_max` in `multi-rate summary`) and matches the fine fixed-step rebound
//!      height within $4\%$.
//! 2. **Automatic multicore (`MulticoreMode::Auto` vs `MulticoreMode::Off`)**:
//!    - Below the auto-activation threshold (`MULTICORE_AUTO_BODIES = 64`), `Auto` stays on the serial
//!      solver and matches `Off` to $< 10^{-12}$.
//!    - At or above 64 colliding rigid bodies ($4\times 4\times 5 = 80$ settling spheres), `Auto`
//!      activates `Chrono::Multicore` (when available) and matches the serial `Off` settled bed mean
//!      height within $5\%$ (broadphase/contact solver formulation tolerance).
//! 3. **End-to-end `StudyKind::RandomVibration` against Miles' equation** (Miles 1954,
//!    *J. Aeronaut. Sci.* 21(3):183–184; Wirsching, Paez & Ortiz 1995):
//!    - SDOF oscillator ($M = 10\text{ kg}, f_n = 10\text{ Hz}, k = M\omega_n^2$) on a flat base
//!      acceleration PSD $G = 0.04\text{ g}^2/\text{Hz}$ over $[1, 100]\text{ Hz}$ ($0.1 f_n \dots 10 f_n$)
//!      at $Q = 10$ ($\zeta = 0.05$) and $Q = 25$ ($\zeta = 0.02$).
//!    - Verifies input base RMS $\sqrt{G\Delta f} = 1.990\text{ g}$, unit modal mass participation,
//!      relative displacement RMS $z_{\text{rms}} = \omega_n^{-2}\sqrt{(\pi/2) f_n Q G g_0^2}$,
//!      $3\sigma$ peak $= 3 z_{\text{rms}}$, velocity RMS $\omega_n z_{\text{rms}}$, exact absolute
//!      acceleration RMS $\sqrt{(\pi/2) f_n Q G g_0^2 (1 + 4\zeta^2)}$, and zero-crossing rate
//!      $f_0^+ \approx f_n$ within $2\%$ (truncation of $[0.1 f_n, 10 f_n]$ band).

use crate::common::*;
use omp::model::{AccuracyPreset, MulticoreMode, PsdInputUnit, SteppingMode, Study};
use std::f64::consts::PI;

fn metric_of(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.as_str()).collect();
            panic!("metric {comp}:{name} missing (have: {names:?})")
        })
}

fn thermal_step_pulse_project(mode: SteppingMode, accuracy: AccuracyPreset, dt: f64) -> Project {
    let mut bld = B::new("Thermal RC step pulse", "");
    let mass = bld.add("th_mass", "Node", 200.0, 200.0, &[("c", n(100.0)), ("T0", n(400.0))]);
    let cond = bld.add("th_conduction", "Link", 350.0, 200.0, &[("mode", ch("Thermal conductance")), ("g", n(10.0))]);
    let sink = bld.add("th_temperature", "Ambient", 500.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let src = bld.add(
        "th_heat_source",
        "StepHeat",
        200.0,
        80.0,
        &[("P", f(FnSpec::Pulse { t_on: 5.0, t_off: 100.0, value: 500.0 }))],
    );
    bld.con(cond, "a", mass, "node");
    bld.con(cond, "b", sink, "node");
    bld.con(src, "node", mass, "node");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 15.0;
    s.dt = dt;
    s.out_dt = 0.5;
    s.substeps.mode = mode;
    s.substeps.accuracy = accuracy;
    bld.p
}

fn falling_sphere_project(mode: SteppingMode, accuracy: AccuracyPreset, multicore: MulticoreMode, dt: f64) -> Project {
    let mut bld = B::new("Falling sphere impact", "");
    bld.add("floor", "Floor", 0.0, 0.0, &[("restitution", n(0.7)), ("young", n(2.0e6))]);
    let ball = bld.add(
        "body",
        "Ball",
        180.0,
        120.0,
        &[
            ("mass", n(1.0)),
            ("pos", v3(0.0, 0.0, 0.25)),
            ("collide", b(true)),
            ("restitution", n(0.7)),
            ("young", n(2.0e6)),
            ("friction", n(0.2)),
        ],
    );
    bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.05));
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.45;
    s.dt = dt;
    s.out_dt = 0.005;
    s.substeps.mode = mode;
    s.substeps.accuracy = accuracy;
    s.multicore = multicore;
    bld.p
}

fn granular_bed_project(mode: MulticoreMode) -> Project {
    let mut bld = B::new("Granular bed auto multicore", "");
    let bed = bld.add(
        "granular",
        "Bed",
        100.0,
        100.0,
        &[
            ("radius", n(0.02)),
            ("layers", i(5)),
            ("density", n(2000.0)),
            ("friction", n(0.4)),
            ("restitution", n(0.1)),
            ("young", n(2.0e6)),
        ],
    );
    bld.set_geom(bed, box_asset("GranularBox", [0.0, 0.0, 0.2], [0.2, 0.2, 0.4], [0.0; 3]));
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 2e-4;
    s.out_dt = 0.02;
    s.substeps.mode = SteppingMode::Fixed;
    s.multicore = mode;
    bld.p
}

/// Parses `(dt_lo, dt_hi)` from a `"multi-rate summary: ... mech N steps (dt lo..hi s, ...)"` log line.
fn parse_mech_dt_range(log: &[String]) -> Option<(f64, f64)> {
    let line = log.iter().find(|l| l.contains("multi-rate summary:") && l.contains("mech "))?;
    let after_dt = line.split("mech ").nth(1)?.split("(dt ").nth(1)?;
    let range_str = after_dt.split(" s,").next()?;
    let (lo_s, hi_s) = range_str.split_once("..")?;
    Some((lo_s.trim().parse::<f64>().ok()?, hi_s.trim().parse::<f64>().ok()?))
}

/// Parses `(dt_lo, dt_hi)` from a `"multi-rate summary: ... thermal N steps (dt lo..hi s)"` log line.
fn parse_thermal_dt_range(log: &[String]) -> Option<(f64, f64)> {
    let line = log.iter().find(|l| l.contains("multi-rate summary:") && l.contains("thermal "))?;
    let after_dt = line.split("thermal ").nth(1)?.split("(dt ").nth(1)?;
    let range_str = after_dt.split(" s)").next()?;
    let (lo_s, hi_s) = range_str.split_once("..")?;
    Some((lo_s.trim().parse::<f64>().ok()?, hi_s.trim().parse::<f64>().ok()?))
}

#[test]
fn adaptive_stepping_accuracy_presets_and_event_refinement() {
    // 0. Default stepping mode must be AutoAdaptive.
    assert_eq!(Study::default().substeps.mode, SteppingMode::AutoAdaptive);

    // 1. Piecewise-analytic thermal RC step pulse: AutoAdaptive vs fine Fixed vs exact closed form.
    //    t <= 5 s: T(t) = 300 + 100 * exp(-t/10) => T(5) = 360.653066 K
    //    t >  5 s: T(t) = 350 + (T(5) - 350) * exp(-(t - 5)/10) => T(15) = 353.919046 K
    let t5_exact = 300.0 + 100.0 * (-0.5_f64).exp();
    let t15_exact = 350.0 + (t5_exact - 350.0) * (-1.0_f64).exp();

    let r_fixed_th = run(&thermal_step_pulse_project(SteppingMode::Fixed, AccuracyPreset::Standard, 0.02), 0);
    let t15_fixed = last(&r_fixed_th, "Node", "temperature");
    assert!(
        (t15_fixed - t15_exact).abs() < 0.05,
        "fine fixed thermal RC T(15) = {t15_fixed:.4} K vs exact {t15_exact:.4} K"
    );

    for (preset, dt_tol) in [
        (AccuracyPreset::Tight, 0.5),
        (AccuracyPreset::Standard, 2.0),
        (AccuracyPreset::Draft, 5.0),
    ] {
        let r_ad = run(&thermal_step_pulse_project(SteppingMode::AutoAdaptive, preset, 2.0), 0);
        let t15_ad = last(&r_ad, "Node", "temperature");
        assert!(
            (t15_ad - t15_exact).abs() < dt_tol,
            "AutoAdaptive/{preset:?} T(15) = {t15_ad:.4} K vs exact {t15_exact:.4} K (tol {dt_tol} K)"
        );
        assert!(
            (t15_ad - t15_fixed).abs() < dt_tol,
            "AutoAdaptive/{preset:?} T(15) = {t15_ad:.4} K vs fine fixed {t15_fixed:.4} K (tol {dt_tol} K)"
        );
        assert!(
            r_ad.log.iter().any(|l| l.contains("multi-rate summary: mode Auto-adaptive")),
            "AutoAdaptive/{preset:?} missing multi-rate summary log"
        );
    }

    // 2. Thermostat switching event localization on `th_room_thermostat` (3-hour window covering both
    //    opening at 21 °C and re-closing at 20 °C)
    let make_thermostat = |mode: SteppingMode, acc: AccuracyPreset, dt: f64| {
        let mut p = demo_id("th_room_thermostat");
        p.study.t_end = 10800.0;
        p.study.dt = dt;
        p.study.out_dt = 30.0;
        p.study.substeps.mode = mode;
        p.study.substeps.accuracy = acc;
        p
    };
    let r_ts_fixed = run(&make_thermostat(SteppingMode::Fixed, AccuracyPreset::Standard, 0.25), 0);
    let mean_t_ref = metric_of(&r_ts_fixed, "Room", "mean temperature");
    let peak_t_ref = metric_of(&r_ts_fixed, "Room", "peak temperature");

    // The thermostat (opens at 21 C, closes at 20 C) reads the room temperature once per macro step, so a switching
    // operation of the adaptive run (macro dt = 15 s) is late by at most three macro steps (sensing, exchange and
    // localisation granularity) = 45 s, against 0.25 s for the fixed run. The room (C = 0.5 MJ/K, UA = 80 W/K, 2 kW
    // heater, outdoor between -5 and -2 C in this window) warms at most (2000 - 80 * 21) / 5e5 = 6.4e-4 K/s near the
    // opening temperature and cools at most 80 * (21 + 5) / 5e5 = 4.2e-3 K/s with the heater off (about 260 s per
    // cooling leg).
    //  - peak: the maximum is reached at the opening and a late opening overshoots by at most 6.4e-4 * 45 = 0.03 K,
    //    so the peaks agree within 0.05 K;
    //  - mean: at most three operations fall in the window (opening, re-closing, opening), so the sawtooth is shifted
    //    by at most 3 * 45 = 135 s. The trajectories then differ by at most 6.4e-4 * 135 = 0.09 K on the heating legs
    //    and 4.2e-3 * 135 = 0.57 K on the two short cooling legs (about 520 s of 10800 s), so the means differ by at
    //    most (10280 * 0.09 + 520 * 0.57) / 10800 = 0.11 K; the tolerance is 0.25 K;
    //  - switching operations: the counts differ by at most one (an operation within 45 s of the end of the window).
    // The tolerances do not depend on the preset: its dT tolerance limits the temperature change of one thermal substep
    // (up to 5 K), which this room (0.06 K per macro step) never reaches, so the macro step sets the accuracy.
    let (mean_tol, peak_tol) = (0.25, 0.05);
    let n_ops_ref = last(&r_ts_fixed, "Thermostat", "switching operations");
    assert!(n_ops_ref >= 2.0, "fixed thermostat run must open and re-close in the window, got {n_ops_ref} operations");

    for preset in [AccuracyPreset::Tight, AccuracyPreset::Standard, AccuracyPreset::Draft] {
        let r_ts_ad = run(&make_thermostat(SteppingMode::AutoAdaptive, preset, 15.0), 0);
        let mean_t = metric_of(&r_ts_ad, "Room", "mean temperature");
        let peak_t = metric_of(&r_ts_ad, "Room", "peak temperature");
        assert!(
            (mean_t - mean_t_ref).abs() < mean_tol,
            "thermostat AutoAdaptive/{preset:?} mean T = {mean_t:.3} K vs fixed {mean_t_ref:.3} K (tol {mean_tol} K)"
        );
        assert!(
            (peak_t - peak_t_ref).abs() < peak_tol,
            "thermostat AutoAdaptive/{preset:?} peak T = {peak_t:.3} K vs fixed {peak_t_ref:.3} K (tol {peak_tol} K)"
        );
        let n_ops = last(&r_ts_ad, "Thermostat", "switching operations");
        assert!(
            (n_ops - n_ops_ref).abs() <= 1.0,
            "thermostat AutoAdaptive/{preset:?} switching operations {n_ops} vs fixed {n_ops_ref}"
        );
        // Verify event localization and true minimum thermal step reduction below macro dt = 15 s
        // (via multi-rate summary, avoiding out_dt = 30 s decimation missing brief guard steps).
        assert!(
            r_ts_ad.log.iter().any(|l| l.contains("events localized ")),
            "thermostat AutoAdaptive/{preset:?} must localize switching events"
        );
        let (th_lo, th_hi) = parse_thermal_dt_range(&r_ts_ad.log).unwrap_or_else(|| {
            panic!("thermostat AutoAdaptive/{preset:?} missing thermal dt range in log: {:?}", r_ts_ad.log)
        });
        assert!(
            th_lo < 10.0 && th_lo < th_hi,
            "thermostat AutoAdaptive/{preset:?} must refine thermal step below macro dt=15 s, got dt {th_lo:.3}..{th_hi:.3} s"
        );
    }

    // 3. Sharp mechanical contact impact: adaptive step refinement + rebound height agreement
    let r_imp_fixed = run(&falling_sphere_project(SteppingMode::Fixed, AccuracyPreset::Standard, MulticoreMode::Off, 5e-4), 0);
    let rebound_peak = |r: &CaseResult| -> f64 {
        let z = channel(r, "Ball", "position z");
        r.time
            .iter()
            .zip(&z)
            .filter(|&(&t, _)| t >= 0.24)
            .map(|(_, &zv)| zv)
            .fold(0.0_f64, f64::max)
    };
    let z_reb_ref = rebound_peak(&r_imp_fixed);
    assert!(z_reb_ref > 0.08 && z_reb_ref < 0.22, "unexpected fixed rebound peak {z_reb_ref:.4} m");

    for preset in [AccuracyPreset::Tight, AccuracyPreset::Standard] {
        let r_imp_ad = run(&falling_sphere_project(SteppingMode::AutoAdaptive, preset, MulticoreMode::Off, 0.005), 0);
        let z_reb_ad = rebound_peak(&r_imp_ad);
        // 4% tolerance covers discrete SMC impact sampling between coarse 5 ms macro and 0.5 ms fixed step.
        assert!(
            rel(z_reb_ad, z_reb_ref) < 0.04,
            "impact AutoAdaptive/{preset:?} rebound peak {z_reb_ad:.4} m vs fine fixed {z_reb_ref:.4} m"
        );
        let (dt_lo, dt_hi) = parse_mech_dt_range(&r_imp_ad.log)
            .unwrap_or_else(|| panic!("AutoAdaptive/{preset:?} missing mech dt range in log: {:?}", r_imp_ad.log));
        assert!(
            dt_lo < dt_hi && dt_lo <= 1.1e-3,
            "impact AutoAdaptive/{preset:?} must drop mech step at contact onset: dt {dt_lo:.4e}..{dt_hi:.4e} s"
        );
    }
}

#[test]
fn multicore_auto_matches_serial_below_and_above_threshold() {
    // 1. Below threshold (< 64 colliding bodies): MulticoreMode::Auto stays serial and matches Off bit-for-bit
    let p_small_auto = falling_sphere_project(SteppingMode::Fixed, AccuracyPreset::Standard, MulticoreMode::Auto, 1e-3);
    let p_small_off = falling_sphere_project(SteppingMode::Fixed, AccuracyPreset::Standard, MulticoreMode::Off, 1e-3);
    assert!(!omp::assemble::use_multicore(&p_small_auto), "2-body model must stay serial under MulticoreMode::Auto");
    let r_sa = run(&p_small_auto, 0);
    let r_so = run(&p_small_off, 0);
    let z_sa = channel(&r_sa, "Ball", "position z");
    let z_so = channel(&r_so, "Ball", "position z");
    assert_eq!(z_sa.len(), z_so.len());
    let max_dz = z_sa.iter().zip(&z_so).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(max_dz < 1e-12, "small model Auto vs Off diverged: max |dz| = {max_dz:.3e} m");

    // 2. Above threshold (>= 64 colliding bodies, 4x4x5 = 80 spheres): MulticoreMode::Auto enables Chrono::Multicore
    let p_bed_auto = granular_bed_project(MulticoreMode::Auto);
    let p_bed_off = granular_bed_project(MulticoreMode::Off);
    let n_bodies = omp::assemble::multicore_compatible(&p_bed_auto).expect("granular bed must be multicore-compatible");
    assert_eq!(n_bodies, 4 * 4 * 5, "expected 80 colliding spheres (>= MULTICORE_AUTO_BODIES=64)");

    let r_off = run(&p_bed_off, 0);
    let r_auto = run(&p_bed_auto, 0);
    let h_off = last(&r_off, "Bed", "bed mean height");
    let h_auto = last(&r_auto, "Bed", "bed mean height");
    assert!(h_off > 0.02 && h_auto > 0.02, "settled bed heights invalid: auto={h_auto}, off={h_off}");

    if omp::chrono::multicore_available() {
        assert!(omp::assemble::use_multicore(&p_bed_auto), "80-body bed must pick Chrono::Multicore under Auto");
        assert!(!omp::assemble::use_multicore(&p_bed_off), "MulticoreMode::Off must disable Chrono::Multicore");
        assert!(
            r_auto.log.iter().any(|l| l.contains("Chrono::Multicore")),
            "MulticoreMode::Auto run on 80 bodies must log Chrono::Multicore"
        );
        // 5% tolerance reflects SMC broadphase & contact solver differences between ChSystemMulticoreSMC and ChSystemSMC.
        assert!(
            rel(h_auto, h_off) < 0.05,
            "80-body bed height: MulticoreMode::Auto {h_auto:.4} m vs serial Off {h_off:.4} m"
        );
    } else {
        assert!(rel(h_auto, h_off) < 1e-12, "without Multicore compiled, Auto must match Off exactly");
    }
}

#[test]
fn random_vibration_study_reproduces_miles_equation() {
    // SDOF oscillator (M = 10 kg, f_n = 10 Hz) driven through StudyKind::RandomVibration with flat
    // base acceleration PSD G = 0.04 g^2/Hz over [1, 100] Hz.
    const M: f64 = 10.0;
    const FN: f64 = 10.0;
    const G0: f64 = 9.80665;
    const PSD_G2_HZ: f64 = 0.04;
    const F_LO: f64 = 1.0;
    const F_HI: f64 = 100.0;

    let wn = 2.0 * PI * FN;
    let k = M * wn * wn;
    let psd_si = PSD_G2_HZ * G0 * G0;
    let input_g_rms_exact = (PSD_G2_HZ * (F_HI - F_LO)).sqrt(); // 1.989975 g

    for q in [10.0_f64, 25.0] {
        let zeta = 0.5 / q;
        let mut bld = B::new("SDOF Random Vibration", "");
        let gnd = bld.add("ground", "Ground", 120.0, 400.0, &[]);
        let mass = bld.add("body", "Mass", 320.0, 240.0, &[("mass", n(M)), ("pos", v3(0.0, 0.0, 0.5))]);
        bld.set_geom(mass, box_asset("Mass", [0.0; 3], [0.4, 0.4, 0.3], [0.0; 3]));
        let mount = bld.add(
            "tsda",
            "Mount",
            220.0,
            320.0,
            &[("pa", v3(0.0, 0.0, 0.35)), ("pb", v3(0.0, 0.0, 0.0)), ("k", n(k)), ("c", n(0.0)), ("l0", n(0.35))],
        );
        bld.con(mount, "A", mass, "frame");
        bld.con(mount, "B", gnd, "frame");
        let guide = bld.add(
            "prismatic",
            "Guide",
            460.0,
            280.0,
            &[("axis", v3(0.0, 0.0, 1.0)), ("loc_mode", ch("Relative to A"))],
        );
        bld.con(guide, "A", mass, "frame");
        bld.con(guide, "B", gnd, "frame");

        let s = &mut bld.p.study;
        s.kind = StudyKind::RandomVibration;
        s.gravity = [0.0; 3];
        s.n_modes = 2;
        s.psd_axis = [0.0, 0.0, 1.0];
        s.psd_damping = zeta;
        s.psd_unit = PsdInputUnit::G2PerHz;
        s.psd_points = vec![[F_LO, PSD_G2_HZ], [F_HI, PSD_G2_HZ]];
        s.psd_f_min = F_LO;
        s.psd_f_max = F_HI;
        s.psd_n_freqs = 200;

        let errs = validation_errors(&bld.p);
        assert!(errs.is_empty(), "Q={q} RandomVibration validation errors: {errs:?}");
        let r = run(&bld.p, 0);

        // Input base RMS and modal effective mass participation
        let in_g = metric_of(&r, "study", "input base acceleration RMS");
        assert!(
            rel(in_g, input_g_rms_exact) < 1e-3,
            "Q={q}: input base RMS = {in_g:.6} g vs exact {input_g_rms_exact:.6} g"
        );
        let eff_ratio = metric_of(&r, "study", "effective mass participation ratio");
        assert!(
            (eff_ratio - 1.0).abs() < 1e-3,
            "Q={q}: SDOF effective mass participation ratio = {eff_ratio:.6} != 1.0"
        );

        // Exact Miles (1954) analytical formulas:
        //   z_rms   = (1 / wn^2) * sqrt((pi / 2) * f_n * Q * G_si)
        //   v_rms   = wn * z_rms
        //   a_rms   = sqrt((pi / 2) * f_n * Q * G_si * (1 + 4 * zeta^2))
        let miles_base = (0.5 * PI * FN * q * psd_si).sqrt();
        let z_exact = miles_base / (wn * wn);
        let v_exact = miles_base / wn;
        let a_exact = miles_base * (1.0 + 4.0 * zeta * zeta).sqrt();

        let z_rms = metric_of(&r, "Mass", "position z RMS");
        let z_3s = metric_of(&r, "Mass", "position z 3-sigma peak");
        let v_rms = metric_of(&r, "Mass", "velocity z RMS");
        let a_rms = metric_of(&r, "Mass", "acceleration z RMS");
        let f0_z = metric_of(&r, "Mass", "position z zero-crossing rate");

        // 2% tolerance accounts for finite integration band [0.1 f_n, 10 f_n] truncating Lorentzian tails.
        assert!(rel(z_rms, z_exact) < 0.02, "Q={q}: position z RMS = {z_rms:.6e} m vs Miles {z_exact:.6e} m");
        assert!(rel(z_3s, 3.0 * z_rms) < 1e-6, "Q={q}: 3-sigma peak {z_3s:.6e} != 3 * RMS {:.6e}", 3.0 * z_rms);
        assert!(rel(v_rms, v_exact) < 0.02, "Q={q}: velocity z RMS = {v_rms:.6e} m/s vs Miles {v_exact:.6e} m/s");
        assert!(
            rel(a_rms, a_exact) < 0.02,
            "Q={q}: acceleration z RMS = {a_rms:.6e} m/s^2 vs Miles {a_exact:.6e} m/s^2"
        );
        assert!(rel(f0_z, FN) < 0.02, "Q={q}: position z zero-crossing rate = {f0_z:.4} Hz vs f_n = {FN} Hz");
        assert!(
            r.spectra.iter().any(|sp| sp.comp == "Mass" && sp.name == "position z PSD" && !sp.data.is_empty()),
            "Q={q}: missing Mass:position z PSD spectrum"
        );
    }
}
