//! Electrical circuit nonstandard regime checks: integration method parity (`TrBdf2`, `Trapezoidal`,
//! `Bdf2`, `BackwardEuler`), forced sparse vs dense LU parity, adaptive step-control RMS accuracy
//! and step-budget bounds, and extreme parameter-scaling robustness.
//!
//! References:
//! - RC step (`el_rc_step`): `V_s = 5 V`, `R = 1 kOhm`, `C = 1 uF` (`tau = R C = 1 ms`), closed-form
//!   capacitor voltage `V_C(t) = 5 * (1 - exp(-t / tau))`.
//! - Series RLC AC sweep (`el_rlc_ac`): `R = 10 Ohm`, `L = 1 mH`, `C = 10 uF`, resonant frequency
//!   `f_0 = 1 / (2*pi*sqrt(L C)) = 1591.55 Hz`, `|Z(f_0)| = R = 10 Ohm`, `Q = 1`.
//! - 6T CMOS SRAM (`el_sram_6t`): Write-1 (0.5–2 ns), Hold (2–4 ns), Read-1 (4–6 ns), Write-0 (6–8 ns),
//!   Hold-0 (8–10 ns) at `V_DD = 1.8 V`, ending in logic '0' (`V_Q ≈ 0 V`, `V_QN ≈ 1.8 V`).
//! - 5-stage CMOS ring oscillator (`el_ring_oscillator`): time-weighted RMS supply current must remain
//!   invariant under adaptive step control (no `O(1/sqrt(h))` inflation from tiny adaptive steps).
//! - Saturated 2D-LUT solenoid (`el_solenoid_flux_lut_pull_in_saturation`): `V = 24 V`, `R = 4 Ohm`,
//!   steady current `I = V / R = 6.0 A`, stop equilibrium `x* = 0.4715 mm` with `F_em = -287 N`
//!   independent of plunger mass.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, scale_param_keys};
use omp::model::CircuitMethod;

/// Physical parameter-scaling robustness (FIRST, at nominal dt, method, and matrix solver):
/// `el_pv_offgrid` under `0.1x h` and `0.1x r0/r1`, and `el_solenoid_flux_lut_pull_in_saturation`
/// under `0.1x` plunger mass (followed by numerical `dt / 2` check).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn circuit_parameter_scaling_robustness() {
    // 1. el_pv_offgrid: baseline -> 0.1x h alone -> 0.1x r0/r1 alone at nominal dt.
    {
        let p_base = demo_id("el_pv_offgrid");
        let r_base = run(&p_base, 0);
        assert_all_finite("el_pv_offgrid/base", &r_base);
        let t_mod_base = channel(&r_base, "ModuleMass", "temperature");
        let dt_max_base = t_mod_base.iter().copied().fold(f64::NEG_INFINITY, f64::max) - t_mod_base[0];
        let e_heat_base = last(&r_base, "LFP", "heat energy");
        let i_base = channel(&r_base, "LFP", "current (discharge +)");
        let di_max_base = i_base.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0_f64, f64::max);

        // 1a. 0.1x convection h -> higher peak module temperature rise dT.
        let mut p_h = demo_id("el_pv_offgrid");
        scale_param_keys(&mut p_h, &["h"], 0.1);
        let r_h = run(&p_h, 0);
        assert_all_finite("el_pv_offgrid/h_x0.1", &r_h);
        assert_audit_not_fail("el_pv_offgrid/h_x0.1", &p_h, &r_h);
        let t_mod_h = channel(&r_h, "ModuleMass", "temperature");
        let t_max_h = t_mod_h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let dt_max_h = t_max_h - t_mod_h[0];
        measure("pv_offgrid_h01_t_max_k", t_max_h, 301.15 + 0.9 * 970.0 * 1.63 / (1.2 * 3.26));
        assert!(
            dt_max_h > dt_max_base,
            "el_pv_offgrid/h_x0.1: module dT ({dt_max_h:.2} K) must exceed nominal ({dt_max_base:.2} K)"
        );
        assert!(
            t_mod_h.iter().all(|&t| t > 250.0 && t < 1200.0),
            "el_pv_offgrid/h_x0.1: module temperature out of range"
        );

        // 1b. 0.1x r0/r1 -> lower battery I^2*R heat energy and >= current slope.
        let mut p_r = demo_id("el_pv_offgrid");
        scale_param_keys(&mut p_r, &["r0", "r1"], 0.1);
        let r_r = run(&p_r, 0);
        assert_all_finite("el_pv_offgrid/r_x0.1", &r_r);
        assert_audit_not_fail("el_pv_offgrid/r_x0.1", &p_r, &r_r);
        let soc = channel(&r_r, "LFP", "state of charge");
        let soc_min = soc.iter().copied().fold(f64::INFINITY, f64::min);
        let soc_max = soc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            soc_min >= -0.1 && soc_max <= 100.1,
            "el_pv_offgrid/r_x0.1: LFP SOC range [{soc_min:.2}, {soc_max:.2}] % out of physical [0, 100] %"
        );
        let e_heat_r = last(&r_r, "LFP", "heat energy");
        let i_r = channel(&r_r, "LFP", "current (discharge +)");
        let di_max_r = i_r.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0_f64, f64::max);
        assert!(
            e_heat_r < 0.25 * e_heat_base,
            "el_pv_offgrid/r_x0.1: I^2R heat energy {e_heat_r:.3} J did not drop vs baseline {e_heat_base:.3} J"
        );
        assert!(
            di_max_r >= 0.99 * di_max_base,
            "el_pv_offgrid/r_x0.1: max |dI| {di_max_r:.4} A below baseline {di_max_base:.4} A"
        );
    }

    // 2. el_solenoid_flux_lut_pull_in_saturation:
    //    baseline (1m) -> physical 0.1x mass at nominal dt -> numerical dt/2 check.
    let closing_time = |r: &CaseResult| -> f64 {
        let x = channel(r, "Solenoid", "position");
        r.time.iter().zip(&x).find(|&(_, &xi)| xi <= 0.6e-3).map(|(&t, _)| t).unwrap_or(f64::INFINITY)
    };
    {
        let p_base = demo_id("el_solenoid_flux_lut_pull_in_saturation");
        let r_base = run(&p_base, 0);
        assert_all_finite("el_solenoid_flux_lut/base", &r_base);
        let t_close_base = closing_time(&r_base);

        let mut p_light = demo_id("el_solenoid_flux_lut_pull_in_saturation");
        scale_param_keys(&mut p_light, &["mass"], 0.1);
        let r_light = run(&p_light, 0);
        assert_all_finite("el_solenoid_flux_lut/inertia_x0.1", &r_light);
        assert_audit_pass("el_solenoid_flux_lut/inertia_x0.1", &p_light, &r_light);
        let t_close_light = closing_time(&r_light);
        assert!(
            t_close_light < 0.55 * t_close_base,
            "el_solenoid_flux_lut: t_close(0.1m)={t_close_light:.5} s not < 0.55 * t_close(1m)={t_close_base:.5} s"
        );
        // Steady current I = V / R = 24 / 4 = 6.0 A, stop x* = 0.4715 mm, and holding force -287 N are mass-invariant.
        let i_end = last(&r_light, "Solenoid", "current");
        let x_end = last(&r_light, "Solenoid", "position");
        let f_end = last(&r_light, "Solenoid", "force");
        assert!(rel(i_end, 6.0) < 0.01, "el_solenoid_flux_lut/0.1m: steady current {i_end:.4} A vs V/R = 6.0 A");
        assert!(
            (x_end - 4.715e-4).abs() < 1.0e-4,
            "el_solenoid_flux_lut/0.1m: steady position {x_end:.6} m vs x* = 4.715e-4 m"
        );
        assert!(
            rel(f_end, -287.0) < 0.03,
            "el_solenoid_flux_lut/0.1m: holding force {f_end:.2} N vs saturated co-energy -287 N"
        );

        // Numerical refinement SECOND: dt / 2 at 0.1x mass preserves steady state.
        let mut p_dt2 = demo_id("el_solenoid_flux_lut_pull_in_saturation");
        scale_param_keys(&mut p_dt2, &["mass"], 0.1);
        p_dt2.study.dt *= 0.5;
        let r_dt2 = run(&p_dt2, 0);
        assert_all_finite("el_solenoid_flux_lut/inertia_x0.1_dt_half", &r_dt2);
        assert_audit_pass("el_solenoid_flux_lut/inertia_x0.1_dt_half", &p_dt2, &r_dt2);
        assert!(rel(last(&r_dt2, "Solenoid", "current"), 6.0) < 0.01);
        assert!((last(&r_dt2, "Solenoid", "position") - 4.715e-4).abs() < 1.0e-4);
        assert!(rel(last(&r_dt2, "Solenoid", "force"), -287.0) < 0.03);
    }
}

/// Energy balance of the off-grid PV module (`el_pv_offgrid`) with `0.1x` convection (`h`) and
/// `0.1x` battery resistances (`r0`, `r1`):
/// - Absorbed irradiance peaks at `0.9 * 970 W/m^2 * 1.63 m^2 = 1423.0 W`; with `h * A = 1.2 * 3.26
///   = 3.912 W/K`, the sun-only steady bound is `301.15 + 1423.0 / 3.912 = 664.9 K`.
/// - Because `el_pv_offgrid` connects `Module` straight to the LFP battery without a blocking diode,
///   once solar heating drops `V_oc(T)` below `V_bat` (~22..26 V, above ~125 C), the battery drives
///   up to ~55 A forward through the PV module's internal diode, adding ~1.0..1.4 kW of electrical
///   Joule/diode heating on top of the sun. Thus the direct-coupled peak (~902 K) obeys the **total**
///   first-law balance `C*(T_end - T_0) + int(h*A*(T - T_amb) dt) = int((alpha*G*A - P_mod) dt)`
///   and stays below the total (sun + peak backfeed) bound, NOT the sun-only bound.
/// - Adding a blocking diode (`Module.p -> BlockingDiode.p`, `BlockingDiode.n -> LFP.p`) eliminates
///   reverse backfeed (`I_mod >= -1 mA`) and restores the exact `664.9 K` sun-only bound.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn el_pv_offgrid_stiff_x0_1_module_stays_below_the_sun_only_temperature_bound() {
    let h_a = 1.2 * 3.26;
    let alpha_a = 0.9 * 1.63;
    let c_th = 18.0 * 900.0;
    let sun_only_bound = 301.15 + alpha_a * 970.0 / h_a;
    let t_amb_at = |t: f64| -> f64 {
        let hr = t / 3600.0;
        if hr <= 6.0 {
            288.15 + (285.15 - 288.15) * (hr / 6.0)
        } else if hr <= 15.0 {
            285.15 + (301.15 - 285.15) * ((hr - 6.0) / 9.0)
        } else {
            301.15 + (289.15 - 301.15) * ((hr - 15.0) / 9.0)
        }
    };

    // 1. Direct-coupled run (no blocking diode): backfeed heats module above 664.9 K, but must obey
    //    the total first-law energy balance (sun + electrical backfeed power).
    let mut p = demo_id("el_pv_offgrid");
    scale_param_keys(&mut p, &["r0", "r1", "h"], 0.1);
    let r = run(&p, 0);
    assert_all_finite("el_pv_offgrid/stiff_x0.1", &r);
    assert_audit_not_fail("el_pv_offgrid/stiff_x0.1", &p, &r);

    let t_mod = channel(&r, "ModuleMass", "temperature");
    let t_max = t_mod.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let i_mod = channel(&r, "Module", "current");
    let i_min = i_mod.iter().copied().fold(f64::INFINITY, f64::min);
    let p_mod = channel(&r, "Module", "power");
    let g_irr = channel(&r, "Module", "irradiance");

    let q_in_max = g_irr.iter().zip(&p_mod).map(|(&g, &pe)| alpha_a * g - pe).fold(0.0_f64, f64::max);
    let total_bound = 301.15 + q_in_max / h_a;

    // Integral first-law energy balance on ModuleMass over the 24 h run (out_dt = 300 s quadrature).
    let mut e_in = 0.0_f64;
    let mut e_loss = 0.0_f64;
    for k in 1..r.time.len() {
        let dt = r.time[k] - r.time[k - 1];
        let q0 = alpha_a * g_irr[k - 1] - p_mod[k - 1];
        let q1 = alpha_a * g_irr[k] - p_mod[k];
        let l0 = h_a * (t_mod[k - 1] - t_amb_at(r.time[k - 1]));
        let l1 = h_a * (t_mod[k] - t_amb_at(r.time[k]));
        e_in += 0.5 * (q0 + q1) * dt;
        e_loss += 0.5 * (l0 + l1) * dt;
    }
    let e_stored = c_th * (t_mod[t_mod.len() - 1] - t_mod[0]);
    let energy_err = (e_in - (e_loss + e_stored)).abs() / e_in.abs().max(1.0);

    measure("pv_offgrid_sun_only_bound_t_max_k", t_max, sun_only_bound);
    measure("pv_offgrid_total_bound_t_max_k", t_max, total_bound);
    measure("pv_offgrid_module_reverse_current_a", i_min, 0.0);
    assert!(
        i_min < -10.0,
        "el_pv_offgrid/stiff_x0.1: expected significant battery backfeed without blocking diode, got i_min={i_min:.2} A"
    );
    assert!(
        t_max < total_bound + 5.0,
        "el_pv_offgrid/stiff_x0.1: module peak {t_max:.1} K exceeds total sun+backfeed bound {total_bound:.1} K"
    );
    assert!(
        energy_err < 0.05,
        "el_pv_offgrid/stiff_x0.1: ModuleMass first-law energy imbalance {:.2}% (e_in={e_in:.3e} J, e_loss={e_loss:.3e} J, e_stored={e_stored:.3e} J)",
        100.0 * energy_err
    );

    // 2. With a series blocking diode between Module and LFP: reverse current is blocked and the
    //    exact 664.9 K sun-only bound holds.
    let mut p_bd = demo_id("el_pv_offgrid");
    scale_param_keys(&mut p_bd, &["r0", "r1", "h"], 0.1);
    let pv_id = p_bd.components.iter().find(|c| c.name == "Module").unwrap().id;
    let bat_id = p_bd.components.iter().find(|c| c.name == "LFP").unwrap().id;
    p_bd.connections.retain(|c| {
        !((c.a.comp == pv_id && c.a.interface == "p" && c.b.comp == bat_id && c.b.interface == "p")
            || (c.b.comp == pv_id && c.b.interface == "p" && c.a.comp == bat_id && c.a.interface == "p"))
    });
    let d_id = p_bd.add("el_diode", [75.0, 0.0]);
    p_bd.rename(d_id, "BlockingDiode");
    p_bd.set(d_id, "preset", ch("Ideal (0.7 V)"));
    p_bd.set(d_id, "thermal", b(false));
    p_bd.connect((pv_id, "p"), (d_id, "p"));
    p_bd.connect((d_id, "n"), (bat_id, "p"));

    let r_bd = run(&p_bd, 0);
    assert_all_finite("el_pv_offgrid/stiff_x0.1_blocking_diode", &r_bd);
    assert_audit_not_fail("el_pv_offgrid/stiff_x0.1_blocking_diode", &p_bd, &r_bd);
    let t_max_bd = channel(&r_bd, "ModuleMass", "temperature").iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let i_min_bd = channel(&r_bd, "Module", "current").iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        i_min_bd >= -1.0e-3,
        "el_pv_offgrid/stiff_x0.1_blocking_diode: blocking diode leaked reverse current {i_min_bd:.4} A"
    );
    assert!(
        t_max_bd < sun_only_bound + 5.0,
        "el_pv_offgrid/stiff_x0.1_blocking_diode: module peak {t_max_bd:.1} K exceeds sun-only bound {sun_only_bound:.1} K"
    );
}

// --- Numerical / integration-method / sparse-dense / adaptive perturbations SECOND ---

/// Circuit method parity (`TrBdf2`, `Trapezoidal`, `Bdf2`, `BackwardEuler`) and forced sparse
/// (`sparse_threshold = 1`) vs dense (`sparse_threshold = 100_000`) parity on `el_rc_step`,
/// `el_rlc_ac`, and `el_sram_6t`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn circuit_method_and_sparse_dense_parity() {
    // 1. el_rc_step: all 4 circuit integration methods vs analytic V_C(t) = 5*(1 - exp(-t/1e-3)).
    for method in CircuitMethod::ALL {
        let mut p = demo_id("el_rc_step");
        p.study.circuit.method = method;
        let r = run(&p, 0);
        let label = format!("el_rc_step/{method:?}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let vc = channel(&r, "C1", "voltage");
        // Backward Euler is O(dt/tau) = 0.01 (max error ~0.018 V at t = tau); 2nd-order rules < 5e-3 V.
        let tol = if method == CircuitMethod::BackwardEuler { 0.03 } else { 5.0e-3 };
        let mut max_err = 0.0_f64;
        for (&t, &v) in r.time.iter().zip(&vc) {
            let exact = 5.0 * (1.0 - (-t / 1.0e-3).exp());
            max_err = max_err.max((v - exact).abs());
        }
        assert!(max_err < tol, "{label}: max |V_C - exact| = {max_err:.4e} V exceeds tolerance {tol:.4e} V");
    }

    // 2. el_sram_6t: all 4 integration methods must preserve the write-1 / read-1 / write-0 bit flip.
    for method in CircuitMethod::ALL {
        let mut p = demo_id("el_sram_6t");
        p.study.circuit.method = method;
        let r = run(&p, 0);
        let label = format!("el_sram_6t/{method:?}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let vq_end = last(&r, "Vq", "voltage");
        let vqn_end = last(&r, "Vqn", "voltage");
        assert!(
            vq_end < 0.05 && (vqn_end - 1.8).abs() < 0.05,
            "{label}: final SRAM state Vq={vq_end:.4} V, Vqn={vqn_end:.4} V (expected ~0 V, ~1.8 V)"
        );
    }

    // 3. Forced sparse (threshold = 1) vs dense (threshold = 100_000) parity on el_rc_step, el_rlc_ac, el_sram_6t.
    let run_thresh = |id: &str, thresh: usize| -> CaseResult {
        let mut p = demo_id(id);
        p.study.circuit.sparse_threshold = thresh;
        let r = run(&p, 0);
        assert_all_finite(&format!("{id}/sparse_{thresh}"), &r);
        r
    };

    for (id, comp, chan, tol) in [
        ("el_rc_step", "C1", "voltage", 1.0e-6),
        // 1e-5 V absolute tolerance is consistent with reltol = 1e-6 on a 1.8 V SRAM rail.
        ("el_sram_6t", "Vq", "voltage", 1.0e-5),
        ("el_sram_6t", "Vqn", "voltage", 1.0e-5),
    ] {
        let rs = run_thresh(id, 1);
        let rd = run_thresh(id, 100_000);
        let vs = channel(&rs, comp, chan);
        let vd = channel(&rd, comp, chan);
        assert_eq!(vs.len(), vd.len(), "{id}: sparse vs dense sample count mismatch");
        let max_diff = vs.iter().zip(&vd).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(max_diff < tol, "{id} ({comp}:{chan}): sparse vs dense max diff = {max_diff:.3e} >= {tol:.1e}");
    }

    // Frequency-domain AC sweep sparse vs dense parity on el_rlc_ac.
    {
        let rs = run_thresh("el_rlc_ac", 1);
        let rd = run_thresh("el_rlc_ac", 100_000);
        assert_eq!(rs.spectra.len(), rd.spectra.len());
        assert!(!rs.spectra.is_empty(), "el_rlc_ac: expected non-empty AC spectra");
        for (ss, sd) in rs.spectra.iter().zip(&rd.spectra) {
            assert_eq!(ss.data.len(), sd.data.len());
            let scale = sd.data.iter().copied().map(f64::abs).fold(0.0_f64, f64::max).max(1.0);
            let max_diff = ss.data.iter().zip(&sd.data).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            assert!(
                max_diff / scale < 1.0e-6,
                "el_rlc_ac ({}:{}): sparse vs dense rel diff {:.3e} >= 1e-6",
                ss.comp,
                ss.name,
                max_diff / scale
            );
        }
    }
}

/// Adaptive circuit stepping RMS accuracy on `el_ring_oscillator` (no `O(1/sqrt(h))` RMS inflation
/// under `adaptive = true`) and bounded wall time / step budget on `pcb_buck_hot_loop_thermal`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn adaptive_circuit_rms_and_step_budget() {
    // 1. el_ring_oscillator: compare adaptive=true against fixed-step baseline and dc_init=true.
    {
        let p_fixed = demo_id("el_ring_oscillator");
        let r_fixed = run(&p_fixed, 0);
        let rms_fixed = last(&r_fixed, "Idd", "RMS (running)");

        let mut p_adapt = demo_id("el_ring_oscillator");
        p_adapt.study.circuit.adaptive = true;
        let r_adapt = run(&p_adapt, 0);
        assert_all_finite("el_ring_oscillator/adaptive", &r_adapt);
        assert_audit_pass("el_ring_oscillator/adaptive", &p_adapt, &r_adapt);
        let rms_adapt = last(&r_adapt, "Idd", "RMS (running)");

        let mut p_dc = demo_id("el_ring_oscillator");
        p_dc.study.circuit.adaptive = true;
        p_dc.study.circuit.dc_init = true;
        let r_dc = run(&p_dc, 0);
        assert_all_finite("el_ring_oscillator/adaptive_dc_init", &r_dc);
        assert_audit_pass("el_ring_oscillator/adaptive_dc_init", &p_dc, &r_dc);
        let rms_dc = last(&r_dc, "Idd", "RMS (running)");

        // Adaptive stepping must not inflate running RMS by O(1/sqrt(h)) relative to fixed-step.
        assert!(
            rms_adapt <= 2.0 * rms_fixed.max(1e-4) && rms_adapt > 1.0e-5,
            "el_ring_oscillator: adaptive Idd RMS {rms_adapt:.4e} A inflated vs fixed {rms_fixed:.4e} A (dc_init {rms_dc:.4e} A)"
        );
        // With DC operating-point initialization there is no t=0 cap-charging current impulse,
        // so RMS supply current is purely the ~O(mA) switching current.
        assert!(
            rms_dc < 5.0e-3 && rms_dc > 1.0e-5,
            "el_ring_oscillator (dc_init + adaptive): Idd RMS {rms_dc:.4e} A outside physical [1e-5, 5e-3] A"
        );
    }

    // 2. pcb_buck_hot_loop_thermal with adaptive = true: must finish well under 5 s wall time.
    {
        let mut p = demo_id("pcb_buck_hot_loop_thermal");
        p.study.circuit.adaptive = true;
        let t0 = Instant::now();
        let r = run(&p, 0);
        let wall = t0.elapsed().as_secs_f64();
        assert_all_finite("pcb_buck_hot_loop_thermal/adaptive", &r);
        assert_audit_not_fail("pcb_buck_hot_loop_thermal/adaptive", &p, &r);
        assert!(wall < 5.0, "pcb_buck_hot_loop_thermal (adaptive): wall time {wall:.2} s exceeded 5 s budget");
        let v_out = last(&r, "V_Out", "voltage");
        assert!(
            (v_out - 5.0).abs() < 0.75,
            "pcb_buck_hot_loop_thermal (adaptive): V_Out = {v_out:.3} V vs expected ~5.0 V"
        );
    }
}
