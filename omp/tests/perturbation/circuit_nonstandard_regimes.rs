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
        assert!(
            max_err < tol,
            "{label}: max |V_C - exact| = {max_err:.4e} V exceeds tolerance {tol:.4e} V"
        );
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
        let max_diff = vs
            .iter()
            .zip(&vd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < tol,
            "{id} ({comp}:{chan}): sparse vs dense max diff = {max_diff:.3e} >= {tol:.1e}"
        );
    }

    // Frequency-domain AC sweep sparse vs dense parity on el_rlc_ac.
    {
        let rs = run_thresh("el_rlc_ac", 1);
        let rd = run_thresh("el_rlc_ac", 100_000);
        assert_eq!(rs.spectra.len(), rd.spectra.len());
        assert!(!rs.spectra.is_empty(), "el_rlc_ac: expected non-empty AC spectra");
        for (ss, sd) in rs.spectra.iter().zip(&rd.spectra) {
            assert_eq!(ss.data.len(), sd.data.len());
            let scale = sd
                .data
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let max_diff = ss
                .data
                .iter()
                .zip(&sd.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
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
        assert!(
            wall < 5.0,
            "pcb_buck_hot_loop_thermal (adaptive): wall time {wall:.2} s exceeded 5 s budget"
        );
        let v_out = last(&r, "V_Out", "voltage");
        assert!(
            (v_out - 5.0).abs() < 0.75,
            "pcb_buck_hot_loop_thermal (adaptive): V_Out = {v_out:.3} V vs expected ~5.0 V"
        );
    }
}

/// Circuit + multiphysics parameter-scaling robustness:
/// `el_pv_offgrid` under `stiff x0.1` scaling and `el_solenoid_flux_lut_pull_in_saturation`
/// under `inertia x0.1` and `dt / 2` must stay finite and match physical steady-state invariants.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn circuit_parameter_scaling_robustness() {
    // 1. el_pv_offgrid with 0.1x stiffness/conductance/resistance scaling.
    {
        let mut p = demo_id("el_pv_offgrid");
        scale_param_keys(&mut p, &["r0", "r1", "h"], 0.1);
        let r = run(&p, 0);
        assert_all_finite("el_pv_offgrid/stiff_x0.1", &r);
        assert_audit_not_fail("el_pv_offgrid/stiff_x0.1", &p, &r);

        let soc = channel(&r, "LFP", "state of charge");
        let soc_min = soc.iter().copied().fold(f64::INFINITY, f64::min);
        let soc_max = soc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            soc_min >= -0.1 && soc_max <= 100.1,
            "el_pv_offgrid/stiff_x0.1: LFP SOC range [{soc_min:.2}, {soc_max:.2}] % out of physical [0, 100] %"
        );
        let t_mod = channel(&r, "ModuleMass", "temperature");
        // With 0.1x convection, no radiative cooling, and no blocking diode against the 26 V LFP
        // battery, reverse-bias heating once V_oc(T) < V_batt drives module temperature up to ~902 K
        // before cooling; verify physical positivity and finiteness without numerical blow-up.
        assert!(
            t_mod.iter().all(|&t| t > 250.0 && t < 1200.0),
            "el_pv_offgrid/stiff_x0.1: module temperature out of physical range [{:.1}, {:.1}] K",
            t_mod.iter().copied().fold(f64::INFINITY, f64::min),
            t_mod.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        );
    }

    // 2. el_solenoid_flux_lut_pull_in_saturation with 0.1x plunger mass and dt / 2.
    {
        let mut p = demo_id("el_solenoid_flux_lut_pull_in_saturation");
        scale_param_keys(&mut p, &["mass"], 0.1);
        p.study.dt *= 0.5;
        let r = run(&p, 0);
        assert_all_finite("el_solenoid_flux_lut/inertia_x0.1_dt_half", &r);
        assert_audit_pass("el_solenoid_flux_lut/inertia_x0.1_dt_half", &p, &r);

        // Steady current I = V / R = 24 / 4 = 6.0 A and stop equilibrium x* = 0.4715 mm are independent of plunger mass.
        let i_end = last(&r, "Solenoid", "current");
        let x_end = last(&r, "Solenoid", "position");
        let f_end = last(&r, "Solenoid", "force");
        assert!(
            rel(i_end, 6.0) < 0.01,
            "el_solenoid_flux_lut: steady current {i_end:.4} A vs V/R = 6.0 A"
        );
        assert!(
            (x_end - 4.715e-4).abs() < 1.0e-4,
            "el_solenoid_flux_lut: steady plunger position {x_end:.6} m vs x* = 4.715e-4 m"
        );
        assert!(
            rel(f_end, -287.0) < 0.03,
            "el_solenoid_flux_lut: holding force {f_end:.2} N vs saturated co-energy -287 N"
        );
    }
}
