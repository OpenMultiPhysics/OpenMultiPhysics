//! Time-integrator perturbation checks: speed-motor startup smoothness, DAE-safe Newmark vs HHT
//! stability across constrained multibody mechanisms, and explicit FEA diagonal-lumping stability sweep.
//!
//! References:
//! - Rigid rotor in bearings (`bearing_ball_rotor`, `bearing_journal_rotor`): rotor starts already
//!   spinning at the prescribed constant motor angular speed (`157.08 rad/s` / `314.16 rad/s`), so the
//!   initial velocity constraint is satisfied identically (`omega(0) = omega_drive`). Bearing friction
//!   torque is `< 1 N·m` on `I_xx ≈ 0.25 kg·m²`, so physical angular acceleration is `< 10 rad/s²`;
//!   a step-1 spike `> 1e3 rad/s²` indicates an `O(1/dt)` numerical startup impulse.
//! - Constrained DAE mechanisms (`double_pendulum`, `rev_sph`, `ujoint`, `robot_scara`, `lock_links`,
//!   `joints_pendulum_screw_spline`): HHT-α (Hilber, Hughes & Taylor 1977) and Newmark-β (Newmark 1959)
//!   must preserve algebraic constraint stability without diverging accelerations.
//! - 1D axial wave in a clamped steel bar (`fea_explicit_bar_lumping`, `L = 1 m`, `h = 0.025 m`,
//!   `E = 210 GPa`, `rho = 7800 kg/m³`, `P = 10 kN`, `A = 2.5e-3 m²`): bar wave speed
//!   `c = sqrt(E / rho) = 5188.75 m/s`, Courant limit `h / c = 4.818 µs`, round-trip period
//!   `T = 4 L / c = 0.7709 ms`, and dynamic peak tip displacement `u_max = 2 P L / (E A) = 3.8095e-5 m`
//!   (Timoshenko & Goodier, Theory of Elasticity).

use crate::common::*;
use crate::{assert_all_finite, assert_audit_pass, max_abs, validation_warning_texts};

/// Speed-motor startup smoothness on `bearing_ball_rotor` and `bearing_journal_rotor`:
/// neither `Hht` nor `EulerImplicitLinearized` should inject an `O(1/dt)` step-1 angular acceleration
/// spike exceeding `1e-5 rad/s²` (the physical value is 0; observed at most 1.8e-6) when the rotor initial angular velocity already matches the drive speed.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn speed_motor_startup_smoothness_bearings() {
    for &(id, expected_omega) in &[("bearing_ball_rotor", 157.07963_f64), ("bearing_journal_rotor", 314.15927_f64)] {
        for integrator in [Integrator::Hht, Integrator::EulerImplicitLinearized] {
            let mut p = demo_id(id);
            p.study.integrator = integrator;
            // Shorten t_end slightly to keep the startup + settling check fast while covering initial transient.
            p.study.t_end = p.study.t_end.min(0.15);
            let r = run(&p, 0);
            let label = format!("{id}/{integrator:?}");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);

            let alpha_x = channel(&r, "Rotor", "angular acceleration x");
            let peak_alpha = max_abs(&alpha_x);
            // The rotor starts at the prescribed speed, so the physical acceleration is 0 (header estimate of any residual
            // torque: < 4 rad/s^2). Observed 3.0e-8 .. 1.8e-6 rad/s^2 (round-off of the constraint solve); the bound 1e-5
            // is 5x the largest, and about 1e8 below an O(1/dt) step-1 spike.
            measure(&format!("startup_peak_alpha_{id}_{integrator:?}"), peak_alpha, 0.0);
            assert!(
                peak_alpha < 1.0e-5,
                "{label}: startup angular acceleration |alpha_x|_max = {peak_alpha:.3e} rad/s² exceeds 1e-5 rad/s²"
            );

            let omega_end = last(&r, "Rotor", "angular velocity x");
            assert!(
                rel(omega_end, expected_omega) < 1e-2,
                "{label}: final angular speed {omega_end:.4} rad/s vs prescribed {expected_omega:.4} rad/s"
            );
        }
    }
}

/// DAE-safe `Newmark` and `Hht` stability on constrained multibody mechanisms:
/// runs must remain finite, pass `audit_case` with `AuditStatus::Pass`, and keep accelerations bounded.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn dae_safe_newmark_and_hht_mechanisms() {
    let ids = ["double_pendulum", "rev_sph", "ujoint", "robot_scara", "lock_links", "joints_pendulum_screw_spline"];

    for id in ids {
        // Peak of every acceleration channel for Newmark (first) and Hht (second); the two integrate the same
        // dynamics, so the peaks agree up to the high-frequency damping of Hht.
        let mut peaks: std::collections::BTreeMap<String, [f64; 2]> = std::collections::BTreeMap::new();
        for (k, integrator) in [Integrator::Newmark, Integrator::Hht].into_iter().enumerate() {
            let mut p = demo_id(id);
            p.study.integrator = integrator;
            // Bound run duration to <= 1.0 s so all 12 mechanism solves stay well within 1 minute.
            if p.study.t_end > 1.0 {
                p.study.t_end = 1.0;
            }
            if p.study.out_dt > p.study.t_end {
                p.study.out_dt = p.study.t_end * 0.1;
            }
            let r = run(&p, 0);
            let label = format!("{id}/{integrator:?}");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);

            // Check that every linear/angular acceleration channel remains bounded (no DAE index-3 blow-up).
            for (ch, series) in r.channels.iter().zip(&r.data) {
                if ch.unit == "m/s²" || ch.unit == "rad/s²" {
                    let peak = max_abs(series);
                    measure(&format!("dae_peak_{id}_{integrator:?}_{}_{}", ch.comp, ch.name.replace(' ', "_")), peak, f64::NAN);
                    // Observed peaks over all 12 solves: 80 (double_pendulum) .. 2131 (joints_pendulum_screw_spline) m/s^2 or
                    // rad/s^2; an index-3 blow-up grows as 1/dt^2 and exceeds the previous bound of 1e6, so 1e4 (5x the largest peak) still
                    // separates the two.
                    assert!(
                        peak < 1.0e4,
                        "{label}: unbounded acceleration in '{} | {}': peak {peak:.3e} {}",
                        ch.comp,
                        ch.name,
                        ch.unit
                    );
                    peaks.entry(format!("{} | {}", ch.comp, ch.name)).or_insert([0.0; 2])[k] = peak;
                }
            }
        }
        // Observed worst Newmark / Hht disagreement of a peak above 1e-3: 29 % (robot_scara, bead of the screw/spline
        // joint); the bound 40 % is 1.4x that.
        for (name, [pn, ph]) in &peaks {
            if pn.max(*ph) > 1.0e-3 {
                let d = (pn - ph).abs() / pn.max(*ph);
                assert!(d < 0.40, "{id}: Newmark peak {pn:.4e} vs Hht peak {ph:.4e} in '{name}' differ by {:.0} %", 100.0 * d);
            }
        }
    }
}

/// Explicit FEA diagonal-lumping stability sweep on `fea_explicit_bar_lumping`:
/// verifies `Leapfrog` and `EulerSemiImplicit` at safe (`2 µs`) and borderline (`3.8 µs < h/c = 4.82 µs`)
/// steps with Rayleigh `beta = 0`, plus validation warnings when explicit stability limits are violated.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn explicit_fea_lumping_stability_sweep() {
    let l = 1.0_f64;
    let h_sec = 0.05_f64;
    let p_load = 1.0e4_f64;
    let e_mod = 2.1e11_f64;
    let rho = 7800.0_f64;
    let c_wave = (e_mod / rho).sqrt(); // 5188.75 m/s
    let t_exact = 4.0 * l / c_wave; // 0.7709 ms
    let u_peak_exact = 2.0 * p_load * l / (e_mod * h_sec * h_sec); // 3.8095e-5 m

    // 1. Safe step (2 us = 0.415 * h/c), beta = 0, across Leapfrog and EulerSemiImplicit.
    for integrator in [Integrator::Leapfrog, Integrator::EulerSemiImplicit] {
        let mut p = demo_id("fea_explicit_bar_lumping");
        p.study.integrator = integrator;
        p.study.explicit_lumping = true;
        p.study.dt = 2.0e-6;
        p.study.out_dt = 5.0e-6;
        p.study.t_end = 2.4e-3; // > 3 full wave periods
        set_attr(&mut p, "fe_solid", "beta", n(0.0));

        let r = run(&p, 0);
        let label = format!("fea_explicit_bar_lumping/{integrator:?}/safe_dt");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let ux = channel(&r, "Bar", "tip mean displacement x");
        let u_max = ux.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let u_min = ux.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            rel(u_max, u_peak_exact) < 0.06,
            "{label}: peak tip displacement {u_max:.4e} m vs 2PL/(EA) = {u_peak_exact:.4e} m"
        );
        assert!(u_min > -0.15 * u_peak_exact, "{label}: unexpected negative overshoot u_min = {u_min:.4e} m");
        let per = period(&r.time, &ux, 0.2e-3);
        assert!(rel(per, t_exact) < 0.02, "{label}: measured wave period {:.4e} s vs 4L/c = {:.4e} s", per, t_exact);
    }

    // 2. Borderline step (3.8 us = 0.79 * h/c) with Leapfrog and beta = 0: must stay stable.
    {
        let mut p = demo_id("fea_explicit_bar_lumping");
        p.study.integrator = Integrator::Leapfrog;
        p.study.explicit_lumping = true;
        p.study.dt = 3.8e-6;
        p.study.out_dt = 7.6e-6;
        p.study.t_end = 1.6e-3;
        set_attr(&mut p, "fe_solid", "beta", n(0.0));

        let r = run(&p, 0);
        let label = "fea_explicit_bar_lumping/Leapfrog/borderline_dt";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);

        let ux = channel(&r, "Bar", "tip mean displacement x");
        let u_max = ux.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            rel(u_max, u_peak_exact) < 0.10,
            "{label}: peak tip displacement {u_max:.4e} m vs 2PL/(EA) = {u_peak_exact:.4e} m"
        );
    }

    // 3. Model-check guard: nonzero Rayleigh beta or dt > h/c must trigger explicit stability warnings.
    {
        let mut p_beta = demo_id("fea_explicit_bar_lumping");
        set_attr(&mut p_beta, "fe_solid", "beta", n(1.0e-4));
        let warns = validation_warning_texts(&p_beta);
        assert!(
            warns.iter().any(|w| w.contains("stiffness-proportional damping")),
            "expected explicit damping stability warning for beta=1e-4, got: {warns:?}"
        );

        let mut p_cfl = demo_id("fea_explicit_bar_lumping");
        p_cfl.study.dt = 6.0e-6; // above h/c = 4.82 us
        let warns_cfl = validation_warning_texts(&p_cfl);
        assert!(
            warns_cfl.iter().any(|w| w.contains("explicit stability limit")),
            "expected explicit CFL warning for dt=6e-6 s, got: {warns_cfl:?}"
        );
    }
}
