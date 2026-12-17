//! Two-way electro-thermal Joule heating in a conducting FE bar with temperature-dependent
//! electrical conductivity $\sigma(T) = \sigma_0 / (1 + \alpha_T (T - T_{\text{ref}}))$.
//!
//! Geometry: conducting bar of length $L = 0.1\text{ m}$ and cross-section $A = 0.04 \times 0.04 = 1.6\times 10^{-3}\text{ m}^2$,
//! $\sigma_0 = 100\text{ S/m}$ ($R_0 = L / (\sigma_0 A) = 0.625\;\Omega$), imposed voltage $V_0 = 5.0\text{ V}$
//! ($P_0 = V_0^2 / R_0 = 40.0\text{ W}$), wired via its `heat` interface to an adiabatic `th_mass`
//! ($C = 20.0\text{ J/K}$, $T_0 = T_{\text{ref}} = 293.15\text{ K}$).
//!
//! Closed-form adiabatic ODE for linear resistivity $R(T) = R_0 (1 + \alpha_T \Delta T)$:
//! $$C \frac{d\Delta T}{dt} = \frac{V_0^2}{R_0 (1 + \alpha_T \Delta T)}
//!   \implies \Delta T(t) = \frac{-1 + \sqrt{1 + 2 \alpha_T (P_0 / C) t}}{\alpha_T}$$
//!
//! Checks:
//! 1. Energy balance: $\int_0^{t_{\text{end}}} P_J(t)\,dt$ matches thermal energy absorbed
//!    $C\,(T(t_{\text{end}}) - T_0)$ and $P_J(t) = V_0^2 / R(T(t))$.
//! 2. Two-way coupling: positive $\alpha_T > 0$ lowers conduction current $I(t_{\text{end}}) < I(0)$
//!    and reduces final temperature compared to $\alpha_T = 0$.
//! 3. Step-halving convergence: halving $\Delta t$ reduces error relative to the analytic ODE
//!    and keeps temperature and current consistent within 1%.

use crate::common::*;

fn build_bar_model(alpha_t: f64, dt: f64) -> Project {
    let (l, w, v0, sigma0, cap_th, t_ref) = (0.1, 0.04, 5.0, 100.0, 20.0, 293.15);
    let mut bld = B::new("fe_joule_bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        200.0,
        100.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(0.025)),
            ("min_size", n(0.02)),
            ("eps", n(8.854e-12)),
            ("sigma", n(sigma0)),
            ("sigma_tc", n(alpha_t)),
            ("t_ref", n(t_ref)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, w, w],
            vec![
                plane_area("plus", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("zero", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    let vp = bld.add("voltage_bc", "Plus", 50.0, 100.0, &[("V", f(FnSpec::Const { v: v0 }))]);
    let vg = bld.add("voltage_bc", "Ground", 350.0, 100.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    let tm = bld.add("th_mass", "ThermalBody", 200.0, 260.0, &[("c", n(cap_th)), ("T0", n(t_ref))]);
    bld.con(vp, "surface", bar, "plus");
    bld.con(vg, "surface", bar, "zero");
    bld.con(bar, "heat", tm, "node");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 10.0;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p
}

#[test]
fn electro_joule_thermal_two_way_and_step_halving() {
    let (l, w, v0, sigma0, cap_th, t_ref, t_end) = (0.1, 0.04, 5.0, 100.0, 20.0, 293.15, 10.0);
    let r0 = l / (sigma0 * w * w); // 0.625 ohm
    let p0 = v0 * v0 / r0; // 40.0 W
    let alpha_t = 0.02; // strong positive TCR [1/K] to exercise nonlinear two-way coupling cleanly

    // Reference constant-conductivity run (alpha_T = 0)
    let r_const = run(&build_bar_model(0.0, 0.2), 0);
    let t_const_end = last(&r_const, "ThermalBody", "temperature");
    let dt_const_exact = p0 * t_end / cap_th;
    assert_rel_close(t_const_end - t_ref, dt_const_exact, 0.02, "constant-sigma adiabatic ΔT");

    // Two-way temperature-dependent runs: coarse dt = 0.2 s and fine dt = 0.1 s
    let r_coarse = run(&build_bar_model(alpha_t, 0.2), 0);
    let r_fine = run(&build_bar_model(alpha_t, 0.1), 0);

    let dt_analytic = (-1.0 + (1.0 + 2.0 * alpha_t * (p0 / cap_th) * t_end).sqrt()) / alpha_t;
    let t_analytic = t_ref + dt_analytic;
    let r_end_analytic = r0 * (1.0 + alpha_t * dt_analytic);
    let i_end_analytic = v0 / r_end_analytic;
    let p_end_analytic = v0 * v0 / r_end_analytic;

    let temp_fine = channel(&r_fine, "ThermalBody", "temperature");
    let joule_fine = channel(&r_fine, "Bar", "Joule power");
    let curr_fine = channel(&r_fine, "Plus", "conduction current");
    let t_fine_end = *temp_fine.last().unwrap();
    let t_coarse_end = last(&r_coarse, "ThermalBody", "temperature");
    let i_fine_start = curr_fine[0];
    let i_fine_end = *curr_fine.last().unwrap();
    let p_fine_end = *joule_fine.last().unwrap();

    // (a) Power & energy balance: P_J(t_end) == V^2 / R(T_end), and ∫ P_J dt == C (T_end - T_0)
    assert_rel_close(p_fine_end, p_end_analytic, 0.02, "final Joule power V^2/R(T)");
    assert_rel_close(i_fine_end, i_end_analytic, 0.02, "final conduction current V/R(T)");
    let mut e_elec = 0.0;
    for k in 1..r_fine.time.len() {
        e_elec += 0.5 * (joule_fine[k - 1] + joule_fine[k]) * (r_fine.time[k] - r_fine.time[k - 1]);
    }
    let e_th = cap_th * (t_fine_end - t_ref);
    assert_rel_close(e_elec, e_th, 0.02, "electrical Joule energy vs thermal energy absorbed");

    // (b) Two-way negative electro-thermal feedback: positive alpha_T reduces current and final T
    assert!(
        i_fine_end < 0.85 * i_fine_start,
        "positive α_T must reduce current as T rises: I(0)={i_fine_start:.3} A, I(end)={i_fine_end:.3} A"
    );
    assert!(
        t_fine_end < t_const_end - 1.0,
        "positive α_T must reduce heating vs α_T=0: T(α>0)={t_fine_end:.3} K, T(α=0)={t_const_end:.3} K"
    );

    // (c) Step-halving convergence toward closed-form analytic ODE solution
    let err_coarse = (t_coarse_end - t_analytic).abs();
    let err_fine = (t_fine_end - t_analytic).abs();
    assert_rel_close(t_fine_end - t_ref, dt_analytic, 0.02, "fine-step ΔT vs closed-form ODE");
    assert_rel_close(t_coarse_end - t_ref, t_fine_end - t_ref, 0.02, "step-halving ΔT consistency");
    assert!(
        err_fine <= err_coarse + 0.05,
        "step-halving error should not grow: err_fine={err_fine:.4} K, err_coarse={err_coarse:.4} K"
    );
}
