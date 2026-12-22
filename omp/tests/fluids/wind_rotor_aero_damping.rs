//! Lumped aerodynamic wind rotor (`wind_rotor`, module `omp::aero`) validation:
//!
//! 1. **Constant wind and rotor speed**: matches closed-form Heier/Slootweg $C_p(\lambda,\beta)$,
//!    actuator-disk/Glauert $C_t(\lambda,\beta)$, rotor power $P = \frac{1}{2}\rho A C_p v_w^3$,
//!    aerodynamic torque $T_{\text{aero}} = P/\omega$ against a Chrono shaft (`motor_speed`
//!    balances $-T_{\text{aero}}$), and aerodynamic thrust $F_T = \frac{1}{2}\rho A C_t v_w^2$, plus
//!    lookup-table $C_p(\lambda), C_t(\lambda)$ mode and positive pitch $\beta$ sensitivity. $C_p$ is compared with the
//!    published Heier/Slootweg expression written out in this file; the thrust coefficient is a smooth momentum-theory
//!    fit of the component (no published coefficient set), so it is only bounded here (0 < $C_t$ <= 1 and
//!    $C_p$ below the actuator-disk limit for that $C_t$) and the thrust, torque and power channels are checked
//!    against the component's own $C_t$, $C_p$ (plumbing check).
//! 2. **Two-way nacelle aerodynamic damping and step-halving convergence**: a rigid nacelle mass
//!    translating on a 1-DOF spring-rail (zero structural damping, $c = 0$) sees $v_{\text{rel}} = v_w - v_{\text{nac}}$,
//!    generating aerodynamic damping $\partial F_T / \partial v_{\text{nac}} < 0$ that reduces
//!    oscillation energy in exact agreement with integrated fluctuating thrust work, and converges
//!    cleanly under step halving ($\Delta t = 4, 2, 1\;\mathrm{ms}$).

use crate::common::*;
use omp::aero::{cp_ct_heier_slootweg, eval_wind_rotor};
use std::f64::consts::PI;

/// Heier (1998) / Slootweg et al. (2003, IEEE Trans. Power Syst. 18(1):144-151) power coefficient, written out here
/// from the published coefficients (independent of `omp::aero`):
///   Cp = c1 (c2/λi − c3 β − c4) exp(−c5/λi) + c6 λ,   1/λi = 1/(λ + 0.08 β) − 0.035/(β³ + 1),
///   c1 = 0.5176, c2 = 116, c3 = 0.4, c4 = 5, c5 = 21, c6 = 0.0068 (β in degrees).
fn heier_slootweg_cp(lam: f64, beta_deg: f64) -> f64 {
    let inv_li = 1.0 / (lam + 0.08 * beta_deg) - 0.035 / (beta_deg.powi(3) + 1.0);
    0.5176 * (116.0 * inv_li - 0.4 * beta_deg - 5.0) * (-21.0 * inv_li).exp() + 0.0068 * lam
}

/// Cp bound of 1-D momentum (actuator-disk) theory for a given thrust coefficient: with Ct = 4a(1 − a) the power
/// extracted by the disk is Ct (1 − a) v³ ρ A / 2, and rotor losses (wake rotation, drag) can only reduce it.
fn cp_disk_bound(ct: f64) -> f64 {
    let a = 0.5 * (1.0 - (1.0 - ct).sqrt());
    ct * (1.0 - a)
}

const WIND_LUT: (&str, &str, &str) = ("wind_rotor", "cp_model", "Lookup tables Cp(λ), Ct(λ)");

#[test]
fn wind_rotor_steady_power_torque_and_pitch_sensitivity() {
    let (r, rho, vw, w) = (40.0_f64, 1.225_f64, 10.0_f64, 2.0_f64);
    let area = PI * r * r;
    let lam = w * r / vw;
    let (cp_ex, ct_ex) = cp_ct_heier_slootweg(lam, 0.0);
    // The Cp curve against the published Heier / Slootweg expression (written out above). Hand evaluation (python,
    // double precision) at the test points: Cp(8, 0°) = 0.479780, Cp(8, 12°) = 0.210641, Cp(6, 0°) = 0.375674,
    // Cp(10, 0°) = 0.403750 (the curve peaks near Cp ≈ 0.48 at λ ≈ 8, below the Betz limit 16/27 = 0.5926).
    assert!((lam - 8.0).abs() < 1e-12, "test point must be λ = 8, got {lam}");
    for (l, beta, cp_hand) in [(8.0, 0.0, 0.479780), (8.0, 12.0, 0.210641), (6.0, 0.0, 0.375674), (10.0, 0.0, 0.403750)] {
        let cp_pub = heier_slootweg_cp(l, beta);
        assert!((cp_pub - cp_hand).abs() < 1e-6, "local Heier Cp({l}, {beta}°) = {cp_pub} vs hand value {cp_hand}");
        let (cp_model, ct_model) = cp_ct_heier_slootweg(l, beta);
        assert!(
            (cp_model - cp_pub).abs() < 1e-9,
            "cp_ct_heier_slootweg Cp({l}, {beta}°) = {cp_model} vs published Heier/Slootweg {cp_pub}"
        );
        // the thrust law is a smooth momentum-theory fit: it must stay below the disk limit and keep Cp physical
        assert!(ct_model > 0.0 && ct_model <= 1.0, "Ct({l}, {beta}°) = {ct_model} outside the momentum-theory range");
        assert!(
            cp_model <= cp_disk_bound(ct_model) + 1e-9,
            "Cp({l}, {beta}°) = {cp_model} exceeds the actuator-disk bound {} at Ct = {ct_model}",
            cp_disk_bound(ct_model)
        );
    }
    let p_ex = 0.5 * rho * area * cp_ex * vw.powi(3);
    let t_ex = p_ex / w;
    let ft_ex = 0.5 * rho * area * ct_ex * vw * vw;

    let build_steady = |pitch_deg: f64, use_lut: bool| -> Project {
        let mut b = B::new("Wind rotor steady", "");
        let sh = b.add("shaft", "RotorShaft", 120.0, 0.0, &[("inertia", n(500.0)), ("speed0", n(w))]);
        let drive = b.add("motor_speed", "Drive", 260.0, 0.0, &[("speed", f(FnSpec::Const { v: w }))]);
        let mut prms = vec![
            ("radius", n(r)),
            ("rho", n(rho)),
            ("wind_speed", f(FnSpec::Const { v: vw })),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("pitch", n(pitch_deg)),
        ];
        if use_lut {
            prms.push((WIND_LUT.1, ch(WIND_LUT.2)));
            prms.push((
                "cp_table",
                f(FnSpec::Table { pts: vec![[0.0, 0.0], [4.0, 0.20], [8.0, 0.42], [12.0, 0.20]] }),
            ));
            prms.push((
                "ct_table",
                f(FnSpec::Table { pts: vec![[0.0, 0.1], [4.0, 0.50], [8.0, 0.80], [12.0, 0.90]] }),
            ));
        }
        let wr = b.add(WIND_LUT.0, "Turbine", 0.0, 0.0, &prms);
        b.con(wr, "shaft", sh, "shaft");
        b.con(drive, "out", sh, "shaft");
        let s = &mut b.p.study;
        s.kind = StudyKind::Transient;
        s.gravity = [0.0; 3];
        s.t_end = 0.2;
        s.dt = 0.005;
        s.out_dt = 0.01;
        b.p
    };

    let res0 = run(&build_steady(0.0, false), 0);
    assert!(rel(last(&res0, "Turbine", "tip speed ratio"), lam) < 1e-6);
    assert!(rel(last(&res0, "Turbine", "Cp"), cp_ex) < 1e-6);
    assert!(rel(last(&res0, "Turbine", "Ct"), ct_ex) < 1e-6);
    assert!(rel(last(&res0, "Turbine", "aerodynamic power"), p_ex) < 1e-3);
    assert!(rel(last(&res0, "Turbine", "aerodynamic torque"), t_ex) < 1e-3);
    assert!(rel(last(&res0, "Turbine", "aerodynamic thrust"), ft_ex) < 1e-3);
    // Generator speed motor absorbs positive +T_aero by applying equal and opposite -T_aero on shaft
    let motor_tq = last(&res0, "Drive", "motor torque");
    assert!(
        rel(motor_tq, -t_ex) < 5e-3,
        "motor torque {motor_tq:.2} N·m vs -T_aero = {:.2} N·m",
        -t_ex
    );

    // Pitching blades to β = 12 deg lowers Cp and Ct cleanly
    let res_p = run(&build_steady(12.0, false), 0);
    let (cp_p, ct_p) = cp_ct_heier_slootweg(lam, 12.0);
    assert!(rel(last(&res_p, "Turbine", "Cp"), cp_p) < 1e-6);
    assert!(last(&res_p, "Turbine", "aerodynamic power") < 0.7 * p_ex);
    assert!(last(&res_p, "Turbine", "aerodynamic thrust") < ft_ex);
    assert!(cp_p < cp_ex && ct_p < ct_ex);

    // Lookup-table mode reproduces exact tabulated Cp(8) = 0.42, Ct(8) = 0.80
    let res_lut = run(&build_steady(0.0, true), 0);
    let p_lut = 0.5 * rho * area * 0.42 * vw.powi(3);
    assert!(rel(last(&res_lut, "Turbine", "Cp"), 0.42) < 1e-6);
    assert!(rel(last(&res_lut, "Turbine", "Ct"), 0.80) < 1e-6);
    assert!(rel(last(&res_lut, "Turbine", "aerodynamic power"), p_lut) < 1e-3);
}

#[test]
fn wind_rotor_nacelle_aerodynamic_damping_and_step_halving() {
    let (r, rho, vw, w0) = (25.0_f64, 1.225_f64, 12.0_f64, 2.5_f64);
    let (mass, k_spr, x0, v0) = (5000.0_f64, 2.0e5_f64, 1.0_f64, 2.0_f64);

    let run_nacelle = |dt: f64| -> CaseResult {
        let mut b = B::new("Wind rotor nacelle damping", "");
        let gnd = b.add("ground", "Ground", 0.0, 0.0, &[]);
        let nac = b.add(
            "body",
            "Nacelle",
            150.0,
            0.0,
            &[
                ("mass_mode", ch("Given mass (scaled inertia)")),
                ("mass", n(mass)),
                ("pos", v3(x0, 0.0, 0.0)),
                ("vel", v3(v0, 0.0, 0.0)),
            ],
        );
        let rail = b.add("prismatic", "TowerGuide", 150.0, 120.0, &[("axis", v3(1.0, 0.0, 0.0))]);
        b.con(rail, "A", nac, "frame");
        b.con(rail, "B", gnd, "frame");
        // Zero structural damping (c = 0.0): all decay comes strictly from aerodynamic thrust feedback
        let spr = b.add(
            "tsda",
            "TowerSpring",
            0.0,
            120.0,
            &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(x0, 0.0, 0.0)), ("k", n(k_spr)), ("c", n(0.0)), ("l0", n(x0))],
        );
        b.con(spr, "A", gnd, "frame");
        b.con(spr, "B", nac, "frame");

        let wr = b.add(
            "wind_rotor",
            "Turbine",
            300.0,
            0.0,
            &[
                ("radius", n(r)),
                ("rho", n(rho)),
                ("wind_speed", f(FnSpec::Const { v: vw })),
                ("axis", v3(1.0, 0.0, 0.0)),
                ("omega0", n(w0)),
            ],
        );
        b.con(wr, "nacelle", nac, "frame");

        let s = &mut b.p.study;
        s.kind = StudyKind::Transient;
        s.gravity = [0.0; 3];
        s.t_end = 2.0;
        s.dt = dt;
        s.out_dt = 0.01;
        s.integrator = Integrator::Hht;
        run(&b.p, 0)
    };

    let res_f = run_nacelle(1e-3);
    let t = &res_f.time;
    let x = channel(&res_f, "Nacelle", "position x");
    let vx = channel(&res_f, "Nacelle", "velocity x");
    let vrel = channel(&res_f, "Turbine", "relative wind speed");
    let ft = channel(&res_f, "Turbine", "aerodynamic thrust");

    // 1. Exact relative wind & thrust feedback across the whole motion
    for k in 1..t.len() {
        close(vrel[k], vw - vx[k], 1e-4, "relative wind speed");
        let ev = eval_wind_rotor(r, rho, vw, vx[k], w0, 0.0, 0.0, 0.1, None, None);
        assert!(rel(ft[k], ev.thrust) < 5e-4, "t={}: F_T {} vs {}", t[k], ft[k], ev.thrust);
    }

    // 2. Aerodynamic damping reduces thrust at positive downwind speed and lowers peak oscillation speed
    let (mut i_min, mut i_max) = (1usize, 1usize);
    for i in 1..vx.len() {
        if vx[i] < vx[i_min] {
            i_min = i;
        }
        if vx[i] > vx[i_max] {
            i_max = i;
        }
    }
    assert!(
        ft[i_max] < ft[i_min],
        "thrust must decrease when moving downwind: F(v_max)={:.1} >= F(v_min)={:.1}",
        ft[i_max],
        ft[i_min]
    );
    let n_mid = t.len() / 2;
    let v_amp_early = vx[..n_mid].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let v_amp_late = vx[n_mid..].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        v_amp_late < 0.7 * v_amp_early,
        "aerodynamic damping must decay nacelle amplitude: early={v_amp_early:.3}, late={v_amp_late:.3}"
    );

    // 3. Work-energy balance of spring-mass + aero thrust force: E(t1) - E(0) = integral F_T * v_x dt
    let e_mech = |k: usize| -> f64 {
        let dx = x[k] - x0;
        0.5 * mass * vx[k] * vx[k] + 0.5 * k_spr * dx * dx
    };
    let mut w_aero = 0.0_f64;
    for k in 1..t.len() {
        let dt_k = t[k] - t[k - 1];
        w_aero += 0.5 * (ft[k - 1] * vx[k - 1] + ft[k] * vx[k]) * dt_k;
    }
    let de = e_mech(t.len() - 1) - e_mech(0);
    assert!(
        rel(de, w_aero) < 0.015,
        "work-energy balance: dE = {de:.1} J vs integral F_T*v dt = {w_aero:.1} J"
    );

    // 4. Step-halving convergence (dt = 4 ms -> 2 ms -> 1 ms)
    let res_c = run_nacelle(4e-3);
    let res_m = run_nacelle(2e-3);
    let xf = *x.last().unwrap();
    let xm = *channel(&res_m, "Nacelle", "position x").last().unwrap();
    let xc = *channel(&res_c, "Nacelle", "position x").last().unwrap();
    let e_cm = (xc - xm).abs();
    let e_mf = (xm - xf).abs();
    assert!(
        e_mf < e_cm && e_mf < 5e-4,
        "step halving did not converge: |x(4ms)-x(2ms)|={e_cm:.3e}, |x(2ms)-x(1ms)|={e_mf:.3e}"
    );
}
