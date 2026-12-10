//! L2 circuit-level SI & PI validation tests:
//! 1. Lossless Branin TDR exact reflection `Γ = (Z_L - Z_0) / (Z_L + Z_0)` and propagation delay
//!    `τ = length * √ε_eff / c`.
//! 2. Coupled-line lossless Branin NEXT vs Paul's weak-coupling closed form (< 1 %).
//! 3. Lossy RLGC channel + via π-model passivity (`|S_11|² + |S_21|² <= 1`), PRBS eye opening,
//!    and strict quarter-wave via-stub notch degradation near Nyquist.
//! 4. PDN multi-port impedance `Z(f)` + **exact AC adjoint** `∂|Z|/∂C_k` and `∂|Z|/∂L_k` verified
//!    against 4-point O(h⁴) central finite differences to `< 1e-6` relative error.

use omp::pcb::board::BBox2;
use omp::pcb::cavity::CavitySpec;
use omp::pcb::l0::{C0, coupled_line_crosstalk, diff_microstrip_kirschning_jansen};
use omp::pcb::si_pi::{
    PdnAcProblem, PdnDecap, ViaPiModel, evaluate_lossy_channel_eye, simulate_branin_tdr,
    simulate_coupled_branin, solve_pdn_ac_with_adjoint,
};

#[test]
fn l2_branin_tdr_reflection_and_delay_match_exact() {
    let z0 = 50.0;
    let r_load = 100.0;
    let len_m = 0.15;
    let eps_eff: f64 = 4.0;
    let tau_exact = len_m * eps_eff.sqrt() / C0; // 1.00069 ns
    let gamma_exact = (r_load - z0) / (r_load + z0); // +1/3

    let tdr = simulate_branin_tdr(
        z0,
        len_m,
        eps_eff,
        z0,
        r_load,
        2.0,
        50e-12,
        4.5 * tau_exact,
        5e-12,
    );
    assert!(
        (tdr.one_way_delay_s - tau_exact).abs() / tau_exact < 1e-6,
        "Branin delay {:.4e} s vs exact {:.4e} s",
        tdr.one_way_delay_s,
        tau_exact
    );
    assert!(
        (tdr.reflection_coeff - gamma_exact).abs() < 0.005,
        "Branin Γ_L = {:.5} vs exact {:.5}",
        tdr.reflection_coeff,
        gamma_exact
    );

    let tdr_open = simulate_branin_tdr(
        z0,
        len_m,
        eps_eff,
        z0,
        1.0e6,
        2.0,
        50e-12,
        4.0 * tau_exact,
        5e-12,
    );
    assert!(
        (tdr_open.reflection_coeff - 1.0).abs() < 0.005,
        "open-circuit Γ = {:.5} vs 1.0",
        tdr_open.reflection_coeff
    );
    let vf_max = tdr_open.v_far.iter().copied().fold(0.0_f64, f64::max);
    assert!((vf_max - 2.0).abs() < 0.02, "open far-end doubling {vf_max:.4} V vs 2.0 V");
}

#[test]
fn l2_coupled_branin_crosstalk_and_lossy_channel_eye_passivity() {
    // Weakly coupled microstrip pair: compare Branin transient NEXT against Paul closed form (< 1 %).
    let dp = diff_microstrip_kirschning_jansen(0.25, 0.35, 0.20, 0.035, 4.2, 1.0e9);
    let r_term = (dp.z_even_ohm * dp.z_odd_ohm).sqrt();
    let len_m = 0.06;
    let t_rise = 0.3e-9;
    let v_step = 2.0; // incident wave amplitude on matched aggressor = 1.0 V

    let sim = simulate_coupled_branin(
        dp.z_even_ohm,
        dp.eps_eff_even,
        dp.z_odd_ohm,
        dp.eps_eff_odd,
        len_m,
        r_term,
        v_step,
        t_rise,
        3.0e-9,
        5.0e-12,
    );
    let cf = coupled_line_crosstalk(&dp, len_m * 1e3, t_rise * 1e9);
    let rel_next = (sim.peak_next_v - cf.next_ratio).abs() / cf.next_ratio.max(1e-4);
    assert!(
        rel_next < 0.01,
        "Branin NEXT = {:.5} V vs closed-form {:.5} V ({:.2}%)",
        sim.peak_next_v,
        cf.next_ratio,
        100.0 * rel_next
    );
    assert!(sim.peak_fext_v > 0.0, "microstrip inhomogeneous dielectric produces non-zero FEXT");

    // Lossy 20 Gbps channel (f_nyq = 10 GHz) + via π-model: a 3.5 mm backplane stub has
    // quarter-wave notch f_stub = c / (4 * 3.5 mm * sqrt(4.2)) = 10.45 GHz right near Nyquist,
    // causing severe insertion-loss degradation (> 10 dB) while staying strictly passive.
    let via_clean = ViaPiModel {
        l_via_h: 0.8e-9,
        c_pad1_f: 0.25e-12,
        c_pad2_f: 0.25e-12,
        stub_length_m: 0.0,
        z0_stub_ohm: 50.0,
        eps_eff_stub: 4.2,
    };
    let via_stub = ViaPiModel {
        stub_length_m: 3.5e-3,
        ..via_clean
    };
    let eye_clean = evaluate_lossy_channel_eye(
        2.0,
        1.5e-4,
        330e-9,
        130e-12,
        0.015,
        0.10,
        Some(&via_clean),
        50.0,
        0.8,
        20.0,
        0.2,
    );
    let eye_stub = evaluate_lossy_channel_eye(
        2.0,
        1.5e-4,
        330e-9,
        130e-12,
        0.015,
        0.10,
        Some(&via_stub),
        50.0,
        0.8,
        20.0,
        0.2,
    );
    assert!(eye_clean.is_passive && eye_stub.is_passive, "lossy channel + via must be passive");
    assert!(eye_clean.eye_height_v > 0.3 && eye_clean.eye_width_ps > 20.0);
    assert!(
        eye_stub.s21_nyquist_db < eye_clean.s21_nyquist_db - 10.0,
        "3.5 mm stub at 10 GHz Nyquist must severely degrade S21: stub {:.2} dB vs clean {:.2} dB",
        eye_stub.s21_nyquist_db,
        eye_clean.s21_nyquist_db
    );
    assert!(
        eye_stub.eye_height_v < eye_clean.eye_height_v,
        "stub must close eye height: stub {:.3} V vs clean {:.3} V",
        eye_stub.eye_height_v,
        eye_clean.eye_height_v
    );
}

#[test]
fn l2_pdn_ac_adjoint_sensitivities_match_central_finite_differences() {
    let prob = PdnAcProblem {
        cavity: CavitySpec {
            bbox_mm: BBox2::new([0.0, 0.0], [80.0, 60.0]),
            d_mm: 0.20,
            eps_r: 4.2,
            tan_d: 0.018,
            conductivity_s_m: 5.8e7,
            cutouts_mm: vec![],
        },
        vrm_pos_mm: [12.0, 30.0],
        vrm_r_ohm: 0.010,
        vrm_l_h: 120.0e-9,
        load_pos_mm: [50.0, 30.0],
        z_target_ohm: 0.10,
        decaps: vec![
            PdnDecap {
                name: "C1".into(),
                pos_mm: [22.0, 30.0],
                c_f: 4.7e-6,
                esr_ohm: 0.012,
                esl_h: 1.2e-9,
                count: 1.0,
            },
            PdnDecap {
                name: "C2".into(),
                pos_mm: [44.0, 30.0],
                c_f: 220.0e-9,
                esr_ohm: 0.020,
                esl_h: 0.8e-9,
                count: 2.0,
            },
        ],
    };

    let freqs = [500.0e3, 3.0e6, 15.0e6, 60.0e6];
    let base = solve_pdn_ac_with_adjoint(&prob, &freqs).expect("PDN AC adjoint solve");

    // 4-point O(h^4) central finite-difference stencil `(-f(p+2h) + 8f(p+h) - 8f(p-h) + f(p-2h)) / (12h)`
    // avoids both O(h^2) truncation error and low-frequency roundoff cancellation on small ESL terms.
    let eval_z = |p: &PdnAcProblem| solve_pdn_ac_with_adjoint(p, &freqs).unwrap();
    for k in 0..prob.decaps.len() {
        let hc = prob.decaps[k].c_f * 1e-3;
        let p_c = |mult: f64| {
            let mut q = prob.clone();
            q.decaps[k].c_f += mult * hc;
            eval_z(&q)
        };
        let (cp2, cp1, cm1, cm2) = (p_c(2.0), p_c(1.0), p_c(-1.0), p_c(-2.0));

        // At 500 kHz, ωL ≪ 1/(ωC) so a 1% ESL step balances float64 cancellation vs O(h⁴) truncation.
        let hl = prob.decaps[k].esl_h * 1e-2;
        let p_l = |mult: f64| {
            let mut q = prob.clone();
            q.decaps[k].esl_h += mult * hl;
            eval_z(&q)
        };
        let (lp2, lp1, lm1, lm2) = (p_l(2.0), p_l(1.0), p_l(-1.0), p_l(-2.0));

        for (fi, &f) in freqs.iter().enumerate() {
            let adj_c = base.points[fi].dz_dc[k];
            let fd_c = (-cp2.points[fi].z_mag_ohm + 8.0 * cp1.points[fi].z_mag_ohm
                - 8.0 * cm1.points[fi].z_mag_ohm
                + cm2.points[fi].z_mag_ohm)
                / (12.0 * hc);
            let scale_c = fd_c.abs().max(1.0);
            assert!(
                (adj_c - fd_c).abs() / scale_c < 1e-6,
                "decap {k} f={:.2e} Hz ∂|Z|/∂C: adjoint={adj_c:.8e} vs FD={fd_c:.8e}",
                f
            );

            let adj_l = base.points[fi].dz_dl[k];
            let fd_l = (-lp2.points[fi].z_mag_ohm + 8.0 * lp1.points[fi].z_mag_ohm
                - 8.0 * lm1.points[fi].z_mag_ohm
                + lm2.points[fi].z_mag_ohm)
                / (12.0 * hl);
            let scale_l = fd_l.abs().max(1.0);
            assert!(
                (adj_l - fd_l).abs() / scale_l < 1e-6,
                "decap {k} f={:.2e} Hz ∂|Z|/∂L: adjoint={adj_l:.8e} vs FD={fd_l:.8e}",
                f
            );
        }
    }
}
