//! 2.5D/3D chiplet packaging, Ott/Paul relative EMI ranking, optimization/UQ, `review_pcb`,
//! MCP tool dispatch, and PCB flagship demo validation checks.
//!
//! Closed-form references asserted (all evaluated in this file from the published formulas):
//! * TSV interposer (50 um pitch, 10 um Cu via, 0.5 um SiO2 liner, k = 385 / 1.4 / 148 W/(m K)): through-plane
//!   parallel rule `k_z = f_Cu k_Cu + f_ox k_ox + f_Si k_Si = 154.478 W/(m K)` with `f = pi r^2 / p^2`; in-plane
//!   conductivity from the composite-cylinder formula (Hasselman and Johnson 1987, perfect interface) for the coated
//!   via followed by the 2D Maxwell mixing rule in silicon: `k_xy = 139.000 W/(m K)`.
//! * Micro-bump layer (40 um pitch, 20 um solder 58 W/(m K) in 0.8 W/(m K) underfill): `f = 0.19635`,
//!   `k_z = 12.031`, `k_xy = 1.1778 W/(m K)` (same two rules).
//! * Solder fatigue at `dT = 55 K`, 12 cycles/day, `T_max = 95 C` for a reference of 3000 cycles at 165 K,
//!   24 cycles/day, 125 C: Coffin-Manson `N = 3000 (165/55)^2 = 27000`; Norris-Landzberg with the
//!   Pan et al. (2005) lead-free constants `n = 2.65`, `m = 0.136`, `E_a/k = 2185 K`:
//!   `N = 3000 (165/55)^2.65 (12/24)^0.136 exp(2185 (1/368.15 - 1/398.15)) = 78 482`.
//! * Ott/Paul screening (Paul, *Introduction to Electromagnetic Compatibility*): `E_DM = 1.316e-14 f^2 A I / r`,
//!   `E_CM = 1.257e-6 f L I_cm / r`, total `hypot` in dB uV/m. The common-mode term dominates both layouts, so the
//!   improvement is `20 log10(2e-3 / 0.2e-3) = 20 dB` minus the small differential-mode share: `19.949 dB`.
//! * Trace yield: nominal impedance from the Hammerstad-Jensen (1980) microstrip formulas (`51.56 Ohm` for
//!   0.36 / 0.20 / 0.035 mm, `eps_r = 4.2`); first-order propagation of the four fabrication sigmas gives
//!   `sigma_Z = 1.517 Ohm`, yield `98.8 %` and `C_pk = 0.755` for the `45..55 Ohm` window. With 400 samples the
//!   sampling scatter is `0.076 Ohm` on the mean (`sigma/sqrt(n)`), 3.5 % on sigma, 0.03 on `C_pk` and 0.55 % on
//!   the yield, which sets the bounds below (about four standard deviations).

use omp::pcb::board::{BBox2, BoardModel};
use omp::pcb::cavity::CavitySpec;
use omp::pcb::chiplet::{
    ThermalRcStage, TsvArraySpec, WarpageLayer, compute_multilayer_warpage, emi_ott_paul_estimate,
    emi_relative_improvement_db, evaluate_solder_fatigue, foster_to_cauer, foster_zth, homogenize_microbump_layer,
    homogenize_tsv_interposer, timoshenko_bilayer_curvature,
};
use omp::pcb::intent::{BoardType, DesignIntent};
use omp::pcb::optimize::{
    TraceFabSpec, generate_synthetic_dataset, optimize_decaps, optimize_key_part_placement, trace_fab_yield_mc,
};
use omp::pcb::si_pi::{PdnAcProblem, PdnDecap, solve_pdn_ac_with_adjoint};
use omp::pcb::{EvalOptions, Fidelity, PcbCache, evaluate_pcb, review_pcb};
use serde_json::json;
use std::f64::consts::{E, PI};

/// Hammerstad-Jensen (1980) static microstrip impedance with the finite-thickness correction; `w`, `h`, `t` in mm.
fn hj_microstrip_z0(w: f64, h: f64, t: f64, er: f64) -> f64 {
    let z01 = |u: f64| {
        let f = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
        376.730313 / (2.0 * PI) * (f / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln()
    };
    let (u, th) = (w / h, t / h);
    let s = (6.517 * u).sqrt();
    let coth = s.cosh() / s.sinh();
    let du1 = th / PI * (1.0 + 4.0 * E / (th * coth * coth)).ln();
    let dur = 0.5 * (1.0 + 1.0 / (er - 1.0).sqrt().cosh()) * du1;
    let (u1, ur) = (u + du1, u + dur);
    let a = 1.0
        + ((ur.powi(4) + (ur / 52.0).powi(2)) / (ur.powi(4) + 0.432)).ln() / 49.0
        + (1.0 + (ur / 18.1).powi(3)).ln() / 18.7;
    let b = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let ee0 = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / ur).powf(-a * b);
    let ee = ee0 * (z01(u1) / z01(ur)).powi(2);
    z01(ur) / ee.sqrt()
}

/// Two-dimensional Maxwell mixing rule for circular inclusions `k_i` (area fraction `f`) in a matrix `k_m`.
fn maxwell_2d(k_m: f64, k_i: f64, f: f64) -> f64 {
    k_m * ((k_i + k_m) + f * (k_i - k_m)) / ((k_i + k_m) - f * (k_i - k_m))
}

#[test]
fn timoshenko_warpage_tsv_homogenization_foster_cauer_and_emi_ranking() {
    // 1. Exact bilayer Timoshenko curvature check: Si die (0.2 mm) on organic substrate (0.8 mm), ΔT = -220 K.
    let layers = vec![
        WarpageLayer { name: "OrganicSub".into(), thickness_mm: 0.8, e_gpa: 24.0, nu: 0.25, cte_ppm_k: 16.0 },
        WarpageLayer { name: "SiDie".into(), thickness_mm: 0.2, e_gpa: 130.0, nu: 0.28, cte_ppm_k: 2.6 },
    ];
    let dt = -220.0;
    let warp = compute_multilayer_warpage(&layers, dt, 40.0).expect("warpage");
    let m1 = 24e9 / (1.0 - 0.25);
    let m2 = 130e9 / (1.0 - 0.28);
    let k_tim = timoshenko_bilayer_curvature(0.8e-3, m1, 16e-6, 0.2e-3, m2, 2.6e-6, dt);
    assert!(
        (warp.curvature_1_per_m - k_tim).abs() / k_tim.abs() < 1e-9,
        "multilayer curvature {:.6} vs exact Timoshenko {:.6}",
        warp.curvature_1_per_m,
        k_tim
    );
    // Symmetric stackup must have zero curvature.
    let sym_layers = vec![
        WarpageLayer { name: "CuBot".into(), thickness_mm: 0.035, e_gpa: 117.0, nu: 0.34, cte_ppm_k: 16.5 },
        WarpageLayer { name: "FR4".into(), thickness_mm: 1.50, e_gpa: 22.0, nu: 0.20, cte_ppm_k: 14.0 },
        WarpageLayer { name: "CuTop".into(), thickness_mm: 0.035, e_gpa: 117.0, nu: 0.34, cte_ppm_k: 16.5 },
    ];
    let sym_w = compute_multilayer_warpage(&sym_layers, dt, 100.0).expect("sym warpage");
    assert!(sym_w.warpage_um.abs() < 1e-9, "symmetric stackup warpage must vanish: {}", sym_w.warpage_um);

    // 2. Orthotropic TSV interposer & micro-bump homogenization.
    let tsv = homogenize_tsv_interposer(&TsvArraySpec::default());
    assert!(tsv.k_z_w_mk > 150.0 && tsv.k_z_w_mk > tsv.k_xy_w_mk, "Cu TSV boosts k_z > k_xy: {tsv:?}");
    let (pitch, r_cu, r_ox) = (50.0_f64, 5.0_f64, 5.5_f64);
    let (k_si, k_cu, k_ox) = (148.0, 385.0, 1.4);
    let f_cu = PI * r_cu * r_cu / (pitch * pitch);
    let f_tot = PI * r_ox * r_ox / (pitch * pitch);
    let kz_ref = f_cu * k_cu + (f_tot - f_cu) * k_ox + (1.0 - f_tot) * k_si;
    // Composite cylinder (Cu core in SiO2 shell) conductivity, then 2D Maxwell mixing in silicon.
    let g = (r_cu / r_ox).powi(2);
    let k_inc = k_ox * ((k_cu + k_ox) + g * (k_cu - k_ox)) / ((k_cu + k_ox) - g * (k_cu - k_ox));
    let kxy_ref = maxwell_2d(k_si, k_inc, f_tot);
    assert!((kz_ref - 154.478).abs() < 1e-3 && (kxy_ref - 139.000).abs() < 1e-3, "{kz_ref} {kxy_ref}");
    assert!((tsv.metal_fraction - f_cu).abs() < 1e-12, "Cu area fraction {} vs {f_cu}", tsv.metal_fraction);
    assert!(
        (tsv.k_z_w_mk - kz_ref).abs() < 1e-6 * kz_ref,
        "TSV k_z = {:.4} W/(m K) vs parallel rule {kz_ref:.4}",
        tsv.k_z_w_mk
    );
    assert!(
        (tsv.k_xy_w_mk - kxy_ref).abs() < 1e-6 * kxy_ref,
        "TSV k_xy = {:.4} W/(m K) vs coated-cylinder + Maxwell {kxy_ref:.4}",
        tsv.k_xy_w_mk
    );
    let ub = homogenize_microbump_layer(40.0, 20.0, 58.0, 0.8, 45.0, 8.0, 22.0, 35.0);
    assert!(ub.k_z_w_mk > ub.k_xy_w_mk && ub.k_z_w_mk > 10.0);
    let f_ub = PI * 10.0_f64.powi(2) / 40.0_f64.powi(2);
    let (ub_kz_ref, ub_kxy_ref) = (f_ub * 58.0 + (1.0 - f_ub) * 0.8, maxwell_2d(0.8, 58.0, f_ub));
    assert!((ub.metal_fraction - f_ub).abs() < 1e-12, "bump area fraction {} vs {f_ub}", ub.metal_fraction);
    assert!((ub.k_z_w_mk - ub_kz_ref).abs() < 1e-6 * ub_kz_ref, "bump k_z {} vs {ub_kz_ref}", ub.k_z_w_mk);
    assert!((ub.k_xy_w_mk - ub_kxy_ref).abs() < 1e-6 * ub_kxy_ref, "bump k_xy {} vs {ub_kxy_ref}", ub.k_xy_w_mk);

    // 3. Foster -> Cauer exact conversion: preserves ∑ R_i = R_th,DC identically!
    let foster = vec![
        ThermalRcStage { r_k_w: 0.25, c_j_k: 0.01 },
        ThermalRcStage { r_k_w: 0.60, c_j_k: 0.15 },
        ThermalRcStage { r_k_w: 1.15, c_j_k: 2.00 },
    ];
    let cauer = foster_to_cauer(&foster).expect("foster_to_cauer");
    assert_eq!(cauer.len(), 3);
    let r_foster_sum: f64 = foster.iter().map(|s| s.r_k_w).sum();
    let r_cauer_sum: f64 = cauer.iter().map(|s| s.r_k_w).sum();
    assert!(
        (r_foster_sum - r_cauer_sum).abs() < 1e-9,
        "Cauer DC thermal resistance {r_cauer_sum:.6} vs Foster {r_foster_sum:.6}"
    );
    assert!((foster_zth(&foster, 100.0) - r_foster_sum).abs() < 1e-6);

    // 4. Solder / micro-bump fatigue (via crate::life).
    let fat = evaluate_solder_fatigue(55.0, 95.0, 12.0, 120.0, 1.6, 15.0, 2.25, 180.0, 0.05, 3600.0);
    assert!(fat.cycles_coffin_manson > 10_000.0 && fat.cycles_norris_landzberg_sac > 10_000.0);
    let n_cm_ref = 3000.0 * (165.0_f64 / 55.0).powi(2);
    let n_nl_ref = 3000.0
        * (165.0_f64 / 55.0).powf(2.65)
        * (12.0_f64 / 24.0).powf(0.136)
        * (2185.0_f64 * (1.0 / 368.15 - 1.0 / 398.15)).exp();
    assert!(
        (fat.cycles_coffin_manson - n_cm_ref).abs() < 1e-9 * n_cm_ref,
        "Coffin-Manson cycles {} vs {n_cm_ref}",
        fat.cycles_coffin_manson
    );
    assert!(
        (fat.cycles_norris_landzberg_sac - n_nl_ref).abs() < 1e-9 * n_nl_ref,
        "Norris-Landzberg cycles {} vs {n_nl_ref}",
        fat.cycles_norris_landzberg_sac
    );
    assert!(fat.steinberg_z_allow_mm > 0.0 && fat.steinberg_damage >= 0.0);

    // 5. Ott / Paul EMI relative ranking: a 5x smaller hot-loop area and a 10x smaller common-mode current.
    let bad = emi_ott_paul_estimate(100e6, 200.0, 0.3, 0.5, 2.0e-3, 3.0);
    let good = emi_ott_paul_estimate(100e6, 40.0, 0.3, 0.5, 0.2e-3, 3.0);
    let delta_db = emi_relative_improvement_db(&bad, &good);
    let dbuv = |e: f64| 20.0 * (e * 1e6).log10();
    let field = |area_mm2: f64, i_cm: f64| {
        let e_dm = 1.316e-14 * (100e6_f64).powi(2) * (area_mm2 * 1e-6) * 0.3 / 3.0;
        let e_cm = 1.257e-6 * 100e6 * 0.5 * i_cm / 3.0;
        (dbuv(e_dm), dbuv(e_cm), dbuv(e_dm.hypot(e_cm)))
    };
    let (bad_ref, good_ref) = (field(200.0, 2.0e-3), field(40.0, 0.2e-3));
    for (got, want, label) in [
        (bad.e_dm_dbuv_m, bad_ref.0, "bad E_DM"),
        (bad.e_cm_dbuv_m, bad_ref.1, "bad E_CM"),
        (bad.e_total_dbuv_m, bad_ref.2, "bad total"),
        (good.e_dm_dbuv_m, good_ref.0, "good E_DM"),
        (good.e_cm_dbuv_m, good_ref.1, "good E_CM"),
        (good.e_total_dbuv_m, good_ref.2, "good total"),
    ] {
        assert!((got - want).abs() < 1e-6, "Ott/Paul {label}: {got:.4} dBuV/m vs {want:.4}");
    }
    assert!(
        (delta_db - 19.949).abs() < 2e-3 && (delta_db - (bad_ref.2 - good_ref.2)).abs() < 1e-9,
        "relative EMI improvement {delta_db:.4} dB vs closed form 19.949 dB (bad {:.2} vs good {:.2} dBuV/m)",
        bad.e_total_dbuv_m,
        good.e_total_dbuv_m
    );
    assert!(bad.disclaimer.contains("not a regulatory EMC compliance prediction"));
}

#[test]
fn optimization_uq_review_cache_and_mcp_tools() {
    // 1. AC-adjoint decap optimization reduces peak PDN Z(f).
    let pdn = PdnAcProblem {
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
        vrm_l_h: 150.0e-9,
        load_pos_mm: [48.0, 30.0],
        z_target_ohm: 0.15,
        decaps: vec![
            PdnDecap { name: "C1".into(), pos_mm: [24.0, 30.0], c_f: 100e-9, esr_ohm: 0.02, esl_h: 1.0e-9, count: 1.0 },
            PdnDecap { name: "C2".into(), pos_mm: [44.0, 30.0], c_f: 10e-9, esr_ohm: 0.04, esl_h: 0.8e-9, count: 1.0 },
        ],
    };
    let freqs: Vec<f64> = (0..25).map(|i| 1.0e5 * 10.0_f64.powf(3.0 * (i as f64) / 24.0)).collect();
    let dopt = optimize_decaps(&pdn, &freqs, 15, 10.0).expect("decap opt");
    assert!(
        dopt.optimized_peak_z_ohm < dopt.initial_peak_z_ohm,
        "decap opt should reduce peak Z: {:.4} -> {:.4} Ω",
        dopt.initial_peak_z_ohm,
        dopt.optimized_peak_z_ohm
    );
    // The reported peaks must be the real peaks of the networks: re-solve the base problem and the selected
    // decap set independently of the optimizer's bookkeeping (same deterministic sweep, so equal to 1e-9), and the
    // part count and target flag must follow from the selected set.
    let base_sweep = solve_pdn_ac_with_adjoint(&pdn, &freqs).expect("base sweep");
    let mut opt_problem = pdn.clone();
    opt_problem.decaps = dopt.selected_decaps.clone();
    let opt_sweep = solve_pdn_ac_with_adjoint(&opt_problem, &freqs).expect("optimized sweep");
    crate::common::measure("decap_initial_peak_z", dopt.initial_peak_z_ohm, base_sweep.peak_z_ohm);
    crate::common::measure("decap_optimized_peak_z", dopt.optimized_peak_z_ohm, opt_sweep.peak_z_ohm);
    crate::common::measure("decap_peak_ratio", dopt.optimized_peak_z_ohm / dopt.initial_peak_z_ohm, f64::NAN);
    assert!(
        (dopt.initial_peak_z_ohm - base_sweep.peak_z_ohm).abs() <= 1e-9 * base_sweep.peak_z_ohm,
        "reported initial peak {:.6} Ω vs re-solved {:.6} Ω",
        dopt.initial_peak_z_ohm,
        base_sweep.peak_z_ohm
    );
    assert!(
        (dopt.optimized_peak_z_ohm - opt_sweep.peak_z_ohm).abs() <= 1e-9 * opt_sweep.peak_z_ohm,
        "reported optimized peak {:.6} Ω vs re-solved {:.6} Ω",
        dopt.optimized_peak_z_ohm,
        opt_sweep.peak_z_ohm
    );
    assert_eq!(dopt.meets_target, opt_sweep.peak_z_ohm <= dopt.z_target_ohm, "target flag vs re-solved peak");
    // Regression guard next to the consistency checks above (observed ratio 0.548 with 15 iterations): the
    // optimizer must remove at least 35 % of the peak impedance of this two-decap problem.
    assert!(
        dopt.optimized_peak_z_ohm < 0.65 * dopt.initial_peak_z_ohm,
        "decap optimization ratio {:.3} (guard < 0.65)",
        dopt.optimized_peak_z_ohm / dopt.initial_peak_z_ohm
    );
    let n_parts: f64 = dopt.selected_decaps.iter().map(|d| d.count).sum();
    assert_eq!(dopt.total_part_count as f64, n_parts.round(), "part count vs selected decaps");

    // 2. Monte Carlo trace impedance yield & C_pk.
    let yld = trace_fab_yield_mc(
        &TraceFabSpec {
            width_mm: 0.36,
            gap_mm: None,
            height_mm: 0.20,
            thickness_mm: 0.035,
            eps_r: 4.2,
            target_z_ohm: 50.0,
            tol_pct: 10.0,
            sigma_w_mm: 0.008,
            sigma_h_mm: 0.008,
            sigma_t_mm: 0.002,
            sigma_er: 0.12,
        },
        400,
        1234,
    );
    assert!(yld.yield_pct > 90.0 && yld.c_pk > 0.6, "yield = {:.1}%, C_pk = {:.2}", yld.yield_pct, yld.c_pk);
    // Independent reference: Hammerstad-Jensen nominal and first-order propagation of the four sigmas.
    let x0 = [0.36_f64, 0.20, 0.035, 4.2];
    let sig = [0.008_f64, 0.008, 0.002, 0.12];
    let z_nom = hj_microstrip_z0(x0[0], x0[1], x0[2], x0[3]);
    let sigma_z = (0..4)
        .map(|i| {
            let (mut xp, mut xm) = (x0, x0);
            xp[i] += 1e-6;
            xm[i] -= 1e-6;
            let d =
                (hj_microstrip_z0(xp[0], xp[1], xp[2], xp[3]) - hj_microstrip_z0(xm[0], xm[1], xm[2], xm[3])) / 2e-6;
            (d * sig[i]).powi(2)
        })
        .sum::<f64>()
        .sqrt();
    let c_pk_ref = ((55.0 - z_nom) / (3.0 * sigma_z)).min((z_nom - 45.0) / (3.0 * sigma_z));
    assert!((yld.lsl_ohm - 45.0).abs() < 1e-9 && (yld.usl_ohm - 55.0).abs() < 1e-9, "limits {yld:?}");
    assert_eq!(yld.n_samples, 400);
    // Dispersion at 1 GHz changes the static value by about 1e-5 relative; 1e-3 covers the transcription.
    assert!(
        (yld.nominal_z_ohm - z_nom).abs() < 1e-3 * z_nom,
        "nominal Z = {:.3} Ohm vs Hammerstad-Jensen {z_nom:.3} Ohm",
        yld.nominal_z_ohm
    );
    // Sampling scatter at n = 400: mean sigma/sqrt(n) = 0.076 Ohm, sigma 3.5 %, C_pk about 0.03.
    assert!((yld.mean_z_ohm - z_nom).abs() < 0.4, "mean Z = {:.3} Ohm vs nominal {z_nom:.3}", yld.mean_z_ohm);
    assert!(
        (yld.std_z_ohm - sigma_z).abs() < 0.15 * sigma_z,
        "sigma Z = {:.3} Ohm vs first-order propagation {sigma_z:.3} Ohm",
        yld.std_z_ohm
    );
    let c_pk_def =
        ((55.0 - yld.mean_z_ohm) / (3.0 * yld.std_z_ohm)).min((yld.mean_z_ohm - 45.0) / (3.0 * yld.std_z_ohm));
    assert!((yld.c_pk - c_pk_def).abs() < 1e-9, "C_pk {} vs definition {c_pk_def}", yld.c_pk);
    assert!(
        (yld.c_pk - c_pk_ref).abs() < 0.15,
        "C_pk = {:.3} vs first-order estimate {c_pk_ref:.3} (+-0.15)",
        yld.c_pk
    );
    // Expected yield 98.8 %: 96 % is about four binomial standard deviations (0.55 %) below it.
    assert!(yld.yield_pct >= 96.0, "yield = {:.2} % (expected about 98.8 %)", yld.yield_pct);

    // 3. Staged placement Pareto front & synthetic labelled board generator.
    let board = BoardModel::sample_4layer_mixed_signal();
    let popt = optimize_key_part_placement(&board, 30, 7, 5.0);
    assert!(!popt.pareto_front.is_empty());

    let synth = generate_synthetic_dataset(8, 99);
    assert_eq!(synth.len(), 8);
    assert!(synth.iter().all(|s| s.z0_ohm > 20.0 && s.z_diff_ohm > 40.0));

    // 4. Incremental geometry-hash cache hit on repeated evaluate_pcb + severity-ranked review_pcb.
    let intent = DesignIntent::from_board_defaults(&board, BoardType::MixedSignal);
    let mut cache = PcbCache::new();
    let opts = EvalOptions { fidelity: Fidelity::L1, ..Default::default() };
    let e1 = evaluate_pcb(&board, &intent, &opts, &mut cache).expect("first eval");
    let e2 = evaluate_pcb(&board, &intent, &opts, &mut cache).expect("cached eval");
    assert_eq!(e1.cache_hits, 0);
    assert!(e2.cache_hits >= 3, "expected incremental cache hits on unchanged board, got {}", e2.cache_hits);

    let rev = review_pcb(&board, &intent, &opts, &mut cache).expect("review_pcb");
    let md = rev.to_markdown();
    assert!(md.contains("PCB Physics Review"));
    assert!(md.contains("not a regulatory EMC/safety certification"));

    // 5. MCP standalone tool workflow (`import_pcb` -> `evaluate_pcb` -> `pcb_kpis` -> `review_pcb` -> `explain_kpi`).
    let imp = omp::mcp::pcb::call_standalone("import_pcb", &json!({"preset": "sample_mixed_signal"}))
        .expect("import_pcb registered")
        .expect("import_pcb ok");
    assert!(imp.contains("MixedSignal_4L_Reference"));
    let ev = omp::mcp::pcb::call_standalone("evaluate_pcb", &json!({"fidelity": "L1"}))
        .expect("evaluate_pcb registered")
        .expect("evaluate_pcb ok");
    assert!(ev.contains("l1_xsec") && ev.contains("l1_thermal"));
    let exp = omp::mcp::pcb::call_standalone("explain_kpi", &json!({"kpi_id": "return_path_split"}))
        .expect("explain_kpi registered")
        .expect("explain_kpi ok");
    assert!(exp.contains("Paul"));
}

#[test]
fn flagship_pcb_demos_build_and_validate_cleanly() {
    for id in [
        "pcb_buck_hot_loop_thermal",
        "pcb_mixed_signal_fpga_adc_si_pi",
        "pcb_usb_diff_pair_plane_split",
        "pcb_chiplet_2p5d_tsv_thermal_warpage",
    ] {
        let d = crate::common::demos()
            .into_iter()
            .find(|d| d.id == id)
            .unwrap_or_else(|| panic!("PCB flagship demo '{id}' is not registered in omp::demos"));
        let p = (d.build)();
        let issues: Vec<_> = omp::subassembly::validate(&p)
            .into_iter()
            .filter(|i| {
                if i.error {
                    return true;
                }
                let t = i.text(&p);
                // the chiplet bilayer keeps a coarse Hexa 8 mesh on purpose: its locking deficit (-7 %)
                // is quantified by a mesh study in the description and allowed for in the expected values
                let locking = id == "pcb_chiplet_2p5d_tsv_thermal_warpage" && t.contains("parasitic bending");
                !locking && !t.contains("multithreaded direct solver") && !t.contains("no compute device found")
            })
            .collect();
        assert!(issues.is_empty(), "demo '{id}' failed validation with errors/warnings: {issues:?}");
    }
}
