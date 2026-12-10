//! L3 2.5D/3D chiplet packaging, Ott/Paul relative EMI ranking, optimization/UQ, `review_pcb`,
//! MCP tool dispatch, and PCB flagship demo validation checks.

use omp::pcb::board::{BBox2, BoardModel};
use omp::pcb::cavity::CavitySpec;
use omp::pcb::chiplet::{
    ThermalRcStage, TsvArraySpec, WarpageLayer, compute_multilayer_warpage, emi_ott_paul_estimate,
    emi_relative_improvement_db, evaluate_solder_fatigue, foster_to_cauer, foster_zth,
    homogenize_microbump_layer, homogenize_tsv_interposer, timoshenko_bilayer_curvature,
};
use omp::pcb::intent::{BoardType, DesignIntent};
use omp::pcb::optimize::{
    TraceFabSpec, generate_synthetic_dataset, optimize_decaps, optimize_key_part_placement,
    trace_fab_yield_mc,
};
use omp::pcb::si_pi::{PdnAcProblem, PdnDecap};
use omp::pcb::{EvalOptions, Fidelity, PcbCache, evaluate_pcb, review_pcb};
use serde_json::json;

#[test]
fn l3_timoshenko_warpage_tsv_homogenization_foster_cauer_and_emi_ranking() {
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
    let ub = homogenize_microbump_layer(40.0, 20.0, 58.0, 0.8, 45.0, 8.0, 22.0, 35.0);
    assert!(ub.k_z_w_mk > ub.k_xy_w_mk && ub.k_z_w_mk > 10.0);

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
    assert!(fat.steinberg_z_allow_mm > 0.0 && fat.steinberg_damage >= 0.0);

    // 5. Ott / Paul EMI relative ranking: halving hot-loop area & eliminating CM current reduces emissions > 6 dB.
    let bad = emi_ott_paul_estimate(100e6, 200.0, 0.3, 0.5, 2.0e-3, 3.0);
    let good = emi_ott_paul_estimate(100e6, 40.0, 0.3, 0.5, 0.2e-3, 3.0);
    let delta_db = emi_relative_improvement_db(&bad, &good);
    assert!(
        delta_db > 10.0,
        "expected >10 dB relative EMI improvement, got {delta_db:.2} dB (bad {:.1} vs good {:.1})",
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
    let freqs: Vec<f64> = (0..25)
        .map(|i| 1.0e5 * 10.0_f64.powf(3.0 * (i as f64) / 24.0))
        .collect();
    let dopt = optimize_decaps(&pdn, &freqs, 15, 10.0).expect("decap opt");
    assert!(
        dopt.optimized_peak_z_ohm < dopt.initial_peak_z_ohm,
        "decap opt should reduce peak Z: {:.4} -> {:.4} Ω",
        dopt.initial_peak_z_ohm,
        dopt.optimized_peak_z_ohm
    );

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
                !t.contains("multithreaded direct solver") && !t.contains("no compute device found")
            })
            .collect();
        assert!(
            issues.is_empty(),
            "demo '{id}' failed validation with errors/warnings: {issues:?}"
        );
    }
}
