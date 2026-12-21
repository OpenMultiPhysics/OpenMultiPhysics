//! Validation of Gaussian/Nataf copula correlation & PSD repair, reliability/capability
//! statistics, streaming percentile bands, and surrogate-accelerated Monte Carlo UQ.
//!
//! References:
//! - Kruskal (1958) / Nataf (1962): Gaussian copula Spearman rank correlation rho_S = (6/pi) * arcsin(R_ij / 2).
//! - Clopper & Pearson (1934): exact binomial confidence bounds via regularized incomplete beta quantiles.
//! - Hasofer & Lind (1974): generalized reliability index beta = -Phi^{-1}(P_f).
//! - Hyndman & Fan (1996) Type-7 linear quantiles and standard Six Sigma C_p, C_pk definitions.
//! - Analytic thermal-electrical junction model: T_j = T_amb + I^2 * R * R_th.

use faer::Side;
use omp::model::StudyKind;
use omp::opt::copula::{GaussianCopula, beta_inc, norm_inv_cdf};
use omp::opt::engine::sample_copula;
use omp::opt::mc::{
    McSurrogate, PercentileBandAccumulator, compute_kpi_stats, pearson_r, reliability_stats, sample_correlated,
    spearman_rho,
};
use omp::opt::schema::{CorrelationSpec, Distribution, McOutputSpec, McSampler, SurrogateKind, UncertainVar};
use omp::run::{CaseResult, ChannelMeta};
use std::f64::consts::PI;

#[test]
fn gaussian_copula_correlation_and_psd_repair() {
    // 1. Valid correlated marginals (Normal + Uniform + LogNormal)
    let vars = vec![
        UncertainVar { param: "a".into(), unit: String::new(), dist: Distribution::Normal { mean: 10.0, std: 2.0 } },
        UncertainVar { param: "b".into(), unit: String::new(), dist: Distribution::Normal { mean: 0.0, std: 1.0 } },
        UncertainVar { param: "c".into(), unit: String::new(), dist: Distribution::Uniform { lo: 1.0, hi: 5.0 } },
    ];
    let pairs = vec![("a".into(), "b".into(), 0.7), ("a".into(), "c".into(), -0.4), ("b".into(), "c".into(), 0.25)];
    let corr_spec = CorrelationSpec { pairs };
    let (samples, warn) = sample_copula(&vars, &corr_spec, 2000, McSampler::Sobol, 42).unwrap();
    assert!(warn.is_none(), "unexpected PSD repair warning on valid matrix: {warn:?}");

    let col = |j: usize| -> Vec<f64> { samples.iter().map(|r| r[j]).collect() };
    let (xa, xb, xc) = (col(0), col(1), col(2));

    // For two Normal marginals, Gaussian copula target R_ab equals Pearson r_ab directly
    let r_ab = pearson_r(&xa, &xb);
    assert!((r_ab - 0.7).abs() < 0.03, "Normal-Normal Pearson r_ab = {r_ab:.4} vs target 0.7");

    // For general marginals, Gaussian copula Spearman rho_S = (6/pi) * arcsin(R_ij / 2) (Kruskal 1958)
    let spearman_from_gauss = |r: f64| (6.0 / PI) * (0.5 * r).asin();
    let rho_ab = spearman_rho(&xa, &xb);
    let rho_ac = spearman_rho(&xa, &xc);
    let rho_bc = spearman_rho(&xb, &xc);
    assert!(
        (rho_ab - spearman_from_gauss(0.7)).abs() < 0.03,
        "Spearman rho_ab = {rho_ab:.4} vs {:.4}",
        spearman_from_gauss(0.7)
    );
    assert!(
        (rho_ac - spearman_from_gauss(-0.4)).abs() < 0.03,
        "Spearman rho_ac = {rho_ac:.4} vs {:.4}",
        spearman_from_gauss(-0.4)
    );
    assert!(
        (rho_bc - spearman_from_gauss(0.25)).abs() < 0.03,
        "Spearman rho_bc = {rho_bc:.4} vs {:.4}",
        spearman_from_gauss(0.25)
    );

    // Also verify Nataf round-trip to_std_normal_from_physical(to_physical_from_unit(u)) == Phi^{-1}(u)
    let (cop, _) = GaussianCopula::new(&vars, &corr_spec).unwrap();
    let u_pt = [0.2, 0.85, 0.4];
    let x_pt = cop.to_physical_from_unit(&u_pt);
    let z_back = cop.to_std_normal_from_physical(&x_pt);
    for (j, &u) in u_pt.iter().enumerate() {
        assert!((z_back[j] - norm_inv_cdf(u)).abs() < 1e-10, "Nataf round-trip mismatch at dim {j}");
    }

    // 2. Non-PSD input matrix: R01 = 0.9, R02 = 0.9, R12 = -0.8 has min eigenvalue < 0
    let bad_spec = CorrelationSpec {
        pairs: vec![("a".into(), "b".into(), 0.9), ("a".into(), "c".into(), 0.9), ("b".into(), "c".into(), -0.8)],
    };
    let (repaired_cop, rep_warn) = GaussianCopula::new(&vars, &bad_spec).unwrap();
    assert!(rep_warn.is_some(), "expected PSD repair warning on non-PSD correlation matrix");
    assert!(
        repaired_cop.corr_matrix.llt(Side::Lower).is_ok(),
        "repaired correlation matrix must be Cholesky-factorizable"
    );
    for i in 0..3 {
        assert!((repaired_cop.corr_matrix[(i, i)] - 1.0).abs() < 1e-12, "diagonal must remain 1.0");
    }

    let rep_samples = sample_correlated(&repaired_cop, McSampler::Sobol, 2000, 42);
    let ra: Vec<f64> = rep_samples.iter().map(|r| r[0]).collect();
    let rb: Vec<f64> = rep_samples.iter().map(|r| r[1]).collect();
    let rc: Vec<f64> = rep_samples.iter().map(|r| r[2]).collect();
    let r_rep_ab = spearman_from_gauss(repaired_cop.corr_matrix[(0, 1)]);
    let r_rep_ac = spearman_from_gauss(repaired_cop.corr_matrix[(0, 2)]);
    let r_rep_bc = spearman_from_gauss(repaired_cop.corr_matrix[(1, 2)]);
    assert!((spearman_rho(&ra, &rb) - r_rep_ab).abs() < 0.03, "repaired rho_ab mismatch");
    assert!((spearman_rho(&ra, &rc) - r_rep_ac).abs() < 0.03, "repaired rho_ac mismatch");
    assert!((spearman_rho(&rb, &rc) - r_rep_bc).abs() < 0.03, "repaired rho_bc mismatch");
}

fn empty_case_result(time: Vec<f64>, channels: Vec<ChannelMeta>, data: Vec<Vec<f64>>) -> CaseResult {
    CaseResult {
        case: 0,
        case_name: "synthetic".into(),
        kind: StudyKind::Transient,
        channels,
        time,
        data,
        frames: vec![],
        modes: vec![],
        spectra: vec![],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 1.0,
        log: vec![],
        error: None,
        wall_time: 0.0,
        simulated_time: None,
        solver_wall_time: None,
        n_coords: (0, 0, 0),
        field_name: String::new(),
        harmonics: vec![],
        flow: None,
        flow_frames: vec![],
        audio: vec![],
        curves: vec![],
        pathways: vec![],
        circ: None,
        mech: None,
        therm: None,
        vehicles: vec![],
        cfd: None,
        nozzle_fields: vec![],
        pde_fields: vec![],
        mag: None,
        mag_3d: None,
        sensor_raw: vec![],
        stress_tensors: vec![],
        fe_volumes: vec![],
        fatigue_maps: vec![],
        audit: None,
        topopt: None,
        store: None,
        store_key: omp::run::StoreKey::fresh(),
        sections: Default::default(),
    }
}

#[test]
fn reliability_kpi_stats_and_percentile_bands() {
    // 1. Clopper-Pearson 95% CI and Hasofer-Lind reliability index
    let (pf, ci, beta) = reliability_stats(10, 1000);
    assert!((pf - 0.01).abs() < 1e-12, "pf = {pf}");
    assert!(ci[0] < pf && pf < ci[1], "CI {:?} must bracket pf = {pf}", ci);
    // Exact Clopper-Pearson condition: I_{lo}(k, n - k + 1) = 0.025, I_{hi}(k + 1, n - k) = 0.975
    assert!((beta_inc(10.0, 991.0, ci[0]) - 0.025).abs() < 1e-10, "lower CP quantile mismatch");
    assert!((beta_inc(11.0, 990.0, ci[1]) - 0.975).abs() < 1e-10, "upper CP quantile mismatch");
    assert!((beta - (-norm_inv_cdf(0.01))).abs() < 1e-10, "Hasofer-Lind beta = {beta}");

    // Zero-failure exact analytical upper bound: 1 - 0.025^(1/N)
    let (pf0, ci0, _) = reliability_stats(0, 100);
    let exact_hi0 = 1.0 - 0.025f64.powf(1.0 / 100.0);
    assert_eq!(pf0, 0.0);
    assert_eq!(ci0[0], 0.0);
    assert!((ci0[1] - exact_hi0).abs() < 1e-10, "zero-fail CP upper = {}, exact = {exact_hi0}", ci0[1]);

    // 2. compute_kpi_stats: exact quantiles and Cp / Cpk on Normal(100, 2) quantiles
    let n = 1000;
    let xs: Vec<Vec<f64>> = (0..n).map(|i| vec![(i as f64 + 0.5) / n as f64]).collect();
    let ys: Vec<f64> = xs.iter().map(|r| 100.0 + 2.0 * norm_inv_cdf(r[0])).collect();
    let spec =
        McOutputSpec { name: "Vout".into(), expr: "Vout".into(), unit: "V".into(), lsl: Some(94.0), usl: Some(103.0) };
    let stats = compute_kpi_stats(&spec, &xs, &ys, &["u".into()], None);
    assert_eq!(stats.n, n);
    assert!((stats.mean - 100.0).abs() < 1e-3, "mean = {}", stats.mean);
    assert!((stats.std - 2.0).abs() < 0.02, "std = {}", stats.std);
    assert!(
        stats.p1 <= stats.p5
            && stats.p5 <= stats.p25
            && stats.p25 <= stats.p50
            && stats.p50 <= stats.p75
            && stats.p75 <= stats.p95
            && stats.p95 <= stats.p99
    );
    // Cp = (103 - 94) / (6 * 2) = 0.75; Cpk = min((103 - 100)/(3*2), (100 - 94)/(3*2)) = 0.5
    assert!((stats.cp.unwrap() - 0.75).abs() < 0.01, "Cp = {:?}, expected 0.75", stats.cp);
    assert!((stats.cpk.unwrap() - 0.50).abs() < 0.01, "Cpk = {:?}, expected 0.50", stats.cpk);
    assert_eq!(stats.hist_counts.iter().sum::<usize>(), n);

    // 3. PercentileBandAccumulator: y_k(t) = k * t for k = 0..=20
    let mut acc = PercentileBandAccumulator::new("Probe.value".into());
    let grid = vec![0.0, 0.5, 1.0, 2.0];
    for k in 0..=20 {
        let vals: Vec<f64> = grid.iter().map(|&t| k as f64 * t).collect();
        let res = empty_case_result(
            grid.clone(),
            vec![ChannelMeta { comp: "Probe".into(), name: "value".into(), unit: "m".into() }],
            vec![vals],
        );
        acc.push(&res);
    }
    let band = acc.finish().expect("percentile band");
    assert_eq!(band.grid, grid);
    for i in 0..grid.len() {
        assert!(
            band.p5[i] <= band.p25[i]
                && band.p25[i] <= band.p50[i]
                && band.p50[i] <= band.p75[i]
                && band.p75[i] <= band.p95[i]
        );
    }
    // At t = 1.0 (index 2), values are 0..=20 so Type-7 quantiles are 1, 5, 10, 15, 19
    assert!((band.p5[2] - 1.0).abs() < 1e-12);
    assert!((band.p25[2] - 5.0).abs() < 1e-12);
    assert!((band.p50[2] - 10.0).abs() < 1e-12);
    assert!((band.p75[2] - 15.0).abs() < 1e-12);
    assert!((band.p95[2] - 19.0).abs() < 1e-12);
}

#[test]
fn surrogate_uq_matches_direct_mc_on_thermal_electrical_model() {
    // T_j = T_amb + I^2 * R * R_th; failure limit T_j > T_limit = 345 K
    let vars = vec![
        UncertainVar { param: "T_amb".into(), unit: "K".into(), dist: Distribution::Normal { mean: 300.0, std: 5.0 } },
        UncertainVar { param: "I".into(), unit: "A".into(), dist: Distribution::Uniform { lo: 1.5, hi: 2.5 } },
        UncertainVar { param: "R".into(), unit: "Ohm".into(), dist: Distribution::Normal { mean: 2.0, std: 0.1 } },
        UncertainVar { param: "R_th".into(), unit: "K/W".into(), dist: Distribution::Uniform { lo: 4.0, hi: 6.0 } },
    ];
    let eval_tj = |x: &[f64]| -> f64 { x[0] + x[1] * x[1] * x[2] * x[3] };
    let t_limit = 345.0;

    let (copula, _) = GaussianCopula::new(&vars, &CorrelationSpec::default()).unwrap();
    let n_mc = 4096;
    let x_mc = sample_correlated(&copula, McSampler::Sobol, n_mc, 101);
    let y_mc: Vec<f64> = x_mc.iter().map(|x| eval_tj(x)).collect();
    let spec = McOutputSpec { name: "Tj".into(), expr: "Tj".into(), unit: "K".into(), lsl: None, usl: Some(t_limit) };
    let mc_stats = compute_kpi_stats(&spec, &x_mc, &y_mc, &copula.var_names, None);
    let mc_fails = y_mc.iter().filter(|&&y| y > t_limit).count();
    let (pf_mc, pf_ci, _) = reliability_stats(mc_fails, n_mc);

    // Analytic mean: E[T_amb] + E[I^2]*E[R]*E[R_th]
    // E[I^2] = (1.5^2 + 1.5*2.5 + 2.5^2)/3 = (2.25 + 3.75 + 6.25)/3 = 12.25/3 = 4.083333...
    let exact_mean = 300.0 + (12.25 / 3.0) * 2.0 * 5.0;
    assert!((mc_stats.mean - exact_mean).abs() < 0.2, "MC mean {} vs analytic {exact_mean}", mc_stats.mean);

    // PCE degree-4 surrogate (exact polynomial degree of T_amb + I^2 * R * R_th) trained on 120 samples
    let x_train_pce = sample_correlated(&copula, McSampler::Sobol, 120, 7);
    let y_train_pce: Vec<f64> = x_train_pce.iter().map(|x| eval_tj(x)).collect();
    let (pce_surr, pce_diag) =
        McSurrogate::fit(SurrogateKind::Pce, &x_train_pce, &y_train_pce, &vars, &copula, 4, 7, "Tj").unwrap();
    assert!(pce_diag.q2_loo > 0.999, "PCE q2_loo = {}, expected > 0.999", pce_diag.q2_loo);

    let y_pce: Vec<f64> = x_mc.iter().map(|x| pce_surr.predict(x)).collect();
    let pce_stats = compute_kpi_stats(&spec, &x_mc, &y_pce, &copula.var_names, None);
    let pce_fails = y_pce.iter().filter(|&&y| y > t_limit).count();
    let (pf_pce, _, _) = reliability_stats(pce_fails, n_mc);
    assert!((pce_stats.p5 - mc_stats.p5).abs() < 0.05, "PCE p5 {} vs MC {}", pce_stats.p5, mc_stats.p5);
    assert!((pce_stats.p50 - mc_stats.p50).abs() < 0.05, "PCE p50 {} vs MC {}", pce_stats.p50, mc_stats.p50);
    assert!((pce_stats.p95 - mc_stats.p95).abs() < 0.05, "PCE p95 {} vs MC {}", pce_stats.p95, mc_stats.p95);
    assert!(
        pf_pce >= pf_ci[0] && pf_pce <= pf_ci[1],
        "PCE P_f = {pf_pce} outside direct MC 95% CI {pf_ci:?} (MC P_f = {pf_mc})"
    );

    // Matérn-5/2 GP surrogate trained on 80 Sobol samples
    let x_train_gp = sample_correlated(&copula, McSampler::Sobol, 80, 19);
    let y_train_gp: Vec<f64> = x_train_gp.iter().map(|x| eval_tj(x)).collect();
    let (gp_surr, gp_diag) =
        McSurrogate::fit(SurrogateKind::GpMatern52, &x_train_gp, &y_train_gp, &vars, &copula, 3, 19, "Tj").unwrap();
    assert!(gp_diag.q2_loo > 0.98, "GP q2_loo = {}, expected > 0.98", gp_diag.q2_loo);

    let y_gp: Vec<f64> = x_mc.iter().map(|x| gp_surr.predict(x)).collect();
    let gp_stats = compute_kpi_stats(&spec, &x_mc, &y_gp, &copula.var_names, None);
    let gp_fails = y_gp.iter().filter(|&&y| y > t_limit).count();
    let (pf_gp, _, _) = reliability_stats(gp_fails, n_mc);
    assert!((gp_stats.p5 - mc_stats.p5).abs() < 0.5, "GP p5 {} vs MC {}", gp_stats.p5, mc_stats.p5);
    assert!((gp_stats.p50 - mc_stats.p50).abs() < 0.5, "GP p50 {} vs MC {}", gp_stats.p50, mc_stats.p50);
    assert!((gp_stats.p95 - mc_stats.p95).abs() < 0.5, "GP p95 {} vs MC {}", gp_stats.p95, mc_stats.p95);
    assert!(
        pf_gp >= pf_ci[0] && pf_gp <= pf_ci[1],
        "GP P_f = {pf_gp} outside direct MC 95% CI {pf_ci:?} (MC P_f = {pf_mc})"
    );
}
