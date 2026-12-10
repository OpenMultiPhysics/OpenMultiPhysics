//! Validation test for `soft_nitinol_stent` (superelastic Nitinol vascular stent radial deployment).
//!
//! References: Brinson (1993); Auricchio & Taylor (1997); Duerig, Pelton & Stockel (1999).
//! Verifies zero validation issues, exact Clausius–Clapeyron transformation plateau stresses
//! `sigma_s,AM = C_M*(T - M_s)` and `sigma_s,MA = C_A*(T - A_s)`, positive superelastic hysteresis
//! (`RRF > COF > 0` at deployed lumen diameter), nonzero martensite transformation, positive loop
//! dissipation, and full superelastic zero-force shape recovery at `T > A_f`.

use crate::support::{curve, metric, single_comp_project};
use omp::soft::cavity_link::{SOFT_NITINOL_STENT, defs, run_standalone, validate};
use omp::soft::nitinol::NitinolParams;

#[test]
fn soft_nitinol_stent_crimp_deploy_hysteresis() {
    let comp_defs = defs();
    let p = single_comp_project(&comp_defs, SOFT_NITINOL_STENT, "NiTiStent", &[]);
    let mut issues = Vec::new();
    validate(&p, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r = run_standalone(&p, 0).expect("Nitinol stent run");
    let rrf = curve(&r, "NiTiStent", "RRF radial force (crimp)");
    let cof = curve(&r, "NiTiStent", "COF radial force (deploy)");
    let p_cof = curve(&r, "NiTiStent", "COF radial pressure (deploy)");
    let xi = curve(&r, "NiTiStent", "outer fiber martensite fraction");
    let loop_c = curve(&r, "NiTiStent", "uniaxial stress-strain loop");
    assert_eq!(rrf.x.len(), 31);
    assert_eq!(cof.x.len(), 31);
    assert_eq!(p_cof.y.len(), 31);
    assert_eq!(xi.y.len(), 31);
    assert!(loop_c.x.len() > 20);

    // Exact Clausius-Clapeyron transformation plateau stress checks at 310.15 K
    let mat = NitinolParams::default();
    let sig_am_exact = mat.c_m_pa_per_k * (310.15 - mat.m_s_k);
    let sig_ma_exact = mat.c_a_pa_per_k * (310.15 - mat.a_s_k);
    let sig_am = metric(&r, "NiTiStent", "forward plateau stress");
    let sig_ma = metric(&r, "NiTiStent", "reverse plateau stress");
    assert!((sig_am - sig_am_exact).abs() / sig_am_exact < 1e-12, "sigma_s,AM {sig_am} != {sig_am_exact}");
    assert!((sig_ma - sig_ma_exact).abs() / sig_ma_exact < 1e-12, "sigma_s,MA {sig_ma} != {sig_ma_exact}");

    // Superelastic martensite transformation & positive RRF > COF hysteresis
    let xi_peak = metric(&r, "NiTiStent", "peak martensite fraction");
    let rrf_mid = metric(&r, "NiTiStent", "RRF at mid-diameter");
    let cof_mid = metric(&r, "NiTiStent", "COF at mid-diameter");
    let w_diss = metric(&r, "NiTiStent", "superelastic loop dissipation");
    assert!(xi_peak > 0.1, "expected martensite transformation during crimping, got xi_peak = {xi_peak}");
    assert!(cof_mid > 0.0 && rrf_mid > cof_mid, "expected RRF ({rrf_mid}) > COF ({cof_mid}) > 0");
    assert!(w_diss > 0.0, "superelastic loop dissipation must be strictly positive, got {w_diss}");

    // Complete superelastic shape recovery at D_nom (T = 310.15 K > A_f = 292 K)
    let f_recovered = *cof.y.last().unwrap();
    assert!(
        f_recovered.abs() < 1e-9,
        "stent must fully recover to zero force at D_nom above A_f, got {f_recovered} N"
    );
}
