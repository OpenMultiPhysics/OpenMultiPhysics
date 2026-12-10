//! Validation test for `topopt_simp_2d` (2D Q4 SIMP compliance topology optimization component).
//!
//! References: Sigmund (2001); Andreassen et al. (2011); Lazarov & Sigmund (2011); Svanberg (1987).
//! Verifies zero validation issues, strict volume-fraction constraint satisfaction, > 50% compliance
//! reduction on both half-MBB (OC + cone filter) and cantilever (MMA + Helmholtz filter), and valid
//! 2D physical density field in [0, 1].

use crate::support::{curve, metric, single_comp_project};
use omp::model::Value;
use omp::pde::rf_topopt_comps::{
    TOPOPT_CASES, TOPOPT_FILTERS, TOPOPT_SIMP_2D, TOPOPT_UPDATERS, defs, run_standalone, validate,
};

#[test]
fn topopt_simp_2d_mbb_and_cantilever() {
    let comp_defs = defs();

    // 1. Default Half-MBB beam (30x10, Vf = 0.50, OC, Cone density)
    let p_mbb = single_comp_project(&comp_defs, TOPOPT_SIMP_2D, "MbbBeam", &[]);
    let mut issues = Vec::new();
    validate(&p_mbb, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_mbb = run_standalone(&p_mbb, 0).expect("SIMP MBB run");
    let c_hist = curve(&r_mbb, "MbbBeam", "compliance");
    assert!(c_hist.x.len() >= 10, "expected >= 10 iterations, got {}", c_hist.x.len());

    let c0 = metric(&r_mbb, "MbbBeam", "initial compliance");
    let cf = metric(&r_mbb, "MbbBeam", "final compliance");
    let vf = metric(&r_mbb, "MbbBeam", "volume fraction");
    assert!(cf < 0.55 * c0, "MBB compliance did not drop sufficiently: {c0:.4e} -> {cf:.4e}");
    assert!((vf - 0.50).abs() < 1e-2, "MBB volume fraction {vf:.5} != 0.50");

    // 2D density field checks
    let fld = r_mbb
        .fields
        .iter()
        .find(|f| f.comp == "MbbBeam" && f.name == "2D density field")
        .expect("2D density field missing");
    assert_eq!(fld.tris.len(), 2 * 30 * 10);
    assert!(
        fld.values[0].iter().all(|v| v[0].is_finite() && v[0] >= -1e-6 && v[0] <= 1.0 + 1e-6),
        "density field values must lie in [0, 1]"
    );

    // 2. Cantilever bracket (24x12, Vf = 0.40, MMA + Helmholtz PDE filter)
    let p_cant = single_comp_project(
        &comp_defs,
        TOPOPT_SIMP_2D,
        "Cantilever",
        &[
            ("load_case", Value::Choice(TOPOPT_CASES[1].into())),
            ("nx", Value::Int(24)),
            ("ny", Value::Int(12)),
            ("vol_frac", Value::Num(0.40)),
            ("filter", Value::Choice(TOPOPT_FILTERS[2].into())),
            ("updater", Value::Choice(TOPOPT_UPDATERS[1].into())),
            ("max_iter", Value::Int(35)),
        ],
    );
    let mut issues_c = Vec::new();
    validate(&p_cant, &mut issues_c);
    assert!(issues_c.is_empty(), "Cantilever validation issues: {issues_c:?}");

    let r_cant = run_standalone(&p_cant, 0).expect("SIMP Cantilever MMA run");
    let c0_c = metric(&r_cant, "Cantilever", "initial compliance");
    let cf_c = metric(&r_cant, "Cantilever", "final compliance");
    let vf_c = metric(&r_cant, "Cantilever", "volume fraction");
    assert!(cf_c < 0.55 * c0_c, "Cantilever compliance reduction insufficient: {c0_c:.4e} -> {cf_c:.4e}");
    assert!((vf_c - 0.40).abs() < 2e-2, "Cantilever volume fraction {vf_c:.5} != 0.40");
}
