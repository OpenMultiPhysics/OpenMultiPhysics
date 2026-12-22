//! Validation test for `topopt_simp_2d` (2D Q4 SIMP compliance topology optimization component)
//! wired to `fe_solid` parts, `fixed_support`s, and `force` loads on the model map.
//!
//! References: Sigmund (2001); Andreassen et al. (2011); Lazarov & Sigmund (2011); Svanberg (1987).
//! Verifies:
//! - Case A: `"Connected Part (from map)"` on a wired 30x10 half-MBB `fe_solid` (`0.30 x 0.10 x 0.01 m`,
//!   `E = 200 GPa`, `nu = 0.30`) with `Symmetry_X` (`cx=true, cy=false, cz=true`), `Roller_Y`
//!   (`cx=false, cy=true, cz=true`), and `Tip_Load` (`[0, -1000, 0]` N): 0 validation issues,
//!   `cf < 0.35 * c0` (measured 0.194), `|vf - 0.50| < 1e-2`, and valid 2D physical density field in `[0, 1]`.
//! - Case B: `"Connected Part (from map)"` on a wired 24x12 cantilever `fe_solid` (`0.24 x 0.12 x 0.01 m`)
//!   with clamped left face and mid-height tip load (`Vf = 0.40`, MMA + Helmholtz PDE density filter):
//!   0 validation issues, `cf < 0.55 * c0`, and `|vf - 0.40| < 2e-2`.
//! - Case C: Unwired `topopt_simp_2d` (no connected `fe_solid`/`fe_shell`) produces a validation error.

use crate::common::measure;
use crate::support::{curve, metric, single_comp_project};
use omp::demos::{B, all_iface, b, ch, i, n, near_iface, plane_iface, solid_box_asset, v3};
use omp::model::{StudyKind, Value};
use omp::pde::rf_topopt_comps::{
    TOPOPT_CASES, TOPOPT_FILTERS, TOPOPT_SIMP_2D, TOPOPT_UPDATERS, defs, run_standalone, validate,
};

#[test]
fn topopt_simp_2d_mbb_and_cantilever() {
    // 1. Case A: Half-MBB beam driven directly from a wired fe_solid part on the model map
    //    (30x10 Q4, 0.30 x 0.10 x 0.01 m, E = 200 GPa, nu = 0.30, Vf = 0.50, OC + Cone density).
    let mut b_mbb = B::new("SIMP Half-MBB (from map)", "");
    let part_mbb =
        b_mbb.add("fe_solid", "MBB_Part", 180.0, 140.0, &[("E", n(200.0e9)), ("nu", n(0.30)), ("rho", n(7850.0))]);
    b_mbb.set_geom(
        part_mbb,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.30, 0.10, 0.01],
            vec![
                all_iface("design_domain"),
                plane_iface("symmetry_x", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("roller_y", [0.30, 0.0, 0.0]),
                near_iface("tip_load", [0.0, 0.10, 0.0]),
            ],
            0.02,
        ),
    );
    let sym_x =
        b_mbb.add("fixed_support", "Symmetry_X", 40.0, 100.0, &[("cx", b(true)), ("cy", b(false)), ("cz", b(true))]);
    let roller_y =
        b_mbb.add("fixed_support", "Roller_Y", 40.0, 180.0, &[("cx", b(false)), ("cy", b(true)), ("cz", b(true))]);
    let tip_load = b_mbb.add("force", "Tip_Load", 180.0, 40.0, &[("dir", v3(0.0, -1000.0, 0.0))]);
    let simp_mbb = b_mbb.add(
        TOPOPT_SIMP_2D,
        "MbbBeam",
        360.0,
        140.0,
        &[
            ("load_case", ch(TOPOPT_CASES[0])),
            ("nx", i(30)),
            ("ny", i(10)),
            ("vol_frac", n(0.50)),
            ("filter", ch(TOPOPT_FILTERS[0])),
            ("updater", ch(TOPOPT_UPDATERS[0])),
            ("max_iter", i(40)),
        ],
    );
    b_mbb.con(sym_x, "to", part_mbb, "symmetry_x");
    b_mbb.con(roller_y, "to", part_mbb, "roller_y");
    b_mbb.con(tip_load, "to", part_mbb, "tip_load");
    b_mbb.con(simp_mbb, "part", part_mbb, "design_domain");
    b_mbb.p.study.kind = StudyKind::Static;
    b_mbb.p.study.gravity = [0.0; 3];
    let p_mbb = b_mbb.p;

    let mut issues = Vec::new();
    validate(&p_mbb, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues on wired MBB, got {issues:?}");
    let proj_errs: Vec<String> =
        omp::validate::validate(&p_mbb).into_iter().filter(|iss| iss.error).map(|iss| iss.text(&p_mbb)).collect();
    assert!(proj_errs.is_empty(), "expected 0 project validation errors on wired MBB, got {proj_errs:?}");

    let r_mbb = run_standalone(&p_mbb, 0).expect("SIMP MBB run");
    let c_hist = curve(&r_mbb, "MbbBeam", "compliance");
    assert!(c_hist.x.len() >= 10, "expected >= 10 iterations, got {}", c_hist.x.len());

    let c0 = metric(&r_mbb, "MbbBeam", "initial compliance");
    let cf = metric(&r_mbb, "MbbBeam", "final compliance");
    let vf = metric(&r_mbb, "MbbBeam", "volume fraction");
    // Independent reference for the map-to-solver unit mapping: for square plane-stress Q4 elements the stiffness is
    // K = E t K_unit (independent of the element size), so the compliance scales as c = F^2 / (E t) * c_unit with the
    // dimensionless compliance c_unit of the unit problem (E = 1, t = 1, F = 1). The initial design is the uniform
    // density 0.50 (a Heaviside projection at eta = 0.5 and the normalised cone filter both leave it unchanged).
    let unit = omp::pde::topopt::TopOptProblem::mbb_beam_2d(30, 10, 0.50, 1.5);
    let (c0_unit, _) = omp::pde::topopt::eval_compliance_and_sensitivity(&unit, &vec![0.50; unit.n_elems()])
        .expect("unit MBB compliance");
    let c0_scaled = 1000.0_f64.powi(2) / (200.0e9 * 0.01) * c0_unit;
    measure("mbb_c0_vs_unit_scaling", c0, c0_scaled);
    assert!((c0 / c0_scaled - 1.0).abs() < 1e-9, "initial compliance {c0:.6e} vs F^2/(E t) c_unit = {c0_scaled:.6e}");
    measure("mbb_cf_over_c0", cf / c0, 0.35);
    // Observed final / initial compliance 0.194 (bound 0.35).
    assert!(cf < 0.35 * c0, "MBB compliance did not drop sufficiently: {c0:.4e} -> {cf:.4e}");
    assert!((vf - 0.50).abs() < 1e-2, "MBB volume fraction {vf:.5} != 0.50");

    // 2D density field checks
    let fld = r_mbb
        .pde_fields
        .iter()
        .find(|f| f.comp == "MbbBeam" && f.field == "2D density field")
        .expect("2D density field missing");
    assert_eq!(fld.tris.len(), 2 * 30 * 10);
    assert!(
        fld.frames[0].values.iter().all(|&v| v.is_finite() && (v as f64) >= -1e-6 && (v as f64) <= 1.0 + 1e-6),
        "density field values must lie in [0, 1]"
    );

    // 2. Case B: Cantilever bracket driven from a wired fe_solid part on the model map
    //    (24x12 Q4, 0.24 x 0.12 x 0.01 m, clamped left face + mid-height tip load,
    //    Vf = 0.40, MMA + Helmholtz PDE density filter).
    let mut b_cant = B::new("SIMP Cantilever (from map)", "");
    let part_cant = b_cant.add(
        "fe_solid",
        "Cantilever_Part",
        180.0,
        140.0,
        &[("E", n(200.0e9)), ("nu", n(0.30)), ("rho", n(7850.0))],
    );
    b_cant.set_geom(
        part_cant,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.24, 0.12, 0.01],
            vec![
                all_iface("design_domain"),
                plane_iface("clamp_left", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("tip_load", [0.24, 0.06, 0.0]),
            ],
            0.02,
        ),
    );
    let clamp_left =
        b_cant.add("fixed_support", "Clamp_Left", 40.0, 140.0, &[("cx", b(true)), ("cy", b(true)), ("cz", b(true))]);
    let cant_load = b_cant.add("force", "Cantilever_Tip_Load", 180.0, 40.0, &[("dir", v3(0.0, -1000.0, 0.0))]);
    let simp_cant = b_cant.add(
        TOPOPT_SIMP_2D,
        "Cantilever",
        360.0,
        140.0,
        &[
            ("load_case", ch(TOPOPT_CASES[0])),
            ("nx", i(24)),
            ("ny", i(12)),
            ("vol_frac", n(0.40)),
            ("filter", ch(TOPOPT_FILTERS[2])),
            ("updater", ch(TOPOPT_UPDATERS[1])),
            ("max_iter", i(35)),
        ],
    );
    b_cant.con(clamp_left, "to", part_cant, "clamp_left");
    b_cant.con(cant_load, "to", part_cant, "tip_load");
    b_cant.con(simp_cant, "part", part_cant, "design_domain");
    b_cant.p.study.kind = StudyKind::Static;
    b_cant.p.study.gravity = [0.0; 3];
    let p_cant = b_cant.p;

    let mut issues_c = Vec::new();
    validate(&p_cant, &mut issues_c);
    assert!(issues_c.is_empty(), "Cantilever validation issues: {issues_c:?}");
    let proj_errs_c: Vec<String> =
        omp::validate::validate(&p_cant).into_iter().filter(|iss| iss.error).map(|iss| iss.text(&p_cant)).collect();
    assert!(proj_errs_c.is_empty(), "expected 0 project validation errors on wired Cantilever, got {proj_errs_c:?}");

    let r_cant = run_standalone(&p_cant, 0).expect("SIMP Cantilever MMA run");
    let c0_c = metric(&r_cant, "Cantilever", "initial compliance");
    let cf_c = metric(&r_cant, "Cantilever", "final compliance");
    let vf_c = metric(&r_cant, "Cantilever", "volume fraction");
    assert!(cf_c < 0.55 * c0_c, "Cantilever compliance reduction insufficient: {c0_c:.4e} -> {cf_c:.4e}");
    assert!((vf_c - 0.40).abs() < 2e-2, "Cantilever volume fraction {vf_c:.5} != 0.40");

    // 3. Case C: Unwired topopt_simp_2d (no connected fe_solid/fe_shell) must fail validation.
    let comp_defs = defs();
    let p_unwired = single_comp_project(
        &comp_defs,
        TOPOPT_SIMP_2D,
        "UnwiredSimp",
        &[("load_case", Value::Choice(TOPOPT_CASES[0].into()))],
    );
    let mut issues_u = Vec::new();
    validate(&p_unwired, &mut issues_u);
    assert!(
        issues_u.iter().any(|iss| iss.error && iss.msg.contains("not connected")),
        "expected validation error for unwired topopt_simp_2d, got {issues_u:?}"
    );
}
