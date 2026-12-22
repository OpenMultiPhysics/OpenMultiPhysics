//! Topology optimization perturbation, scaling-law, and parameter-sensitivity suite.
//!
//! Validates physical scaling laws, monotonicity under design-parameter perturbations,
//! conservation laws, Pareto trade-offs, multi-stage cascade sensitivity, and numerical edge
//! cases across all seven OpenMultiPhysics topology optimization examples and core solvers:
//!
//! 1. **2D SIMP compliance scaling & sensitivity (`simp_topopt_mbb_bracket`):**
//!    In linear elasticity $\mathbf{K}(\mathbf{x})\mathbf{u} = \mathbf{f}$ with
//!    $\mathbf{K} \propto E_0$ (and void floor $E_{\min} = 10^{-9} E_0$), compliance
//!    $C = \mathbf{f}^T \mathbf{K}^{-1} \mathbf{f} \propto \|\mathbf{f}\|^2 / E_0$.
//!    Therefore scaling $E_0 \mapsto 10 E_0$ scales $C$ by exact $0.1$ and scaling
//!    $F \mapsto 2 F$ scales $C$ by exact $4.0$ with invariant volume fraction $V_f$
//!    (Bendsøe & Sigmund 2003; Svanberg 1987). Raising $V_f$ expands the feasible design set,
//!    strictly reducing optimal compliance $C(0.30) > C(0.50) > C(0.70) > 0$.
//! 2. **Advanced 2D continuum solid & thermal sensitivity (`topopt_bracket_stress_am`):**
//!    Langelaar $45^\circ$ additive-manufacturing overhang filter (Langelaar 2016, 2017),
//!    $qp$-relaxed Kreisselmeier–Steinhauser von Mises stress limits (Le et al. 2010),
//!    RAMP/Pedersen fundamental eigenfrequency maximization (Pedersen 2000; Stolpe & Svanberg
//!    2001), and conductive thermal compliance / peak temperature monotonicity in $V_f$.
//! 3. **Compliant force-inverter sensitivity (`topopt_compliant_gripper`):**
//!    Mutual strain-energy adjoint with 3-field robust projection achieves strict sign reversal
//!    of output displacement ($u_{\mathrm{out}} < 0$ from positive uniform baseline) across
//!    volume fraction, filter radius, and mesh perturbations (Sigmund 1997; Wang et al. 2011).
//! 4. **Darcy–Brinkman fluid & CHT sensitivity (`topopt_coldplate_cht`):**
//!    Staggered-MAC discrete mass and thermal energy conservation ($< 10^{-6}$ across
//!    $Re \in \{1, 20, 50\}$), pressure-drop vs peak-temperature Pareto trade-off under
//!    `weight_pressure` sweep, hydraulic dissipation monotonicity in fluid fraction on the
//!    $90^\circ$ bend, and Mode A implicit MMV channel CHT variant (Borrvall & Petersson 2003;
//!    Alexandersen et al. 2014).
//! 5. **Frequency-domain RF & acoustic wave inverse design (`topopt_wave_inverse_design`):**
//!    Lossless WR-90 waveguide passivity $|S_{11}|^2 + |S_{21}|^2 \le 1$ under volume-fraction
//!    and resolution perturbations, reactive acoustic muffler transmission-loss gain $> 2\text{ dB}$,
//!    and non-default 90-degree dielectric bend & sound-barrier variants (Jensen & Sigmund 2011;
//!    Dühring, Jensen & Sigmund 2008).
//! 6. **3D lights-out implicit gearbox housing & graded TPMS (`topopt_implicit_gearbox_3d`):**
//!    100% zero-failure SDF rebuilds, watertight Marching Tetrahedra surfaces, and zero inverted
//!    `Tet4` elements across Stage-2 modal frequency constraints, surrogate NSGA-II search, and
//!    Schwarz-P / Diamond graded TPMS variants (Schoen 1970; Bronson et al. 2014; Maskery et al.
//!    2018).
//! 7. **Multi-physics IPM motor rotor cascade (`topopt_ipm_motor_wltc`):**
//!    Exact centrifugal quadratic stress scaling $\sigma_{\mathrm{vM}}(\omega) \propto \omega^2$
//!    ($1.15^2 = 1.3225$ within $1\%$), negative NdFeB temperature coefficients
//!    ($\partial H_{cJ}/\partial T < 0$, $\partial B_r/\partial T < 0$) lowering hot demagnetization
//!    margin and peak torque at $150\,^\circ\text{C}$ vs $80\,^\circ\text{C}$, outer radial bridge
//!    DFM margin monotonicity, and B-spline / NSGA-II / UQ demo perturbation (Pyrhönen et al. 2014;
//!    Burress et al. ORNL/TM-2011/267).
//! 8. **Core solver & implicit SDF edge perturbations:**
//!    Direct thin-wall DFM rejection on `GearboxHousingTopOpt`, permutation invariance of
//!    `SmoothUnionAll` ($< 10^{-13}$), `eval_compliance_unstructured` adjoint accuracy under
//!    nonzero prescribed Dirichlet displacements ($u_{\mathrm{fixed}} \ne 0$, centered FD
//!    $< 10^{-5}$), `eval_fluid_cht` mass/energy conservation at creeping ($Re = 0.01$),
//!    inertial ($Re = 40$), and tiny-velocity ($10^{-8}\text{ m/s}$) regimes ($< 10^{-10}$), and
//!    `MmaSolver` conditioning on tiny SI-scale ($10^{-8}$) objectives (Svanberg 1987, 2002).

use std::any::Any;

use crate::common::*;
use crate::{assert_all_finite, assert_audit_pass, scale_param_keys, set_comp_attr};
use omp::geom::implicit::{Implicit2D, Implicit3D};
use omp::pde::solid::PlaneKind;
use omp::topopt::{
    CachedStatorMotorHarness, FlowBoundaryBc, FluidChtProblem, FluidChtSolverCache, GearboxHousingTopOpt, LoadCase,
    MmaConfig, MmaSolver, MotorHarnessOptions, MotorTopOptSpec, SolidFemWorkspace, SolidSolverCache,
    SolidSolverOptions, TopOptPhysics, TopologySnapshot, eval_compliance_unstructured, eval_fluid_cht,
};

/// Looks up an optional scalar metric `comp` / `name` from `r`.
fn opt_metric(r: &CaseResult, comp: &str, name: &str) -> Option<f64> {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2)
}

/// Returns the final (winning or last) [`TopologySnapshot`] stored in `r.topopt`.
fn winning_snapshot<'a>(label: &str, r: &'a CaseResult) -> &'a TopologySnapshot {
    let study = r.topopt.as_ref().unwrap_or_else(|| panic!("{label}: expected non-empty r.topopt study archive"));
    assert!(!study.candidates.is_empty(), "{label}: r.topopt has no candidates");
    let cand = study
        .best_feasible_index
        .and_then(|idx| study.candidates.get(idx))
        .or_else(|| study.candidates.last())
        .or(study.baseline_candidate.as_ref())
        .unwrap_or_else(|| panic!("{label}: no candidate available in r.topopt"));
    cand.snapshot
        .as_ref()
        .or_else(|| study.candidates.iter().rev().find_map(|c| c.snapshot.as_ref()))
        .or_else(|| study.baseline_candidate.as_ref().and_then(|c| c.snapshot.as_ref()))
        .unwrap_or_else(|| panic!("{label}: no TopologySnapshot found in r.topopt"))
}

/// Asserts that `r.topopt` carries a non-empty 2D density/field grid and extracted iso-contours.
fn assert_viewable_topopt_2d(label: &str, r: &CaseResult) {
    let snap = winning_snapshot(label, r);
    assert!(
        snap.grid_nx > 0 && snap.grid_ny > 0 && !snap.primary_field.is_empty(),
        "{label}: empty primary_field in TopologySnapshot ({}x{}, len={})",
        snap.grid_nx,
        snap.grid_ny,
        snap.primary_field.len()
    );
    assert!(
        snap.primary_field.iter().all(|v| v.is_finite()),
        "{label}: non-finite entry in TopologySnapshot primary_field"
    );
    assert!(!snap.contours.is_empty(), "{label}: expected non-empty 2D iso-contours in TopologySnapshot");
    assert!(
        !r.fields.is_empty() || !r.pde_fields.is_empty(),
        "{label}: expected at least one 2D FieldResult or PdeFieldViz"
    );
    if !r.pde_fields.is_empty() {
        let pf = &r.pde_fields[0];
        assert!(
            !pf.nodes.is_empty() && !pf.tris.is_empty() && !pf.frames.is_empty(),
            "{label}: empty mesh or frames in PdeFieldViz '{}'",
            pf.field
        );
        let vals = &pf.frames.last().unwrap().values;
        assert!(
            !vals.is_empty() && vals.iter().all(|v| v.is_finite()),
            "{label}: non-finite or empty values in PdeFieldViz '{}'",
            pf.field
        );
    }
}

/// Builds a small structured 2D `Tri3` mesh on `[0, lx] x [0, ly]` (2 triangles per cell).
fn build_small_rect_tri3_mesh(nx: usize, ny: usize, lx: f64, ly: f64) -> fe::Mesh {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for ix in 0..=nx {
        for iy in 0..=ny {
            nodes.push([ix as f64 * dx, iy as f64 * dy, 0.0]);
        }
    }
    let nid = |ix: usize, iy: usize| -> u32 { (ix * (ny + 1) + iy) as u32 };
    let mut elems = Vec::with_capacity(2 * nx * ny);
    for ix in 0..nx {
        for iy in 0..ny {
            let n00 = nid(ix, iy);
            let n10 = nid(ix + 1, iy);
            let n11 = nid(ix + 1, iy + 1);
            let n01 = nid(ix, iy + 1);
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
        }
    }
    let mut mesh =
        fe::Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![0; 2 * nx * ny], ..Default::default() };
    mesh.finalize();
    mesh
}

// -------------------------------------------------------------------------------------------------
// 1. SIMP MBB bracket: exact linear-elastic scaling laws & parameter sensitivity
// -------------------------------------------------------------------------------------------------

/// Exact linear elasticity compliance scaling (`C ~ F^2 / E_0`), monotonic volume-fraction sweep,
/// and filter-radius / penalty / updater perturbations on `simp_topopt_mbb_bracket`.
///
/// Analytic references (Bendsøe & Sigmund 2003; Svanberg 1987):
/// - Scaling `E * 10` on the connected `MBB_Design_Domain` (`fe_solid`) leaves the normalized
///   OC/MMA density trajectory invariant because `e_min = 1e-9 * E`, scaling `final compliance`
///   by exact `0.1` (`rel < 1e-4`).
/// - Doubling the applied force `dir` on the wired `Tip_Load` (`force`) scales nodal displacements
///   by `2` and `final compliance` by exact `4.0` (`rel < 1e-4`) with identical `volume fraction`.
/// - Tightening/relaxing `vol_frac` (`0.30`, `0.50`, `0.70`) gives strictly decreasing optimal
///   compliance `C(0.30) > C(0.50) > C(0.70) > 0` while hitting each target within `1e-2`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn simp_mbb_bracket_scaling_and_parameter_sensitivity() {
    let comp = "SIMP_MBB_Bracket";

    // 1. Exact linear-elasticity scaling laws on case 0 (Connected Part from map: Helmholtz PDE + OC)
    //    and case 1 (Pin-Loaded Clevis: Cone + MMA), driven through the wired fe_solid and force.
    for case_idx in [0usize, 1usize] {
        let base_p = demo_id("simp_topopt_mbb_bracket");
        let base_r = run(&base_p, case_idx);
        let base_label = format!("simp_mbb/case{case_idx}/base");
        assert_all_finite(&base_label, &base_r);
        assert_audit_pass(&base_label, &base_p, &base_r);
        assert_viewable_topopt_2d(&base_label, &base_r);

        let c_base = metric(&base_r, comp, "final compliance");
        let c_init = metric(&base_r, comp, "initial compliance");
        let vf_base = metric(&base_r, comp, "volume fraction");
        // Verify the emitted 2D density PdeFieldViz matches the reported final volume fraction.
        let rho_viz = base_r
            .pde_fields
            .iter()
            .find(|f| f.comp == comp && f.field == "2D density field")
            .unwrap_or_else(|| panic!("{base_label}: missing '2D density field' in r.pde_fields"));
        let rho_vals = &rho_viz.frames.last().unwrap().values;
        let rho_sum: f64 = rho_vals.iter().map(|&v| f64::from(v)).sum();
        // `TopOptProblem::volume_fraction` divides by non-void domain elements (`!is_void[i]`),
        // whereas case 1 (Pin-Loaded Clevis Bracket) pads passive void cutouts with 0.0 in the grid.
        let n_domain = if case_idx == 1 {
            let pr = omp::pde::topopt::TopOptProblem::clevis_bracket_2d(72, 24, 0.45, 2.0);
            let n_elem_dom = pr.passive.as_deref().map_or(72 * 24, |ps| ps.iter().filter(|p| **p != Some(false)).count());
            // `push_quad_scalar_field` emits 4 corner vertices per Q4 element (4 * 72 * 24 values).
            n_elem_dom * (rho_vals.len() / (72 * 24))
        } else {
            rho_vals.len()
        };
        let rho_mean = rho_sum / n_domain as f64;
        assert!(
            rho_vals.iter().all(|&v| (-1e-5..=1.0 + 1e-5).contains(&f64::from(v))),
            "{base_label}: density field out of [0, 1]"
        );
        assert!(
            (rho_mean - vf_base).abs() < 1.0e-2,
            "{base_label}: active-domain density mean {rho_mean:.4} != volume fraction {vf_base:.4}"
        );
        assert!(
            c_base > 0.0 && c_base < c_init,
            "{base_label}: expected strict compliance reduction ({c_base:.4e} vs init {c_init:.4e})"
        );

        // Stiffness scaling on connected MBB_Design_Domain (fe_solid): E * 10 -> C * 0.1, V_f unchanged.
        // Tolerance 1e-4 covers iterative OC/MMA bisection rounding (~1e-6) without masking scaling errors.
        let mut p_stiff = demo_id("simp_topopt_mbb_bracket");
        scale_param_keys(&mut p_stiff, &["E"], 10.0);
        let r_stiff = run(&p_stiff, case_idx);
        let lbl_s = format!("simp_mbb/case{case_idx}/E_x10");
        assert_all_finite(&lbl_s, &r_stiff);
        assert_audit_pass(&lbl_s, &p_stiff, &r_stiff);
        let c_stiff = metric(&r_stiff, comp, "final compliance");
        let vf_stiff = metric(&r_stiff, comp, "volume fraction");
        assert!(
            rel(c_stiff, 0.1 * c_base) < 1e-4,
            "{lbl_s}: expected C = 0.1 * {c_base:.6e} = {:.6e}, got {c_stiff:.6e} (rel {:.3e})",
            0.1 * c_base,
            rel(c_stiff, 0.1 * c_base)
        );
        assert!(
            (vf_stiff - vf_base).abs() < 1e-4,
            "{lbl_s}: volume fraction drifted under E scaling ({vf_stiff:.6} vs {vf_base:.6})"
        );

        // Load scaling on wired Tip_Load (force): dir [0, -1000, 0] -> [0, -2000, 0] => C * 4, V_f unchanged.
        let mut p_load = demo_id("simp_topopt_mbb_bracket");
        set_comp_attr(&mut p_load, "Tip_Load", "dir", Value::Vec3([0.0, -2000.0, 0.0]));
        let r_load = run(&p_load, case_idx);
        let lbl_f = format!("simp_mbb/case{case_idx}/load_x2");
        assert_all_finite(&lbl_f, &r_load);
        assert_audit_pass(&lbl_f, &p_load, &r_load);
        let c_load = metric(&r_load, comp, "final compliance");
        let vf_load = metric(&r_load, comp, "volume fraction");
        assert!(
            rel(c_load, 4.0 * c_base) < 1e-4,
            "{lbl_f}: expected C = 4.0 * {c_base:.6e} = {:.6e}, got {c_load:.6e} (rel {:.3e})",
            4.0 * c_base,
            rel(c_load, 4.0 * c_base)
        );
        assert!(
            (vf_load - vf_base).abs() < 1e-4,
            "{lbl_f}: volume fraction drifted under load scaling ({vf_load:.6} vs {vf_base:.6})"
        );
    }

    // 2. Monotonic volume-fraction sweep: C(0.30) > C(0.50) > C(0.70) > 0.
    let mut vf_compliances = Vec::new();
    for &vf_target in &[0.30_f64, 0.50, 0.70] {
        let mut p = demo_id("simp_topopt_mbb_bracket");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf_target));
        let r = run(&p, 0);
        let label = format!("simp_mbb/vf_{vf_target:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_viewable_topopt_2d(&label, &r);

        let c_init = metric(&r, comp, "initial compliance");
        let c_fin = metric(&r, comp, "final compliance");
        let vf_end = metric(&r, comp, "volume fraction");
        assert!(
            c_fin > 0.0 && c_fin < c_init,
            "{label}: compliance did not decrease ({c_fin:.4e} vs init {c_init:.4e})"
        );
        assert!(
            (vf_end - vf_target).abs() < 1e-2,
            "{label}: final volume fraction {vf_end:.4} missed target {vf_target:.2} by > 1e-2"
        );
        vf_compliances.push(c_fin);
    }
    assert!(
        vf_compliances[0] > vf_compliances[1] && vf_compliances[1] > vf_compliances[2] && vf_compliances[2] > 0.0,
        "simp_mbb: expected strictly decreasing compliance across vol_frac [0.30, 0.50, 0.70], got {vf_compliances:?}"
    );

    // 3. Filter radius & SIMP penalty perturbations across OC (case 0) and MMA (case 1).
    let perturbations = [
        ("r_min_1.2_oc", 0usize, "r_min", 1.2_f64),
        ("r_min_2.4_oc", 0usize, "r_min", 2.4_f64),
        ("penal_2.0_oc", 0usize, "penal", 2.0_f64),
        ("penal_4.0_oc", 0usize, "penal", 4.0_f64),
        ("r_min_1.2_mma", 1usize, "r_min", 1.2_f64),
        ("penal_4.0_mma", 1usize, "penal", 4.0_f64),
    ];
    for (tag, case_idx, key, val) in perturbations {
        let mut p = demo_id("simp_topopt_mbb_bracket");
        set_comp_attr(&mut p, comp, key, Value::Num(val));
        let r = run(&p, case_idx);
        let label = format!("simp_mbb/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_viewable_topopt_2d(&label, &r);

        let c_init = metric(&r, comp, "initial compliance");
        let c_fin = metric(&r, comp, "final compliance");
        assert!(
            c_fin > 0.0 && c_fin < c_init,
            "{label}: expected strict compliance reduction ({c_fin:.4e} vs init {c_init:.4e})"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// 2. Advanced 2D solid & thermal bracket: AM overhang, stress, modal, and thermal sensitivity
// -------------------------------------------------------------------------------------------------

/// Parameter sensitivity across all four physics cases of `topopt_bracket_stress_am`:
/// - Case 0 (Langelaar $45^\circ$ AM overhang; Langelaar 2016, 2017): `vol_frac` (`0.35` vs `0.55`)
///   strictly lowers compliance at `0.55`; `r_min` (`1.2` vs `2.2`) stays feasible and finite.
/// - Case 1 ($qp$-KS stress-constrained bracket; Le et al. 2010): `sigma_allow_mpa` (`180`, `220`,
///   `300`) and mesh resolution (`16x8` vs `28x14`) satisfy stress limits cleanly.
/// - Case 2 (RAMP/Pedersen modal frequency cantilever; Pedersen 2000): `vol_frac` and `r_min`
///   perturbations all raise fundamental frequency `f1_hz` strictly above `initial_objective`.
/// - Case 3 (Conductive heat spreader): `vol_frac` (`0.30`, `0.45`, `0.60`) strictly reduces both
///   `final_objective` (`thermal_compliance`) and `max_temp_k`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn bracket_stress_am_modal_thermal_parameter_sensitivity() {
    let comp = "Solid_Adv_Bracket";

    // --- 1. Physical perturbations FIRST (nominal r_min and nominal mesh nx x ny) ---

    // Case 0: Langelaar 45-deg AM overhang bracket — vol_frac sensitivity.
    let mut am_c = Vec::new();
    for &vf in &[0.35_f64, 0.55] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        let r = run(&p, 0);
        let label = format!("bracket_am/vf_{vf:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_viewable_topopt_2d(&label, &r);
        let c_init = metric(&r, comp, "initial_objective");
        let c_fin = metric(&r, comp, "final_objective");
        assert!(
            c_fin > 0.0 && c_fin < c_init,
            "{label}: AM compliance did not improve ({c_fin:.4e} vs init {c_init:.4e})"
        );
        am_c.push(c_fin);
    }
    assert!(
        am_c[1] < am_c[0],
        "bracket_am: expected strictly lower compliance at vol_frac=0.55 ({:.4e}) than 0.35 ({:.4e})",
        am_c[1],
        am_c[0]
    );

    // Case 1: Stress-constrained qp-KS bracket — sigma_allow_mpa sensitivity.
    let mut peak_stresses = Vec::new();
    for &sigma_allow in &[180.0_f64, 220.0, 300.0] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "sigma_allow_mpa", Value::Num(sigma_allow));
        let r = run(&p, 1);
        let label = format!("bracket_stress/sigma_{sigma_allow:.0}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_viewable_topopt_2d(&label, &r);

        let max_vm = metric(&r, comp, "max_von_mises_mpa");
        let ks_vm = metric(&r, comp, "ks_von_mises_mpa");
        assert!(
            max_vm > 0.0 && max_vm <= sigma_allow + 1e-3,
            "{label}: peak von Mises {max_vm:.2} MPa exceeded allowable {sigma_allow:.1} MPa"
        );
        assert!(
            ks_vm <= sigma_allow + 2.0,
            "{label}: KS von Mises {ks_vm:.2} MPa exceeded allowable {sigma_allow:.1} MPa + 2 MPa tol"
        );
        peak_stresses.push(max_vm);
    }
    assert!(
        peak_stresses[0] <= peak_stresses[2] + 1e-3,
        "bracket_stress: tighter limit (180 MPa -> {:.2} MPa) produced higher peak stress than loose limit (300 MPa -> {:.2} MPa)",
        peak_stresses[0],
        peak_stresses[2]
    );

    // Case 2: Modal eigenfrequency maximization — vol_frac sensitivity.
    for &vf in &[0.35_f64, 0.55] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        let r = run(&p, 2);
        let label = format!("bracket_modal/vol_frac_{vf:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let f1_init = metric(&r, comp, "initial_objective");
        let f1_fin = metric(&r, comp, "f1_hz");
        assert!(
            f1_init > 0.0 && f1_fin > f1_init,
            "{label}: fundamental frequency f1 did not increase ({f1_fin:.2} Hz vs init {f1_init:.2} Hz)"
        );
    }

    // Case 3: Thermal heat spreader — strict monotonicity in thermal_compliance AND max_temp_k.
    let mut th_comp = Vec::new();
    let mut th_tmax = Vec::new();
    for &vf in &[0.30_f64, 0.45, 0.60] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        let r = run(&p, 3);
        let label = format!("bracket_thermal/vf_{vf:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let c_init = metric(&r, comp, "initial_objective");
        let c_fin = metric(&r, comp, "final_objective");
        let tmax = metric(&r, comp, "max_temp_k");
        assert!(
            c_fin > 0.0 && c_fin < c_init,
            "{label}: thermal compliance did not improve ({c_fin:.4e} vs init {c_init:.4e})"
        );
        assert!(tmax > 300.0, "{label}: peak temperature {tmax:.2} K must exceed heat-sink boundary 300 K");
        th_comp.push(c_fin);
        th_tmax.push(tmax);
    }
    assert!(
        th_comp[0] > th_comp[1] && th_comp[1] > th_comp[2],
        "bracket_thermal: expected strictly decreasing thermal_compliance across vol_frac [0.30, 0.45, 0.60], got {th_comp:?}"
    );
    assert!(
        th_tmax[0] > th_tmax[1] && th_tmax[1] > th_tmax[2],
        "bracket_thermal: expected strictly decreasing max_temp_k across vol_frac [0.30, 0.45, 0.60], got {th_tmax:?}"
    );

    // --- 2. Numerical / discretization perturbations SECOND (filter radius r_min & mesh nx x ny) ---

    for &rmin in &[1.2_f64, 2.2] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "r_min", Value::Num(rmin));
        let r = run(&p, 0);
        let label = format!("bracket_am/rmin_{rmin:.1}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let c_init = metric(&r, comp, "initial_objective");
        let c_fin = metric(&r, comp, "final_objective");
        assert!(
            c_fin > 0.0 && c_fin < c_init,
            "{label}: AM compliance did not improve ({c_fin:.4e} vs init {c_init:.4e})"
        );
    }

    for &(nx, ny) in &[(16_i64, 8_i64), (28, 14)] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "nx", Value::Int(nx));
        set_comp_attr(&mut p, comp, "ny", Value::Int(ny));
        let r = run(&p, 1);
        let label = format!("bracket_stress/mesh_{nx}x{ny}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let c_init = metric(&r, comp, "initial_objective");
        let c_fin = metric(&r, comp, "final_objective");
        assert!(
            c_fin > 0.0 && c_fin < c_init,
            "{label}: stress-constrained compliance did not decrease ({c_fin:.4e} vs init {c_init:.4e})"
        );
    }

    for &rmin in &[1.2_f64, 2.2] {
        let mut p = demo_id("topopt_bracket_stress_am");
        set_comp_attr(&mut p, comp, "r_min", Value::Num(rmin));
        let r = run(&p, 2);
        let label = format!("bracket_modal/r_min_{rmin:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let f1_init = metric(&r, comp, "initial_objective");
        let f1_fin = metric(&r, comp, "f1_hz");
        assert!(
            f1_init > 0.0 && f1_fin > f1_init,
            "{label}: fundamental frequency f1 did not increase ({f1_fin:.2} Hz vs init {f1_init:.2} Hz)"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// 3. Compliant force inverter: volume fraction, filter radius, and mesh perturbations
// -------------------------------------------------------------------------------------------------

/// Sweeps volume fraction (`0.25`, `0.35`, `0.50`), filter radius (`1.3`, `2.0`), and mesh
/// resolution (`20x10` vs `28x14`) on `topopt_compliant_gripper`.
///
/// Reference (Sigmund 1997; Wang, Lazarov & Sigmund 2011):
/// A uniform elastic sheet pushed rightward moves rightward at the output port ($u_{\mathrm{out}} > 0$).
/// Optimizing the 3-field robust mutual strain-energy objective reverses the output motion
/// ($u_{\mathrm{out}} < 0$) while respecting the dilated volume fraction bound within `2e-2`
/// (allowing finite Heaviside $\beta$ continuation residual over 30 MMA iterations).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn compliant_gripper_volume_filter_and_mesh_sensitivity() {
    let comp = "Compliant_Gripper";

    let check_case = |label: &str, p: &Project, target_vf: f64| {
        let r = run(p, 0);
        assert_all_finite(label, &r);
        assert_audit_pass(label, p, &r);
        assert_viewable_topopt_2d(label, &r);

        let u_init = metric(&r, comp, "initial_objective");
        let u_out = metric(&r, comp, "output_displacement_m");
        let vf_dil = metric(&r, comp, "dilated_volume_fraction");
        assert!(u_init > 0.0, "{label}: uniform initial output displacement should be positive, got {u_init:.4e} m");
        assert!(
            u_out < 0.0,
            "{label}: expected strict force inversion (u_out < 0), got {u_out:.4e} m (init {u_init:.4e} m)"
        );
        assert!(
            vf_dil <= target_vf + 2e-2,
            "{label}: dilated volume fraction {vf_dil:.4} exceeded target {target_vf:.2} + 2e-2"
        );
    };

    for &vf in &[0.25_f64, 0.35, 0.50] {
        let mut p = demo_id("topopt_compliant_gripper");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        check_case(&format!("compliant_gripper/vf_{vf:.2}"), &p, vf);
    }

    for &rmin in &[1.3_f64, 2.0] {
        let mut p = demo_id("topopt_compliant_gripper");
        set_comp_attr(&mut p, comp, "r_min", Value::Num(rmin));
        check_case(&format!("compliant_gripper/rmin_{rmin:.1}"), &p, 0.35);
    }

    for &(nx, ny) in &[(20_i64, 10_i64), (28, 14)] {
        let mut p = demo_id("topopt_compliant_gripper");
        set_comp_attr(&mut p, comp, "nx", Value::Int(nx));
        set_comp_attr(&mut p, comp, "ny", Value::Int(ny));
        check_case(&format!("compliant_gripper/mesh_{nx}x{ny}"), &p, 0.35);
    }
}

// -------------------------------------------------------------------------------------------------
// 4. Cold plate CHT & pipe bend: Pareto weight, Reynolds, volume fraction, and implicit MMV
// -------------------------------------------------------------------------------------------------

/// Verifies Pareto pressure-vs-temperature trade-off (`weight_pressure` = `0.2` vs `0.8`),
/// discrete mass & thermal energy conservation across $Re \in \{1, 20, 50\}$ (`< 1e-6`),
/// fluid-fraction monotonicity on the Borrvall–Petersson $90^\circ$ bend, and the non-default
/// `"Implicit Channel CHT (MMV)"` variant on `topopt_coldplate_cht`.
///
/// References (Borrvall & Petersson 2003; Alexandersen et al. 2014; Harlow & Welch 1965):
/// On an inf-sup-stable MAC staggered grid with direct sparse LU, discrete continuity and
/// global first-law thermal energy balance hold to machine precision ($\sim 10^{-15}$, checked
/// against a conservative $10^{-6}$ bound across all Reynolds regimes).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn coldplate_cht_reynolds_weight_volfrac_and_implicit_sensitivity() {
    let comp = "Fluid_CHT_TopOpt";

    // Case 0: Pareto trade-off between thermal-biased (w_p = 0.2) and pressure-biased (w_p = 0.8).
    let mut p_th = demo_id("topopt_coldplate_cht");
    set_comp_attr(&mut p_th, comp, "weight_pressure", Value::Num(0.2));
    let r_th = run(&p_th, 0);
    assert_all_finite("coldplate_cht/wp_0.2", &r_th);
    assert_audit_pass("coldplate_cht/wp_0.2", &p_th, &r_th);

    let mut p_dp = demo_id("topopt_coldplate_cht");
    set_comp_attr(&mut p_dp, comp, "weight_pressure", Value::Num(0.8));
    let r_dp = run(&p_dp, 0);
    assert_all_finite("coldplate_cht/wp_0.8", &r_dp);
    assert_audit_pass("coldplate_cht/wp_0.8", &p_dp, &r_dp);

    let dp_02 = metric(&r_th, comp, "pressure_drop_pa");
    let dp_08 = metric(&r_dp, comp, "pressure_drop_pa");
    let t_02 = metric(&r_th, comp, "peak_temp_k");
    let t_08 = metric(&r_dp, comp, "peak_temp_k");
    assert!(
        dp_08 < dp_02,
        "coldplate_cht Pareto: pressure-biased dP(0.8) = {dp_08:.3} Pa should be < thermal-biased dP(0.2) = {dp_02:.3} Pa"
    );
    assert!(
        t_02 < t_08,
        "coldplate_cht Pareto: thermal-biased T_peak(0.2) = {t_02:.3} K should be < pressure-biased T_peak(0.8) = {t_08:.3} K"
    );

    // Case 0: Reynolds sweep (Re = 1, 20, 50) — discrete mass & energy conservation.
    for &re in &[1.0_f64, 20.0, 50.0] {
        let mut p = demo_id("topopt_coldplate_cht");
        set_comp_attr(&mut p, comp, "reynolds", Value::Num(re));
        let r = run(&p, 0);
        let label = format!("coldplate_cht/re_{re:.0}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let mass_imb = metric(&r, comp, "mass_imbalance_rel");
        let energy_imb = metric(&r, comp, "energy_imbalance_rel");
        assert!(mass_imb < 1e-6, "{label}: relative mass imbalance {mass_imb:.3e} >= 1e-6");
        assert!(energy_imb < 1e-6, "{label}: relative energy imbalance {energy_imb:.3e} >= 1e-6");
    }

    // Case 1: 90-deg Pipe Bend — larger fluid fraction strictly lowers viscous power dissipation.
    let mut bend_phi = Vec::new();
    for &vf in &[0.35_f64, 0.55] {
        let mut p = demo_id("topopt_coldplate_cht");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        let r = run(&p, 1);
        let label = format!("pipe_bend/vf_{vf:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert!(metric(&r, comp, "mass_imbalance_rel") < 1e-6, "{label}: mass imbalance exceeded 1e-6");
        bend_phi.push(metric(&r, comp, "power_dissipation_w"));
    }
    assert!(
        bend_phi[1] < bend_phi[0] && bend_phi[1] > 0.0,
        "pipe_bend: expected strictly lower power_dissipation_w at vol_frac=0.55 ({:.4e} W) than 0.35 ({:.4e} W)",
        bend_phi[1],
        bend_phi[0]
    );

    // Non-default problem variant: Mode A Implicit Channel CHT (MMV).
    let mut p_imp = demo_id("topopt_coldplate_cht");
    set_comp_attr(&mut p_imp, comp, "problem", Value::Choice("Implicit Channel CHT (MMV)".into()));
    set_comp_attr(&mut p_imp, comp, "nx", Value::Int(16));
    set_comp_attr(&mut p_imp, comp, "ny", Value::Int(10));
    set_comp_attr(&mut p_imp, comp, "max_iter", Value::Int(10));
    let r_imp = run(&p_imp, 0);
    assert_all_finite("coldplate_cht/implicit_mmv", &r_imp);
    assert_audit_pass("coldplate_cht/implicit_mmv", &p_imp, &r_imp);
    assert_viewable_topopt_2d("coldplate_cht/implicit_mmv", &r_imp);
}

// -------------------------------------------------------------------------------------------------
// 5. Wave inverse design: WR-90 passivity, acoustic muffler TL gain, and non-default variants
// -------------------------------------------------------------------------------------------------

/// Perturbs `vol_frac`, mesh resolution, and problem variants on `topopt_wave_inverse_design`.
///
/// References (Jensen & Sigmund 2011; Dühring, Jensen & Sigmund 2008):
/// - In a lossless PEC WR-90 waveguide terminated with UPML ports, power conservation requires
///   $|S_{11}|^2 + |S_{21}|^2 \le 1$ (checked within `1e-3` for discrete UPML reflection tolerance)
///   and passband optimization raises $|S_{21}|^2$ strictly above the uniform initial design.
/// - In the 2D reactive acoustic duct muffler, internal rigid baffles achieve positive
///   transmission loss gain $\Delta\mathrm{TL} > 2.0\text{ dB}$ across all solid volume fractions.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn wave_inverse_design_volfrac_resolution_and_variant_sensitivity() {
    let comp = "Wave_Inverse_Design";

    // Case 0: RF WR-90 Bandpass — vol_frac sweep (strictly monotonic, <= vf + 0.03) + coarser resolution perturbation.
    let mut vf_got_bp = Vec::new();
    for &vf in &[0.35_f64, 0.50, 0.65] {
        let mut p = demo_id("topopt_wave_inverse_design");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        let r = run(&p, 0);
        let label = format!("wave_wr90_bp/vf_{vf:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_viewable_topopt_2d(&label, &r);

        let vf_f = metric(&r, comp, "volume_fraction");
        assert!(vf_f <= vf + 0.03, "{label}: volume_fraction {vf_f:.4} exceeded target {vf:.2} + 0.03");
        vf_got_bp.push(vf_f);

        let s11 = metric(&r, comp, "final_s11_sq");
        let s21 = metric(&r, comp, "final_s21_sq");
        let s21_init = metric(&r, comp, "initial_s21_sq");
        assert!(
            s11 + s21 <= 1.0 + 1e-3,
            "{label}: lossless passivity violated (|S11|^2 + |S21|^2 = {:.6} > 1.001)",
            s11 + s21
        );
        assert!(s21 > s21_init, "{label}: passband transmission did not improve ({s21:.4} vs init {s21_init:.4})");
    }
    assert!(
        vf_got_bp[0] < vf_got_bp[1] && vf_got_bp[1] < vf_got_bp[2],
        "wave_wr90_bp: volume_fraction must grow strictly with target vol_frac ({vf_got_bp:?})"
    );

    {
        let mut p = demo_id("topopt_wave_inverse_design");
        set_comp_attr(&mut p, comp, "nx", Value::Int(20));
        set_comp_attr(&mut p, comp, "ny", Value::Int(10));
        set_comp_attr(&mut p, comp, "max_iter", Value::Int(12));
        let r = run(&p, 0);
        let label = "wave_wr90_bp/20x10_12iter";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);
        let s11 = metric(&r, comp, "final_s11_sq");
        let s21 = metric(&r, comp, "final_s21_sq");
        let s21_init = metric(&r, comp, "initial_s21_sq");
        assert!(
            s11 + s21 <= 1.0 + 1e-3,
            "{label}: lossless passivity violated (|S11|^2 + |S21|^2 = {:.6} > 1.001)",
            s11 + s21
        );
        assert!(s21 > s21_init, "{label}: passband transmission did not improve ({s21:.4} vs init {s21_init:.4})");
    }

    // Case 2: Acoustic Reactive Muffler — vol_frac sweep must maintain positive TL gain > 2.0 dB
    // and satisfy vol_f <= vf + 0.03 monotonically.
    let mut vf_got_muf = Vec::new();
    for &vf in &[0.35_f64, 0.50, 0.65] {
        let mut p = demo_id("topopt_wave_inverse_design");
        set_comp_attr(&mut p, comp, "vol_frac", Value::Num(vf));
        let r = run(&p, 2);
        let label = format!("wave_muffler/vf_{vf:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        let vf_f = metric(&r, comp, "volume_fraction");
        assert!(vf_f <= vf + 0.03, "{label}: volume_fraction {vf_f:.4} exceeded target {vf:.2} + 0.03");
        vf_got_muf.push(vf_f);
        let tl_gain = metric(&r, comp, "tl_gain_db");
        assert!(tl_gain > 2.0, "{label}: expected acoustic muffler tl_gain_db > 2.0 dB, got {tl_gain:.3} dB");
    }
    assert!(
        vf_got_muf[0] < vf_got_muf[1] && vf_got_muf[1] < vf_got_muf[2],
        "wave_muffler: volume_fraction must grow strictly with target vol_frac ({vf_got_muf:?})"
    );

    // Non-default problem variants: RF 90-deg Dielectric Bend and Acoustic Sound Barrier 2D.
    for variant in ["RF 90-deg Dielectric Bend", "Acoustic Sound Barrier 2D"] {
        let mut p = demo_id("topopt_wave_inverse_design");
        set_comp_attr(&mut p, comp, "problem", Value::Choice(variant.into()));
        set_comp_attr(&mut p, comp, "nx", Value::Int(18));
        set_comp_attr(&mut p, comp, "ny", Value::Int(10));
        set_comp_attr(&mut p, comp, "max_iter", Value::Int(10));
        let r = run(&p, 0);
        let label = format!("wave_variant/{variant}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
        assert_viewable_topopt_2d(&label, &r);
    }
}

// -------------------------------------------------------------------------------------------------
// 6. 3D implicit gearbox housing & graded TPMS: modal cascade, NSGA-II, and Schwarz-P / Diamond
// -------------------------------------------------------------------------------------------------

/// Perturbs mesh size, stress limit, Stage-2 modal frequency gate, search algorithm, and TPMS
/// minimal-surface families on `topopt_implicit_gearbox_3d`.
///
/// References (Schoen 1970 NASA TN D-5541; Bronson, Levine & Whitaker 2014; Maskery et al. 2018):
/// Every Sobol parameter draw must rebuild cleanly (`exact_builds == 4`), extract a closed
/// watertight surface (`watertight_surfaces == 4`), and cleave into strictly positive-volume
/// tetrahedra (`zero_inverted_tet_meshes == 4`), with 3D visual preview geometry emitted.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn implicit_3d_gearbox_and_tpms_perturbation_and_sensitivity() {
    let comp = "Implicit_Housing_3D";

    // Case 0: Ribbed Gearbox Housing 3D with Stage-2 modal cascade + Surrogate NSGA-II.
    {
        let mut p = demo_id("topopt_implicit_gearbox_3d");
        set_comp_attr(&mut p, comp, "max_evals", Value::Int(6));
        set_comp_attr(&mut p, comp, "init_doe", Value::Int(4));
        set_comp_attr(&mut p, comp, "rebuild_bench_samples", Value::Int(4));
        set_comp_attr(&mut p, comp, "mesh_size_mm", Value::Num(14.0));
        set_comp_attr(&mut p, comp, "sigma_allow_mpa", Value::Num(120.0));
        set_comp_attr(&mut p, comp, "enable_modal", Value::Int(1));
        set_comp_attr(&mut p, comp, "f1_min_hz", Value::Num(150.0));
        set_comp_attr(&mut p, comp, "search_method", Value::Choice("Surrogate NSGA-II".into()));
        let r = run(&p, 0);
        let label = "implicit_3d/gearbox_modal_nsga2";
        assert_all_finite(label, &r);
        assert_audit_pass(label, &p, &r);

        assert_eq!(metric(&r, comp, "exact_builds") as usize, 4, "{label}: expected 4/4 exact SDF rebuilds");
        assert_eq!(
            metric(&r, comp, "watertight_surfaces") as usize,
            4,
            "{label}: expected 4/4 watertight Marching Tetrahedra surfaces"
        );
        assert_eq!(
            metric(&r, comp, "zero_inverted_tet_meshes") as usize,
            4,
            "{label}: expected 4/4 zero-inverted Tet4 meshes"
        );
        let f1_hz = metric(&r, comp, "f1_hz");
        assert!(f1_hz > 150.0, "{label}: Stage-2 modal frequency f1_hz = {f1_hz:.2} Hz must exceed f1_min = 150 Hz");
        let snap = winning_snapshot(label, &r);
        let mesh_3d =
            snap.mesh_3d.as_ref().unwrap_or_else(|| panic!("{label}: expected 3D preview mesh_3d in TopologySnapshot"));
        assert!(!mesh_3d.verts.is_empty() && !mesh_3d.tris.is_empty(), "{label}: mesh_3d preview is empty");
        assert!(!r.visuals.is_empty(), "{label}: expected non-empty r.visuals for 3D viewer");
    }

    // Case 1: Graded TPMS variants (Schwarz-P and Diamond) with finer mesh perturbation.
    // Schwarz-P uses 14 mm (scaled 0.28x -> 3.92 mm) to stay fast (< 5 s); Diamond exercises 12 mm (3.36 mm).
    let tpms_variants = [("Graded TPMS Panel 3D (Schwarz-P)", 14.0_f64), ("Graded TPMS Panel 3D (Diamond)", 12.0_f64)];
    for (variant, mesh_mm) in tpms_variants {
        let mut p = demo_id("topopt_implicit_gearbox_3d");
        set_comp_attr(&mut p, comp, "assembly_kind", Value::Choice(variant.into()));
        set_comp_attr(&mut p, comp, "mesh_size_mm", Value::Num(mesh_mm));
        set_comp_attr(&mut p, comp, "max_evals", Value::Int(6));
        set_comp_attr(&mut p, comp, "init_doe", Value::Int(4));
        set_comp_attr(&mut p, comp, "rebuild_bench_samples", Value::Int(4));
        let r = run(&p, 1);
        let label = format!("implicit_3d/{variant}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        assert_eq!(metric(&r, comp, "exact_builds") as usize, 4, "{label}: expected 4/4 exact SDF rebuilds");
        assert_eq!(metric(&r, comp, "watertight_surfaces") as usize, 4, "{label}: expected 4/4 watertight surfaces");
        assert_eq!(
            metric(&r, comp, "zero_inverted_tet_meshes") as usize,
            4,
            "{label}: expected 4/4 zero-inverted Tet4 meshes"
        );
        let c_j = metric(&r, comp, "best_compliance_j");
        assert!(c_j > 0.0, "{label}: expected positive strain energy compliance_j, got {c_j:.4e} J");
    }
}

// -------------------------------------------------------------------------------------------------
// 7. IPM motor rotor cascade: exact overspeed/temperature/DFM sensitivity + B-spline/NSGA-II/UQ
// -------------------------------------------------------------------------------------------------

/// Direct deterministic multi-physics sensitivity on `CachedStatorMotorHarness`
/// (`MotorTopOptSpec::ev_150kw_hairpin_ipm()`) plus perturbed demo run on `topopt_ipm_motor_wltc`.
///
/// References (Pyrhönen et al. 2014; Burress et al. ORNL/TM-2011/267):
/// - **Centrifugal quadratic scaling:** Body force $\rho \omega^2 r$ and no-tension radial magnet
///   load transfer both scale strictly as $\omega^2$, so raising overspeed by $1.15\times$
///   ($12\,000 \to 13\,800\text{ rpm}$) scales both `max_von_mises_mpa` and `p99_von_mises_mpa`
///   by exact $1.15^2 = 1.3225$ (tolerance `1%` allows iterative/mesh rounding).
/// - **Magnet thermal derating:** Sintered NdFeB has $\alpha_{B_r} < 0$ and $\alpha_{H_{cJ}} < 0$,
///   so raising $T_{\mathrm{PM}}$ from $80\,^\circ\text{C}$ to $150\,^\circ\text{C}$ strictly
///   reduces both `min_demag_margin_pct` and `peak_torque_nm`.
/// - **Outer radial bridge DFM:** Tightening `min_outer_bridge_m` from $0.8\text{ mm}$ to
///   $2.5\text{ mm}$ increases the signed `radial_bridge_m` constraint violation monotonically.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn ipm_motor_wltc_overspeed_temp_bridge_mode_and_uq_sensitivity() {
    let cancel = AtomicBool::new(false);
    let opts = MotorHarnessOptions {
        stator_mesh_size_m: 0.0038,
        rotor_mesh_size_m: 0.0030,
        stator_n_arc: 24,
        stator_n_rad: 8,
        rotor_n_arc: 24,
        rotor_n_rad: 8,
        rotor_refine_passes: 2,
        n_angles: 2,
        id_grid_n: 4,
        iq_grid_n: 4,
        effmap_n_speed: 17,
        effmap_n_torque: 15,
        snapshot_nx: 32,
        snapshot_ny: 32,
    };

    // 1. Direct overspeed quadratic stress scaling: 12000 rpm vs 13800 rpm (ratio = 1.15^2 = 1.3225).
    let mut spec_lo = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    spec_lo.overspeed_rpm = 12_000.0;
    let h_lo = CachedStatorMotorHarness::new(spec_lo, opts.clone()).expect("harness 12000 rpm");
    let theta_0 = h_lo.baseline().expect("baseline theta_0");

    let mut st_lo: Box<dyn Any + Send> = Box::new(());
    let _s0_lo = h_lo.eval_stage(0, &theta_0, false, &mut st_lo, &cancel).expect("stage 0 lo");
    let s1_lo = h_lo.eval_stage(1, &theta_0, false, &mut st_lo, &cancel).expect("stage 1 lo");

    let mut spec_hi = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    spec_hi.overspeed_rpm = 13_800.0;
    let h_hi = CachedStatorMotorHarness::new(spec_hi, opts.clone()).expect("harness 13800 rpm");
    let mut st_hi: Box<dyn Any + Send> = Box::new(());
    let _s0_hi = h_hi.eval_stage(0, &theta_0, false, &mut st_hi, &cancel).expect("stage 0 hi");
    let s1_hi = h_hi.eval_stage(1, &theta_0, false, &mut st_hi, &cancel).expect("stage 1 hi");

    let expected_ratio = 1.15_f64.powi(2); // 1.3225
    let max_vm_lo = s1_lo.metrics["max_von_mises_mpa"];
    let max_vm_hi = s1_hi.metrics["max_von_mises_mpa"];
    let p99_vm_lo = s1_lo.metrics["p99_von_mises_mpa"];
    let p99_vm_hi = s1_hi.metrics["p99_von_mises_mpa"];
    assert!(
        max_vm_lo > 0.0 && p99_vm_lo > 0.0,
        "ipm_motor Stage 1: stress must be positive (max={max_vm_lo}, p99={p99_vm_lo})"
    );
    assert!(
        rel(max_vm_hi / max_vm_lo, expected_ratio) < 0.01,
        "ipm_motor overspeed max_von_mises ratio {:.5} vs exact 1.15^2 = {expected_ratio:.5} (lo={max_vm_lo:.2}, hi={max_vm_hi:.2} MPa)",
        max_vm_hi / max_vm_lo
    );
    assert!(
        rel(p99_vm_hi / p99_vm_lo, expected_ratio) < 0.01,
        "ipm_motor overspeed p99_von_mises ratio {:.5} vs exact 1.15^2 = {expected_ratio:.5} (lo={p99_vm_lo:.2}, hi={p99_vm_hi:.2} MPa)",
        p99_vm_hi / p99_vm_lo
    );

    // 2. Direct hot PM temperature sensitivity: Stage 2 at 80 degC vs 150 degC.
    let mut spec_t80 = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    spec_t80.pm_temp_c = 80.0;
    let h_t80 = CachedStatorMotorHarness::new(spec_t80, opts.clone()).expect("harness 80C");
    let mut st_t80: Box<dyn Any + Send> = Box::new(());
    let _ = h_t80.eval_stage(0, &theta_0, false, &mut st_t80, &cancel).expect("stage 0 80C");
    let s2_t80 = h_t80.eval_stage(2, &theta_0, false, &mut st_t80, &cancel).expect("stage 2 80C");

    let mut spec_t150 = MotorTopOptSpec::ev_150kw_hairpin_ipm();
    spec_t150.pm_temp_c = 150.0;
    let h_t150 = CachedStatorMotorHarness::new(spec_t150, opts.clone()).expect("harness 150C");
    let mut st_t150: Box<dyn Any + Send> = Box::new(());
    let _ = h_t150.eval_stage(0, &theta_0, false, &mut st_t150, &cancel).expect("stage 0 150C");
    let s2_t150 = h_t150.eval_stage(2, &theta_0, false, &mut st_t150, &cancel).expect("stage 2 150C");

    let demag_80 = s2_t80.metrics["min_demag_margin_pct"];
    let demag_150 = s2_t150.metrics["min_demag_margin_pct"];
    let tq_80 = s2_t80.metrics["peak_torque_nm"];
    let tq_150 = s2_t150.metrics["peak_torque_nm"];
    assert!(
        demag_150 < demag_80,
        "ipm_motor hot PM demag: expected min_demag_margin_pct(150C) = {demag_150:.2}% < (80C) = {demag_80:.2}%"
    );
    assert!(
        tq_150 < tq_80 && tq_150 > 0.0,
        "ipm_motor hot PM torque: expected peak_torque_nm(150C) = {tq_150:.2} N*m < (80C) = {tq_80:.2} N*m"
    );

    // 3. Direct outer bridge DFM sensitivity: min_outer_bridge_m = 0.8 mm vs 2.5 mm.
    let eval_bridge_viol = |min_bridge_m: f64| -> f64 {
        let mut spec_b = MotorTopOptSpec::ev_150kw_hairpin_ipm();
        spec_b.dfm.min_outer_bridge_m = min_bridge_m;
        let h_b = CachedStatorMotorHarness::new(spec_b, opts.clone()).expect("harness bridge");
        let mut st_b: Box<dyn Any + Send> = Box::new(());
        let s0 = h_b.eval_stage(0, &theta_0, false, &mut st_b, &cancel).expect("stage 0 bridge");
        s0.constraints.iter().find(|c| c.name == "radial_bridge_m").expect("radial_bridge_m constraint").violation
    };
    let viol_08 = eval_bridge_viol(0.8e-3);
    let viol_25 = eval_bridge_viol(2.5e-3);
    assert!(
        viol_25 > viol_08,
        "ipm_motor outer bridge DFM: signed violation at 2.5 mm ({viol_25:+.4e} m) must exceed 0.8 mm ({viol_08:+.4e} m)"
    );

    // 4. Demo component perturbation: B-Spline Level-Set + Surrogate NSGA-II + overspeed 1.15 + 120 C + UQ.
    let comp = "IPM_Motor_TopOpt";
    let mut p = demo_id("topopt_ipm_motor_wltc");
    set_comp_attr(&mut p, comp, "param_mode", Value::Choice("Implicit B-Spline Level-Set".into()));
    set_comp_attr(&mut p, comp, "search_method", Value::Choice("Surrogate NSGA-II".into()));
    set_comp_attr(&mut p, comp, "overspeed_factor", Value::Num(1.15));
    set_comp_attr(&mut p, comp, "pm_temp_c", Value::Num(120.0));
    set_comp_attr(&mut p, comp, "run_uq", Value::Int(1));
    set_comp_attr(&mut p, comp, "max_evals", Value::Int(6));
    set_comp_attr(&mut p, comp, "init_doe", Value::Int(4));

    let r = run(&p, 0);
    let label = "ipm_motor/bspline_nsga2_uq";
    assert_all_finite(label, &r);
    assert_audit_pass(label, &p, &r);
    assert_viewable_topopt_2d(label, &r);

    let rebuild_pct = metric(&r, comp, "rebuild_success_pct");
    assert!((rebuild_pct - 100.0).abs() < 1e-9, "{label}: expected rebuild_success_pct == 100.0, got {rebuild_pct:.3}");
    let study = r.topopt.as_ref().expect("r.topopt study");
    let n_stage1 = study.candidates.iter().filter(|c| c.highest_stage_reached >= 1).count();
    measure("ipm_perturbed_candidates", study.candidates.len() as f64, f64::NAN);
    measure("ipm_perturbed_stage1_reached", n_stage1 as f64, f64::NAN);
    let stage0_rejections: Vec<Vec<&str>> = study
        .candidates
        .iter()
        .filter(|c| c.highest_stage_reached == 0)
        .map(|c| c.constraints.iter().filter(|k| k.violation > 0.0).map(|k| k.name.as_str()).collect())
        .collect();
    // The perturbed spec (overspeed 1.15, 120 C magnets) must still let at least one candidate pass the Stage 0 DFM
    // gate, otherwise the stress check below would never run and the case would exercise nothing past Stage 0.
    assert!(
        n_stage1 > 0,
        "{label}: no candidate reached Stage 1 ({} candidates; Stage 0 violations: {stage0_rejections:?})",
        study.candidates.len()
    );
    let p99 = opt_metric(&r, comp, "p99_von_mises_mpa")
        .unwrap_or_else(|| panic!("{label}: Stage 1 reached but p99_von_mises_mpa metric missing"));
    measure("ipm_perturbed_p99_mpa", p99, f64::NAN);
    // Observed 81.1 MPa (4 of 6 candidates reached Stage 1). A Stage-1 survivor must stay below the lamination yield
    // stress of 420 MPa (preset `rotor_yield_pa`), the physical ceiling of the allowable stress gate.
    assert!(p99.is_finite() && p99 > 0.0 && p99 < 420.0, "{label}: invalid p99_von_mises_mpa = {p99}");
    assert!(
        study.uq_report.is_some()
            && opt_metric(&r, comp, "uq_feasible_rate_pct").is_some()
            && opt_metric(&r, comp, "uq_reliability_beta").is_some(),
        "{label}: expected manufacturing tolerance UQ report and metrics when run_uq = 1"
    );
}

// -------------------------------------------------------------------------------------------------
// 8. Core topopt solvers & implicit SDF numerical edge perturbations
// -------------------------------------------------------------------------------------------------

/// Direct unit/integration edge checks for core `omp::topopt` & `omp::geom::implicit` accuracy:
/// 1. `GearboxHousingTopOpt` thin-wall rejection (`wall_thickness = 3.0 mm < 4.5 mm`) vs nominal
///    (`8.0 mm`) passing `dfm_min_wall_mm` directly without nominal override.
/// 2. `SmoothUnionAll` exact permutation invariance across 4 shuffled rib orderings (`< 1e-13`).
/// 3. `eval_compliance_unstructured` exact discrete adjoint under nonzero prescribed Dirichlet
///    displacements ($u_{\mathrm{fixed}} \ne 0$) verified against centered finite differences
///    (`rel < 1e-5`).
/// 4. `eval_fluid_cht` discrete mass and energy conservation (`< 1e-10`) at creeping ($Re = 0.01$),
///    inertial ($Re = 40$), and tiny-velocity ($10^{-8}\text{ m/s}$) regimes.
/// 5. `MmaSolver` conditioning on tiny SI-scale ($10^{-8}$) convex objectives across
///    `vol_frac` (`0.20` vs `0.80`) (Svanberg 1987, 2002).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn topopt_core_solvers_and_implicit_sdf_edge_perturbations() {
    let cancel = AtomicBool::new(false);

    // 1. GearboxHousingTopOpt thin-wall DFM rejection (3.0 mm < 4.5 mm) vs nominal (8.0 mm).
    {
        let prob = GearboxHousingTopOpt::default();
        let theta_nom = prob.baseline().expect("gearbox baseline");
        let mut st_nom: Box<dyn Any + Send> = Box::new(());
        let s0_nom = prob.eval_stage(0, &theta_nom, false, &mut st_nom, &cancel).expect("gearbox nominal stage 0");
        let wall_nom = s0_nom
            .constraints
            .iter()
            .find(|c| c.name == "dfm_min_wall_mm")
            .expect("dfm_min_wall_mm constraint on nominal");
        assert!(
            wall_nom.is_feasible() && wall_nom.measured >= 4.5,
            "gearbox nominal (wall_t=8mm) should pass dfm_min_wall_mm >= 4.5 mm, got measured={:.3} mm (viol={:+.3})",
            wall_nom.measured,
            wall_nom.violation
        );

        let mut theta_thin = theta_nom.clone();
        theta_thin[0] = 0.003; // 3.0 mm < dfm_spec.min_wall_m (4.5 mm)
        let mut st_thin: Box<dyn Any + Send> = Box::new(());
        let s0_thin = prob.eval_stage(0, &theta_thin, false, &mut st_thin, &cancel).expect("gearbox thin-wall stage 0");
        let wall_thin = s0_thin
            .constraints
            .iter()
            .find(|c| c.name == "dfm_min_wall_mm")
            .expect("dfm_min_wall_mm constraint on thin wall");
        assert!(
            !wall_thin.is_feasible() && wall_thin.violation > 0.0 && wall_thin.measured < 4.5,
            "gearbox thin wall (wall_t=3mm) must fail dfm_min_wall_mm (< 4.5 mm), got measured={:.3} mm (viol={:+.3})",
            wall_thin.measured,
            wall_thin.violation
        );
    }

    // 2. SmoothUnionAll permutation invariance across 4 shuffled rib orderings (< 1e-13).
    {
        let ribs = [
            Implicit3D::Box { center: [-0.04, 0.01, 0.0], half_extents: [0.006, 0.045, 0.025] },
            Implicit3D::Box { center: [0.00, -0.005, 0.01], half_extents: [0.005, 0.040, 0.028] },
            Implicit3D::RoundedBox {
                center: [0.035, 0.008, -0.005],
                half_extents: [0.007, 0.038, 0.022],
                radius: 0.002,
            },
            Implicit3D::Capsule3D { a: [-0.03, -0.02, -0.015], b: [0.04, 0.02, 0.015], radius: 0.007 },
        ];
        let perms: [[usize; 4]; 4] = [[0, 1, 2, 3], [3, 1, 0, 2], [2, 3, 1, 0], [1, 0, 3, 2]];
        let k = 0.008;
        let unions: Vec<Implicit3D> = perms
            .iter()
            .map(|p| Implicit3D::SmoothUnionAll { items: p.iter().map(|&idx| ribs[idx].clone()).collect(), k })
            .collect();

        let probes = [
            [0.0, 0.0, 0.0],
            [-0.038, 0.012, 0.004],
            [0.018, -0.002, 0.008],
            [0.035, 0.005, -0.004],
            [0.08, 0.06, 0.05],
            [-0.02, 0.03, -0.01],
        ];
        for &pt in &probes {
            let v_ref = unions[0].eval(pt);
            for (pi, u) in unions.iter().enumerate().skip(1) {
                let v = u.eval(pt);
                assert!(
                    (v - v_ref).abs() < 1e-13,
                    "Implicit3D::SmoothUnionAll perm {pi} differed at {pt:?}: {v:.16e} vs {v_ref:.16e} (diff {:.3e})",
                    (v - v_ref).abs()
                );
            }
        }

        // Also check 2D SmoothUnionAll permutation invariance across 4 permutations.
        let disks = [
            Implicit2D::Circle { center: [-0.02, 0.00], radius: 0.012 },
            Implicit2D::Circle { center: [0.00, 0.015], radius: 0.010 },
            Implicit2D::Circle { center: [0.02, -0.005], radius: 0.011 },
            Implicit2D::Circle { center: [0.005, -0.018], radius: 0.009 },
        ];
        let u2_ref =
            Implicit2D::SmoothUnionAll { items: perms[0].iter().map(|&idx| disks[idx].clone()).collect(), k: 0.006 };
        for &pt in &[[0.0, 0.0], [-0.01, 0.008], [0.012, -0.010], [0.05, 0.04]] {
            let v_ref = u2_ref.eval(pt);
            for &p in &perms[1..] {
                let u2 =
                    Implicit2D::SmoothUnionAll { items: p.iter().map(|&idx| disks[idx].clone()).collect(), k: 0.006 };
                let v = u2.eval(pt);
                assert!(
                    (v - v_ref).abs() < 1e-13,
                    "Implicit2D::SmoothUnionAll perm {p:?} differed at {pt:?}: diff {:.3e}",
                    (v - v_ref).abs()
                );
            }
        }
    }

    // 3. eval_compliance_unstructured under nonzero prescribed displacement (u_fixed != 0) vs centered FD.
    {
        let (nx, ny) = (4usize, 2usize);
        let mesh = build_small_rect_tri3_mesh(nx, ny, 0.20, 0.10);
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, 0.30, PlaneKind::Stress, 0.01).expect("elastic workspace");
        let nid = |ix: usize, iy: usize| -> usize { ix * (ny + 1) + iy };

        let mut fixed_dofs = Vec::new();
        for iy in 0..=ny {
            let n = nid(0, iy);
            // Nonzero prescribed translation + shear on left clamp
            fixed_dofs.push((2 * n, 1.5e-4 * (1.0 + 0.2 * iy as f64)));
            fixed_dofs.push((2 * n + 1, -0.8e-4));
        }
        // Additional nonzero prescribed vertical displacement on top-right node
        fixed_dofs.push((2 * nid(nx, ny) + 1, 2.0e-4));

        let mut forces = vec![0.0; ws.ndof()];
        forces[2 * nid(nx, 0)] = 2500.0;
        forces[2 * nid(nx, 0) + 1] = -4000.0;
        forces[2 * nid(nx, 1) + 1] = -3000.0;

        let elem_moduli: Vec<f64> = (0..ws.n_elems).map(|e| (0.5 + 0.08 * e as f64) * 1.0e11).collect();
        let opts = SolidSolverOptions::default();
        let mut cache = SolidSolverCache::default();
        let lc = [LoadCase { forces: &forces, weight: 1.0 }];

        let base = eval_compliance_unstructured(&ws, &elem_moduli, &fixed_dofs, None, &lc, &opts, &mut cache)
            .expect("compliance with nonzero u_fixed");

        let max_grad = base.d_compliance_de.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        assert!(max_grad > 0.0, "nonzero u_fixed compliance sensitivity should be nontrivial");

        for e in 0..ws.n_elems {
            let h = 1e-5 * elem_moduli[e];
            let mut ep = elem_moduli.clone();
            let mut em = elem_moduli.clone();
            ep[e] += h;
            em[e] -= h;
            let cp = eval_compliance_unstructured(&ws, &ep, &fixed_dofs, None, &lc, &opts, &mut cache)
                .expect("fd +")
                .compliance;
            let cm = eval_compliance_unstructured(&ws, &em, &fixed_dofs, None, &lc, &opts, &mut cache)
                .expect("fd -")
                .compliance;
            let fd = (cp - cm) / (2.0 * h);
            let adj = base.d_compliance_de[e];
            let denom = fd.abs().max(1e-3 * max_grad);
            let err = (adj - fd).abs() / denom;
            assert!(
                err < 1e-5,
                "nonzero u_fixed adjoint mismatch at elem {e}: adj={adj:.6e} vs fd={fd:.6e} (rel={err:.3e})"
            );
        }
    }

    // 4. eval_fluid_cht at Re = 0.01 (creeping), Re = 40.0 (inertial), and tiny velocity (1e-8 m/s).
    {
        let (nx, ny) = (12usize, 8usize);
        let rho_field: Vec<f64> =
            (0..nx * ny).map(|k| if (k % ny) >= 2 && (k % ny) <= 5 { 0.85 } else { 0.25 }).collect();

        let check_cht_regime = |label: &str, prob: &FluidChtProblem| {
            let mut cache = FluidChtSolverCache::default();
            let ev = eval_fluid_cht(prob, &rho_field, true, &mut cache)
                .unwrap_or_else(|e| panic!("{label}: eval_fluid_cht failed: {e}"));
            assert!(
                ev.pressure_drop_pa.is_finite()
                    && ev.max_heated_temp_k.is_finite()
                    && ev.d_objective_drho.iter().all(|v| v.is_finite()),
                "{label}: non-finite primal or adjoint output"
            );
            assert!(
                ev.mass_imbalance_rel < 1e-10,
                "{label}: mass_imbalance_rel = {:.3e} >= 1e-10",
                ev.mass_imbalance_rel
            );
            assert!(
                ev.energy_imbalance_rel < 1e-10,
                "{label}: energy_imbalance_rel = {:.3e} >= 1e-10",
                ev.energy_imbalance_rel
            );
        };

        // Creeping regime: Re = 0.01
        let mut p_creep = FluidChtProblem::cold_plate_cht_2d(nx, ny, 0.50);
        p_creep.include_convection = true;
        let mu_creep = p_creep.rho_fluid_kg_m3 * 0.02 * 0.024 / 0.01;
        p_creep.alpha_max *= mu_creep / p_creep.mu_pa_s;
        p_creep.mu_pa_s = mu_creep;
        check_cht_regime("fluid_cht/Re_0.01", &p_creep);

        // Inertial regime: Re = 40.0
        let mut p_inert = FluidChtProblem::cold_plate_cht_2d(nx, ny, 0.50);
        p_inert.include_convection = true;
        p_inert.mu_pa_s = p_inert.rho_fluid_kg_m3 * 0.02 * 0.024 / 40.0;
        check_cht_regime("fluid_cht/Re_40.0", &p_inert);

        // Tiny inlet velocity: u_max = 1e-8 m/s
        let mut p_tiny = FluidChtProblem::cold_plate_cht_2d(nx, ny, 0.50);
        p_tiny.include_convection = true;
        for bc in &mut p_tiny.west_bc {
            if let FlowBoundaryBc::Inlet { u_n, .. } = bc {
                *u_n *= 1e-8 / 0.02;
            }
        }
        check_cht_regime("fluid_cht/u_1e-8", &p_tiny);
    }

    // 5. MmaSolver on tiny SI-scale objective (1e-8) with vol_frac sweep (0.20 vs 0.80).
    {
        let n = 12usize;
        let weights: Vec<f64> = (0..n).map(|j| 1.0 + 0.3 * j as f64).collect();
        let scale = 1e-8_f64;

        let solve_tiny_mma = |vol_frac: f64| -> (f64, f64, f64) {
            let cfg = MmaConfig::new(n, 1);
            let mut mma = MmaSolver::new(cfg).expect("MmaSolver::new");
            let mut x = vec![vol_frac; n];
            let eval_f = |xv: &[f64]| -> (f64, Vec<f64>) {
                let mut f0 = 0.0;
                let mut df = Vec::with_capacity(n);
                for j in 0..n {
                    let denom = xv[j] + 0.05;
                    f0 += scale * weights[j] / denom;
                    df.push(-scale * weights[j] / (denom * denom));
                }
                (f0, df)
            };
            let (f_init, _) = eval_f(&x);
            let dg0 = vec![1.0 / n as f64; n];
            for _ in 0..40 {
                let (f0, df0) = eval_f(&x);
                let g0 = x.iter().sum::<f64>() / n as f64 - vol_frac;
                x = mma.step(&x, f0, &df0, &[g0], std::slice::from_ref(&dg0)).expect("MmaSolver::step");
                assert!(
                    x.iter().all(|v| v.is_finite() && *v >= -1e-12 && *v <= 1.0 + 1e-12),
                    "MmaSolver tiny-scale iterate out of bounds for vol_frac={vol_frac}: {x:?}"
                );
            }
            let (f_final, _) = eval_f(&x);
            let g_final = x.iter().sum::<f64>() / n as f64 - vol_frac;
            (f_init, f_final, g_final)
        };

        let (f0_20, ff_20, g_20) = solve_tiny_mma(0.20);
        let (f0_80, ff_80, g_80) = solve_tiny_mma(0.80);
        assert!(
            ff_20 < f0_20 && g_20 <= 1e-3,
            "MmaSolver tiny-scale vf=0.20 failed: f {f0_20:.4e} -> {ff_20:.4e}, g={g_20:+.4e}"
        );
        assert!(
            ff_80 < f0_80 && g_80 <= 1e-3,
            "MmaSolver tiny-scale vf=0.80 failed: f {f0_80:.4e} -> {ff_80:.4e}, g={g_80:+.4e}"
        );
        assert!(
            ff_80 < ff_20,
            "MmaSolver tiny-scale: expected strictly lower objective at vf=0.80 ({ff_80:.4e}) than vf=0.20 ({ff_20:.4e})"
        );
    }
}
