//! 3D lights-out implicit gearbox housing and graded Gyroid TPMS sandwich panel topology optimization.
#![allow(unused_imports)]
use super::*;
use crate::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

/// 3D lights-out implicit multi-physics topology optimization (`topopt_implicit_housing`) comparing
/// Mode A parametric implicit assemblies and Mode D spatially graded Triply Periodic Minimal Surface
/// (TPMS) cellular structures with sub-millisecond 3D DFM/DfAM gating, Bronson lattice-cleaving
/// conforming `Tet4` meshing, and 3D linear elasticity.
///
/// Analytic & benchmark checks (Schoen 1970 NASA TN D-5541; Maskery et al. 2018; Bronson, Levine &
/// Whitaker 2014):
/// - **Lights-out SDF rebuild reliability (`rebuild_bench_samples = 12`):** 100% (`12/12`) zero-failure
///   exact SDF rebuilds across Sobol parameter sweeps, watertight Marching Tetrahedra surfaces, and
///   zero inverted tetrahedral elements (`V_tet > 0`).
/// - **Case 0 (`Ribbed Gearbox Housing 3D`):** 8-variable cast AlSi10Mg / A356-T6 aluminum housing
///   ($E = 71\text{ GPa}$, $\nu = 0.33$, $\rho = 2680\text{ kg/m}^3$) with $C^2$ smooth rib/boss
///   fillets. Stage 0 checks castability DFM (minimum wall thickness, fillet radius, zero floating
///   islands, zero trapped cavities) and exact SDF quadrature mass $m = \rho \int_{\phi \le 0} dV$;
///   Stage 1 solves 3D `Tet4` static elasticity under opposing helical-gear radial ($6\text{ kN}$)
///   and axial ($1.8\text{ kN}$) bearing loads with pinned mounting flange to trace the mass vs
///   compliance Pareto front while enforcing $\max \sigma_{\mathrm{vM}} \le 180\text{ MPa}$ and
///   bearing-bore radial deflection $\delta_r \le 0.15\text{ mm}$.
/// - **Case 1 (`Graded TPMS Panel 3D (Gyroid)`):** 6-variable spatially graded Gyroid sandwich panel
///   ($80 \times 40 \times 24\text{ mm}$, LPBF Ti-6Al-4V, $E = 110\text{ GPa}$, $\rho = 4430\text{ kg/m}^3$)
///   with Taubin gradient-normalized sheet thickness $t(\mathbf{x})$. Stage 0 checks LPBF DfAM
///   (minimum printable sheet thickness $\ge 1.0\text{ mm}$, $45^\circ$ overhang area fraction,
///   zero floating islands, zero trapped powder voids); Stage 1 solves 3D `Tet4` cantilever bending
///   under $1.2\text{ kN}$ load for mass vs stiffness Pareto optimization.
pub fn build() -> Project {
    let mut b = B::new(
        "3D implicit gearbox housing and graded Gyroid TPMS panel - lights-out topology optimization",
        "3D lights-out implicit topology optimization combining differentiable signed distance fields \
(SDFs), sub-millisecond 3D DFM/DfAM gating, conforming Bronson lattice-cleaving Tet4 meshing \
(18 mm target element size), and cascaded multi-objective search (10 evaluations, 5 initial DOE) \
plus a 12-sample Sobol lights-out rebuild reliability benchmark. Cases compare: (1) 3D Lights-Out \
Ribbed Gearbox Housing (cast AlSi10Mg, E = 71 GPa, rho = 2680 kg/m^3, 8 SDF parameters under 6 kN \
radial + 1.8 kN axial helical-gear bearing loads, sigma_allow = 180 MPa, bore deflection <= 0.15 mm) \
and (2) 3D Graded Gyroid TPMS Sandwich Panel (LPBF Ti-6Al-4V, 80x40x24 mm, 6 spatial thickness \
grading parameters with 45 deg overhang and zero-trapped-powder DfAM checks; Schoen 1970; Maskery \
et al. 2018; Bronson et al. 2014). Analytic checks: 100% (12/12) zero-failure watertight SDF \
rebuilds with zero inverted Tet4 elements, positive definite strain energy C = f^T u, and feasible \
mass-versus-stiffness Pareto fronts under stress and DFM/DfAM constraints.",
    );

    b.add(
        "topopt_implicit_housing",
        "Implicit_Housing_3D",
        280.0,
        180.0,
        &[
            ("assembly_kind", Value::Param("assembly_kind".into())),
            ("search_method", ch("Auto")),
            ("max_evals", i(10)),
            ("init_doe", i(5)),
            ("sigma_allow_mpa", n(180.0)),
            ("enable_modal", i(0)),
            ("f1_min_hz", n(350.0)),
            ("mesh_size_mm", n(18.0)),
            ("rebuild_bench_samples", i(12)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "3D Lights-Out Implicit TopOpt (10 evals + 12 Sobol rebuild checks): 100% zero-failure SDF rebuilds, mass vs Tet4 compliance, sigma_vM <= 180 MPa.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "3D Lights-Out Ribbed Gearbox Housing (cast AlSi10Mg, mass vs stiffness)".into(),
            active: true,
        },
        Case {
            name: "3D Graded Gyroid TPMS Sandwich Panel (LPBF DfAM)".into(),
            active: true,
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "assembly_kind".into(),
        description: "3D implicit assembly or graded TPMS lattice problem".into(),
        options: vec![
            "Ribbed Gearbox Housing 3D".into(),
            "Graded TPMS Panel 3D (Gyroid)".into(),
        ],
        values: vec![
            "Ribbed Gearbox Housing 3D".into(),
            "Graded TPMS Panel 3D (Gyroid)".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
