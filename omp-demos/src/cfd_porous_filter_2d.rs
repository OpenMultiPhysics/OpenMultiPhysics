#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Porous media (Darcy–Forchheimer) filter and inline axial fan in a 2D duct (`cfd_body` in
/// `"Porous / fan blockage"` mode, D2Q9 `128 × 32` lattice, `dx = 0.005 m`, `bc_x = Far field`,
/// `bc_y = Periodic`, `ρ = 1.2 kg/m³`, `ν = 0.01 m²/s`, `μ = 0.012 Pa·s`, `τ = 0.80`).
///
/// Two cases compare the passive filter against an inline fan-boosted duct:
/// - **Filter zone** (`L_f = 0.16 m`, `K = 2.0e-3 m²`, `C₂ = 5.0 1/m`):
///   `omp-lbm` applies Darcy–Forchheimer acceleration drag `a = −(ν/K)·u − C₂·|u|·u`, giving the
///   1D steady pressure drop (equivalent to `0.5·ρ·C₂_eff·U²·L` with `C₂_eff = 2·C₂`):
///   `Δp_filter = (μ/K)·U·L_f + ρ·C₂·U²·L_f = 0.96·U + 0.96·U²` Pa (equal Darcy and Forchheimer
///   contributions at `U = 1.0 m/s`).
/// - **Inline fan zone** (`L_fan = 0.10 m`, `fan_dir = +x`, `Δp_fan(U) = Δp₀ − k_fan·U²`):
///   off in Case 1 (`Δp₀ = 0`, `k_fan = 0`) and active in Case 2 (`Δp₀ = 5.0 Pa`,
///   `k_fan = 1.5 Pa·s²/m²`).
/// - **Operating-point balance**: with lattice speed of sound `c_s = (1/√3)·(u_ref/u_lat) = 11.55 m/s`
///   (`2·ρ·c_s = 27.71 Pa·s/m`) and `U∞ = 1.0 m/s`, the far-field impedance satisfies
///   `2·ρ·c_s·(U∞ − U) = Δp_filter(U) − Δp_fan(U)`:
///   - Case 1 (*Passive filter*): `U ≈ 0.937 m/s`, `Δp_Darcy ≈ 0.90 Pa`, `Δp_Forch ≈ 0.84 Pa`,
///     total filter drop `Δp_filter = p_Inlet − p_Mid ≈ 1.74 Pa`, `Δp_fan ≈ 0 Pa`.
///   - Case 2 (*Fan-boosted duct*): `U ≈ 1.047 m/s`, `Δp_filter ≈ 2.06 Pa` (`1.01 + 1.05 Pa`),
///     `Δp_fan = p_Outlet − p_Mid ≈ 3.36 Pa`, net duct pressure rise `p_Outlet − p_Inlet ≈ +1.30 Pa`
///     (isolated zero-net-head fan–filter intersection `Δp_filter = Δp_fan` is `U* ≈ 1.24 m/s`,
///     `Δp* ≈ 2.68 Pa`).
pub fn build() -> Project {
    let mut b = B::new(
        "Porous filter and inline axial fan in a 2D duct (Darcy-Forchheimer, cases)",
        "Uniform 2D plug duct (0.64 m × 0.16 m, 128 × 32 D2Q9 cells, dx = 5 mm, far-field x faces at U∞ = 1.0 m/s, \
         periodic y faces, ρ = 1.2 kg/m³, ν = 0.01 m²/s, μ = 0.012 Pa·s, τ = 0.80) containing two series volumetric \
         blockage zones (`cfd_body` in 'Porous / fan blockage' mode): an upstream Darcy–Forchheimer porous filter \
         (L_f = 0.16 m, permeability K = 2.0×10⁻³ m², inertial coefficient C₂ = 5.0 1/m) and a downstream inline axial \
         fan (L_fan = 0.10 m, fan curve Δp_fan = Δp₀ − k_fan·U² along +x). Case parameters [fan_dp0] and [fan_slope] \
         compare Case 1 (Passive filter: Δp₀ = 0 Pa, k_fan = 0 Pa·s²/m²) against Case 2 (Fan-boosted duct: \
         Δp₀ = 5.0 Pa, k_fan = 1.5 Pa·s²/m²). Analytic Darcy–Forchheimer check: with `omp-lbm` volumetric drag \
         −(ν/K)·u − C₂·|u|·u (matching 0.5·ρ·C₂_eff·U²·L with C₂_eff = 2·C₂), the steady filter pressure drop is \
         Δp_filter = (μ/K)·U·L_f + ρ·C₂·U²·L_f = 0.96·U + 0.96·U² Pa (50/50 viscous/inertial split at 1 m/s). \
         Operating-point balance with the far-field acoustic impedance 2·ρ·c_s·(U∞ − U) = Δp_filter(U) − Δp_fan(U) \
         (c_s = 11.55 m/s, 2·ρ·c_s = 27.71 Pa·s/m): Case 1 settles at U ≈ 0.937 m/s with Δp_filter = p_Inlet − p_Mid \
         ≈ 1.74 Pa (0.90 Pa Darcy + 0.84 Pa Forchheimer) and Δp_fan ≈ 0 Pa; Case 2 accelerates the duct to \
         U ≈ 1.047 m/s with Δp_filter ≈ 2.06 Pa, Δp_fan = p_Outlet − p_Mid ≈ 3.36 Pa, and a net pressure boost \
         p_Outlet − p_Inlet ≈ +1.30 Pa (isolated fan–filter intersection Δp_filter = Δp_fan lies at U* ≈ 1.24 m/s, \
         Δp* ≈ 2.68 Pa). CFD view: pressure drop across the filter and pressure jump across the fan; Plots: 'Inlet' \
         pressure difference (Δp_filter), 'Outlet' pressure difference (Δp_fan), and duct velocity x.",
    );

    let dom = b.add(
        "cfd_domain",
        "Duct",
        380.0,
        280.0,
        &[
            ("dim", ch(DIMS[0])),
            ("depth", n(1.0)),
            ("cells", i(128)),
            ("fluid", ch(FLUIDS[2])),
            ("rho", n(1.2)),
            ("nu", n(0.01)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("gravity", no()),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[1])),
            ("u_ref", n(1.0)),
            ("u_lat", n(0.05)), // dx = 0.005 m, dt = 2.5e-4 s, ν_lat = 0.10, τ = 0.80
            ("frame_px", i(256)),
        ],
    );
    b.set_geom(dom, rect_asset("Duct", [0.0, 0.0], [0.64, 0.16], 0.0));

    let filter = b.add(
        "cfd_body",
        "Porous filter",
        220.0,
        110.0,
        &[
            ("source", ch(BODY_SOURCES[2])),
            ("porous_center", v3(-0.08, 0.0, 0.0)),
            ("porous_size", v3(0.16, 0.20, 1.0)),
            ("porous_k", n(2.0e-3)),
            ("forchheimer_c2", n(5.0)),
            ("fan_dp0", n(0.0)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(0.0)),
        ],
    );

    let fan = b.add(
        "cfd_body",
        "Inline fan",
        540.0,
        110.0,
        &[
            ("source", ch(BODY_SOURCES[2])),
            ("porous_center", v3(0.13, 0.0, 0.0)),
            ("porous_size", v3(0.10, 0.20, 1.0)),
            ("porous_k", n(0.0)),
            ("forchheimer_c2", n(0.0)),
            ("fan_dp0", Value::Param("fan_dp0".into())),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", Value::Param("fan_slope".into())),
        ],
    );

    let inlet = b.add(
        "cfd_probe",
        "Inlet",
        60.0,
        110.0,
        &[("pos", v3(-0.24, 0.0, 0.0)), ("ref_probe", txt("Mid"))],
    );
    let mid = b.add(
        "cfd_probe",
        "Mid",
        380.0,
        110.0,
        &[("pos", v3(0.04, 0.0, 0.0))],
    );
    let outlet = b.add(
        "cfd_probe",
        "Outlet",
        700.0,
        110.0,
        &[("pos", v3(0.25, 0.0, 0.0)), ("ref_probe", txt("Mid"))],
    );

    for comp in [inlet, filter, mid, fan, outlet] {
        b.con(comp, "domain", dom, "objects");
    }

    b.p.cases.cases = vec![
        Case { name: "Passive filter".into(), active: true },
        Case { name: "Fan-boosted duct".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "fan_dp0".into(),
            unit: "Pa".into(),
            description: "inline axial fan zero-flow pressure rise Δp₀".into(),
            values: vec![0.0, 5.0],
        },
        CaseParam {
            name: "fan_slope".into(),
            unit: "Pa·s²/m²".into(),
            description: "inline axial fan quadratic pressure drop k_fan".into(),
            values: vec![0.0, 1.5],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.80;
    s.dt = 0.02;
    s.out_dt = 0.02;
    b.p
}
