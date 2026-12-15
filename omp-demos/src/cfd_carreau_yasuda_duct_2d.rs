#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, DIMS, FLUIDS, RHEOLOGIES};
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Non-Newtonian shear-thinning flow in a 2D duct using Carreau–Yasuda rheology (`cfd_domain.rheology`),
/// comparing Case 1 (`"Newtonian"`) vs. Case 2 (`"Carreau-Yasuda"`) via `ChoiceCaseParam`.
///
/// Duct `0.40 m × 0.10 m` (`160 × 40` D2Q9 lattice, `dx = 2.5 mm`, 38 fluid rows so effective
/// bounce-back height `H_eff = 38·dx = 0.095 m`, `bc_x = Far field` at `U∞ = 0.50 m/s`,
/// `bc_y = No-slip walls`, `ρ = 1.2 kg/m³`, `u_ref = 0.75 m/s`, `u_lat = 0.03`, `dt_lbm = 1.0e-4 s`,
/// `τ₀ = 1.076`, `τ_∞ = 0.596`).
///
/// Analytic reference across the `L = 0.20 m` probe span (`Up` at `x = −0.10 m`, `Down` at `+0.10 m`):
/// - **Case 1 (Newtonian, `ν = ν₀ = 0.012 m²/s`)**: laminar planar Poiseuille flow satisfies
///   `Δp = 8·ρ·ν₀·U_cl·L / H_eff²` with constant hydraulic resistance
///   `R_Newt = Δp / U_cl = 8·ρ·ν₀·L / H_eff² = 2.55 Pa·s/m` (at `U_cl ≈ 0.61 m/s`, `Δp ≈ 1.57 Pa`;
///   near-wall velocity at `y = 0.035 m`, `y/(H_eff/2) = 0.737`, follows the parabola
///   `u / U_cl = 1 − (2y/H_eff)² ≈ 0.46`).
/// - **Case 2 (Carreau–Yasuda, `ν₀ = 0.012 m²/s`, `ν_∞ = 0.002 m²/s`, `λ = 1.0 s`, `n = 0.4`, `a = 2.0`)**:
///   local viscosity `ν(γ̇) = ν_∞ + (ν₀ − ν_∞)·[1 + (λ·γ̇)^a]^((n−1)/a)` drops from `ν₀` at the
///   zero-shear centerline to `ν(γ̇_w) ≈ 0.0033 m²/s ≈ 0.28·ν₀` at the high-shear walls
///   (`γ̇_w ≈ 6·U_b/H_eff ≈ 30 s⁻¹`). Shear-thinning blunts the velocity profile (`u_wall / U_cl`
///   rises above the Newtonian `0.46`), raises throughput (`U_CY > U_Newt`), and cuts both pressure
///   drop (`Δp_CY < 0.70·Δp_Newt`) and hydraulic resistance (`(Δp/U_cl)_CY < 0.65·R_Newt`, typically
///   `≈ 40–55 %` of Newtonian).
pub fn build() -> Project {
    let mut b = B::new(
        "Non-Newtonian shear-thinning flow in a 2D duct (Carreau-Yasuda vs. Newtonian, cases)",
        "Steady laminar flow through a 0.40 m × 0.10 m 2D duct (160 × 40 D2Q9 lattice, dx = 2.5 mm, 38 fluid rows \
         giving effective height H_eff = 0.095 m, no-slip y walls, far-field x faces at U∞ = 0.50 m/s, ρ = 1.2 kg/m³, \
         τ₀ = 1.076, τ_∞ = 0.596). Dropdown case parameter [rheology] compares Case 1 (Newtonian at constant \
         ν = ν₀ = 0.012 m²/s) against Case 2 (Carreau–Yasuda shear-thinning: ν(γ̇) = ν_∞ + (ν₀ − ν_∞)·[1 + (λ·γ̇)^a]^((n−1)/a) \
         with ν₀ = 0.012 m²/s, ν_∞ = 0.002 m²/s, λ = 1.0 s, n = 0.4, a = 2.0, computed locally from the LBM \
         non-equilibrium strain-rate tensor). Analytic checks between probes 'Up' (x = −0.10 m) and 'Down' \
         (x = +0.10 m, span L = 0.20 m): (1) the Newtonian baseline obeys planar Poiseuille theory \
         Δp = 8·ρ·ν₀·U_cl·L / H_eff² with hydraulic resistance R_Newt = Δp/U_cl = 8·ρ·ν₀·L / H_eff² = 2.55 Pa·s/m \
         (Δp ≈ 1.57 Pa at U_cl ≈ 0.61 m/s) and parabolic near-wall speed ratio u(0.035 m)/U_cl ≈ 0.46; \
         (2) under Carreau–Yasuda shear-thinning, wall shear rates γ̇_w ≈ 30 s⁻¹ reduce the near-wall viscosity to \
         ν(γ̇_w) ≈ 0.28·ν₀, blunting the velocity profile (higher 'Near-wall' speed ratio), increasing centerline \
         throughput (U_CY > U_Newt), and lowering both pressure drop (Δp_CY < 0.70·Δp_Newt) and hydraulic resistance \
         (Δp/U_cl drops to ≈ 40–55 % of the Newtonian value). CFD view: parabolic vs. plug-like velocity profiles \
         and axial pressure gradient; Plots: 'Up' pressure difference (Δp) and 'Up' / 'Near-wall' velocity x.",
    );

    let dom = b.add(
        "cfd_domain",
        "Duct",
        360.0,
        260.0,
        &[
            ("dim", ch(DIMS[0])),
            ("depth", n(1.0)),
            ("cells", i(160)),
            ("fluid", ch(FLUIDS[2])),
            ("rho", n(1.2)),
            ("nu", n(0.012)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("gravity", no()),
            ("rheology", Value::Param("rheology".into())),
            ("nu_zero", n(0.012)),
            ("nu_inf", n(0.002)),
            ("cy_lambda", n(1.0)),
            ("cy_n", n(0.4)),
            ("cy_a", n(2.0)),
            ("u_inf", f(FnSpec::Const { v: 0.50 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[2])),
            ("u_ref", n(0.75)),
            ("u_lat", n(0.03)), // dx = 2.5 mm, dt = 1e-4 s, τ₀ = 1.076, τ_∞ = 0.596
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Duct", [0.0, 0.0], [0.40, 0.10], 0.0));

    let up = b.add(
        "cfd_probe",
        "Up",
        160.0,
        100.0,
        &[("pos", v3(-0.10, 0.0, 0.0)), ("ref_probe", txt("Down"))],
    );
    let wall = b.add(
        "cfd_probe",
        "Near-wall",
        360.0,
        100.0,
        &[("pos", v3(0.0, 0.035, 0.0))],
    );
    let down = b.add(
        "cfd_probe",
        "Down",
        560.0,
        100.0,
        &[("pos", v3(0.10, 0.0, 0.0))],
    );

    for probe in [up, wall, down] {
        b.con(probe, "domain", dom, "objects");
    }

    b.p.cases.cases = vec![
        Case { name: "Newtonian".into(), active: true },
        Case { name: "Carreau-Yasuda".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "rheology".into(),
        description: "fluid viscosity model (constant Newtonian vs. Carreau-Yasuda shear-thinning)".into(),
        options: RHEOLOGIES.iter().map(|s| (*s).into()).collect(),
        values: vec![RHEOLOGIES[0].into(), RHEOLOGIES[1].into()],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.70;
    s.dt = 0.02;
    s.out_dt = 0.02;
    b.p
}
