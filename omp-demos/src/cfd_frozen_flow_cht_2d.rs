#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS, HEAT_MODES};
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Frozen-flow conjugate heat transfer (CHT) acceleration (`frozen_flow_after` / `FROZEN_FLOW 1`):
/// heated electronics block in a 2D air cooling channel coupled to a lumped thermal network.
///
/// Channel `0.16 m × 0.04 m` (`160 × 40` D2Q9/D2Q5 lattice, `dx = 1.0 mm`, `bc_x = Far field`,
/// `bc_y = No-slip walls`, Air at `20 °C`: `ρ = 1.204 kg/m³`, `ν = 1.516e-5 m²/s`,
/// `k = 0.0257 W/(m·K)`, `c_p = 1005 J/(kg·K)`, `Pr = 0.714`, `buoyancy = false`).
/// At `U∞ = 0.06 m/s`, `u_ref = 0.12 m/s`, `u_lat = 0.09`, `dt_lbm = 7.5e-4 s`, `τ = 0.534`,
/// `τ_T = 0.564`. A `12 mm × 10 mm` electronics block (`Re_D ≈ 40`, perimeter `A = 0.044 m²` per
/// 1 m depth, heat capacity `C = 1.5 J/K`, heat dissipation `P = 15 W`) develops a steady laminar
/// wake over `t ∈ [0, 3.5 s]`. At `t_freeze = 3.5 s`, `FROZEN_FLOW 1` freezes the momentum LBM and
/// only the thermal lattice and lumped thermal node continue advancing to `t_end = 15.0 s`.
///
/// Analytic & physics checks:
/// - **Velocity freeze**: once `FROZEN_FLOW 1` triggers at `t = 3.5 s`, `'Wake probe'` velocity and
///   `'Cooling channel'` `max. flow speed` stay strictly stationary (`Δu < 1e-5 m/s`) while the
///   thermal wake and block temperature continue climbing to steady state.
/// - **Global energy balance**: at thermal steady state (`t → 15 s`, `~4.5–5.5 τ_th`), `'Heated chip'`
///   `heat flow` converges to `P = 15.0 W`, and the channel bulk outlet temperature rise satisfies
///   `ΔT_bulk = P / (ρ·U∞·H·c_p) = 15.0 / (2.89e-3 × 1005) ≈ 5.16 K`.
/// - **Nusselt / film coefficient**: at `Re_D ≈ 40, Pr = 0.714`, laminar cross-flow correlations
///   (Hilpert / Churchill–Bernstein for `D_eq = 11 mm`) give `Nu_D ≈ 3.5`, `h ≈ 8.2 W/(m²·K)`;
///   resolved LBM on the `12 × 10`-cell staircase wall yields `h_LBM ≈ 10–13 W/(m²·K)`
///   (`h·A ≈ 0.44–0.57 W/K`), steady temperature rise `ΔT_ss = P/(h·A) ≈ 26–34 K`
///   (`T_chip ≈ 319–327 K`), and thermal time constant `τ_th = C/(h·A) ≈ 2.6–3.4 s`.
pub fn build() -> Project {
    let mut b = B::new(
        "Frozen-flow CHT cooling of a heated electronics block (2D CFD + thermal network)",
        "A heated 12 mm × 10 mm electronics package (P = 15 W per metre depth, thermal mass C = 1.5 J/K per metre) \
         sits inside a 0.16 m × 0.04 m 2D air cooling channel (160 × 40 D2Q9/D2Q5 lattice, dx = 1 mm, Air at 20 °C, \
         U∞ = 0.06 m/s, Re_D ≈ 40, no-slip y walls, buoyancy off so forced-convection momentum decouples from \
         temperature). During t ∈ [0, 3.5 s] (> 1.3 channel transits), momentum and thermal LBM run coupled until \
         the laminar channel profile and recirculation wake establish. At t = 3.5 s ('Freeze flow after time'), \
         `omp-lbm` executes `FROZEN_FLOW 1`: momentum collision and streaming stop and the velocity field remains \
         strictly stationary (Δu < 10⁻⁵ m/s on 'Wake probe' and 'Cooling channel' max. flow speed), while the \
         resolved thermal lattice and lumped thermal node continue advancing to thermal steady state at t = 15 s \
         at a fraction of the computational cost. Analytic checks: (1) global steady energy balance gives wall \
         heat flow Q_wall → P = 15.0 W and channel bulk temperature rise ΔT_bulk = P/(ρ·U∞·H·c_p) = \
         15.0 / (2.89×10⁻³ × 1005) ≈ 5.16 K; (2) laminar cross-flow Nusselt correlations at Re_D ≈ 40, Pr = 0.714 \
         (D_eq = 11 mm, wetted area A = 0.044 m²/m) predict Nu_D ≈ 3.5, h ≈ 8.2 W/(m²·K), while the 12 × 10-cell \
         resolved staircase wall yields h_LBM ≈ 10–13 W/(m²·K) (h·A ≈ 0.44–0.57 W/K), settling the block at \
         ΔT_ss = P/(h·A) ≈ 26–34 K (T_chip ≈ 319–327 K) with thermal time constant τ_th = C/(h·A) ≈ 2.6–3.4 s. \
         CFD view: steady velocity streamlines with a growing thermal plume; Plots: 'Chip mass' temperature, \
         'Heated chip' heat flow, and 'Wake probe' velocity x (flat after 3.5 s) vs. temperature.",
    );

    let dom = b.add(
        "cfd_domain",
        "Cooling channel",
        380.0,
        240.0,
        &[
            ("dim", ch(DIMS[0])),
            ("depth", n(1.0)),
            ("cells", i(160)),
            ("fluid", ch(FLUIDS[0])),
            ("gravity", no()),
            ("u_inf", f(FnSpec::Const { v: 0.06 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[2])),
            ("thermal", yes()),
            ("T0", n(293.15)),
            ("t_span", n(40.0)),
            ("buoyancy", no()),
            ("frozen_flow_after", n(3.5)),
            ("u_ref", n(0.12)),
            ("u_lat", n(0.09)), // dx = 1 mm, dt = 7.5e-4 s, τ = 0.534, τ_T = 0.564
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Cooling channel", [0.0, 0.0], [0.16, 0.04], 0.0));

    let chip = b.add(
        "cfd_body",
        "Heated chip",
        380.0,
        100.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("heat", ch(HEAT_MODES[2])),
            ("gravity", no()),
        ],
    );
    b.set_geom(chip, rect_asset("Heated chip", [-0.02, 0.0], [0.012, 0.010], 0.0));

    let mass = b.add("th_mass", "Chip mass", 380.0, 390.0, &[("c", n(1.5)), ("T0", n(293.15))]);
    let power = b.add("th_heat_source", "Chip power", 180.0, 390.0, &[("P", f(FnSpec::Const { v: 15.0 }))]);

    let inlet_probe = b.add("cfd_probe", "Inlet probe", 160.0, 100.0, &[("pos", v3(-0.06, 0.0, 0.0))]);
    let wake_probe = b.add(
        "cfd_probe",
        "Wake probe",
        600.0,
        100.0,
        &[("pos", v3(0.02, 0.0, 0.0)), ("ref_probe", txt("Inlet probe"))],
    );

    b.con(chip, "domain", dom, "objects");
    b.con(inlet_probe, "domain", dom, "objects");
    b.con(wake_probe, "domain", dom, "objects");
    b.con(chip, "heat", mass, "node");
    b.con(power, "node", mass, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 15.0;
    s.dt = 0.05;
    s.out_dt = 0.10;
    b.p
}
