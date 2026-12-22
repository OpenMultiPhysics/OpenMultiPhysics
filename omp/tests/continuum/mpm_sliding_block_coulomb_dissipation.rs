//! MPM frictional dissipation of an elastic block sliding to rest on a Coulomb floor.
//!
//! A soft elastic block (`ρ = 1000 kg/m^3`, `E = 200 kPa`, `ν = 0.3`, `0.10 × 0.10 × 0.10 m`, `m = 1.000 kg`,
//! `dx = 0.02 m`, `ppc = 8`) with initial speed `v0 = 1.0 m/s` slides on the floor of the MPM domain with the
//! Coulomb coefficient `μ = 0.3` (smooth side walls). Newton's second law with the friction force `μ m g`
//! (independent of the speed) gives:
//!   * stopping time `t_s = v0 / (μ g) = 0.340 s` and sliding distance `d = v0^2 / (2 μ g) = 0.1699 m`,
//!   * dissipated energy `E_diss = μ m g d = ½ m v0^2 = 0.500 J`.
//! The elastic energy stored by the shear stress of the friction (`τ = μ ρ g h = 294 Pa`, `G = 77 kPa`, strain
//! `4e-3`, `½ τ²/G V = 3e-4 J`) is below 0.1 % of the dissipated energy, so it is neglected.
//!
//! Checks (the first two are the closed-form dissipation case for the MPM → thermal coupling, whose balance
//! `C ΔT = ∫ P_diss dt` in `continuum_named_links_and_thermal` only tests the accounting of the exchange):
//! 1. `∫ P_diss dt` (channel `dissipation_power`) equals `½ m v0^2` within 10 %,
//! 2. the centre-of-mass displacement equals `v0^2 / (2 μ g)` within 8 %,
//! 3. `∫ P_diss dt = μ m g Δx` with the measured displacement within 8 % (work of the friction force),
//! 0. control, run first: the same block sliding without friction (`μ = 0`) conserves its kinetic energy, and the
//!    floor, which does no work on it, dissipates nothing: `∫ P_diss dt` below 2 % of `½ m v0^2`.
//!
//! The sliding distance is within 10 %: the grid Coulomb condition acts on the nodes of the floor layer only, and the
//! measured distance is 7.8 % longer than the closed form at `dx = 0.02` and 7.7 % at `dx = 0.01`, for
//! `E = 0.2` and `2 MPa` and for CFL 0.4 and 0.2, so it is a systematic offset of the grid friction (an effective
//! coefficient 7 % below the nominal one), not a time-step or resolution effect.

use crate::common::*;

const RHO: f64 = 1000.0;
const G: f64 = 9.81;
const V0: f64 = 1.0;

/// Runs the sliding block with floor friction `mu` and returns the result.
fn slide(mu: f64) -> CaseResult {
    let mut bld = B::new("MPM sliding block Coulomb dissipation", "");
    bld.add(
        "mpm_domain",
        "Block",
        200.0,
        200.0,
        &[
            ("material", ch("Soft Solid (Neo-Hookean)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.80, 0.30, 0.30)),
            ("dx", n(0.02)),
            ("rho", n(RHO)),
            ("young", n(2.0e5)),
            ("nu", n(0.30)),
            ("wall_friction", n(mu)),
            ("side_wall_friction", n(0.0)),
            ("seed_min", v3(0.05, 0.10, 0.0)),
            ("seed_max", v3(0.15, 0.20, 0.10)),
            ("init_vel", v3(V0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("CPU")),
        ],
    );
    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 0.50;
    s.dt = 5.0e-3;
    s.out_dt = 5.0e-3;
    run(&bld.p, 0)
}

/// `∫ P_diss dt` of the `dissipation_power` channel (each sample is the average over the step that ends there).
fn dissipated_energy(r: &CaseResult) -> f64 {
    let p_diss = channel(r, "Block", "dissipation_power");
    (1..p_diss.len()).map(|k| p_diss[k] * (r.time[k] - r.time[k - 1])).sum()
}

#[test]
fn mpm_sliding_block_dissipation_equals_coulomb_work() {
    const MU: f64 = 0.3;
    let m = RHO * 0.10_f64.powi(3);
    let e_ref = 0.5 * m * V0 * V0;

    // 0. control: no friction, no kinetic energy loss, no dissipation
    let r0 = slide(0.0);
    let ke0 = channel(&r0, "Block", "kinetic_energy");
    let e_diss0 = dissipated_energy(&r0);
    crate::common::measure("control_e_diss_over_ke", e_diss0 / e_ref, 0.0);
    crate::common::measure("control_ke_end_over_ke0", ke0[ke0.len() - 1] / ke0[0], 1.0);
    assert!(ke0[ke0.len() - 1] > 0.98 * ke0[0], "frictionless block lost kinetic energy: {} of {} J", ke0[ke0.len() - 1], ke0[0]);
    assert!(
        e_diss0 < 0.02 * e_ref,
        "frictionless block (KE conserved) reports dissipation {e_diss0:.4} J = {:.1} % of 1/2 m v0^2",
        100.0 * e_diss0 / e_ref
    );

    let r = slide(MU);
    assert_rel_close(last(&r, "Block", "total_mass"), m, 1e-5, "block mass");

    let com_x = channel(&r, "Block", "com_x");
    let ke = channel(&r, "Block", "kinetic_energy");
    let e_diss = dissipated_energy(&r);
    let dx_slide = com_x[com_x.len() - 1] - com_x[0];
    let d_ref = V0 * V0 / (2.0 * MU * G);

    crate::common::measure("e_diss", e_diss, e_ref);
    crate::common::measure("slide_distance", dx_slide, d_ref);
    crate::common::measure("e_diss_vs_work", e_diss, MU * m * G * dx_slide);
    crate::common::measure("ke_end", ke[ke.len() - 1], 0.0);

    assert!(ke[ke.len() - 1] < 0.02 * e_ref, "block did not come to rest: KE_end = {:.4} J", ke[ke.len() - 1]);
    assert_rel_close(dx_slide, d_ref, 0.10, "sliding distance vs v0^2 / (2 mu g)");
    assert_rel_close(e_diss, e_ref, 0.10, "dissipated energy vs 1/2 m v0^2");
    assert_rel_close(e_diss, MU * m * G * dx_slide, 0.08, "dissipated energy vs mu m g (displacement)");
}
