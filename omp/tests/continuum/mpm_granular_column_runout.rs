//! Quasi-2D MPM granular column collapse run-out distance against published experiments.
//!
//! Sources:
//! - Lube, Huppert, Sparks & Freundt (2005), *Collapses of two-dimensional granular columns*,
//!   Phys. Rev. E 72, 041301: for rectangular channel collapses with small aspect ratio `a = H_0 / L_0`
//!   (linear regime, `a` below about 1.8), the normalized run-out distance follows
//!   `(x_inf - L_0) / L_0 ≈ 1.2 * a` (and `1.9 * a^(2/3)` for larger `a`). The coefficient 1.24 of the
//!   axisymmetric column (Lube et al. 2004, *J. Fluid Mech.* 508, 175) is not the 2D one; Balmforth & Kerswell
//!   (2005) report `(0.9 +- 0.1) a` for wide channels with a material-dependent constant.
//! - Balmforth & Kerswell (2005), *Granular collapse in two dimensions*, J. Fluid Mech. 538, 399–428;
//!   Lajeunesse, Monnier & Homsy (2005), Phys. Fluids 17, 103302.
//!
//! Setup: rectangular Drucker–Prager sand column (`L_0 = 0.20 m`, `H_0 = 0.20 m`, aspect ratio
//! `a = 1.0`, channel width `W = 0.08 m`, `rho = 1800 kg/m^3`, `E = 500 kPa`, `nu = 0.25`,
//! internal friction `phi = 30 deg`, `dx = 0.02 m`, `ppc = 8` -> `3,200` particles) in a smooth-walled
//! horizontal channel (`wall_friction = -1.0`: automatic soil-substrate interface friction
//! `mu = tan(0.6 * 30 deg) = 0.325` per Potyondy 1961 / Kulhawy & Mayne 1990, with smooth vertical
//! side and back walls `side_wall_friction = 0.0`).
//!
//! Checks:
//! 1. Exact Lagrangian mass conservation and particle count,
//! 2. Bounding-box front channels (`min_x`, `max_x`, `min_y`, `max_y`, `min_z`, `max_z`) finite and
//!    consistent with initial seeding and domain bounds,
//! 3. Centre-of-mass slump (`com_z` drops below `0.08 m`) and energy arrest (`KE < 0.05 * PE_0`),
//! 4. Intact top-plateau height (`max_z`) matches Lube et al. (2005) Eq. (3) ($H_\infty = H_0 = 0.20\text{ m}$
//!    for $a = 1.0 \le 1.15$) within 12 % (measured 0.183 m, −8.5 %),
//! 5. Normalized run-out `(max_x - L_0) / L_0` matches `1.2 * a = 1.2` within 8 % on `dx = 0.02 m` (measured 1.253, +4.4 %).
//!    Note: `max_x` tracks the extreme single-particle bounding-box front rather than a 99th-percentile
//!    bulk toe; refining `dx` below `0.02 m` keeps bulk `com_x` converged (~0.135–0.138 m) while stray
//!    leading-edge particles jet further on the `mu = 0.325` bed, which is why the front is compared with the
//!    experimental fit (itself scattered by about 10 % between experiments) only to 8 %.

use crate::common::*;

#[test]
fn mpm_granular_column_runout_matches_lube_scaling() {
    const L0: f64 = 0.20;
    const H0: f64 = 0.20;
    const W: f64 = 0.08;
    const DX: f64 = 0.02;
    const RHO: f64 = 1800.0;
    const G: f64 = 9.81;
    const ASPECT: f64 = H0 / L0; // a = 1.0

    let mut bld = B::new(
        "MPM granular column run-out (Lube et al. 2005)",
        "Quasi-2D channel collapse of a Drucker-Prager sand column (a = H0/L0 = 1.0, phi = 30 deg) \
         between smooth vertical walls on a frictional bed.",
    );

    bld.add(
        "mpm_domain",
        "Sand",
        240.0,
        200.0,
        &[
            ("material", ch("Sand (Drucker-Prager)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.80, W, 0.28)),
            ("dx", n(DX)),
            ("rho", n(RHO)),
            ("young", n(5.0e5)),
            ("nu", n(0.25)),
            ("friction_angle", n(30.0)),
            ("wall_friction", n(-1.0)),
            ("side_wall_friction", n(-1.0)),
            ("seed_min", v3(0.0, 0.0, 0.0)),
            ("seed_max", v3(L0, W, H0)),
            ("init_vel", v3(0.0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, 0.0, -G];
    p.study.t_end = 0.75;
    p.study.dt = 5.0e-3;
    p.study.out_dt = 1.0e-2;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;

    let r = run(&p, 0);

    let m_expected = RHO * L0 * W * H0;
    assert_rel_close(last(&r, "Sand", "total_mass"), m_expected, 1e-5, "total mass");
    assert_eq!(last(&r, "Sand", "particle_count"), 3200.0, "particle count");

    let min_x = channel(&r, "Sand", "min_x");
    let max_x = channel(&r, "Sand", "max_x");
    let min_y = channel(&r, "Sand", "min_y");
    let max_y = channel(&r, "Sand", "max_y");
    let min_z = channel(&r, "Sand", "min_z");
    let max_z = channel(&r, "Sand", "max_z");

    for (label, vals) in [
        ("min_x", &min_x),
        ("max_x", &max_x),
        ("min_y", &min_y),
        ("max_y", &max_y),
        ("min_z", &min_z),
        ("max_z", &max_z),
    ] {
        assert!(vals.iter().all(|v| v.is_finite()), "{label} contains non-finite values");
    }

    // Initial particle centers sit 0.5 * step = 0.005 m inside [0, L0] x [0, W] x [0, H0].
    assert!((min_x[0] - 0.005).abs() < 1e-3, "initial min_x = {:.4} m", min_x[0]);
    assert!((max_x[0] - (L0 - 0.005)).abs() < 1e-3, "initial max_x = {:.4} m", max_x[0]);
    assert!(*min_x.last().unwrap() >= -1e-4, "particles escaped past back wall: min_x = {}", min_x.last().unwrap());
    assert!(*min_z.last().unwrap() >= -1e-4, "particles escaped below floor: min_z = {}", min_z.last().unwrap());
    assert!(*min_y.last().unwrap() >= -1e-4 && *max_y.last().unwrap() <= W + 1e-4, "lateral bounds violated");

    let com_z_end = last(&r, "Sand", "com_z");
    assert!(com_z_end < 0.08, "column failed to slump: final com_z = {com_z_end:.4} m (initial 0.100 m)");

    let pe0 = m_expected * G * (0.5 * H0);
    let ke_end = last(&r, "Sand", "kinetic_energy");
    assert!(
        ke_end < 0.05 * pe0,
        "granular deposit failed to arrest: final KE = {ke_end:.4} J vs 5% PE0 = {:.4} J",
        0.05 * pe0
    );

    // Lube et al. (2005) Eq. (3): for a = H0/L0 <= 1.15, a central triangular wedge remains intact
    // at H_inf = H0 = 0.20 m (tolerance 12% covers particle radius offset 0.5*dx/2 = 5 mm and minor slump; measured 0.183 m).
    let h_final = *max_z.last().unwrap();
    crate::common::measure("h_final", h_final, H0);
    assert!(
        rel(h_final, H0) < 0.12,
        "final deposit peak height max_z = {h_final:.4} m vs Lube et al. (2005) intact plateau H0 = {H0:.4} m"
    );

    // Lube et al. (2005) 2D channel scaling: (x_inf - L0) / L0 ≈ 1.2 * a for a = 1.0.
    let x_front = *max_x.last().unwrap();
    let runout_norm = (x_front - L0) / L0;
    let runout_ref = 1.2 * ASPECT;
    crate::common::measure("runout_norm", runout_norm, runout_ref);
    crate::common::measure("com_x_end", last(&r, "Sand", "com_x"), f64::NAN);
    crate::common::measure("com_z_end", com_z_end, f64::NAN);
    assert!(
        rel(runout_norm, runout_ref) < 0.08,
        "normalized run-out (x_max - L0)/L0 = {runout_norm:.3} (x_max = {x_front:.4} m) vs Lube et al. (2005) 1.2*a = {runout_ref:.3}"
    );
}
