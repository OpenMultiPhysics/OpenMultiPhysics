//! Two-way MPM–rigid-body impact momentum and impulse conservation (J27).
//!
//! A zero-gravity 3D elastoplastic snow block (`mpm_domain`, `0.20 × 0.20 × 0.20 m`, `dx = 0.04 m`,
//! `ppc = 8` → `1000` particles, `ρ = 400 kg/m³`, `m_snow = 3.200 kg`, initial velocity
//! `v0 = −5.0 m/s` along `−x`, initial momentum `P_x(0) = −16.00 N·s`) impacts a free, unfixed
//! coupled Chrono rigid block (`TargetWall`, `M_wall = 12.80 kg = 4·m_snow`, initially at rest).
//!
//! With zero external forces (`gravity = 0`, wall and snow remain strictly inside the MPM domain
//! away from all domain boundary layers), two-way SDF momentum exchange must satisfy:
//!
//!   1. Exact particle mass conservation: `Snowball | total_mass == 3.200 kg`.
//!   2. Rigid-body impulse-momentum law: `M_wall · v_wall,x(T) == ∫_0^T (Snowball | rigid_fx) dt`.
//!   3. Closed-system linear momentum conservation (Newton's 3rd law):
//!      `m_snow · v_snow,x(T) + M_wall · v_wall,x(T) == m_snow · v0 = −16.00 N·s`.

use crate::common::*;

#[test]
fn mpm_rigid_body_impact_conserves_momentum_and_impulse() {
    let m_snow = 400.0 * 0.20_f64.powi(3); // 3.200 kg
    let v0 = -5.0_f64;
    let m_wall = 12.80_f64;
    let p_init = m_snow * v0; // -16.00 N·s

    let mut bld = B::new("MPM rigid-body impact momentum", "");
    bld.add(
        "mpm_domain",
        "Snowball",
        200.0,
        200.0,
        &[
            ("material", ch("Snow (Compaction)")),
            ("box_min", v3(0.0, 0.0, 0.0)),
            ("box_max", v3(0.84, 0.60, 0.60)),
            ("dx", n(0.04)),
            ("rho", n(400.0)),
            ("young", n(1.8e4)),
            ("nu", n(0.20)),
            ("hardening", n(4.5)),
            ("wall_friction", n(0.45)),
            ("seed_min", v3(0.46, 0.20, 0.20)),
            ("seed_max", v3(0.66, 0.40, 0.40)),
            ("init_vel", v3(v0, 0.0, 0.0)),
            ("ppc", i(8)),
            ("cfl", n(0.4)),
            ("coupled_bodies", Value::Text("TargetWall".into())),
            ("solver_mode", ch("Explicit")),
            ("backend", ch("Auto (GPU)")),
        ],
    );

    let wall = bld.add(
        "body",
        "TargetWall",
        450.0,
        200.0,
        &[
            ("fixed", b(false)),
            ("mass", n(m_wall)),
            ("pos", v3(0.35, 0.30, 0.30)),
            ("collide", b(true)),
            ("friction", n(0.45)),
            ("restitution", n(0.02)),
        ],
    );
    bld.set_geom(wall, box_asset("TargetWall", [0.0; 3], [0.06, 0.52, 0.52], [0.0; 3]));

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.14;
    s.dt = 1.0e-3;
    s.out_dt = 1.0e-3;

    let r = run(&bld.p, 0);

    // 1. Exact MPM particle mass invariance.
    assert_rel_close(last(&r, "Snowball", "total_mass"), m_snow, 1e-5, "MPM total mass");

    // 2. Impulse-momentum balance on the free coupled Chrono rigid body.
    let rigid_fx = channel(&r, "Snowball", "rigid_fx");
    let mut impulse_x = 0.0;
    for k in 0..r.time.len() - 1 {
        impulse_x += 0.5 * (rigid_fx[k] + rigid_fx[k + 1]) * (r.time[k + 1] - r.time[k]);
    }
    let vx_wall = last(&r, "TargetWall", "velocity x");
    let p_wall = m_wall * vx_wall;
    assert!(vx_wall < -0.7, "TargetWall did not receive expected -x momentum: vx = {vx_wall:.4} m/s");
    assert_rel_close(p_wall, impulse_x, 0.03, "TargetWall momentum M·vx vs integrated MPM rigid_fx impulse");

    // 3. Closed-system linear momentum conservation (snow + rigid body == m_snow * v0).
    let com_x = channel(&r, "Snowball", "com_x");
    let n_t = r.time.len();
    let vx_snow = (com_x[n_t - 1] - com_x[n_t - 2]) / (r.time[n_t - 1] - r.time[n_t - 2]);
    let p_snow = m_snow * vx_snow;
    let p_total = p_snow + p_wall;
    assert_rel_close(p_total, p_init, 0.05, "total linear momentum (MPM + rigid body) vs initial m_snow·v0");
}
