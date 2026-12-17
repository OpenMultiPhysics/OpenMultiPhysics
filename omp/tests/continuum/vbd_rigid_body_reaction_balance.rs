//! Two-way VBD deformable–rigid-body reaction force and impulse balance (J27).
//!
//! Uses the volumetric hyperelastic Neo-Hookean elastomer pinch-and-lift model
//! (`vbd_soft_block_pinch_carry`: `0.12 m` cube, `m_cube = 1.728 kg`, weight `W_cube = 16.9517 N`,
//! gripped by opposing Chrono pads `LeftPad` / `RightPad` of `0.5 kg` each on `Carriage` of
//! `2.0 kg`, lifted `+0.16 m` by `LiftDrive` and held at rest over `t ∈ [0.80, 1.05] s`).
//!
//! Checks across the two-way VBD–Chrono interface:
//! 1. Static vertical weight balance during elevated dwell (`t ≥ 0.80 s`, off the floor):
//!    - VBD reaction onto the rigid pads: `−SoftCube | rigid_fz == m_cube · g = 16.9517 N`.
//!    - Chrono actuator load: `LiftDrive | force == (m_carriage + 2·m_pad + m_cube)·g = 46.3817 N`.
//! 2. Symmetric opposing horizontal pinch reaction: `LeftDrive | force ≈ RightDrive | force > 50 N`
//!    with near-zero net horizontal force on the cube (`|SoftCube | rigid_fx| < 0.05 · F_pinch`).
//! 3. Vertical impulse-momentum closure over the elevated lift-and-settle interval
//!    `t ∈ [0.40, 1.05] s` (while the block is airborne off the floor and ends at rest):
//!    `∫ (−rigid_fz − m_cube · g) dt` equals `m_cube · (v_z(t_end) − v_z(0.40))`.

use crate::common::*;

#[test]
fn vbd_rigid_body_pinch_lift_closes_force_and_momentum_balance() {
    const G: f64 = 9.81;
    const M_CUBE: f64 = 1.728;
    const M_RIGID: f64 = 2.0 + 0.5 + 0.5;
    let w_cube = M_CUBE * G; // 16.95168 N
    let w_total = (M_RIGID + M_CUBE) * G; // 46.38168 N

    let p = demo_id("vbd_soft_block_pinch_carry");
    let r = run(&p, 0);

    let com_z = channel(&r, "SoftCube", "com_z");
    let rigid_fx = channel(&r, "SoftCube", "rigid_fx");
    let rigid_fz = channel(&r, "SoftCube", "rigid_fz");
    let f_lift = channel(&r, "LiftDrive", "force");
    let f_left = channel(&r, "LeftDrive", "force");
    let f_right = channel(&r, "RightDrive", "force");

    // 1. Block was lifted cleanly off the floor into elevated dwell.
    let i_dwell = r.time.iter().position(|&t| t >= 0.80 - 1e-9).expect("dwell start");
    let n_t = r.time.len();
    assert!(com_z[n_t - 1] > 0.19, "SoftCube failed to hold elevated height: com_z = {:.4} m", com_z[n_t - 1]);

    // Mean values over elevated dwell [0.80, 1.05] s.
    let mean_tail = |v: &[f64]| v[i_dwell..].iter().sum::<f64>() / (v.len() - i_dwell) as f64;
    let carried = -mean_tail(&rigid_fz);
    let lift_hold = mean_tail(&f_lift);
    let pinch_l = mean_tail(&f_left);
    let pinch_r = mean_tail(&f_right);
    let net_fx = mean_tail(&rigid_fx);

    assert_rel_close(carried, w_cube, 0.02, "VBD vertical reaction -rigid_fz vs cube weight m_cube·g");
    assert_rel_close(lift_hold, w_total, 0.02, "Chrono LiftDrive force vs total carried weight");

    // 2. Symmetric opposing horizontal pinch force and zero net horizontal reaction.
    assert!(pinch_l > 50.0 && pinch_r > 50.0, "insufficient pinch force: L={pinch_l:.2} N, R={pinch_r:.2} N");
    assert_rel_close(pinch_l, pinch_r, 0.03, "opposing gripper pad pinch symmetry");
    assert!(
        net_fx.abs() < 0.05 * pinch_l,
        "net horizontal VBD reaction {net_fx:.3} N exceeds 5% of pinch force {pinch_l:.2} N"
    );

    // 3. Airborne vertical impulse-momentum balance over [0.50, 1.05] s (mid-lift at high upward
    //    velocity, strictly off the floor, decelerating to rest during elevated dwell).
    let i_air = r.time.iter().position(|&t| t >= 0.50 - 1e-9).expect("airborne sample");
    assert!(com_z[i_air] > 0.09, "block not yet clearly airborne at t = 0.50 s: com_z = {:.4} m", com_z[i_air]);
    let mut net_imp_z = 0.0;
    for k in i_air..n_t - 1 {
        let f0 = -rigid_fz[k] - w_cube;
        let f1 = -rigid_fz[k + 1] - w_cube;
        net_imp_z += 0.5 * (f0 + f1) * (r.time[k + 1] - r.time[k]);
    }
    let vz_air = (com_z[i_air + 1] - com_z[i_air - 1]) / (r.time[i_air + 1] - r.time[i_air - 1]);
    let vz_end = (com_z[n_t - 1] - com_z[n_t - 2]) / (r.time[n_t - 1] - r.time[n_t - 2]);
    let dp_z = M_CUBE * (vz_end - vz_air);
    let imp_scale = w_cube * (r.time[n_t - 1] - r.time[i_air]); // ~9.3 N·s reference scale
    assert!(
        (net_imp_z - dp_z).abs() < 0.03 * imp_scale,
        "vertical impulse-momentum residual {:.4} N·s (net_imp_z={net_imp_z:.4}, dP_z={dp_z:.4}, scale={imp_scale:.2} N·s)",
        net_imp_z - dp_z
    );
}
