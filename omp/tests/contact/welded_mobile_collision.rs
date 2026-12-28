//! Regression test for mobile welded rigid-body clusters (`SeparateWeldedBodies`):
//! overlapping mobile bodies joined by a `fixed_joint` must not generate internal self-collision
//! forces or spin-braking torque, while still colliding with external surfaces such as the floor.

use crate::common::*;

#[test]
fn spinning_top_with_top_contact_precesses_and_rests_on_floor() {
    let p = demo_id("spinning_top");
    let issues = omp::validate::validate(&p);
    let errs: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&p)).collect();
    assert!(errs.is_empty(), "spinning_top check errors: {errs:?}");

    let r = run(&p, 0);
    let t = &r.t;
    let pz = chan(&r, "Top", "position z");
    let w = chan(&r, "Top", "angular speed |ω|");
    let fz_top = chan(&r, "Top", "contact force z");

    // While upright and precessing (t <= 4.0 s), Top and Tip are welded together so Top must
    // experience zero internal contact force from its overlapping Tip sphere.
    let max_internal_fz = t
        .iter()
        .zip(fz_top.iter())
        .filter(|(ti, _)| **ti <= 4.0)
        .map(|(_, f)| f.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_internal_fz < 1e-6,
        "welded Top-Tip overlap must produce zero internal contact force while spinning (got {max_internal_fz:.3} N)"
    );

    // At t = 3.0 s the top is still spinning and precessing upright (CM height r_t + l cos 15 deg = 0.04164 m,
    // angular speed w3(3 s) ~ 120 - 3 * 9.883 = 90.35 rad/s).
    let idx3 = t
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| ((*a - 3.0).abs()).total_cmp(&((*b - 3.0).abs())))
        .unwrap()
        .0;
    measure("spinning_top_collide_z_3s", pz[idx3], 0.041637);
    measure("spinning_top_collide_w_3s", w[idx3], 90.35);
    assert!(
        (pz[idx3] - 0.041637).abs() < 1.5e-3,
        "Top should stay upright at t = 3 s (z = {:.5} m, expected 0.04164 m)",
        pz[idx3]
    );
    assert!(
        (w[idx3] - 90.35).abs() < 1.5,
        "Top spin at t = 3 s should match Euler drag deceleration (|w| = {:.2} rad/s, expected ~90.35)",
        w[idx3]
    );

    // After spin drops below the sleeping limit (~5 s) and the top tips over, Top's colliding
    // rotor rim must strike and rest on the floor (z_end ~ 0.032 m) instead of clipping through it.
    let max_floor_fz = fz_top.iter().copied().fold(0.0_f64, f64::max);
    let z_end = *pz.last().unwrap();
    assert!(
        max_floor_fz > 1.0,
        "Top rotor should contact the floor after tipping over (max contact force z = {max_floor_fz:.3} N)"
    );
    assert!(
        z_end > 0.025,
        "Top should rest on the floor after falling over rather than clipping through it (z_end = {z_end:.5} m)"
    );
}
