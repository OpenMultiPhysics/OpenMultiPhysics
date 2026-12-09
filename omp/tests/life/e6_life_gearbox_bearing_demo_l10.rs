//! Example 'life_gearbox_bearing_l10': input bearing of a 4:1 gearbox at 1500 rpm under a three-step load. The bearing loads
//! (17.7366 N per N m of motor torque) are 3547 / 6651 / 8868 N for 1 s each, so P_m = ((3547^3 + 6651^3 + 8868^3) / 3)^(1/3)
//! = 7016.6 N (sum of cubes 1.03634e12, / 3 = 3.4545e11, cube root), L10 = (50000 / 7016.6)^3 = 361.85
//! million revolutions = 4020.5 h at 1500 rpm. At 95 % reliability a1 = [ln(1/0.95) / ln(1/0.9)]^(1/1.5)
//! = (0.0512933 / 0.1053605)^(2/3) = 0.486836^(2/3) = 0.618854 and a_life = 1 (user input), so
//! L10m = a1 a_life L10 = 223.93 Mrev = 2488.1 h; damage of the 75 revolutions = 75 / 223.93e6 = 3.35e-7.

use crate::common::*;
use crate::{metric, run_life};

#[test]
fn bearing_l10_from_the_load_history() {
    let res = run_life(&demo_id("life_gearbox_bearing_l10"));
    let m = "InputBearing";
    let pm = metric(&res, m, "equivalent load");
    assert!(rel(pm, 7016.5) < 0.02, "P_m {pm} N");
    let l10 = metric(&res, m, "L10");
    assert!(rel(l10, (50000.0f64 / pm).powi(3)) < 1e-6, "L10 {l10} Mrev");
    assert!(rel(l10, 361.85) < 0.05, "L10 {l10} Mrev");
    assert!(rel(metric(&res, m, "mean speed"), 1500.0) < 0.01);
    assert!((metric(&res, m, "a_life") - 1.0).abs() < 1e-12);
    let a1 = metric(&res, m, "a1");
    assert!(rel(a1, 0.618854) < 1e-5, "a1 {a1}");
    let l10h = metric(&res, m, "L10h");
    assert!(rel(l10h, 4020.5) < 0.05, "L10h {l10h}");
    assert!(rel(metric(&res, m, "L10mh"), 2488.1) < 0.05);
    // the damage of the 3 s window is revolutions / L10m (modified life)
    let revs = metric(&res, m, "revolutions in the run");
    let l10m = metric(&res, m, "L10m");
    assert!(rel(metric(&res, m, "damage"), revs / 1e6 / l10m) < 1e-6);
}
