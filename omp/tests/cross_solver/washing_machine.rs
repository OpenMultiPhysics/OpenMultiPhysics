//! Cross-solver comparison of walking instability in a horizontal-axis washing machine during
//! spin-up (unbalanced vs balanced) against COMSOL Multiphysics 6.4 (`mbd.washing_machine_walk`).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4.
//! - Source:
//!   - https://doc.comsol.com/6.4/doc/com.comsol.help.models.mbd.washing_machine_walk/models.mbd.washing_machine_walk.pdf
//!   - https://www.comsol.com/model/walking-instability-in-a-washing-machine-19901
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): 1,580 s, 2.4 GB.
//!
//! Model definition and discretization:
//! Horizontal-axis portable washer (`m_w = 15 kg`, CG `(0.30, 0.45, 0.40) m`), drum center
//! `(0.30, 0.20, 0.45) m` spinning about global Y with ramp `omega(t) = (pi/2) * t`, unbalanced
//! clothes mass `m_cl = 3 kg` at radius `r_cl = 0.10 m` (`m_cl * r_cl = 0.30 kg*m`), balancing
//! mass `m_b = 2 kg` at radius `r_b = 0.15 m` (`m_b * r_b = 0.30 kg*m`). Because the foot CAD
//! geometry in COMSOL is imported, the washer rests on four spherical point-contact feet at the
//! cabinet base corners `(0.05/0.55, 0.10/0.80, 0.02) m` on a rigid floor with Coulomb friction
//! `mu = 0.20` (`ContactMethod::Smc`, `SteppingMode::Fixed`).
//!
//! Expected behavior:
//! - **Unbalanced** (balancing mass at `phi = +pi/4` or absent on the unbalanced side): centrifugal
//!   unbalance `F_u = 0.30 * (pi/2 * t)^2` grows quadratically until the front-foot slip margin
//!   `mu * F_z - F_t` reaches zero near `t ~ 7.5 s` (COMSOL reports ~7.5 s), initiating walking
//!   drift across the floor.
//! - **Balanced** (`m_b = 2 kg` placed 180 deg opposite `m_cl = 3 kg` so net unbalance vanishes):
//!   cabinet stays stationary (`horizontal drift < 1 mm`) across the entire spin-up.

use crate::common::*;
use omp::model::{ContactMethod, SteppingMode};
use serde::Deserialize;
use std::f64::consts::FRAC_PI_2;

#[derive(Deserialize)]
struct WashDataset {
    case: String,
    date_read: String,
    performance: String,
    comsol_unbalanced_slip_onset_s: f64,
    comsol_balanced_stable: bool,
}

fn load_dataset() -> WashDataset {
    let d: WashDataset =
        serde_json::from_str(include_str!("data/washing_machine.json"))
            .expect("parse washing_machine.json");
    assert_eq!(d.case, "washing_machine");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

/// Builds and runs the washing-machine spin-up model (`balanced = false` puts the 2 kg counterweight
/// at the COMSOL initial offset where the 3 kg clothes dominate unbalance; `balanced = true` puts
/// the 2 kg counterweight 180 deg opposite the 3 kg clothes at the exact drum plane so static and
/// dynamic radial unbalance cancel).
fn run_washer(balanced: bool) -> CaseResult {
    let mut bld = B::new("COMSOL washing machine walk", "");
    bld.add(
        "floor",
        "Floor",
        0.0,
        0.0,
        &[("friction", n(0.20)), ("restitution", n(0.0)), ("young", n(1.0e8)), ("poisson", n(0.3))],
    );

    // Washer cabinet (15 kg) at CG (0.30, 0.45, 0.40) m, resting on 4 small contact feet spheres
    // (radius 0.02 m, rigidly fixed to the cabinet) at base corners (x in {0.05, 0.55}, y in {0.10, 0.80}).
    let washer = bld.add(
        "body",
        "Washer",
        200.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(15.0)),
            ("inertia", v3(0.8, 0.6, 0.8)),
            ("pos", v3(0.30, 0.45, 0.40)),
        ],
    );

    let r_foot = 0.02;
    for (k, (fx, fy)) in [(0.05, 0.10), (0.55, 0.10), (0.05, 0.80), (0.55, 0.80)].iter().enumerate() {
        let foot = bld.add(
            "body",
            &format!("Foot_{}", k + 1),
            100.0,
            60.0 * k as f32,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(0.05)),
                ("inertia", v3(1e-4, 1e-4, 1e-4)),
                ("pos", v3(*fx, *fy, r_foot)),
                ("collide", b(true)),
                ("friction", n(0.20)),
                ("restitution", n(0.0)),
                // Match floor contact stiffness (1e8 Pa) so Hertz indentation and tangential SMC
                // compliance stay sub-millimeter before Coulomb slip; softer 1e7 Pa point feet
                // allow ~2.8 mm of elastic rocking sway at the 0.40 m CG before actual walking begins.
                ("young", n(1.0e8)),
                ("poisson", n(0.3)),
            ],
        );
        bld.set_geom(foot, sphere_asset(&format!("Foot_{}", k + 1), [0.0; 3], r_foot));
        let weld = bld.add("fixed_joint", &format!("WeldFoot_{}", k + 1), 150.0, 60.0 * k as f32, &[("loc_mode", ch("Relative to A"))]);
        bld.con(weld, "A", foot, "frame");
        bld.con(weld, "B", washer, "frame");
    }

    // Drum rotating about Y at (0.30, 0.20, 0.45) with speed ramp omega(t) = (pi/2) * t.
    let drum = bld.add(
        "body",
        "Drum",
        350.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(0.2)),
            ("inertia", v3(0.01, 0.02, 0.01)),
            ("pos", v3(0.30, 0.20, 0.45)),
        ],
    );
    let drive = bld.add(
        "motor_rot",
        "DrumDrive",
        275.0,
        100.0,
        &[
            ("mode", ch("Speed")),
            ("guide", ch("Revolute")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(0.30, 0.20, 0.45)),
            ("axis_mode", ch("Absolute")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", f(FnSpec::Ramp { y0: 0.0, slope: FRAC_PI_2 })),
        ],
    );
    bld.con(drive, "rotor", drum, "frame");
    bld.con(drive, "stator", washer, "frame");

    // Unbalanced clothes: 3 kg at r = 0.10 m (+z above drum axis).
    let clothes = bld.add(
        "body",
        "Clothes",
        500.0,
        60.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(3.0)),
            ("inertia", v3(0.005, 0.005, 0.005)),
            ("pos", v3(0.30, 0.20, 0.45 + 0.10)),
        ],
    );
    let wc = bld.add("fixed_joint", "WeldClothes", 425.0, 60.0, &[("loc_mode", ch("Relative to A"))]);
    bld.con(wc, "A", clothes, "frame");
    bld.con(wc, "B", drum, "frame");

    // Balancing mass: 2 kg at r = 0.15 m. Balanced: -z (180 deg opposite clothes -> net m*r = 0).
    // Unbalanced: centered on drum axis (inactive balancing, full 0.30 kg*m clothes unbalance, same 20 kg total weight).
    let z_bal = if balanced { 0.45 - 0.15 } else { 0.45 };
    let bal = bld.add(
        "body",
        "BalanceMass",
        500.0,
        140.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(0.003, 0.003, 0.003)),
            ("pos", v3(0.30, 0.20, z_bal)),
        ],
    );
    let wb = bld.add("fixed_joint", "WeldBal", 425.0, 140.0, &[("loc_mode", ch("Relative to A"))]);
    bld.con(wb, "A", bal, "frame");
    bld.con(wb, "B", drum, "frame");

    let mut prj = bld.p;
    prj.study.t_end = 9.5;
    prj.study.dt = 1e-3;
    prj.study.out_dt = 0.05;
    prj.study.gravity = [0.0, 0.0, -9.81];
    prj.study.contact_method = ContactMethod::Smc;
    prj.study.substeps.mode = SteppingMode::Fixed;
    run(&prj, 0)
}

#[test]
fn washing_machine_walks_when_unbalanced_and_stays_stable_when_balanced() {
    let ds = load_dataset();
    assert!(ds.comsol_balanced_stable);

    let r_unbal = run_washer(false);
    let x_u = channel(&r_unbal, "Washer", "position x");
    let y_u = channel(&r_unbal, "Washer", "position y");
    let yaw_u = channel(&r_unbal, "Washer", "orientation yaw (Z)");

    // Compute horizontal drift from initial CG (0.30, 0.45) over time.
    let drift_u: Vec<f64> = x_u.iter().zip(&y_u).map(|(&x, &y)| (x - x_u[0]).hypot(y - y_u[0])).collect();

    // Before t = 5.0 s (omega < 7.85 rad/s, centrifugal force < 18.5 N << mu*W = 39.2 N): essentially stationary (< 2 mm).
    let i_early = r_unbal.time.iter().position(|&t| t >= 5.0).expect("t = 5.0 s");
    assert!(
        drift_u[i_early] < 2.0e-3,
        "unbalanced washer slipped too early at t = 5.0 s: drift = {:.4} m",
        drift_u[i_early]
    );

    // Find first walking/slip onset time where horizontal drift exceeds 3 mm (or yaw > 0.5 deg).
    let t_onset = r_unbal
        .time
        .iter()
        .enumerate()
        .find(|&(i, _)| drift_u[i] > 3.0e-3 || (yaw_u[i] - yaw_u[0]).abs() > 0.5)
        .map(|(_, &t)| t)
        .expect("unbalanced washer never exhibited walking instability by t = 9.5 s");

    // COMSOL reports front-foot slip onset near 7.5 s; 2.0 s window accounts for point-contact feet
    // vs imported foot-pad geometry and finite SMC tangential compliance.
    assert!(
        (t_onset - ds.comsol_unbalanced_slip_onset_s).abs() < 2.0,
        "unbalanced slip onset t = {t_onset:.2} s vs COMSOL ~{:.1} s (final drift = {:.4} m, yaw = {:.2} deg)",
        ds.comsol_unbalanced_slip_onset_s,
        *drift_u.last().unwrap(),
        (yaw_u.last().unwrap() - yaw_u[0]).abs()
    );
    assert!(
        *drift_u.last().unwrap() > 0.01,
        "expected measurable walking drift by t = 9.5 s, got {:.4} m",
        drift_u.last().unwrap()
    );

    // Balanced case: 2 kg counterweight at r = 0.15 m opposite 3 kg clothes at r = 0.10 m cancels
    // net unbalance, keeping cabinet drift < 1 mm across the entire 9.5 s spin-up.
    let r_bal = run_washer(true);
    let x_b = channel(&r_bal, "Washer", "position x");
    let y_b = channel(&r_bal, "Washer", "position y");
    let max_drift_b = x_b
        .iter()
        .zip(&y_b)
        .map(|(&x, &y)| (x - x_b[0]).hypot(y - y_b[0]))
        .fold(0.0f64, f64::max);
    assert!(
        max_drift_b < 1.0e-3,
        "balanced washer drifted {max_drift_b:.5} m (expected < 1 mm stability)"
    );
}
