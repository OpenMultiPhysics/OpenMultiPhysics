//! Rigid box dropping and sliding on a contact force plate measured by two `sensor_contact` sensors.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactMethod, LinearSolver, Project, StudyKind, Value};

// Physical parameters (SI):
// Rigid block: mass m = 2.0 kg, footprint 0.24 x 0.24 m, height 0.16 m (half-height h_b = 0.08 m).
// Released from bottom clearance H = 0.10 m above the floor (top at z = 0) with horizontal launch
// speed v_x0 = 1.0 m/s and zero vertical speed. Gravity g = 9.81 m/s^2, Coulomb friction mu = 0.25,
// restitution e = 0.0 (inelastic impact), NSC contact (mu * v_x0 = 0.25 < 0.30, free of Anitescu-Tasora lift-off).
const MASS: f64 = 2.0;
const HALF_H: f64 = 0.08;
const DROP_H: f64 = 0.10;
const VX0: f64 = 1.0;
const MU: f64 = 0.25;
const G: f64 = 9.81;

/// Drop-and-slide force-plate benchmark exercising `sensor_contact` (unfiltered total wrench and
/// counterpart-filtered pair wrench).
///
/// Analytic reference (m = 2.0 kg, H = 0.10 m, v_x0 = 1.0 m/s, mu = 0.25, e = 0, g = 9.81 m/s^2):
/// - Free fall (0 <= t < t_imp = sqrt(2 H / g) = 0.1428 s): F_n = F_t = F_z = 0, impact speed
///   v_z,imp = -sqrt(2 g H) = -1.4007 m/s, horizontal travel x_imp = 0.1428 m.
/// - Inelastic impact (near t = 0.143 s): excess vertical impulse
///   integral_{t_imp}^{t_s} (F_z - m g) dt = m * |v_z,imp| = 2.8014 N*s, and over any interval
///   [0, t_1] ending at static rest (v_z(0) = v_z(t_1) = 0), integral_0^{t_1} F_z dt = m g t_1.
/// - Sliding deceleration (a_x = -mu g = -2.4525 m/s^2, post-impact v_x+ ~ 0.650 m/s):
///   F_n = F_z = m g = 19.62 N, F_t = -F_x = mu m g = 4.905 N; total horizontal impulse over
///   [0, t_end] satisfies integral F_t dt = -integral F_x dt = m v_x0 = 2.000 N*s; block stops near
///   t_stop ~ 0.408 s around x ~ 0.23 m.
/// - Static rest (t >= 0.55 s): F_n = F_z = 19.62 N, F_t = 0 N.
/// - Both `TotalWrench` (counterpart = "") and `FloorWrench` (counterpart = "Floor") agree
///   identically on all 9 channels because `Floor` is the block's sole contact partner.
pub fn build() -> Project {
    let mut b = B::new(
        "Contact force plate - drop, slide and static weight",
        "A 2.0 kg rigid box (0.24 x 0.24 x 0.16 m) is released 0.10 m above a horizontal force plate \
         (Floor, top at z = 0) with initial horizontal speed v_x0 = 1.0 m/s, Coulomb friction mu = 0.25, \
         and inelastic restitution e = 0 (NSC contact). Two Contact Force Sensor \
         components (sensor_contact) are mounted on Block: TotalWrench sums all contacts on the body \
         (counterpart empty), while FloorWrench filters strictly to contacts against 'Floor'. Analytic \
         check (g = 9.81 m/s^2): free fall lasts t_imp = sqrt(2 H / g) = 0.1428 s (impact speed \
         v_z = -1.401 m/s, zero contact force); inelastic impact transfers excess vertical impulse \
         int (F_z - m g) dt = m * |v_z| = 2.801 N·s (equivalently int_0^{t_1} F_z dt = m g t_1 at any \
         resting t_1 >= 0.55 s) and total horizontal impulse int F_t dt = m v_x0 = 2.000 N·s; during \
         steady sliding (0.18 to 0.36 s) F_n = F_z = m g = 19.62 N and F_t = -F_x = mu m g = 4.905 N \
         (deceleration a_x = -2.453 m/s^2, stopping near t ~ 0.408 s); at static rest (t >= 0.55 s) \
         F_n = F_z = 19.62 N and F_t = 0 N. TotalWrench and FloorWrench match identically across all \
         channels. Plot TotalWrench | fz, TotalWrench | ft, FloorWrench | fn and Block | velocity x.",
    );

    b.note(
        60.0,
        20.0,
        "Block drops H = 0.10 m onto Floor with v_x0 = 1.0 m/s, mu = 0.25. TotalWrench (all contacts) and FloorWrench (counterpart = 'Floor') verify impulse-momentum, sliding friction (4.905 N) and resting weight (19.62 N).",
    );

    // Contact force plate (top face at z = 0.0 m, covers x in [-0.5, 3.5] m)
    let floor = b.add(
        "floor",
        "Floor",
        240.0,
        340.0,
        &[
            ("young", n(5.0e6)),
            ("friction", n(MU)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(floor, box_asset("Floor", [1.5, 0.0, -0.05], [4.0, 2.0, 0.10], [0.0; 3]));

    // Rigid 2.0 kg block with low aspect ratio (a/h = 1.5 >> mu = 0.25) so it slides flat without tipping
    let block = b.add(
        "body",
        "Block",
        240.0,
        170.0,
        &[
            ("mass", n(MASS)),
            ("pos", v3(0.0, 0.0, DROP_H + HALF_H)),
            ("vel", v3(VX0, 0.0, 0.0)),
            ("collide", yes()),
            ("young", n(5.0e6)),
            ("friction", n(MU)),
            ("restitution", n(0.0)),
        ],
    );
    b.set_geom(block, box_asset("Block", [0.0; 3], [0.24, 0.24, 2.0 * HALF_H], [0.0; 3]));

    // Two contact wrench sensors on Block: unfiltered total wrench and counterpart-filtered Floor wrench
    let s_total = b.add(
        "sensor_contact",
        "TotalWrench",
        520.0,
        110.0,
        &[("counterpart", txt("")), ("rate", n(0.0))],
    );
    let s_floor = b.add(
        "sensor_contact",
        "FloorWrench",
        520.0,
        240.0,
        &[("counterpart", txt("Floor")), ("rate", n(0.0))],
    );

    b.con(s_total, "body", block, "frame");
    b.con(s_floor, "body", block, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Apgd);
    s.max_iters = 200;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 2e-3;
    b.p
}
