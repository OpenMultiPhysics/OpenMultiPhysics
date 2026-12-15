//! Rigid box placed on a moving conveyor belt verifying exact Coulomb slip-to-stick transition.
#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset};
use omp_core::model::{ContactMethod, FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};

// Physical parameters (SI):
// - Rigid box: mass m = 2.0 kg, footprint 0.30 x 0.30 m, height 0.12 m (half-height 0.06 m, aspect
//   ratio w/h = 5.0 >> mu = 0.25 so it accelerates flat without tipping), starts at rest 0.1 mm above belt.
// - Conveyor belt (`ChConveyor`): top surface at z = 0, moving along +X at v_belt = 0.80 m/s.
// - Coulomb friction mu = 0.25 (<= ChConveyor default 0.60, so pair min(mu_box, mu_belt) = 0.25 exact,
//   and mu * v_belt = 0.20 < 0.30 avoids Anitescu-Tasora NSC lift-off), restitution e = 0.0, g = 9.81 m/s^2.
const MASS: f64 = 2.0;
const HALF_H: f64 = 0.06;
const CLEARANCE: f64 = 1.0e-4;
const V_BELT: f64 = 0.80;
const MU: f64 = 0.25;
const G: f64 = 9.81;

/// Rigid box on a moving `conveyor` belt verifying Coulomb slip-to-stick kinematics and traction force.
///
/// Analytic reference (m = 2.0 kg, v_belt = 0.80 m/s, mu = 0.25, g = 9.81 m/s^2):
/// - Normal contact force: F_n = F_z = m * g = 19.620 N throughout.
/// - Kinetic net traction force during slip (0 <= t < t_s): `Traction | fx` = mu * m * g = 4.905 N,
///   giving constant acceleration a_x = mu * g = 2.4525 m/s^2.
/// - Exact slip-to-stick time: t_s = v_belt / (mu * g) = 0.80 / 2.4525 = 0.3262 s.
/// - Box travel during slip: x_box(t_s) = v_belt^2 / (2 * mu * g) = 0.1305 m.
/// - Relative slip distance on belt: s_slip = v_belt * t_s - x_box(t_s) = v_belt^2 / (2 * mu * g) = 0.1305 m.
/// - Total tangential impulse: integral_0^{t_s} F_x dt = m * v_belt = 1.600 N*s.
/// - Stick phase (t > t_s): box locks to belt speed v_x = 0.800 m/s, net traction `Traction | fx`
///   drops from 4.905 N to 0.000 N (individual multi-point corner shear magnitudes summed in `ft`
///   remain non-zero internally while cancelling identically in net `fx`), and position at t = 1.50 s
///   reaches x(1.5) = x_box(t_s) + v_belt * (1.5 - t_s) = 1.0695 m.
pub fn build() -> Project {
    let fn_weight = MASS * G;
    let ft_slip = MU * fn_weight;
    let a_slip = MU * G;
    let t_stick = V_BELT / a_slip;
    let x_stick = 0.5 * V_BELT * t_stick;
    let x_end = x_stick + V_BELT * (0.9 - t_stick);
    let impulse = MASS * V_BELT;

    let desc = format!(
        "A {MASS:.1} kg rigid box (0.30 x 0.30 x 0.12 m, low aspect ratio so it cannot tip) starts at \
         rest 0.1 mm above a horizontal Conveyor Belt (ChConveyor, top at z = 0) running along +X at \
         v_belt = {V_BELT:.2} m/s with Coulomb friction mu = {MU:.2} (NSC contact, APGD solver; \
         mu*v_belt = 0.20 < 0.30 avoids Anitescu-Tasora lift-off). A Contact Force Sensor (Traction) on \
         Box measures normal load F_z and net tangential traction F_x. \
         Analytic Coulomb slip-to-stick check (g = {G:.2} m/s^2): during slip (0 <= t < t_s), \
         F_n = F_z = m*g = {fn_weight:.3} N and net traction Traction | fx = mu*m*g = {ft_slip:.3} N, \
         accelerating the box at a_x = mu*g = {a_slip:.4} m/s^2; exact slip-to-stick time is \
         t_s = v_belt / (mu*g) = {t_stick:.4} s, box travel at stick is x(t_s) = v_belt^2 / (2*mu*g) = \
         {x_stick:.4} m, relative belt slip distance is s_slip = v_belt*t_s - x(t_s) = {x_stick:.4} m, \
         and total traction impulse is m*v_belt = {impulse:.3} N·s. For t > t_s, the box rides at \
         constant speed v_x = {V_BELT:.3} m/s (reaching x(0.9 s) = {x_end:.4} m) while net traction \
         Traction | fx drops cleanly to 0.000 N and F_z remains {fn_weight:.3} N (equal-and-opposite \
         corner contact shear components cancel identically in net fx). \
         Plot Box | velocity x, Box | position x, Traction | fx and Traction | fz."
    );

    let mut b = B::new(
        "Conveyor belt friction - Coulomb slip-to-stick transition and traction force",
        &desc,
    );
    b.note(
        40.0,
        20.0,
        "Box (2 kg, mu = 0.25) starts at rest on Belt (0.80 m/s): Traction | fx measures mu*m*g = 4.905 N until t_s = v_belt/(mu*g) = 0.3262 s, then drops to 0.000 N as Box sticks at 0.800 m/s.",
    );

    // Conveyor belt: local +X = world +X (rot = 0), top surface at z = -0.025 + 0.025 = 0.0 m, x in [-0.6, 2.4] m
    let belt = b.add(
        "conveyor",
        "Belt",
        240.0,
        340.0,
        &[
            ("pos", v3(0.90, 0.0, -0.025)),
            ("rot", v3(0.0, 0.0, 0.0)),
            ("speed", n(V_BELT)),
            ("friction", n(MU)),
        ],
    );
    b.set_geom(belt, box_asset("Belt", [0.0; 3], [3.0, 0.70, 0.05], [0.0; 3]));
    b.p.comp_mut(belt).unwrap().material = Some("natural_rubber_mr".into());

    // Grounded floor (z = -0.50 m) and conveyor support frame/legs (non-colliding visual structure)
    let floor = b.add("floor", "Floor", 520.0, 340.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.90, 0.0, -0.54], [3.6, 1.5, 0.08], [0.0; 3]));
    let frame = b.add("body", "BeltFrame", 520.0, 440.0, &[("fixed", yes()), ("pos", v3(0.90, 0.0, 0.0))]);
    b.set_geom(
        frame,
        GeometryAsset {
            name: "BeltFrame".into(),
            dim: GeomDim::D3,
            features: vec![
                // Side rails flanking the belt
                geom_union(GeomOp::Box {
                    center: pv3([0.0, 0.37, -0.04]),
                    size: pv3([3.06, 0.04, 0.08]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([0.0, -0.37, -0.04]),
                    size: pv3([3.06, 0.04, 0.08]),
                    rot_deg: pv3([0.0; 3]),
                }),
                // Four grounded steel support legs down to Floor (z = -0.50 m)
                geom_union(GeomOp::Box {
                    center: pv3([-1.35, 0.37, -0.29]),
                    size: pv3([0.05, 0.05, 0.42]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([-1.35, -0.37, -0.29]),
                    size: pv3([0.05, 0.05, 0.42]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([1.35, 0.37, -0.29]),
                    size: pv3([0.05, 0.05, 0.42]),
                    rot_deg: pv3([0.0; 3]),
                }),
                geom_union(GeomOp::Box {
                    center: pv3([1.35, -0.37, -0.29]),
                    size: pv3([0.05, 0.05, 0.42]),
                    rot_deg: pv3([0.0; 3]),
                }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(frame).unwrap().material = Some("steel_s355".into());

    // Rigid 2.0 kg box placed 0.1 mm above belt top surface (z_center = HALF_H + CLEARANCE) to avoid step-1 overlap bounce
    let bx = b.add(
        "body",
        "Box",
        240.0,
        160.0,
        &[
            ("mass", n(MASS)),
            ("pos", v3(0.0, 0.0, HALF_H + CLEARANCE)),
            ("collide", yes()),
            ("friction", n(MU)),
            ("restitution", n(0.0)),
            ("young", n(2.0e7)),
        ],
    );
    b.set_geom(bx, box_asset("Box", [0.0; 3], [0.30, 0.30, 2.0 * HALF_H], [0.0; 3]));
    b.p.comp_mut(bx).unwrap().material = Some("brass_c360".into());

    // Contact wrench sensor measuring normal support and tangential belt traction on Box
    let sensor = b.add(
        "sensor_contact",
        "Traction",
        520.0,
        160.0,
        &[("counterpart", txt("")), ("rate", n(0.0))],
    );
    b.con(sensor, "body", bx, "frame");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver = Some(LinearSolver::Apgd);
    s.solver_qr = false;
    s.max_iters = 200;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 0.9;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
