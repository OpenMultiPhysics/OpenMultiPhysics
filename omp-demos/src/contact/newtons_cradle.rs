use crate::prelude::*;

/// Five-ball Newton's cradle with smooth Hertz contact (SMC) and high restitution (e = 0.998).
///
/// Parameters:
/// - 5 identical steel spheres: R = 0.025 m, rho = 7800 kg/m^3 => m = (4/3)*pi*R^3*rho = 0.510509 kg
/// - Suspension length L = 0.40 m (revolute hinges about y at z = L, modeling planar bifilar suspension)
/// - Center-to-center spacing s = 2*R + 0.0002 m = 0.0502 m (0.2 mm micro-gap yields sequential binary
///   elastic collisions without multi-body Hertz wave dispersion)
/// - Ball 1 released from rest at theta_0 = 30 deg (h0 = L*(1 - cos 30 deg) = 0.053590 m)
/// - SMC Hertz contact: young = 1.0e8 Pa (Hertz contact duration t_c = 3.18 ms, resolved by ~64 steps at
///   dt = 50 us with EulerImplicitLinearized, which acts as symplectic Euler on explicit SMC contact
///   forces and prevents the artificial energy injection of multi-step Newton integrators when collision
///   detection is evaluated once per step), restitution e = 0.998, friction = 0.0
///
/// Analytic reference:
/// - Initial mechanical energy (balls 2..5 at z = 0):
///   E0 = m * g * h0 = 0.268383 J
/// - Effective pivot inertia I_p = m * L^2 + (2/5) * m * R^2 = m * L^2 * 1.0015625
/// - Impact speed of Ball 1 at the bottom:
///   v1 = L * sqrt(2 * E0 / I_p) = 1.02459 m/s
/// - Large-angle pendulum period (30 deg):
///   T_pend = 2*pi*sqrt(I_p/(m*g*L)) * (2*K(sin 15 deg)/pi) = 1.2918 s
///   => first impact at T_pend/4 = 0.3230 s, Ball 5 apex at T_pend/2 = 0.6459 s
/// - Sequential binary collisions of equal spheres with restitution e = 0.998 transfer velocity
///   fraction (1 + e)/2 = 0.999 per impact:
///   v5 / v1 = ((1 + e)/2)^4 = 0.9960 => Ball 5 carries 99.2% of the kinetic energy and rises to
///   h5 = (v5/v1)^2 * h0 = 0.05316 m (theta_5 = 29.88 deg), while Balls 1..4 remain nearly stationary.
/// - Total mechanical energy (Energy | total mechanical energy) stays conserved near 0.2684 J across
///   two full swing cycles (t_end = 2.6 s).
pub fn build() -> Project {
    let r = 0.025_f64;
    let gap = 2.0e-4_f64;
    let pitch = 2.0 * r + gap;
    let len = 0.40_f64;
    let theta0_deg = 30.0_f64;
    let theta0 = theta0_deg.to_radians();

    let mut b = B::new(
        "Newton's cradle - five steel spheres (SMC Hertz contact)",
        "Five identical steel spheres (R = 25 mm, rho = 7800 kg/m^3, m = 0.5105 kg) suspended on 0.40 m \
planar revolute hinges (modeling bifilar V-wires) at 50.2 mm pitch (0.2 mm micro-gap for clean sequential \
binary collisions) with frictionless SMC Hertz contact (e = 0.998, E = 100 MPa, contact duration 3.18 ms \
resolved over 64 steps at dt = 50 us, Euler implicit linearized, t_end = 2.6 s = two full swing cycles). Ball 1 is released \
from rest at 30 deg (h0 = 53.59 mm, E0 = m*g*h0 = 0.2684 J). Analytic checks: Ball 1 reaches the bottom at \
T_pend/4 = 0.3230 s (T_pend = 1.2918 s including the 30 deg elliptic correction and sphere rotary inertia) \
with v1 = 1.0246 m/s; four binary collisions with e = 0.998 transfer v5/v1 = ((1 + e)/2)^4 = 0.9960 (99.2% \
energy transfer) to Ball 5, which climbs to h5 = 53.16 mm (29.88 deg) at t = 0.646 s while Balls 1..4 remain \
nearly at rest; Energy | total mechanical energy decays monotonically by ~0.8% per pass from E0 = 0.2684 J. The Stand is drawn only (no contact): its cross pins mark the five hinge axes, and the suspension wires are not drawn.",
    );

    let frame = b.add("ground", "Frame", 420.0, 80.0, &[]);
    let ball_geom = b.add_geom(sphere_asset("SteelBall", [0.0; 3], r));

    for k in 0..5 {
        let xk = (k as f64 - 2.0) * pitch;
        let mx = 140.0 + 140.0 * k as f32;
        let (pos, rot) = if k == 0 {
            ([xk - len * theta0.sin(), 0.0, len * (1.0 - theta0.cos())], [0.0, theta0_deg, 0.0])
        } else {
            ([xk, 0.0, 0.0], [0.0, 0.0, 0.0])
        };

        let ball = b.add(
            "body",
            &format!("Ball{}", k + 1),
            mx,
            340.0,
            &[
                ("density", n(7800.0)),
                ("pos", v3(pos[0], pos[1], pos[2])),
                ("rot", v3(rot[0], rot[1], rot[2])),
                ("collide", Value::Bool(true)),
                ("restitution", n(0.998)),
                ("friction", n(0.0)),
                ("young", n(1.0e8)),
            ],
        );
        b.bind_geom(ball, ball_geom);

        let hinge = b.add(
            "revolute",
            &format!("Hinge{}", k + 1),
            mx,
            200.0,
            &[
                ("loc_mode", ch("Absolute")),
                ("pos", v3(xk, 0.0, len)),
                ("axis", v3(0.0, 1.0, 0.0)),
            ],
        );
        b.con(hinge, "A", ball, "frame");
        b.con(hinge, "B", frame, "frame");
    }

    // drawn only (no contact): base plate, two top rails and one cross pin on each hinge axis
    let stand = b.add("body", "Stand", 60.0, 80.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 0.0))]);
    import_step(&mut b, stand, "cradle_stand");

    b.add("energy_probe", "Energy", 860.0, 340.0, &[]);

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Smc;
    s.contact_model = ContactModel::Hertz;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver = Some(LinearSolver::SparseLU);
    s.solver_qr = false;
    s.t_end = 2.6;
    s.dt = 5e-5;
    s.out_dt = 4e-3;
    b.p
}
