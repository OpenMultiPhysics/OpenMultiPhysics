use crate::prelude::*;

/// Round-bar T-handle: crossbar along y at `x1` with grip ends, stem along x with a collar, ending at `tip`.
fn t_handle(x1: f64, tip: f64) -> GeometryAsset {
    let rod = |a: [f64; 3], b: [f64; 3], r: f64| GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) };
    let grip = |y0: f64, y1: f64| rod([x1, y0, 0.0], [x1, y1, 0.0], 0.0115);
    cad_union(
        "THandle",
        vec![
            ("Crossbar", rod([x1, -0.09, 0.0], [x1, 0.09, 0.0], 0.009)),
            ("Left grip", grip(-0.09, -0.062)),
            ("Right grip", grip(0.062, 0.09)),
            ("Collar", rod([x1, 0.0, 0.0], [x1 + 0.024, 0.0, 0.0], 0.013)),
            ("Stem", rod([x1, 0.0, 0.0], [tip, 0.0, 0.0], 0.008)),
        ],
    )
}

/// Zero-gravity rigid T-handle demonstrating the Dzhanibekov (tennis-racket / intermediate-axis)
/// instability under torque-free Euler dynamics.
///
/// Geometry & inertia (aluminium, rho = 2700 kg/m^3, COM placed at the origin). The handle is drawn with round bars;
/// the mass properties given to the body are those of this square-bar idealization:
/// - Crossbar: 0.020 x 0.180 x 0.020 m centered at x1 = -0.01107266 m (m1 = 0.194400 kg)
/// - Stem: 0.080 m protruding length (0.090 m box overlapping 0.010 m inside crossbar),
///   0.016 x 0.016 m section, centered at x = +0.03392734 m (protruding mass mp = 0.055296 kg)
/// - Total mass: m = 0.249696 kg, COM = (0, 0, 0), principal axes aligned with (x, y, z):
///   - I1 = I_yy = 1.512571e-4 kg*m^2 (minimum, crossbar axis y)
///   - I2 = I_xx = 5.337193e-4 kg*m^2 (intermediate, stem axis x)
///   - I3 = I_zz = 6.696571e-4 kg*m^2 (maximum, normal to T-plane z)
///
/// Initial state: spun about the intermediate stem axis with a 1% transverse perturbation,
/// omega_0 = (25.0, 0.25, 0.0) rad/s (g = 0, no external forces or torques).
///
/// Analytic reference (Landau & Lifshitz, Mechanics, Sec. 37; Euler rigid-body equations):
/// - Conserved rotational kinetic energy:
///   T = 0.5 * (I1 * w1^2 + I2 * w2^2) = 0.166792 J
/// - Conserved angular momentum magnitude:
///   |L| = sqrt((I1 * w1)^2 + (I2 * w2)^2) = 1.334304e-2 N*m*s
/// - Linearized intermediate-axis growth rate:
///   lambda = w2_0 * sqrt((I2 - I1) * (I3 - I2) / (I1 * I3)) = 17.911 s^-1
/// - Elliptic modulus k^2 = ((I3 - I2) * (L^2 - 2 I1 T)) / ((I2 - I1) * (2 I3 T - L^2))
///   => 1 - k^2 = 1.08064e-4, K(k) = 5.95282
/// - Exact 180-deg flip interval (half-period of omega_x):
///   T_flip = 2 * K(k) * sqrt(I1 * I2 * I3 / ((I2 - I1) * (2 I3 T - L^2))) = 0.6647 s
/// - Full 360-deg cycle period: T_full = 2 * T_flip = 1.3293 s
/// - Zero-crossings of stem-tip x position (StemTip | position x, oscillating between +0.0789 m
///   and -0.0789 m) occur at t = 0.332, 0.997, 1.662, 2.326, 2.991 s.
pub fn build() -> Project {
    let (a1, b1, c1) = (0.020_f64, 0.180_f64, 0.020_f64);
    let (lp, b2, c2) = (0.080_f64, 0.016_f64, 0.016_f64);
    let rho = 2700.0_f64;

    let v1 = a1 * b1 * c1;
    let vp = lp * b2 * c2;
    let m1 = rho * v1;
    let mp = rho * vp;
    let mass = m1 + mp;

    // Shift geometry so the exact volume centroid sits at (0, 0, 0).
    let x1 = -vp * (0.5 * a1 + 0.5 * lp) / (v1 + vp);
    let xp = x1 + 0.5 * a1 + 0.5 * lp;
    let tip_x = x1 + 0.5 * a1 + lp;

    let ixx = m1 * (b1 * b1 + c1 * c1) / 12.0 + mp * (b2 * b2 + c2 * c2) / 12.0;
    let iyy = m1 * (a1 * a1 + c1 * c1) / 12.0 + m1 * x1 * x1 + mp * (lp * lp + c2 * c2) / 12.0 + mp * xp * xp;
    let izz = m1 * (a1 * a1 + b1 * b1) / 12.0 + m1 * x1 * x1 + mp * (lp * lp + b2 * b2) / 12.0 + mp * xp * xp;

    let mut b = B::new(
        "Dzhanibekov effect - intermediate-axis instability of a free T-handle",
        "A torque-free, zero-gravity aluminium T-handle (m = 0.2497 kg, distinct principal moments of inertia \
I1 = Iyy = 1.513e-4 < I2 = Ixx = 5.337e-4 < I3 = Izz = 6.697e-4 kg*m^2) spun about its intermediate stem axis \
at omega_0 = (25.0, 0.25, 0.0) rad/s (1% transverse perturbation) and integrated with HHT-alpha (dt = 0.5 ms, \
tol = 1e-9, t_end = 3.0 s). Because rotation about the intermediate principal axis is linearly unstable \
(growth rate lambda = w2_0 * sqrt((I2 - I1)(I3 - I2)/(I1 I3)) = 17.91 s^-1), the stem periodically flips 180 deg \
while conserving both kinetic energy and angular momentum. Analytic checks (Jacobi elliptic solution, Landau & \
Lifshitz, Mechanics, Sec. 37): conserved kinetic energy T = 0.16679 J (Energy | kinetic energy (bodies)), \
conserved angular momentum |L| = 1.3343e-2 N*m*s, exact 180-deg flip interval T_flip = 2*K(k)*sqrt(I1*I2*I3 / \
((I2 - I1)*(2*I3*T - L^2))) = 0.6647 s (full 360-deg period 1.3293 s), with StemTip | position x reversing \
between +0.0789 m and -0.0789 m across zero-crossings at t = 0.332, 0.997, 1.662, 2.326 and 2.991 s. \
The handle is drawn with round bars; its mass, center of mass and inertia are those of the square-bar idealization.",
    );

    let thandle = b.add(
        "body",
        "THandle",
        280.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(mass)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(ixx, iyy, izz)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("angvel", v3(25.0, 0.25, 0.0)),
            ("collide", Value::Bool(false)),
        ],
    );
    b.set_geom(thandle, t_handle(x1, tip_x));

    let tip = b.add("point_probe", "StemTip", 480.0, 200.0, &[("point", v3(tip_x, 0.0, 0.0))]);
    b.con(tip, "at", thandle, "frame");

    b.add("energy_probe", "Energy", 480.0, 320.0, &[]);

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 3.0;
    s.dt = 5e-4;
    s.out_dt = 5e-3;
    s.tol = 1e-9;
    b.p
}
