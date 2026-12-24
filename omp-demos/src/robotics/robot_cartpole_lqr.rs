//! Inverted pendulum on a prismatic cart stabilized around upright equilibrium by LQR state-space feedback.
use crate::prelude::*;
use std::f64::consts::PI;

// Plant parameters (SI):
// Cart mass M = 1.0 kg translating along +X; uniform slender pole of mass m = 0.20 kg,
// full length L = 0.80 m (CoM distance l = L/2 = 0.40 m from pivot), inertia about CoM
// I_c = m * L^2 / 12 = 0.0106667 kg*m^2 (about pivot I_p = I_c + m*l^2 = m*L^2 / 3 = 0.0426667 kg*m^2).
const M_CART: f64 = 1.0;
const M_POLE: f64 = 0.20;
const L_POLE: f64 = 0.80;
const L_COM: f64 = L_POLE * 0.5;
const I_COM: f64 = M_POLE * L_POLE * L_POLE / 12.0;
const Z_PIVOT: f64 = 0.05; // top face of the 0.10 m tall cart
const THETA0_DEG: f64 = 8.0; // initial tilt perturbation toward +X [deg]

// Continuous-time infinite-horizon LQR solution (Q = diag(10, 1, 100, 10), R = 0.1) for
// state x_vec = [x, x_dot, theta, theta_dot]^T with theta > 0 tilting the upright pole toward +X
// and force u > 0 accelerating the cart along +X:
//   x_ddot     = -(m^2 g l^2 / D) * theta + (I_p / D) * u
//   theta_ddot = +((M + m) m g l / D) * theta - (m l / D) * u
//   D = (M + m) * I_p - (m l)^2 = 0.04480 kg^2*m^2.
// Optimal state-feedback law u = -K * x_vec = +k1*x + k2*x_dot + k3*theta + k4*theta_dot
// (CARE residual < 1e-11):
const D_GAIN_X: f64 = 10.000000;
const D_GAIN_XD: f64 = 12.608606;
const D_GAIN_TH: f64 = 84.845197;
const D_GAIN_THD: f64 = 20.577306;
const U_LIMIT: f64 = 40.0;

/// Cart-pole LQR stabilization around the unstable upright equilibrium.
///
/// Analytic reference (linearized plant about upright equilibrium, g = 9.81 m/s^2):
/// - Open-loop poles: 0, 0, +-4.585 rad/s (unstable inverted-pendulum mode).
/// - LQR weights Q = diag(10, 1, 100, 10), R = 0.1 yield gain
///   K = [-10.000, -12.609, -84.845, -20.577] (u = -K x).
/// - Closed-loop poles of A - B K:
///   s_{1,2} = -1.290 +- 1.101j rad/s (dominant pair: wn = 1.696 rad/s, zeta = 0.761, 4/|Re(s)| = 3.10 s),
///   s_3 = -3.217 rad/s, s_4 = -18.940 rad/s.
/// - Nonlinear response from theta_0 = +8.0 deg (0.1396 rad): peak cart force ~11.85 N (well below
///   the +-40 N limit), peak cart excursion ~0.200 m, pole angle settles within 2% (|theta| < 0.16 deg)
///   by ~3.5 s and decays below 0.05 deg by t = 5.0 s while the cart returns to x = 0.
pub fn build() -> Project {
    let mut b = B::new(
        "Cart-pole stabilization - LQR state-space feedback",
        "Classic inverted pendulum on a prismatic cart (cart M = 1.0 kg on an X-axis linear force actuator; \
         uniform slender pole m = 0.20 kg, length L = 0.80 m, I_c = m L^2 / 12 = 0.01067 kg·m^2 hinged at the \
         top of the cart), released upright with an 8.0 deg tilt perturbation toward +X. Four Signal Sensor \
         blocks sample the full state vector [x, x_dot, theta, theta_dot] (CartDrive | position, CartDrive | speed, \
         Pole | orientation pitch (Y) scaled by pi/180 to rad, Pole | angular velocity y) and wire into a \
         4-input State-Space (LTI) block (LqrGain) implementing the continuous-time infinite-horizon LQR law \
         u = -K x for Q = diag(10, 1, 100, 10), R = 0.1 (K = [-10.000, -12.609, -84.845, -20.577], \
         D = -K = [10.000, 12.609, 84.845, 20.577]). A Signal Actuator (CartForceAct, +-40 N limit) drives \
         CartDrive | fn. Analytic check: open-loop poles are 0, 0, +-4.585 rad/s; closed-loop eigenvalues of \
         A - B K are s_{1,2} = -1.290 +- 1.101j rad/s (dominant wn = 1.696 rad/s, zeta = 0.761, nominal \
         2% settling time 4/|Re(s)| = 3.10 s), s_3 = -3.217 rad/s and s_4 = -18.940 rad/s. From theta_0 = 8.0 deg, \
         peak control force is ~11.85 N, peak cart excursion is ~0.200 m (non-minimum-phase initial catch in +X), \
         and the pole settles within 2% (|theta| < 0.16 deg) by ~3.5 s while returning the cart to x = 0. \
         Plot Pole | orientation pitch (Y), Cart | position x, CartDrive | force and LqrGain | out1.",
    );

    b.note(
        60.0,
        20.0,
        "Wired LQR state-feedback lane (top) samples [x, x_dot, theta, theta_dot] into LqrGain (ctl_state_space) and commands CartDrive | fn (bottom 3D cart-pole).",
    );

    // ------------------------------------------------------------------ 3D mechanics (bottom lane)
    let th0 = THETA0_DEG.to_radians();
    let track = b.add("ground", "Track", 80.0, 420.0, &[]);
    let cart = b.add(
        "body",
        "Cart",
        420.0,
        420.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_CART)),
            // of a solid box 0.24 x 0.14 x 0.10 m; the CAD shape only draws the cart
            (
                "inertia",
                v3(
                    M_CART * (0.14 * 0.14 + 0.10 * 0.10) / 12.0,
                    M_CART * (0.24 * 0.24 + 0.10 * 0.10) / 12.0,
                    M_CART * (0.24 * 0.24 + 0.14 * 0.14) / 12.0,
                ),
            ),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    b.p.comp_mut(cart).unwrap().material = Some("al_6061_t6".into());
    import_step(&mut b, cart, "cart_carriage");

    let drive = b.add(
        "motor_lin",
        "CartDrive",
        250.0,
        420.0,
        &[
            ("mode", ch("Force")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("guide", ch("Prismatic")),
            ("fn", fc(0.0)),
        ],
    );

    // Pole CoM positioned so its bottom end coincides with Pivot at (0, 0, Z_PIVOT) under rot_y = +8 deg.
    let pole = b.add(
        "body",
        "Pole",
        760.0,
        420.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(M_POLE)),
            ("inertia", v3(I_COM, I_COM, 2.0e-5)),
            ("pos", v3(L_COM * th0.sin(), 0.0, Z_PIVOT + L_COM * th0.cos())),
            ("rot", v3(0.0, THETA0_DEG, 0.0)),
        ],
    );
    b.p.comp_mut(pole).unwrap().material = Some("brass_c360".into());
    import_step(&mut b, pole, "pendulum_rod");

    let pivot = b.add(
        "revolute",
        "Pivot",
        590.0,
        420.0,
        &[("pos", v3(0.0, 0.0, Z_PIVOT)), ("axis", v3(0.0, 1.0, 0.0))],
    );

    b.con(drive, "slider", cart, "frame");
    b.con(drive, "guide", track, "frame");
    b.con(pivot, "A", pole, "frame");
    b.con(pivot, "B", cart, "frame");

    // ------------------------------------------------------------------ 0D LQR state-space control lane (top)
    let s_x = b.add(
        "ctl_sensor",
        "CartPos",
        80.0,
        80.0,
        &[("meas", txt("CartDrive | position")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_xd = b.add(
        "ctl_sensor",
        "CartVel",
        80.0,
        155.0,
        &[("meas", txt("CartDrive | speed")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );
    let s_th = b.add(
        "ctl_sensor",
        "PoleAngle",
        80.0,
        230.0,
        &[
            ("meas", txt("Pole | orientation pitch (Y)")),
            ("scale", n(PI / 180.0)),
            ("offset", n(0.0)),
            ("default_val", n(th0)),
        ],
    );
    let s_thd = b.add(
        "ctl_sensor",
        "PoleRate",
        80.0,
        305.0,
        &[("meas", txt("Pole | angular velocity y")), ("scale", n(1.0)), ("offset", n(0.0)), ("default_val", n(0.0))],
    );

    // State-space feedback block: benign fast auxiliary state (a = -100, B = 0, C = 0) with exact
    // 1x4 direct feedthrough D = -K mapping [x, x_dot, theta, theta_dot]^T -> cart force u [N].
    let d_row = format!("{D_GAIN_X:.6} {D_GAIN_XD:.6} {D_GAIN_TH:.6} {D_GAIN_THD:.6}");
    let lqr = b.add(
        "ctl_state_space",
        "LqrGain",
        380.0,
        190.0,
        &[
            ("a_mat", txt("-100")),
            ("b_mat", txt("0 0 0 0")),
            ("c_mat", txt("0")),
            ("d_mat", txt(&d_row)),
            ("x0", txt("0")),
            ("method", ch("Trapezoidal")),
        ],
    );

    let act = b.add(
        "ctl_actuator",
        "CartForceAct",
        660.0,
        190.0,
        &[
            ("target", txt("CartDrive | fn")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(-U_LIMIT)),
            ("u_max", n(U_LIMIT)),
        ],
    );

    b.con(s_x, "out", lqr, "in1");
    b.con(s_xd, "out", lqr, "in2");
    b.con(s_th, "out", lqr, "in3");
    b.con(s_thd, "out", lqr, "in4");
    b.con(lqr, "out1", act, "in");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.integrator = Integrator::Hht;
    st.gravity = [0.0, 0.0, -9.81];
    st.t_end = 5.0;
    st.dt = 1e-3;
    st.out_dt = 0.01;
    b.p
}
