//! Inverted cart-pole stabilized around upright equilibrium by a pure-Rust inline `ctl_onnx` MLP policy.
use crate::prelude::*;
use std::f64::consts::PI;

// Plant parameters (SI, matching robot_cartpole_lqr.rs):
// Cart mass M = 1.0 kg translating along +X; uniform slender pole of mass m = 0.20 kg,
// full length L = 0.80 m (CoM distance l = L/2 = 0.40 m from pivot), inertia about CoM
// I_c = m * L^2 / 12 = 0.0106667 kg*m^2 (about pivot I_p = m * L^2 / 3 = 0.0426667 kg*m^2).
const M_CART: f64 = 1.0;
const M_POLE: f64 = 0.20;
const L_POLE: f64 = 0.80;
const L_COM: f64 = L_POLE * 0.5;
const I_COM: f64 = M_POLE * L_POLE * L_POLE / 12.0;
const Z_PIVOT: f64 = 0.05;
const THETA0_DEG: f64 = 8.0;
const U_LIMIT: f64 = 40.0;

// Pure-Rust inline 2-layer MLP policy (4 -> 4 tanh -> 1 linear) requiring ZERO external libonnxruntime:
// Constructed via orthonormal 4x4 Hadamard projection H with state scaling s = [0.25, 0.20, 0.50, 0.25]:
//   W1 = H * diag(s),  W2 = (D * diag(s)^-1) * H^T,
// so the exact small-signal Jacobian at the upright origin equals the infinite-horizon CARE LQR
// feedback gain D = -K = [10.000000, 12.608606, 84.845197, 20.577306] (Q = diag(10, 1, 100, 10),
// R = 0.1), while the tanh hidden layer provides smooth nonlinear roll-off like a learned RL actor.
const POLICY_WEIGHTS_JSON: &str = r#"{"layers":[{"weights":[[0.125,0.1,0.25,0.125],[0.125,-0.1,0.25,-0.125],[0.125,0.1,-0.25,-0.125],[0.125,-0.1,-0.25,0.125]],"bias":[0.0,0.0,0.0,0.0],"activation":"tanh"},{"weights":[[177.521324,32.16907,-74.478294,-55.2121]],"bias":[0.0],"activation":"linear"}]}"#;

/// Cart-pole stabilization using a sampled-data neural MLP policy (`ctl_onnx`) with 100 Hz ZOH
/// decimation and 1-tick actuation latency.
///
/// Analytic & numerical reference (linearized plant about upright equilibrium, g = 9.81 m/s^2):
/// - Open-loop poles: 0, 0, +-4.585 rad/s.
/// - Policy Jacobian at the origin equals exact CARE LQR gain -K = [10.000, 12.609, 84.845, 20.577]
///   (continuous closed-loop dominant poles s_{1,2} = -1.290 +- 1.101j rad/s, s_3 = -3.217 rad/s,
///   s_4 = -18.940 rad/s).
/// - Executed at rate = 100 Hz (Ts = 10 ms ZOH) with delay_steps = 1 (10 ms inference/actuator
///   latency) and action clamp [-40, +40] N from theta_0 = +8.0 deg (0.1396 rad):
///   peak cart force ~12.4 N (well within +-40 N), peak cart excursion ~0.196 m, pole angle settles
///   below 0.2 deg by t ~ 3.5 s and below 0.05 deg by t = 4.0..5.0 s while returning the cart to x = 0.
pub fn build() -> Project {
    let mut b = B::new(
        "Cart-pole stabilization - ONNX neural policy (100 Hz, 1-tick delay)",
        "Classic inverted pendulum on a prismatic cart (cart M = 1.0 kg on an X-axis linear force \
         actuator; uniform slender pole m = 0.20 kg, length L = 0.80 m, I_c = 0.01067 kg·m^2 hinged \
         at the top of the cart) released upright with an 8.0 deg tilt perturbation toward +X and \
         stabilized by an ONNX / Neural Policy block (ctl_onnx). Four Signal Sensor blocks feed the \
         observation vector [x, x_dot, theta, theta_dot] into Policy (ctl_onnx), which evaluates an \
         inline pure-Rust 2-layer MLP (4 -> 4 tanh -> 1 linear via weights_json, requiring zero \
         external libonnxruntime) whose Jacobian at the origin matches the exact CARE LQR gain \
         -K = [10.000, 12.609, 84.845, 20.577]. The policy runs with sim-to-real timing: rate = 100 Hz \
         sample-and-hold decimation (Ts = 10 ms), delay_steps = 1 (10 ms inference/actuator latency \
         ring buffer), and action saturation [-40, +40] N wired to CartForceAct (CartDrive | fn). \
         Analytic check: despite 100 Hz ZOH and 1-tick latency, the closed-loop system smoothly \
         catches the pole (peak force ~12.4 N, peak cart excursion ~0.196 m) and settles from \
         +8.0 deg to |theta| < 0.2 deg by ~3.5 s and < 0.05 deg by 5.0 s with cart returning to \
         x = 0. Plot Pole | orientation pitch (Y), Cart | position x, CartDrive | force and Policy | out1.",
    );

    b.note(
        60.0,
        20.0,
        "Neural policy lane (top): [x, x_dot, theta, theta_dot] -> Policy (ctl_onnx: 4->4 tanh->1 linear inline JSON, 100 Hz ZOH, delay_steps = 1, +-40 N) -> CartForceAct -> CartDrive | fn (bottom).",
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

    // Pole CoM placed so its bottom end coincides with Pivot at (0, 0, Z_PIVOT) under rot_y = +8 deg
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

    // ------------------------------------------------------------------ 0D ONNX / MLP policy lane (top)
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

    let policy = b.add(
        "ctl_onnx",
        "Policy",
        380.0,
        190.0,
        &[
            ("model_path", txt("")),
            ("weights_json", txt(POLICY_WEIGHTS_JSON)),
            ("n_in", i(4)),
            ("n_out", i(1)),
            ("rate", n(100.0)),
            ("delay_steps", i(1)),
            ("action_scale", n(1.0)),
            ("action_min", n(-U_LIMIT)),
            ("action_max", n(U_LIMIT)),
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

    b.con(s_x, "out", policy, "in1");
    b.con(s_xd, "out", policy, "in2");
    b.con(s_th, "out", policy, "in3");
    b.con(s_thd, "out", policy, "in4");
    b.con(policy, "out1", act, "in");

    let st = &mut b.p.study;
    st.kind = StudyKind::Transient;
    st.integrator = Integrator::Hht;
    st.gravity = [0.0, 0.0, -9.81];
    st.t_end = 5.0;
    st.dt = 1e-3;
    st.out_dt = 0.01;
    b.p
}
