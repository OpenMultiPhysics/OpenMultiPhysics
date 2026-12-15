//! Wired signal / control block palette, wireless signal bus, gain-scheduled PID & auto-tuning,
//! 3-phase grid control blocks, and swappable-fidelity subassembly helpers (E2).
//!
//! # Architecture
//! All blocks in this module use `ctl_*` component kinds and connect through [`Domain::Signal`]
//! interfaces (plus named wireless tags via `ctl_wireless_tx` / `ctl_wireless_rx`).
//!
//! At build time, [`build_signal_graph`] inspects all E2 control blocks in a [`Project`], builds
//! the directed dependency graph across both wired `Domain::Signal` connections and matched
//! wireless `tag` pairs, and executes Kahn's topological sort:
//! * Acyclic chains (including wireless broadcast hops) execute in exact causal order within the
//!   same time step (zero-step latency).
//! * Any algebraic loop (wired or wireless cycle) is deterministically broken by keeping the
//!   cyclic nodes after the acyclic prefix in model ID order; back-edges read the previous step's
//!   zero-order-hold (ZOH) output without panicking.
//!
//! # Governing equations (SI units)
//! * **Tustin bilinear filter (`ctl_filter`)**:
//!   For continuous transfer function
//!   $$H(s) = \frac{b_2 s^2 + b_1 s + b_0}{a_2 s^2 + a_1 s + a_0}$$
//!   with $s = c\frac{1 - z^{-1}}{1 + z^{-1}}$, $c = \frac{2}{\Delta t}$:
//!   - 1st order ($a_2 = b_2 = 0$):
//!     $y_k = \frac{(b_1 c + b_0) u_k + (b_0 - b_1 c) u_{k-1} - (a_0 - a_1 c) y_{k-1}}{a_1 c + a_0}$.
//!   - 2nd order:
//!     $d_0 = a_2 c^2 + a_1 c + a_0$,
//!     $\beta_0 = (b_2 c^2 + b_1 c + b_0)/d_0$, $\beta_1 = 2(b_0 - b_2 c^2)/d_0$, $\beta_2 = (b_2 c^2 - b_1 c + b_0)/d_0$,
//!     $\alpha_1 = 2(a_0 - a_2 c^2)/d_0$, $\alpha_2 = (a_2 c^2 - a_1 c + a_0)/d_0$,
//!     $y_k = \beta_0 u_k + \beta_1 u_{k-1} + \beta_2 u_{k-2} - \alpha_1 y_{k-1} - \alpha_2 y_{k-2}$.
//!   - Lead-Lag: $H(s) = K \frac{1 + \tau_1 s}{1 + \tau_2 s}$.
//! * **State-space (`ctl_state_space`)**: $\dot{x} = A x + B u,\; y = C x + D u$, integrated per
//!   step with 4th-order Runge-Kutta (RK4) or implicit trapezoidal rule (Crank-Nicolson):
//!   $(I - \tfrac{\Delta t}{2} A) x_{k+1} = (I + \tfrac{\Delta t}{2} A) x_k + \tfrac{\Delta t}{2} B (u_k + u_{k+1})$.
//! * **Clarke-Park transform (`ctl_dq0`)**:
//!   - Amplitude-invariant ($k = 2/3$, $k_0 = 1/3$):
//!     $x_d = \frac{2}{3}[x_a \cos\theta + x_b \cos(\theta - \frac{2\pi}{3}) + x_c \cos(\theta + \frac{2\pi}{3})]$,
//!     $x_q = -\frac{2}{3}[x_a \sin\theta + x_b \sin(\theta - \frac{2\pi}{3}) + x_c \sin(\theta + \frac{2\pi}{3})]$,
//!     $x_0 = \frac{1}{3}(x_a + x_b + x_c)$.
//!   - Power-invariant ($k = \sqrt{2/3}$, $k_0 = 1/\sqrt{3}$): orthogonal matrix $P^{-1} = P^T$
//!     preserving $x_a^2 + x_b^2 + x_c^2 = x_d^2 + x_q^2 + x_0^2$.
//! * **SRF-PLL (`ctl_pll`)**: transforms $(v_a, v_b, v_c) \to (v_d, v_q, v_0)$ at $\hat{\theta}$,
//!   drives $v_q \to 0$ via PI loop filter $\hat{\omega} = \omega_{\text{nom}} + K_p e + \int K_i e\,dt$
//!   with normalized phase error $e = v_q / \max(\sqrt{v_d^2 + v_q^2}, v_{\min})$, and integrates
//!   $\dot{\hat{\theta}} = \hat{\omega} \pmod{2\pi}$.
//! * **Neural / ONNX policy (`ctl_onnx`)**:
//!   Evaluates a 1D vector policy $a = \pi(u_1, \dots, u_{n_{\text{in}}}) \in \mathbb{R}^{n_{\text{out}}}$
//!   via dynamically loaded ONNX Runtime (`.onnx`) or pure-Rust JSON MLP weights (`.json` / inline
//!   `weights_json`), with sample-and-hold decimation at rate $f_p$ [Hz] ($T_p = 1/f_p$ when
//!   $f_p > 0$, else every step), affine scaling and clamping
//!   $\tilde{y}_j = \operatorname{clamp}(s_a a_j, y_{\min}, y_{\max})$, and an optional discrete
//!   latency ring buffer $z^{-d}$ ($d = \text{delay\_steps}$ policy ticks, zero-initialized).
//! * **Robotics Kinematics & Operational-Space Control (`ctl_ik`, `ctl_diff_ik`, `ctl_osc`)**:
//!   Clean-room analytical Featherstone (2008) spatial rigid-body dynamics and Khatib (1987)
//!   operational-space control for serial chains up to 8-DOF (`omp::robotics`):
//!   - `ctl_ik`: Levenberg–Marquardt damped-least-squares nonlinear IK with $\mathrm{SO}(3)$ log-map
//!     orientation error, joint limit clamping, and null-space posture regularization.
//!   - `ctl_diff_ik`: Velocity-level $\dot{q} = J^\dagger_\lambda \dot{x}_d + (I - J^\dagger_\lambda J)k_{\text{null}}(q_{\text{nom}} - q)$.
//!   - `ctl_osc`: Hybrid force/motion torque control $\tau = J^T(F_{\text{motion}} + F_{\text{force}}) + c + g + N^T\tau_{\text{null}}$
//!     with $\Lambda = (J M^{-1} J^T + \lambda^2 I)^{-1}$, compatible with `sensor_contact` (`fx/fy/fz`).
//! * **Relay-feedback PID auto-tuning ([`auto_tune_pid_zn`])**:
//!   Åström-Hägglund describing function $K_u = \frac{4 d}{\pi a}$, $T_u = P_u$, mapped to
//!   Ziegler-Nichols or Tyreus-Luyben PID/PI gains.

use crate::assemble::P;
use crate::library::{boolean, choice, file, int, interface, num, text, Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, Side};
use crate::model::{CaseSetup, Component, Connection, Note, Project, Value};
use crate::subassembly::{SubParam, SubPort};
use crate::validate::Issue;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2, TAU};
use std::sync::{Arc, Mutex};

/// All component kinds provided by the E2 wired/wireless control palette.
pub const BLOCK_KINDS: &[&str] = &[
    "ctl_sensor",
    "ctl_actuator",
    "ctl_gain",
    "ctl_sum",
    "ctl_math",
    "ctl_filter",
    "ctl_state_space",
    "ctl_fmu",
    "ctl_rom",
    "ctl_wasm",
    "ctl_onnx",
    "ctl_delay",
    "ctl_rate_limit",
    "ctl_saturate",
    "ctl_relay",
    "ctl_switch",
    "ctl_mux",
    "ctl_lut1d",
    "ctl_lut2d",
    "ctl_lut3d",
    "ctl_state_machine",
    "ctl_pid_gs",
    "ctl_dq0",
    "ctl_pll",
    "ctl_grid_fault",
    "ctl_wireless_tx",
    "ctl_wireless_rx",
    "ctl_ik",
    "ctl_diff_ik",
    "ctl_osc",
];

/// Whether `kind` is one of the E2 wired/wireless control block kinds.
pub fn is_block_kind(kind: &str) -> bool {
    BLOCK_KINDS.contains(&kind)
}

pub const MATH_OPS: &[&str] = &[
    "Multiply",
    "Divide",
    "Abs",
    "Sqrt",
    "Sin",
    "Cos",
    "Exp",
    "Ln",
    "Pow",
    "Min",
    "Max",
    "Hypot",
    "CustomExpr",
];

pub const FILTER_TYPES: &[&str] = &[
    "1st-order LP",
    "1st-order HP",
    "Butterworth LP 2nd",
    "Butterworth HP 2nd",
    "Bandpass 2nd",
    "Notch 2nd",
    "Lead-Lag",
];

pub const SS_METHODS: &[&str] = &["RK4", "Trapezoidal"];
pub const SWITCH_MODES: &[&str] = &[">=", ">"];
pub const MUX_MODES: &[&str] = &["Weighted sum", "Indexed select", "Average", "Min", "Max"];
pub const EXTRAP_MODES: &[&str] = &["Clamp", "Linear"];
pub const DQ0_MODES: &[&str] = &["abc -> dq0", "dq0 -> abc"];
pub const DQ0_SCALES: &[&str] = &["Amplitude-invariant", "Power-invariant"];

/// Maximum wired observation inputs and action outputs of a `ctl_onnx` control block.
pub const CTL_ONNX_PORTS: usize = 8;

/// Orientation input conventions for `ctl_ik`.
pub const IK_ROT_MODES: &[&str] = &["Euler XYZ (RPY)", "Rotation vector (SO3)"];

/// Default 2-DOF planar articulated arm JSON used when placing a new robotics control block.
pub const DEFAULT_ROBOTICS_CHAIN_JSON: &str = r#"{"joints":[{"name":"j1","type":"R","axis":[0,0,1],"pos":[0,0,0],"mass":2.0,"com":[0.25,0,0],"inertia":[0.01,0.05,0.05]},{"name":"j2","type":"R","axis":[0,0,1],"pos":[0.5,0,0],"mass":1.5,"com":[0.2,0,0],"inertia":[0.01,0.03,0.03]}],"tcp_pos":[0.4,0,0]}"#;

/// Resolves an ONNX / JSON policy model path relative to the working directory or `OMP_ONNX_DIR`.
pub fn resolve_onnx_path(spec: &str) -> Result<std::path::PathBuf, String> {
    let trimmed = spec.trim();
    let p = std::path::PathBuf::from(trimmed);
    if p.exists() {
        return Ok(p);
    }
    if let Ok(dir) = std::env::var("OMP_ONNX_DIR") {
        let q = std::path::Path::new(&dir).join(trimmed);
        if q.exists() {
            return Ok(q);
        }
    }
    Err(format!(
        "ONNX / policy model file '{trimmed}' not found (a relative path is looked up in the working folder and in OMP_ONNX_DIR)"
    ))
}

fn sig_in(name: &str) -> InterfaceDef {
    interface(name, Domain::Signal, false, Side::Left)
}

fn sig_out(name: &str) -> InterfaceDef {
    interface(name, Domain::Signal, true, Side::Right)
}

fn blk(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    chrono: &'static str,
    description: &'static str,
    interfaces: Vec<InterfaceDef>,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D0,
        cat: Cat::Electric,
        also: &[Dim::D3],
        icon,
        chrono,
        description,
        interfaces,
        params,
    }
}

/// Component library definitions for all E2 wired signal/control, grid control, and wireless bus blocks.
pub fn block_defs() -> Vec<CompDef> {
    vec![
        blk(
            "ctl_sensor",
            "Signal Sensor",
            "◎",
            "Control signal graph: samples a model channel 'Component | channel' and emits a wired signal",
            "Reads any output channel of the model ('Component | channel'), applies scale and offset (y = scale·x + offset), and emits a wired control signal on 'out'.",
            vec![sig_out("out")],
            vec![
                text("meas", "Measured channel", "Signals", "").help("Channel to read as 'Component | channel'."),
                num("scale", "Scale factor", "Scaling", "-", 1.0).help("Multiplicative scale applied to the sampled channel before adding offset: y = scale·x + offset."),
                num("offset", "Offset", "Scaling", "-", 0.0),
                num("default_val", "Initial / fallback value", "Scaling", "-", 0.0).help("Output emitted at t = 0 or when the measured channel is unavailable or non-finite (before scaling is bypassed)."),
            ],
        ),
        blk(
            "ctl_actuator",
            "Signal Actuator",
            "▶",
            "Control signal graph: applies a wired control signal to a target component input",
            "Takes a wired control signal on 'in', applies scale, offset, and optional saturation [u_min, u_max], and writes the command to the target component input ('Component | attribute').",
            vec![sig_in("in")],
            vec![
                text("target", "Driven input", "Signals", "").help("Target input as 'Component | attribute' (same targets as PID Controller)."),
                num("scale", "Scale factor", "Scaling", "-", 1.0).help("Multiplicative scale applied to the wired input signal before adding offset and clamping: y = clamp(scale·u + offset, u_min, u_max)."),
                num("offset", "Offset", "Scaling", "-", 0.0),
                num("u_min", "Output minimum", "Limits", "-", -1e12).help("Lower saturation limit applied to the driven command in target-attribute units."),
                num("u_max", "Output maximum", "Limits", "-", 1e12).help("Upper saturation limit applied to the driven command in target-attribute units (must be >= u_min)."),
            ],
        ),
        blk(
            "ctl_gain",
            "Signal Gain",
            "K",
            "Control signal graph: affine gain block y = K·u + b",
            "Scales an input signal by gain K and adds an optional bias b: y = K·u + b.",
            vec![sig_in("in"), sig_out("out")],
            vec![
                num("gain", "Gain K", "Main", "-", 1.0).help("Scalar multiplier K [-] applied to the input signal in y = K·u + b."),
                num("bias", "Bias b", "Main", "-", 0.0).help("Constant additive offset b [-] added after scaling in y = K·u + b."),
            ],
        ),
        blk(
            "ctl_sum",
            "Signal Sum",
            "Σ",
            "Control signal graph: weighted sum y = s1·u1 + s2·u2 + s3·u3 + bias",
            "Combines up to three input signals with configurable signed weights: y = s1·u1 + s2·u2 + s3·u3 + bias (unwired inputs contribute 0).",
            vec![sig_in("in1"), sig_in("in2"), sig_in("in3"), sig_out("out")],
            vec![
                num("s1", "Sign / weight s1", "Main", "-", 1.0).help("Scalar weight s1 [-] multiplying input in1 in y = s1·u1 + s2·u2 + s3·u3 + bias."),
                num("s2", "Sign / weight s2", "Main", "-", 1.0).help("Scalar weight s2 [-] multiplying input in2 (set −1 for subtraction u1 − u2)."),
                num("s3", "Sign / weight s3", "Main", "-", 0.0).help("Scalar weight s3 [-] multiplying input in3 (0 ignores in3)."),
                num("bias", "Bias", "Main", "-", 0.0).help("Constant offset [-] added to the weighted sum of inputs."),
            ],
        ),
        blk(
            "ctl_math",
            "Signal Math",
            "f(u)",
            "Control signal graph: algebraic / transcendental math operator or custom expression",
            "Applies a unary or binary math operation (Multiply, Divide, Abs, Sqrt, Sin, Cos, Exp, Ln, Pow, Min, Max, Hypot) or evaluates a custom expression of u1, u2, and time t.",
            vec![sig_in("in1"), sig_in("in2"), sig_out("out")],
            vec![
                choice("op", "Operation", "Main", MATH_OPS, MATH_OPS[0]).help("Algebraic or transcendental function applied to in1 (and in2 for binary ops: Multiply, Divide, Pow, Min, Max, Hypot), or CustomExpr for a general expression of u1, u2 and t."),
                text("expr", "Custom expression", "Main", "u1").when("op", &["CustomExpr"]).help("Expression of u1 (or u), u2, t, pi, e and case parameters with + - * / ^ and the model expression functions: sqrt, abs, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, exp, ln, log10, floor, ceil, round, sign, min, max, pow, hypot, comparisons eq/ne/lt/gt/le/ge (1 or 0), if(cond, a, b), table(\"name\", x...) and mat(\"material\", \"property\", T). A syntax error or unknown name is a model-check error; a non-finite result (division by zero, ln of a negative number) outputs 0."),
                num("eps", "Safe floor ε", "Numerics", "-", 1e-12).help("Denominator / domain floor for Divide, Sqrt and Ln."),
            ],
        ),
        blk(
            "ctl_filter",
            "Signal Filter",
            "∿",
            "Control signal graph: Tustin-discretized 1st/2nd-order filter or Lead-Lag compensator",
            "Continuous-time filter discretized via the Tustin bilinear transform: 1st-order LP/HP (time constant τ), 2nd-order Butterworth LP/HP, 2nd-order Bandpass/Notch (cutoff f_c, Q), or Lead-Lag K·(1 + τ1·s)/(1 + τ2·s).",
            vec![sig_in("in"), sig_out("out")],
            vec![
                choice("filter_type", "Filter type", "Main", FILTER_TYPES, FILTER_TYPES[0]).help("Continuous-time transfer-function topology discretized with the Tustin bilinear transform: 1st-order LP/HP, 2nd-order Butterworth LP/HP, 2nd-order Bandpass/Notch, or Lead-Lag."),
                num("tau", "Time constant τ", "Main", "s", 0.1).when("filter_type", &["1st-order LP", "1st-order HP"]).help("1st-order time constant τ = 1 / (2π·f_c)."),
                num("fc", "Cutoff / center frequency f_c", "Main", "Hz", 10.0).when("filter_type", &["Butterworth LP 2nd", "Butterworth HP 2nd", "Bandpass 2nd", "Notch 2nd"]).help("Corner (−3 dB) frequency for 2nd-order Butterworth LP/HP or center frequency [Hz] (> 0) for 2nd-order Bandpass/Notch filters."),
                num("q", "Quality factor Q", "Main", "-", FRAC_1_SQRT_2).when("filter_type", &["Bandpass 2nd", "Notch 2nd"]),
                num("tau1", "Lead time constant τ1", "Main", "s", 0.1).when("filter_type", &["Lead-Lag"]).help("Numerator (zero) time constant τ1 [s] in the Lead-Lag transfer function H(s) = K·(1 + τ1·s)/(1 + τ2·s) (τ1 > τ2 gives phase lead)."),
                num("tau2", "Lag time constant τ2", "Main", "s", 0.02).when("filter_type", &["Lead-Lag"]).help("Denominator (pole) time constant τ2 [s] (> 0) in H(s) = K·(1 + τ1·s)/(1 + τ2·s) (τ2 > τ1 gives phase lag)."),
                num("gain", "DC / passband gain K", "Main", "-", 1.0).help("Overall passband (or DC for LP/Lead-Lag) gain multiplier K [-] scaling the filter transfer function."),
                num("y0", "Initial output y0", "Initial state", "-", 0.0).help("Initial output value y0 [-] used to initialize the filter history at t = 0."),
            ],
        ),
        blk(
            "ctl_state_space",
            "State-Space (LTI)",
            "SS",
            "Control signal graph: general LTI MIMO/SISO state-space dx/dt = A·x + B·u, y = C·x + D·u",
            "General linear time-invariant state-space system dx/dt = A·x + B·u, y = C·x + D·u with up to 4 wired inputs and 4 wired outputs. Matrices accept JSON ([[0,1],[-1,-0.2]]) or semicolon rows ('0 1; -1 -0.2'). Integrated per step with RK4 or implicit trapezoidal rule.",
            vec![
                sig_in("in1"),
                sig_in("in2"),
                sig_in("in3"),
                sig_in("in4"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
                sig_out("out4"),
            ],
            vec![
                text("a_mat", "Matrix A (n×n)", "Matrices", "-1").help("Square n×n state dynamics matrix A [1/s] in dx/dt = A·x + B·u; enter as JSON ([[0,1],[-1,-0.2]]) or semicolon-separated rows ('0 1; -1 -0.2')."),
                text("b_mat", "Matrix B (n×m)", "Matrices", "1").help("Input matrix B (n rows by m <= 4 columns) mapping wired inputs in1..inm into state derivatives dx/dt = A·x + B·u."),
                text("c_mat", "Matrix C (p×n)", "Matrices", "1").help("Output matrix C (p <= 4 rows by n columns) mapping state x to wired outputs out1..outp in y = C·x + D·u."),
                text("d_mat", "Matrix D (p×m)", "Matrices", "0").help("Feedthrough matrix D (p rows by m columns) mapping wired inputs directly to outputs in y = C·x + D·u (enter 0 for strictly proper systems)."),
                text("x0", "Initial state x0", "Initial state", "0").help("Initial state vector x(0) of length n (comma-, space-, or semicolon-separated; a single scalar fills all states)."),
                choice("method", "Integration method", "Numerics", SS_METHODS, SS_METHODS[0]).help("Time-stepping scheme for dx/dt = A·x + B·u: explicit 4th-order Runge-Kutta (RK4) or A-stable implicit Trapezoidal (Crank-Nicolson) for stiff dynamics."),
            ],
        ),
        blk(
            "ctl_fmu",
            "FMU (Co-Simulation)",
            "FMU",
            "Control signal graph: imported FMI 2.0 / 3.0 Co-Simulation FMU (pure-Rust loader), stepped with the signal graph",
            "Runs a Functional Mock-up Unit (FMI 2.0 or 3.0 Co-Simulation, from any tool or exported by OpenMultiPhysics) inside the signal graph: up to 6 wired inputs set Real input variables of the FMU, up to 6 wired outputs return Real output variables. At every sample the block sets the inputs of that instant, advances the FMU from the previous sample (communication step = the time since then, or 'Communication step' when it is larger) with the inputs held, and emits the outputs at the new time; the initialization mode is left at the first sample. Start values and string parameters ('mode=detailed; tau=0.5') select FMU variants and parameters before that. File 'builtin:lag1' is a built-in first-order lag y' = (k·u − y)/τ (parameters tau, k, string parameter mode = lag | passthrough) for tests and examples.",
            vec![
                sig_in("in1"),
                sig_in("in2"),
                sig_in("in3"),
                sig_in("in4"),
                sig_in("in5"),
                sig_in("in6"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
                sig_out("out4"),
                sig_out("out5"),
                sig_out("out6"),
            ],
            vec![
                file("fmu", "FMU file", "FMU", "Functional Mock-up Unit, FMI 2.0 or 3.0 Co-Simulation (a relative path is looked up in the working folder and in OMP_FMU_DIR; 'builtin:lag1' is built in)", &["fmu"]).help("Path to an FMI 2.0 or 3.0 Co-Simulation .fmu archive (relative paths search the working directory and OMP_FMU_DIR); 'builtin:lag1' selects the built-in first-order lag."),
                text("in_vars", "Input variables", "FMU", "").help("Names of Real variables of the FMU that the wired inputs in1, in2, ... set, separated by ';' (for example 'u' or 'Heater | Heat flow; Valve | Opening'). Inputs of the FMU that are not listed keep their start values."),
                text("out_vars", "Output variables", "FMU", "").help("Names of Real variables the outputs out1, out2, ... return, separated by ';'."),
                text("start_values", "Start values and parameters", "FMU", "").help("'name=value; name=value' applied before the initialization mode is left. The variable's type decides how the value is read: Real, Integer, Boolean (true / false) or String (optionally in quotes), so a String parameter switches a model variant of the FMU."),
                num("step", "Communication step", "Numerics", "s", 0.0).help("0: the FMU is stepped at every sample of the signal graph (every Run Setup step). A larger value steps it every that many seconds (the outputs are held in between, the inputs are taken at the communication points)."),
                num("tol", "Relative tolerance", "Numerics", "-", 0.0).help("Passed to the FMU in the experiment setup. 0: the FMU's default."),
            ],
        ),
        blk(
            "ctl_rom",
            "Reduced-Order Model",
            "ROM",
            "Control signal graph: reduced-order model (.omprom from omp::rom) - operator-inference / DMD state-space ROM or parametric field ROM",
            "Runs a reduced-order model trained with OpenMultiPhysics (a .omprom file, or its JSON embedded in the model). A dynamic ROM (operator inference dx/dt = c + A x + H (x⊗x) + B u, or a DMD operator) advances its reduced state over every sample with the wired inputs in1, in2, ... held and returns its outputs on out1, out2, .... A parametric field ROM maps its inputs (the design parameters, in the ROM's order and units) to the field values at the listed probe indices, followed by their standard deviations when 'With standard deviation' is on. At most 6 inputs and 6 outputs.",
            vec![sig_in("in1"), sig_in("in2"), sig_in("in3"), sig_in("in4"), sig_in("in5"), sig_in("in6"), sig_out("out1"), sig_out("out2"), sig_out("out3"), sig_out("out4"), sig_out("out5"), sig_out("out6")],
            vec![
                choice("source", "ROM source", "ROM", crate::rom::couple::SOURCES, crate::rom::couple::SOURCES[0]).help("File: a .omprom written by the ROM tools (omp::rom). Embedded: the ROM's JSON is stored in the model itself (attribute 'Embedded ROM'), so that the model carries it."),
                file("rom", "ROM file", "ROM", "Reduced-order model written by omp::rom (.omprom; a relative path is looked up in the working folder and in OMP_ROM_DIR)", &["omprom", "json"]).when("source", &["File"]).help("Path to a reduced-order model (.omprom or .json) exported by omp::rom; relative paths search the working folder and OMP_ROM_DIR."),
                text("rom_data", "Embedded ROM (JSON)", "ROM", "").when("source", &["Embedded in the model"]).help("A ROM as written by omp::rom: the JSON text of a .omprom file (a reduced dynamical system or a parametric field ROM)."),
                text("probes", "Field probe indices", "ROM", "").help("Field ROM only: indices of the field values returned on out1, out2, ... separated by ';' (empty: the first values)."),
                boolean("with_std", "With standard deviation", "ROM", false).help("Field ROM only: the standard deviation of every probe follows the probe values on the next outputs."),
            ],
        ),
        blk(
            "ctl_wasm",
            "WASM / User Code",
            "WASM",
            "Control signal graph: sandboxed user-code module (WebAssembly; native plugin when allowed) with state, inputs -> outputs per step",
            "Runs a user-code module (plugin ABI 1) inside the signal graph: up to 6 wired inputs and 6 outputs. At every sample the module's omp_step gets [t, dt, u1..un] and returns [y1..ym]; its state lives in the module. WebAssembly modules run in a sandbox (no files, network or clock, 16 MiB, a fuel budget per step). 'builtin:pi' is a built-in PI controller (parameters 'kp, ki, u_min, u_max'; inputs set-point, measurement). See omp/src/usercode/sdk.",
            vec![sig_in("in1"), sig_in("in2"), sig_in("in3"), sig_in("in4"), sig_in("in5"), sig_in("in6"), sig_out("out1"), sig_out("out2"), sig_out("out3"), sig_out("out4"), sig_out("out5"), sig_out("out6")],
            vec![
                file("module", "User-code module", "Module", "WebAssembly module (.wasm or WAT text .wat), or a native plugin (.so / .dylib / .dll, only with OMP_ALLOW_NATIVE_USERCODE=1); 'builtin:pi' is built in. A relative path is looked up in the working folder and in OMP_USERCODE_DIR", &["wasm", "wat"]).help("Path to a sandboxed WebAssembly (.wasm / .wat) module or native plugin (requires OMP_ALLOW_NATIVE_USERCODE=1); 'builtin:pi' runs the built-in PI controller. Relative paths search the working folder and OMP_USERCODE_DIR."),
                text("params", "Parameters", "Module", "").help("Numbers separated by ',' or ';' passed to the module's omp_init, e.g. '40, 4, 0, 1500'."),
                num("n_in", "Wired inputs", "Module", "-", 2.0).help("0..6: in1.. are passed to omp_step after [t, dt]."),
                num("n_out", "Outputs", "Module", "-", 1.0).help("1..6: the number of values omp_step returns (out1..)."),
                num("fuel", "Fuel per step", "Limits", "-", 1.0e7).help("About one per executed instruction; a module that uses it up stops the run with a 'fuel exhausted' error."),
            ],
        ),
        blk(
            "ctl_onnx",
            "ONNX / Neural Policy",
            "ONNX",
            "Control signal graph: neural/RL control policy (.onnx via dynamic ONNX Runtime or pure-Rust JSON MLP weights) with sample-and-hold decimation, action clipping, and latency buffer",
            "Runs a learned policy or MLP mapping up to 8 wired inputs (in1..in8) to up to 8 wired outputs (out1..out8). Accepts either a float32/float64 .onnx file (executed via dynamically loaded ONNX Runtime) or pure-Rust JSON MLP weights (.json file or inline weights_json, requiring no external runtime). Supports policy update rate decimation (ZOH between ticks), action scaling/clamping, and a discrete delay_steps latency ring buffer for sim-to-real transfer.",
            vec![
                sig_in("in1"),
                sig_in("in2"),
                sig_in("in3"),
                sig_in("in4"),
                sig_in("in5"),
                sig_in("in6"),
                sig_in("in7"),
                sig_in("in8"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
                sig_out("out4"),
                sig_out("out5"),
                sig_out("out6"),
                sig_out("out7"),
                sig_out("out8"),
            ],
            vec![
                file("model_path", "Policy model file", "Model", "ONNX policy (.onnx, via dynamic ONNX Runtime) or pure-Rust JSON MLP weights (.json). Relative paths search the working folder and OMP_ONNX_DIR. Leave empty to use inline 'weights_json'.", &["onnx", "json"]).help("Path to an ONNX policy (.onnx, loaded via dynamic ONNX Runtime) or pure-Rust JSON MLP weights (.json); relative paths search the working folder and OMP_ONNX_DIR. Leave empty to use inline 'weights_json'."),
                text("weights_json", "Inline MLP weights (JSON)", "Model", "").help("Inline pure-Rust MLP JSON: {\"layers\":[{\"weights\":[ [...] ],\"bias\":[...],\"activation\":\"tanh\"|\"relu\"|\"sigmoid\"|\"silu\"|\"elu\"|\"gelu\"|\"linear\"}],\"obs_mean\":[...],\"obs_std\":[...],\"act_scale\":[...],\"act_bias\":[...]}. Used when 'model_path' is empty (works without libonnxruntime)."),
                int("n_in", "Observation inputs", "Model", 2).help("1..8: wired inputs in1..inN passed to the policy."),
                int("n_out", "Action outputs", "Model", 1).help("1..8: policy outputs emitted on out1..outM."),
                num("rate", "Policy update rate", "Timing", "Hz", 0.0).help("Policy inference rate [Hz]. 0 evaluates at every simulation step; > 0 evaluates every 1/rate seconds and holds outputs (ZOH) in between."),
                int("delay_steps", "Latency delay steps", "Timing", 0).help("Discrete inference/actuator delay in policy ticks (0 = no delay; d > 0 emits the action computed d policy ticks earlier, zero-initialized)."),
                num("action_scale", "Action scale", "Action", "-", 1.0).help("Multiplicative scale applied to raw policy outputs before clamping: y = clamp(action_scale * a, action_min, action_max)."),
                num("action_min", "Action lower limit", "Action", "-", -1e12).help("Lower saturation limit applied to every scaled output."),
                num("action_max", "Action upper limit", "Action", "-", 1e12).help("Upper saturation limit applied to every scaled output."),
            ],
        ),
        blk(
            "ctl_delay",
            "Transport Delay",
            "z⁻ᵈ",
            "Control signal graph: exact transport delay y(t) = u(t − τ) via interpolated ring buffer",
            "Delays the input signal by τ [s] using a linear-interpolated time-stamped ring buffer: y(t) = u(t − τ) for t ≥ τ and y0 for t < τ.",
            vec![sig_in("in"), sig_out("out")],
            vec![
                num("tau", "Delay time τ", "Main", "s", 0.1).help("Pure transport delay duration τ [s] (>= 0) in y(t) = u(t − τ); 0 passes the input through without delay."),
                num("y0", "Initial output (t < τ)", "Initial state", "-", 0.0).help("Constant output value y0 [-] emitted during the initial fill interval t < τ before delayed input samples arrive."),
            ],
        ),
        blk(
            "ctl_rate_limit",
            "Rate Limiter",
            "⟋",
            "Control signal graph: rising and falling slew-rate limiter",
            "Bounds the rate of change dy/dt of the output to [du_neg, du_pos] [unit/s].",
            vec![sig_in("in"), sig_out("out")],
            vec![
                num("du_pos", "Rising slew rate limit", "Limits", "1/s", 10.0).help("Maximum positive rate of change dy/dt [signal units/s] (>= 0) allowed when the output is increasing."),
                num("du_neg", "Falling slew rate limit", "Limits", "1/s", -10.0).help("Maximum negative rate of change dy/dt [signal units/s] (<= 0) allowed when the output is decreasing."),
                num("y0", "Initial output y0", "Initial state", "-", 0.0).help("Initial output value y0 [-] at t = 0 when 'Initialize y0 from first input' is disabled."),
                boolean("init_from_input", "Initialize y0 from first input", "Initial state", true).help("When enabled, snaps the output at the first sample to the initial input u(0) instead of ramping from y0."),
            ],
        ),
        blk(
            "ctl_saturate",
            "Saturation",
            "⏧",
            "Control signal graph: hard or smooth-tanh output saturation [u_min, u_max]",
            "Clamps the signal to [u_min, u_max]. With knee > 0, applies a C¹-smooth hyperbolic-tangent transition band of width 'knee' inside each limit while preserving unity slope in the linear core.",
            vec![sig_in("in"), sig_out("out")],
            vec![
                num("u_min", "Lower limit u_min", "Limits", "-", -1.0).help("Lower saturation bound u_min [-] on the output signal (must be <= u_max)."),
                num("u_max", "Upper limit u_max", "Limits", "-", 1.0).help("Upper saturation bound u_max [-] on the output signal (must be >= u_min)."),
                num("knee", "Smooth tanh knee width (0: hard clamp)", "Limits", "-", 0.0).help("Transition band width [-] inside [u_min, u_max] for C¹-smooth tanh saturation with unity core slope (0 = sharp hard clamp)."),
            ],
        ),
        blk(
            "ctl_relay",
            "Hysteresis Relay",
            "⎍",
            "Control signal graph: Schmitt-trigger hysteresis relay",
            "Two-state Schmitt trigger: switches ON (output v_on) when u ≥ on_thresh and OFF (output v_off) when u ≤ off_thresh.",
            vec![sig_in("in"), sig_out("out")],
            vec![
                num("on_thresh", "Switch-on threshold", "Thresholds", "-", 1.0).help("Input level above or at which an OFF relay switches ON (u >= on_thresh -> output v_on); should be >= off_thresh for hysteresis."),
                num("off_thresh", "Switch-off threshold", "Thresholds", "-", -1.0).help("Input level below or at which an ON relay switches OFF (u <= off_thresh -> output v_off); difference on_thresh − off_thresh is the hysteresis deadband."),
                num("v_on", "Output when ON", "Outputs", "-", 1.0).help("Signal value [-] emitted while the relay is in the ON state."),
                num("v_off", "Output when OFF", "Outputs", "-", 0.0).help("Signal value [-] emitted while the relay is in the OFF state."),
                boolean("init_on", "Initially ON", "Initial state", false).help("Initial relay state at t = 0 before the first threshold crossing (true = starts ON at v_on, false = starts OFF at v_off)."),
            ],
        ),
        blk(
            "ctl_switch",
            "Signal Switch",
            "⑂",
            "Control signal graph: threshold-selected 2-input signal switch",
            "Emits in_hi when sel satisfies the threshold condition (sel ≥ thresh or sel > thresh), otherwise emits in_lo.",
            vec![sig_in("in_hi"), sig_in("in_lo"), sig_in("sel"), sig_out("out")],
            vec![
                num("thresh", "Threshold", "Main", "-", 0.5).help("Switching threshold compared against control input 'sel': routes in_hi when sel satisfies the condition (>= or >), otherwise routes in_lo."),
                choice("mode", "Condition", "Main", SWITCH_MODES, SWITCH_MODES[0]),
            ],
        ),
        blk(
            "ctl_mux",
            "Signal Mux / Combiner",
            "⊞",
            "Control signal graph: weighted or indexed combiner of up to 4 signals",
            "Combines up to 4 input signals via weighted sum, indexed selection (1..4 from 'sel'), average, min, or max.",
            vec![sig_in("in1"), sig_in("in2"), sig_in("in3"), sig_in("in4"), sig_in("sel"), sig_out("out")],
            vec![
                choice("mode", "Combine mode", "Main", MUX_MODES, MUX_MODES[0]),
                num("w1", "Weight w1", "Weights", "-", 1.0).when("mode", &["Weighted sum"]).help("Scalar weight w1 [-] multiplying input in1 in Weighted sum mode."),
                num("w2", "Weight w2", "Weights", "-", 0.0).when("mode", &["Weighted sum"]).help("Scalar weight w2 [-] multiplying input in2 in Weighted sum mode."),
                num("w3", "Weight w3", "Weights", "-", 0.0).when("mode", &["Weighted sum"]).help("Scalar weight w3 [-] multiplying input in3 in Weighted sum mode."),
                num("w4", "Weight w4", "Weights", "-", 0.0).when("mode", &["Weighted sum"]).help("Scalar weight w4 [-] multiplying input in4 in Weighted sum mode."),
                num("n_inputs", "Active input count (1–4)", "Main", "-", 4.0).help("Number of active inputs (1..4) considered by Indexed select (clamps sel to 1..n_inputs), Average, Min and Max modes."),
            ],
        ),
        blk(
            "ctl_lut1d",
            "1D Lookup Table",
            "T1",
            "Control signal graph: 1D table interpolation from TableAsset or inline breakpoints",
            "Evaluates y = f(u1) using a named TableAsset or inline x/y breakpoints with linear interpolation and clamp or linear extrapolation.",
            vec![sig_in("in1"), sig_out("out")],
            vec![
                text("table", "Table asset name", "Table", "").help("Name of a 1D TableAsset (overrides inline breakpoints when found)."),
                text("inline_x", "Inline x breakpoints", "Table", "0, 1").help("Comma- or space-separated strictly increasing input axis breakpoints x_0, x_1, ... used when no TableAsset is matched."),
                text("inline_y", "Inline y values", "Table", "0, 1").help("Comma- or space-separated output values y_0, y_1, ... matching the length of inline_x."),
                choice("extrap", "Extrapolation", "Table", EXTRAP_MODES, EXTRAP_MODES[0]).help("Behavior outside the breakpoint range: Clamp holds the nearest endpoint value; Linear extrapolates using the end-segment slope."),
            ],
        ),
        blk(
            "ctl_lut2d",
            "2D Lookup Table",
            "T2",
            "Control signal graph: 2D bilinear table interpolation from TableAsset or inline grid",
            "Evaluates z = f(u1, u2) using a named 2D TableAsset or inline x, y axes and row-major z matrix (rows separated by ';').",
            vec![sig_in("in1"), sig_in("in2"), sig_out("out")],
            vec![
                text("table", "Table asset name", "Table", "").help("Name of a 2D TableAsset (overrides inline grid when found)."),
                text("inline_x", "Inline axis 1 (x)", "Table", "0, 1").help("Comma- or space-separated strictly increasing breakpoints along axis 1 (mapped to in1)."),
                text("inline_y", "Inline axis 2 (y)", "Table", "0, 1").help("Comma- or space-separated strictly increasing breakpoints along axis 2 (mapped to in2)."),
                text("inline_z", "Inline z grid (rows by x)", "Table", "0, 1; 1, 2").help("Row-major output grid z(x, y) with rows (one per x breakpoint) separated by ';' and columns (along y) separated by ',' or spaces."),
                choice("extrap", "Extrapolation", "Table", EXTRAP_MODES, EXTRAP_MODES[0]).help("Behavior outside either axis range: Clamp holds boundary values; Linear extrapolates bilinearly from the boundary cell."),
            ],
        ),
        blk(
            "ctl_lut3d",
            "3D Lookup Table",
            "T3",
            "Control signal graph: 3D trilinear table interpolation from TableAsset or inline JSON",
            "Evaluates w = f(u1, u2, u3) using a named 3D TableAsset or inline JSON specification {\"axes\":[[...],[...],[...]],\"values\":[...]}.",
            vec![sig_in("in1"), sig_in("in2"), sig_in("in3"), sig_out("out")],
            vec![
                text("table", "Table asset name", "Table", "").help("Name of a 3D TableAsset."),
                text("inline_json", "Inline 3D table JSON", "Table", "").help("JSON object {\"axes\":[[x...],[y...],[z...]],\"values\":[...]} with strictly increasing axes and nx·ny·nz values in row-major order (used when no TableAsset is matched)."),
                choice("extrap", "Extrapolation", "Table", EXTRAP_MODES, EXTRAP_MODES[0]).help("Behavior outside any axis domain: Clamp holds boundary values; Linear extrapolates trilinearly from the boundary cell."),
            ],
        ),
        blk(
            "ctl_state_machine",
            "Finite State Machine",
            "FSM",
            "Control signal graph: finite-state machine with guarded transitions and dwell times",
            "Discrete finite-state machine with named states mapped to numeric outputs and guarded transition rules ('state_a -> state_b when u1 > 5.0' or 'and dwell >= 0.5'). Emits numeric output on 'out' and 0-based state index on 'state_id'.",
            vec![sig_in("in1"), sig_in("in2"), sig_in("in3"), sig_out("out"), sig_out("state_id")],
            vec![
                text("states", "States ('name=val; ...')", "FSM", "idle=0; active=1").help("Semicolon-separated state definitions 'name=value' mapping each state name to the numeric signal emitted on 'out' (assigned 0-based state_id in listed order)."),
                text("initial_state", "Initial state", "FSM", "idle").help("Name of the active state at t = 0 (must match one of the state names defined in 'states')."),
                text("transitions", "Transition rules", "FSM", "idle -> active when u1 > 0.5; active -> idle when u1 < 0.2").help("Semicolon- or newline-separated rules: 'src -> dst when <cond>' with comparisons on u1, u2, u3, dwell, t joined by 'and'."),
                num("min_dwell", "Global minimum dwell time", "FSM", "s", 0.0).help("Minimum time [s] (>= 0) the machine must remain in a state after entering before any outgoing transition can fire (prevents rapid chattering)."),
            ],
        ),
        blk(
            "ctl_pid_gs",
            "Gain-Scheduled PID",
            "PID*",
            "Control signal graph: 1D gain-scheduled PID controller with derivative filtering and anti-windup",
            "Wired PID controller whose gains K_p(s), K_i(s), K_d(s) interpolate smoothly as a function of the scheduling signal 'sched' (from TableAssets or inline breakpoint vectors), with derivative-on-measurement filtering and clamping anti-windup.",
            vec![sig_in("sp"), sig_in("meas"), sig_in("sched"), sig_out("out")],
            vec![
                text("sched_pts", "Scheduling breakpoints s", "Schedule", "0, 1").help("Strictly increasing breakpoints of the scheduling variable 'sched' used to linearly interpolate inline K_p, K_i and K_d gain schedules."),
                text("kp_pts", "K_p(s) values", "Schedule", "1, 1").help("Proportional gain values K_p(s) corresponding to 'sched_pts' (overridden if 'kp_table' names a valid TableAsset)."),
                text("ki_pts", "K_i(s) values", "Schedule", "0, 0").help("Integral gain values K_i(s) [1/s] corresponding to 'sched_pts' (overridden if 'ki_table' names a valid TableAsset)."),
                text("kd_pts", "K_d(s) values", "Schedule", "0, 0").help("Derivative gain values K_d(s) [s] corresponding to 'sched_pts' (overridden if 'kd_table' names a valid TableAsset)."),
                text("kp_table", "K_p TableAsset (optional)", "Schedule", "").help("Optional 1D TableAsset name supplying K_p(sched) in place of inline 'kp_pts'."),
                text("ki_table", "K_i TableAsset (optional)", "Schedule", "").help("Optional 1D TableAsset name supplying K_i(sched) in place of inline 'ki_pts'."),
                text("kd_table", "K_d TableAsset (optional)", "Schedule", "").help("Optional 1D TableAsset name supplying K_d(sched) in place of inline 'kd_pts'."),
                num("kd_tau", "Derivative filter τ_f", "Gains", "s", 0.01).help("First-order low-pass filter time constant τ_f [s] on the measurement derivative dy/dt (0 = unfiltered difference quotient)."),
                num("bias", "Output bias", "Gains", "-", 0.0).help("Constant feed-forward offset [-] added to the PID output before clamping to [u_min, u_max]."),
                num("u_min", "Output minimum", "Limits", "-", -1e9).help("Lower saturation limit u_min [-] on the controller output 'out' (must be <= u_max)."),
                num("u_max", "Output maximum", "Limits", "-", 1e9).help("Upper saturation limit u_max [-] on the controller output 'out' (must be >= u_min)."),
                boolean("antiwindup", "Anti-windup", "Limits", true).help("Clamping anti-windup: pauses integral accumulation when the output sits at u_min or u_max and the error drives it further into saturation."),
            ],
        ),
        blk(
            "ctl_dq0",
            "Clarke-Park (abc ↔ dq0)",
            "dq0",
            "Control signal graph: 3-phase Clarke-Park transform (amplitude- or power-invariant)",
            "Transforms balanced or unbalanced 3-phase signals between stationary abc and rotating dq0 frames using electrical angle θ [rad]. Supports both forward (abc -> dq0) and inverse (dq0 -> abc) directions and amplitude- or power-invariant scaling.",
            vec![
                sig_in("in1"),
                sig_in("in2"),
                sig_in("in3"),
                sig_in("theta"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
            ],
            vec![
                choice("mode", "Direction", "Main", DQ0_MODES, DQ0_MODES[0]),
                choice("scaling", "Scaling", "Main", DQ0_SCALES, DQ0_SCALES[0]).help("Amplitude-invariant (k = 2/3, k0 = 1/3) preserves peak phase amplitude in dq0; Power-invariant (k = √(2/3), k0 = 1/√3) is orthogonal and preserves instantaneous 3-phase power."),
            ],
        ),
        blk(
            "ctl_pll",
            "3-Phase SRF-PLL",
            "PLL",
            "Control signal graph: Synchronous Reference Frame Phase-Locked Loop",
            "Tracks electrical phase θ [rad], angular frequency ω [rad/s], frequency f [Hz], and rotating-frame components (v_d, v_q) of a 3-phase voltage (v_a, v_b, v_c) by regulating v_q -> 0 through a PI loop filter.",
            vec![
                sig_in("va"),
                sig_in("vb"),
                sig_in("vc"),
                sig_out("theta"),
                sig_out("omega"),
                sig_out("freq"),
                sig_out("vd"),
                sig_out("vq"),
            ],
            vec![
                num("f_nom", "Nominal frequency f_nom", "Main", "Hz", 60.0).help("Nominal grid frequency f_nom [Hz] (> 0) providing the feed-forward angular speed ω_nom = 2π·f_nom of the PLL oscillator."),
                num("kp", "Loop filter K_p", "Gains", "rad/(s·pu)", 180.0).help("Proportional gain K_p [rad/(s·pu)] of the SRF-PLL PI loop filter regulating v_q to zero (sets tracking bandwidth and damping)."),
                num("ki", "Loop filter K_i", "Gains", "rad/(s²·pu)", 16000.0).help("Integral gain K_i [rad/(s²·pu)] of the SRF-PLL PI loop filter eliminating steady-state frequency and phase error."),
                boolean("normalize", "Normalize v_q by voltage magnitude", "Gains", true).help("Divides the phase error v_q by max(√(v_d² + v_q²), v_min) so loop dynamics stay independent of grid voltage sag/swell amplitude."),
                num("v_min", "Minimum magnitude floor", "Gains", "V", 1e-3).help("Lower voltage magnitude clamp [V] (> 0) preventing division by zero during deep voltage sags when normalization is enabled."),
                num("f_min", "Minimum frequency", "Limits", "Hz", 40.0),
                num("f_max", "Maximum frequency", "Limits", "Hz", 80.0),
                num("theta0", "Initial phase θ0", "Initial state", "rad", 0.0).help("Initial estimated electrical phase angle θ(0) [rad] wrapped into [0, 2π) at t = 0."),
            ],
        ),
        blk(
            "ctl_grid_fault",
            "Grid Fault (LVRT/HVRT)",
            "⚡",
            "Control signal graph: programmable 3-phase LVRT/HVRT sag, swell, phase jump and negative sequence",
            "Generates a 3-phase grid voltage waveform (or modulates wired va_in/vb_in/vc_in) with a programmable fault window [t_fault, t_clear]: remaining positive-sequence voltage fraction v_rem, negative-sequence unbalance v_neg, and phase jump Δφ [deg].",
            vec![
                sig_in("va_in"),
                sig_in("vb_in"),
                sig_in("vc_in"),
                sig_out("va"),
                sig_out("vb"),
                sig_out("vc"),
                sig_out("fault_active"),
            ],
            vec![
                num("v_peak", "Nominal phase peak voltage", "Grid", "V", 325.27).help("Nominal phase-to-neutral peak voltage [V] of the internal 3-phase generator when va_in/vb_in/vc_in are unwired (325.27 V ≈ 230 V_rms)."),
                num("freq", "Grid frequency", "Grid", "Hz", 60.0).help("Fundamental grid frequency [Hz] used by the internal 3-phase generator and the dq0 reference angle during fault modulation."),
                num("phase0_deg", "Initial phase angle", "Grid", "deg", 0.0).help("Initial electrical phase angle [deg] of phase A at t = 0 (cos(ω·t + phase0))."),
                num("t_fault", "Fault start time t_fault", "Fault", "s", 0.1).help("Simulation time [s] when the fault window begins (fault_active switches to 1 for t_fault <= t <= t_clear)."),
                num("t_clear", "Fault clear time t_clear", "Fault", "s", 0.25).help("Simulation time [s] when the fault clears and nominal voltage is restored."),
                num("v_rem", "Remaining positive-sequence fraction", "Fault", "-", 0.2).help("< 1 for LVRT sag, > 1 for HVRT swell."),
                num("v_neg", "Negative-sequence fraction", "Fault", "-", 0.0).help("Per-unit negative-sequence voltage component [-] superimposed during the fault window to model asymmetric/unbalanced faults (0 = balanced)."),
                num("phase_jump_deg", "Phase jump Δφ during fault", "Fault", "deg", 0.0).help("Sudden positive-sequence phase-angle shift Δφ [deg] applied throughout the fault window [t_fault, t_clear]."),
            ],
        ),
        blk(
            "ctl_wireless_tx",
            "Wireless Signal Transmitter",
            "Tx",
            "Control signal graph: publishes a wired signal to a named wireless signal bus tag",
            "Publishes its input signal into the named wireless bus ('tag') for consumption by any matching Wireless Signal Receiver blocks in topological order.",
            vec![sig_in("in")],
            vec![text("tag", "Bus tag", "Bus", "sig_1").help("Channel name on the wireless signal bus; any Wireless Signal Receiver with the same tag receives this signal in topological order.")],
        ),
        blk(
            "ctl_wireless_rx",
            "Wireless Signal Receiver",
            "Rx",
            "Control signal graph: reads a named wireless signal bus tag",
            "Subscribes to the named wireless bus ('tag') and outputs its current value (or default_val before any transmitter publishes). Algebraic loops across wireless hops are cleanly broken with a 1-step ZOH delay.",
            vec![sig_out("out")],
            vec![
                text("tag", "Bus tag", "Bus", "sig_1").help("Channel name on the wireless signal bus matching a Wireless Signal Transmitter's tag."),
                num("default_val", "Default / initial value", "Bus", "-", 0.0).help("Value [-] emitted on 'out' before any matching transmitter has published (or when no transmitter shares this tag)."),
            ],
        ),
        blk(
            "ctl_ik",
            "Inverse Kinematics",
            "IK",
            "Control signal graph: damped Levenberg-Marquardt nonlinear IK for up to 8-DOF serial chains",
            "Solves damped-least-squares / Levenberg-Marquardt inverse kinematics for a serial rigid-body chain up to 8-DOF (revolute and prismatic joints). Reads target TCP position tx, ty, tz [m] and optional orientation rx, ry, rz [rad], warm-starts from internal state or 'q_meas' channels, enforces joint limits, applies null-space posture regularization, and outputs joint targets out1..out8 [rad or m].",
            vec![
                sig_in("tx"),
                sig_in("ty"),
                sig_in("tz"),
                sig_in("rx"),
                sig_in("ry"),
                sig_in("rz"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
                sig_out("out4"),
                sig_out("out5"),
                sig_out("out6"),
                sig_out("out7"),
                sig_out("out8"),
            ],
            vec![
                choice("preset", "Chain preset", "Kinematics", crate::robotics::featherstone::CHAIN_PRESETS, crate::robotics::featherstone::CHAIN_PRESETS[0]).help("Built-in serial manipulator kinematic geometry (Planar 2R, 3R Spatial, 6R Articulated) or Custom JSON defined in 'chain_json'."),
                text("chain_json", "Kinematic chain (JSON)", "Kinematics", DEFAULT_ROBOTICS_CHAIN_JSON).when("preset", &["Custom JSON"]).help("JSON serial-chain spec: {\"joints\":[{\"type\":\"R\"|\"P\",\"axis\":[x,y,z],\"pos\":[x,y,z],\"rpy\":[r,p,y],\"mass\":m,\"com\":[cx,cy,cz],\"inertia\":[ixx,iyy,izz],\"limits\":[lo,hi]}],\"tcp_pos\":[x,y,z],\"tcp_rpy\":[r,p,y]}."),
                int("n_dof", "Degrees of freedom (1..8)", "Kinematics", 2).help("Number of active joints (1..8) matching the serial chain; populates outputs out1..outN [rad for revolute, m for prismatic]."),
                boolean("use_orientation", "Control 3D orientation (rx, ry, rz)", "Task", false).help("Include 3D end-effector orientation targets (rx, ry, rz) alongside position (tx, ty, tz) in the 6-DOF IK residual."),
                choice("rot_mode", "Orientation input convention", "Task", IK_ROT_MODES, IK_ROT_MODES[0]).when("use_orientation", &["true"]).help("Interpretation of rx, ry, rz [rad]: intrinsic/extrinsic Euler XYZ (roll-pitch-yaw) angles or SO(3) axis-angle rotation vector."),
                num("damping", "Damping λ", "Numerics", "-", 1e-3).help("Levenberg–Marquardt / damped-least-squares regularization λ [-] (>= 0) added as λ²·I to keep Jacobian inversion well-conditioned near singularities."),
                int("max_iters", "Maximum LM iterations", "Numerics", 30).help("Maximum number of damped Gauss–Newton / Levenberg–Marquardt iterations allowed per simulation step (>= 1)."),
                num("tol", "Convergence tolerance", "Numerics", "m / rad", 1e-6).help("Stopping tolerance (> 0) on the combined TCP position [m] and orientation [rad] error norm."),
                num("posture_weight", "Null-space posture weight", "Numerics", "-", 0.01).help("Dimensionless weight [-] (>= 0) pulling redundant degrees of freedom toward the nominal posture q0 in the Jacobian null space."),
                text("q0", "Initial / nominal posture q0", "State", "0").help("Comma/semicolon-separated joint values [rad or m] used as initial warm-start and null-space posture reference."),
                text("q_meas", "Measured joint channels (optional)", "State", "").help("Optional semicolon-separated 'Component | channel' specs for live joint angle seed (e.g. 'J1 | angle; J2 | angle'). Empty uses warm-started internal state."),
            ],
        ),
        blk(
            "ctl_diff_ik",
            "Differential IK",
            "J⁺",
            "Control signal graph: damped-pseudoinverse velocity-level differential IK (up to 8-DOF)",
            "Maps desired spatial TCP twist in1..in6 = [vx, vy, vz, wx, wy, wz] [m/s, rad/s] to joint velocity commands out1..out8 [rad/s or m/s] via damped least squares with optional null-space posture control. Uses live 'q_meas' channels when provided or integrates internal joint state.",
            vec![
                sig_in("in1"),
                sig_in("in2"),
                sig_in("in3"),
                sig_in("in4"),
                sig_in("in5"),
                sig_in("in6"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
                sig_out("out4"),
                sig_out("out5"),
                sig_out("out6"),
                sig_out("out7"),
                sig_out("out8"),
            ],
            vec![
                choice("preset", "Chain preset", "Kinematics", crate::robotics::featherstone::CHAIN_PRESETS, crate::robotics::featherstone::CHAIN_PRESETS[0]).help("Built-in serial manipulator kinematic geometry (Planar 2R, 3R Spatial, 6R Articulated) or Custom JSON defined in 'chain_json'."),
                text("chain_json", "Kinematic chain (JSON)", "Kinematics", DEFAULT_ROBOTICS_CHAIN_JSON).when("preset", &["Custom JSON"]).help("JSON serial-chain spec defining joint types ('R'/'P'), axes, link offsets, limits and TCP frame when preset is Custom JSON."),
                int("n_dof", "Degrees of freedom (1..8)", "Kinematics", 2).help("Number of active joints (1..8) matching the serial chain; populates joint velocity outputs out1..outN [rad/s or m/s]."),
                boolean("use_orientation", "Track angular twist (in4..in6)", "Task", true).help("Track 3D TCP angular velocity [wx, wy, wz] on in4..in6 [rad/s] in addition to linear velocity [vx, vy, vz] on in1..in3 [m/s]."),
                num("damping", "Damping λ", "Numerics", "-", 1e-3).help("Damped-pseudoinverse regularization λ [-] (>= 0) in J†_λ = Jᵀ(J Jᵀ + λ² I)⁻¹ to prevent large joint velocities near kinematic singularities."),
                num("posture_weight", "Null-space posture gain k_null", "Numerics", "1/s", 0.0).help("Proportional null-space gain k_null [1/s] driving redundant joints toward q0 via (I − J†_λ J)·k_null·(q0 − q) (0 disables posture control)."),
                boolean("clamp_vel", "Clamp joint velocity limits", "Limits", true).help("When enabled, clamps commanded joint velocities out1..outN to each joint's velocity limit defined in the chain specification."),
                text("q0", "Initial / nominal posture q0", "State", "0").help("Comma- or semicolon-separated initial joint coordinates [rad or m] used as starting state (when q_meas is empty) and null-space posture target."),
                text("q_meas", "Measured joint channels (optional)", "State", "").help("Optional semicolon-separated 'Component | channel' specs for joint position feedback. Empty integrates internal q state."),
            ],
        ),
        blk(
            "ctl_osc",
            "Operational-Space Control",
            "OSC",
            "Control signal graph: Khatib (1987) operational-space hybrid force/motion torque controller",
            "Computes dynamically decoupled joint torques out1..out8 [N·m or N] using Featherstone CRBA/RNEA inertia and Khatib operational-space hybrid force/motion projection: τ = Jᵀ(Λ S a_cmd + S̄ F_force) + h(q, q̇) + Nᵀ τ_null. Wires directly to sensor_contact (fx, fy, fz), target TCP pose (tx, ty, tz) and desired force (fd), with joint feedback from 'q_meas' and 'qd_meas'.",
            vec![
                sig_in("tx"),
                sig_in("ty"),
                sig_in("tz"),
                sig_in("fd"),
                sig_in("fx"),
                sig_in("fy"),
                sig_in("fz"),
                sig_out("out1"),
                sig_out("out2"),
                sig_out("out3"),
                sig_out("out4"),
                sig_out("out5"),
                sig_out("out6"),
                sig_out("out7"),
                sig_out("out8"),
            ],
            vec![
                choice("preset", "Chain preset", "Kinematics", crate::robotics::featherstone::CHAIN_PRESETS, crate::robotics::featherstone::CHAIN_PRESETS[0]).help("Built-in serial manipulator dynamic/kinematic model (Planar 2R, 3R Spatial, 6R Articulated) or Custom JSON defined in 'chain_json'."),
                text("chain_json", "Kinematic / dynamic chain (JSON)", "Kinematics", DEFAULT_ROBOTICS_CHAIN_JSON).when("preset", &["Custom JSON"]).help("JSON serial-chain spec including joint kinematics plus link mass [kg], CoM [m] and principal inertia [kg·m²] for CRBA/RNEA dynamics."),
                int("n_dof", "Degrees of freedom (1..8)", "Kinematics", 2).help("Number of active joints (1..8) matching the serial chain; populates joint effort outputs out1..outN [N·m for revolute, N for prismatic]."),
                text("selection", "Motion selection [sx, sy, sz]", "Task", "1, 1, 1").help("Diagonal selection weights in [0, 1]: 1 = motion-controlled axis, 0 = force-controlled axis."),
                boolean("use_orientation", "Control 3D orientation (about r_target)", "Task", false).help("Include 3D operational-space orientation PD regulation about 'r_target' alongside translational motion/force control."),
                text("x_target", "Fallback target TCP [x, y, z]", "Task", "").help("Fallback target TCP position [m] for unwired tx/ty/tz (empty holds initial FK pose at q0)."),
                text("r_target", "Target Euler XYZ [rx, ry, rz]", "Task", "0, 0, 0").when("use_orientation", &["true"]).help("Desired TCP orientation as Euler XYZ angles [rx, ry, rz] in radians when 3D orientation control is enabled."),
                text("f_target", "Target contact force [fx, fy, fz]", "Task", "0, 0, 0").help("Desired contact force [N] on force-controlled axes. When wired, 'fd' scales/sets magnitude along this direction (or active force axes)."),
                boolean("measured_is_reaction", "Measured force is reaction ON robot (sensor_contact)", "Task", true).help("Sign convention for measured force fx/fy/fz: true when readings are environmental reaction forces acting ON the end effector (as emitted by sensor_contact), false if acting BY the robot on the environment."),
                num("kp_pos", "Position stiffness kp", "Motion Gains", "1/s²", 100.0).help("Operational-space translational proportional gain k_p [1/s²] in desired acceleration a_cmd = k_p·(x_d − x) − k_d·ẋ (natural frequency ω_n = √k_p)."),
                num("kd_pos", "Position damping kd", "Motion Gains", "1/s", 20.0).help("Operational-space translational derivative damping gain k_d [1/s] (critical damping at k_d = 2·√k_p)."),
                num("kp_rot", "Orientation stiffness kp_rot", "Motion Gains", "1/s²", 50.0).when("use_orientation", &["true"]).help("Operational-space rotational proportional gain k_p,rot [1/s²] acting on the SO(3) orientation error vector."),
                num("kd_rot", "Orientation damping kd_rot", "Motion Gains", "1/s", 10.0).when("use_orientation", &["true"]).help("Operational-space rotational angular-velocity damping gain k_d,rot [1/s] (critical damping at 2·√k_p,rot)."),
                num("kp_force", "Force proportional gain kp_f", "Force Gains", "-", 0.5).help("Dimensionless proportional force-feedback gain k_p,f [-] added to the feedforward target force: F_cmd = f_d + k_p,f·(f_d − f_meas) + ..."),
                num("ki_force", "Force integral gain ki_f", "Force Gains", "1/s", 0.0).help("Integral force-feedback gain k_i,f [1/s] eliminating steady-state contact force error on force-controlled axes (0 disables integral action)."),
                num("kd_vel_force", "Force-axis velocity damping", "Force Gains", "N·s/m", 10.0).help("Active Cartesian damping [N·s/m] opposing TCP velocity along force-controlled axes to stabilize stiff environment contact."),
                num("damping", "Singularity damping λ", "Numerics", "-", 1e-3).help("Damping factor λ [-] (>= 0) regularizing operational-space inertia Λ = (J M⁻¹ Jᵀ + λ² I)⁻¹ near kinematic singularities."),
                num("posture_kp", "Null-space posture stiffness", "Null Space", "N·m/rad", 1.0).help("Joint-space proportional stiffness [N·m/rad or N/m] pulling redundant degrees of freedom toward q0 inside the dynamically consistent null space Nᵀ."),
                num("posture_kd", "Null-space posture damping", "Null Space", "N·m·s/rad", 0.2).help("Joint-space velocity damping [N·m·s/rad or N·s/m] dissipating internal null-space motion of redundant joints."),
                boolean("compensate_coriolis", "Compensate Coriolis + Jdot·qd", "Dynamics", true).help("Include full nonlinear Coriolis, centrifugal and J̇·q̇ bias terms from RNEA in the torque law (gravity compensation is always included)."),
                num("tau_limit", "Joint effort limit", "Limits", "N·m", 1e6).help("Symmetric saturation bound [N·m for revolute, N for prismatic] (> 0) clamping every commanded joint effort out1..outN to [−tau_limit, +tau_limit]."),
                text("q0", "Initial / nominal posture q0", "State", "0").help("Comma- or semicolon-separated nominal joint coordinates [rad or m] used as the null-space posture target and initial fallback state."),
                text("q_meas", "Measured joint position channels", "State", "").help("Semicolon-separated 'Component | channel' specs for q_1..q_n (e.g. 'J1 | angle; J2 | angle')."),
                text("qd_meas", "Measured joint velocity channels", "State", "").help("Semicolon-separated 'Component | channel' specs for qd_1..qd_n (e.g. 'J1 | speed; J2 | speed')."),
                text("f_meas", "Measured force channels fallback (fx; fy; fz)", "State", "").help("Optional semicolon-separated 'Component | channel' specs used when fx/fy/fz signal ports are unwired."),
            ],
        ),
    ]
}

// ------------------------------------------------------------------------------------------------
// TableAsset & N-D interpolation (1D / 2D / 3D)
// ------------------------------------------------------------------------------------------------

/// Boundary behavior outside the axis breakpoint domain of a [`TableAsset`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtrapMode {
    #[default]
    Clamp,
    Linear,
}

impl ExtrapMode {
    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("linear") {
            ExtrapMode::Linear
        } else {
            ExtrapMode::Clamp
        }
    }
}

/// Reusable 1D, 2D, or 3D gridded lookup table asset (stored in `Project::tables` or constructed inline).
///
/// For dimensionality $D \in \{1, 2, 3\}$ with axis lengths $(n_0, \dots, n_{D-1})$, `values` is
/// stored in C/row-major order:
/// * 1D: `values[i]`
/// * 2D: `values[i * n1 + j]`
/// * 3D: `values[(i * n1 + j) * n2 + k]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TableAsset {
    pub name: String,
    pub axes: Vec<Vec<f64>>,
    pub values: Vec<f64>,
    #[serde(default)]
    pub extrap: ExtrapMode,
}

impl TableAsset {
    pub fn new_1d(name: impl Into<String>, x: Vec<f64>, y: Vec<f64>, extrap: ExtrapMode) -> Result<Self, String> {
        if x.is_empty() || x.len() != y.len() {
            return Err("1D table requires non-empty axes of equal length".into());
        }
        check_strictly_increasing(&x, "x")?;
        Ok(TableAsset { name: name.into(), axes: vec![x], values: y, extrap })
    }

    pub fn new_2d(name: impl Into<String>, x: Vec<f64>, y: Vec<f64>, z_row_major: Vec<f64>, extrap: ExtrapMode) -> Result<Self, String> {
        if x.is_empty() || y.is_empty() || z_row_major.len() != x.len() * y.len() {
            return Err("2D table requires non-empty x, y axes and x.len()*y.len() values".into());
        }
        check_strictly_increasing(&x, "x")?;
        check_strictly_increasing(&y, "y")?;
        Ok(TableAsset { name: name.into(), axes: vec![x, y], values: z_row_major, extrap })
    }

    pub fn new_3d(
        name: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        vals_row_major: Vec<f64>,
        extrap: ExtrapMode,
    ) -> Result<Self, String> {
        if x.is_empty() || y.is_empty() || z.is_empty() || vals_row_major.len() != x.len() * y.len() * z.len() {
            return Err("3D table requires non-empty x, y, z axes and x*y*z values".into());
        }
        check_strictly_increasing(&x, "x")?;
        check_strictly_increasing(&y, "y")?;
        check_strictly_increasing(&z, "z")?;
        Ok(TableAsset { name: name.into(), axes: vec![x, y, z], values: vals_row_major, extrap })
    }

    /// Evaluates a 1D table at `x`.
    pub fn eval_1d(&self, x: f64) -> f64 {
        if self.axes.is_empty() || self.values.is_empty() {
            return 0.0;
        }
        let ax = &self.axes[0];
        if ax.len() == 1 || self.values.len() == 1 {
            return self.values[0];
        }
        let (i0, i1, t) = bracket(ax, x, self.extrap);
        self.values[i0] + t * (self.values[i1] - self.values[i0])
    }

    /// Evaluates a 2D table at `(x, y)` via bilinear interpolation.
    pub fn eval_2d(&self, x: f64, y: f64) -> f64 {
        if self.axes.len() < 2 {
            return self.eval_1d(x);
        }
        let (ax, ay) = (&self.axes[0], &self.axes[1]);
        let ny = ay.len();
        if ax.is_empty() || ny == 0 || self.values.len() < ax.len() * ny {
            return 0.0;
        }
        let (i0, i1, tx) = bracket(ax, x, self.extrap);
        let (j0, j1, ty) = bracket(ay, y, self.extrap);
        let v00 = self.values[i0 * ny + j0];
        let v01 = self.values[i0 * ny + j1];
        let v10 = self.values[i1 * ny + j0];
        let v11 = self.values[i1 * ny + j1];
        let v0 = v00 + ty * (v01 - v00);
        let v1 = v10 + ty * (v11 - v10);
        v0 + tx * (v1 - v0)
    }

    /// Evaluates a 3D table at `(x, y, z)` via trilinear interpolation.
    pub fn eval_3d(&self, x: f64, y: f64, z: f64) -> f64 {
        if self.axes.len() < 3 {
            return self.eval_2d(x, y);
        }
        let (ax, ay, az) = (&self.axes[0], &self.axes[1], &self.axes[2]);
        let (ny, nz) = (ay.len(), az.len());
        if ax.is_empty() || ny == 0 || nz == 0 || self.values.len() < ax.len() * ny * nz {
            return 0.0;
        }
        let (i0, i1, tx) = bracket(ax, x, self.extrap);
        let (j0, j1, ty) = bracket(ay, y, self.extrap);
        let (k0, k1, tz) = bracket(az, z, self.extrap);
        let at = |i: usize, j: usize, k: usize| self.values[(i * ny + j) * nz + k];
        let c00 = at(i0, j0, k0) + tz * (at(i0, j0, k1) - at(i0, j0, k0));
        let c01 = at(i0, j1, k0) + tz * (at(i0, j1, k1) - at(i0, j1, k0));
        let c10 = at(i1, j0, k0) + tz * (at(i1, j0, k1) - at(i1, j0, k0));
        let c11 = at(i1, j1, k0) + tz * (at(i1, j1, k1) - at(i1, j1, k0));
        let c0 = c00 + ty * (c01 - c00);
        let c1 = c10 + ty * (c11 - c10);
        c0 + tx * (c1 - c0)
    }
}

fn check_strictly_increasing(ax: &[f64], label: &str) -> Result<(), String> {
    for w in ax.windows(2) {
        if !(w[1] > w[0]) {
            return Err(format!("axis '{label}' must be strictly increasing ({} >= {})", w[0], w[1]));
        }
    }
    Ok(())
}

fn bracket(ax: &[f64], x: f64, extrap: ExtrapMode) -> (usize, usize, f64) {
    let n = ax.len();
    if n <= 1 {
        return (0, 0, 0.0);
    }
    if x <= ax[0] {
        return match extrap {
            ExtrapMode::Clamp => (0, 0, 0.0),
            ExtrapMode::Linear => {
                let d = ax[1] - ax[0];
                (0, 1, if d.abs() > 1e-300 { (x - ax[0]) / d } else { 0.0 })
            }
        };
    }
    if x >= ax[n - 1] {
        return match extrap {
            ExtrapMode::Clamp => (n - 1, n - 1, 0.0),
            ExtrapMode::Linear => {
                let d = ax[n - 1] - ax[n - 2];
                (n - 2, n - 1, if d.abs() > 1e-300 { (x - ax[n - 2]) / d } else { 1.0 })
            }
        };
    }
    let idx = ax.partition_point(|&v| v < x).saturating_sub(1).min(n - 2);
    let d = ax[idx + 1] - ax[idx];
    let t = if d.abs() > 1e-300 { (x - ax[idx]) / d } else { 0.0 };
    (idx, idx + 1, t)
}

fn interp_vec(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() || ys.is_empty() {
        return 0.0;
    }
    let n = xs.len().min(ys.len());
    if n == 1 {
        return ys[0];
    }
    let (i0, i1, t) = bracket(&xs[..n], x, ExtrapMode::Clamp);
    ys[i0] + t * (ys[i1] - ys[i0])
}

// ------------------------------------------------------------------------------------------------
// Gain-scheduled PID & Åström-Hägglund relay-feedback auto-tuner
// ------------------------------------------------------------------------------------------------

/// PID controller gains in parallel form: $u = K_p e + K_i \int e\,dt + K_d \dot{e}$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PidGains {
    pub kp: f64,
    pub ki: f64,
    pub kd: f64,
    pub ti: f64,
    pub td: f64,
}

/// Classical tuning rules mapping ultimate gain $K_u$ and ultimate period $T_u$ to PID/PI gains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuningRule {
    /// Classic Ziegler-Nichols PID: $K_p = 0.6 K_u$, $T_i = 0.5 T_u$, $T_d = 0.125 T_u$.
    ZieglerNicholsClassic,
    /// Ziegler-Nichols PI: $K_p = 0.45 K_u$, $T_i = T_u / 1.2$, $T_d = 0$.
    ZieglerNicholsPi,
    /// Ziegler-Nichols no-overshoot PID: $K_p = 0.2 K_u$, $T_i = 0.5 T_u$, $T_d = T_u / 3$.
    ZieglerNicholsNoOvershoot,
    /// Tyreus-Luyben conservative PID: $K_p = K_u / 2.2$, $T_i = 2.2 T_u$, $T_d = T_u / 6.3$.
    TyreusLuybenPid,
    /// Tyreus-Luyben conservative PI: $K_p = K_u / 3.2$, $T_i = 2.2 T_u$, $T_d = 0$.
    TyreusLuybenPi,
}

/// Computes ultimate gain $K_u$ and ultimate period $T_u$ from an Åström-Hägglund relay-feedback
/// limit cycle of relay amplitude $d$, measured oscillation amplitude $a$, and period $P_u$:
/// $$K_u = \frac{4 d}{\pi a}, \qquad T_u = P_u.$$
pub fn relay_feedback_ultimate(relay_amp: f64, osc_amp: f64, osc_period: f64) -> Result<(f64, f64), String> {
    if !(relay_amp > 0.0 && osc_amp > 0.0 && osc_period > 0.0) {
        return Err("relay amplitude, oscillation amplitude, and period must all be positive".into());
    }
    let ku = 4.0 * relay_amp / (PI * osc_amp);
    Ok((ku, osc_period))
}

/// Estimates sustained oscillation amplitude $a$ and period $T_u$ from the second half of a
/// relay-feedback response `(time, y)`.
pub fn estimate_relay_oscillation(time: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    let n = time.len().min(y.len());
    if n < 8 {
        return None;
    }
    let start = n / 3;
    let slice = &y[start..n];
    let y_min = slice.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = 0.5 * (y_min + y_max);
    let amp = 0.5 * (y_max - y_min);
    if !(amp > 0.0 && amp.is_finite()) {
        return None;
    }
    let mut up_crossings = Vec::new();
    for i in (start + 1)..n {
        let a = y[i - 1] - mean;
        let b = y[i] - mean;
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            up_crossings.push(time[i - 1] + frac * (time[i] - time[i - 1]));
        }
    }
    if up_crossings.len() < 2 {
        return None;
    }
    let periods: Vec<f64> = up_crossings.windows(2).map(|w| w[1] - w[0]).collect();
    let tu = periods.iter().sum::<f64>() / periods.len() as f64;
    (tu > 0.0 && tu.is_finite()).then_some((amp, tu))
}

/// Maps ultimate gain $K_u$ and ultimate period $T_u$ [s] to parallel PID gains using the chosen
/// Ziegler-Nichols or Tyreus-Luyben tuning rule.
pub fn auto_tune_pid_zn(ku: f64, tu: f64, rule: TuningRule) -> Result<PidGains, String> {
    if !(ku > 0.0 && tu > 0.0 && ku.is_finite() && tu.is_finite()) {
        return Err("ultimate gain Ku and period Tu must be positive finite numbers".into());
    }
    let (kp, ti, td) = match rule {
        TuningRule::ZieglerNicholsClassic => (0.6 * ku, 0.5 * tu, 0.125 * tu),
        TuningRule::ZieglerNicholsPi => (0.45 * ku, tu / 1.2, 0.0),
        TuningRule::ZieglerNicholsNoOvershoot => (0.2 * ku, 0.5 * tu, tu / 3.0),
        TuningRule::TyreusLuybenPid => (ku / 2.2, 2.2 * tu, tu / 6.3),
        TuningRule::TyreusLuybenPi => (ku / 3.2, 2.2 * tu, 0.0),
    };
    let ki = if ti > 0.0 { kp / ti } else { 0.0 };
    let kd = kp * td;
    Ok(PidGains { kp, ki, kd, ti, td })
}

/// 1D gain-scheduled PID controller state.
#[derive(Clone, Debug)]
pub struct GainScheduledPid {
    pub sched_pts: Vec<f64>,
    pub kp_pts: Vec<f64>,
    pub ki_pts: Vec<f64>,
    pub kd_pts: Vec<f64>,
    pub kp_table: String,
    pub ki_table: String,
    pub kd_table: String,
    pub kd_tau: f64,
    pub bias: f64,
    pub u_min: f64,
    pub u_max: f64,
    pub antiwindup: bool,
    integ: f64,
    y_prev: Option<f64>,
    e_prev: f64,
    dyf: f64,
    last_u: f64,
    last_kp: f64,
    last_ki: f64,
    last_kd: f64,
}

impl GainScheduledPid {
    pub fn new(
        sched_pts: Vec<f64>,
        kp_pts: Vec<f64>,
        ki_pts: Vec<f64>,
        kd_pts: Vec<f64>,
        kd_tau: f64,
        bias: f64,
        u_min: f64,
        u_max: f64,
        antiwindup: bool,
    ) -> Self {
        let last_kp = kp_pts.first().copied().unwrap_or(1.0);
        let last_ki = ki_pts.first().copied().unwrap_or(0.0);
        let last_kd = kd_pts.first().copied().unwrap_or(0.0);
        GainScheduledPid {
            sched_pts,
            kp_pts,
            ki_pts,
            kd_pts,
            kp_table: String::new(),
            ki_table: String::new(),
            kd_table: String::new(),
            kd_tau: kd_tau.max(0.0),
            bias,
            u_min,
            u_max,
            antiwindup,
            integ: 0.0,
            y_prev: None,
            e_prev: 0.0,
            dyf: 0.0,
            last_u: bias.clamp(u_min, u_max),
            last_kp,
            last_ki,
            last_kd,
        }
    }

    /// Evaluates scheduled `(Kp, Ki, Kd)` at scheduling signal `sched`.
    pub fn gains_at(&self, sched: f64, tables: &BTreeMap<String, TableAsset>) -> (f64, f64, f64) {
        let kp = if !self.kp_table.is_empty() {
            tables.get(&self.kp_table).map(|t| t.eval_1d(sched)).unwrap_or_else(|| interp_vec(&self.sched_pts, &self.kp_pts, sched))
        } else {
            interp_vec(&self.sched_pts, &self.kp_pts, sched)
        };
        let ki = if !self.ki_table.is_empty() {
            tables.get(&self.ki_table).map(|t| t.eval_1d(sched)).unwrap_or_else(|| interp_vec(&self.sched_pts, &self.ki_pts, sched))
        } else {
            interp_vec(&self.sched_pts, &self.ki_pts, sched)
        };
        let kd = if !self.kd_table.is_empty() {
            tables.get(&self.kd_table).map(|t| t.eval_1d(sched)).unwrap_or_else(|| interp_vec(&self.sched_pts, &self.kd_pts, sched))
        } else {
            interp_vec(&self.sched_pts, &self.kd_pts, sched)
        };
        (kp, ki, kd)
    }

    /// Advances the controller by one sample of step `dt` [s] and returns clamped output `u`.
    pub fn step(&mut self, sp: f64, meas: f64, sched: f64, dt: f64, tables: &BTreeMap<String, TableAsset>) -> f64 {
        let (kp, ki, kd) = self.gains_at(sched, tables);
        self.last_kp = kp;
        self.last_ki = ki;
        self.last_kd = kd;
        let e = sp - meas;
        let first = self.y_prev.is_none();
        let dy = match self.y_prev {
            Some(yp) if dt > 0.0 => (meas - yp) / dt,
            _ => 0.0,
        };
        self.dyf = if self.kd_tau > 0.0 && !first && dt > 0.0 {
            let a = (-dt / self.kd_tau).exp();
            a * self.dyf + (1.0 - a) * dy
        } else {
            dy
        };
        if !first && dt > 0.0 {
            let di = ki * self.e_prev * dt;
            let sat_hi = self.last_u >= self.u_max && di > 0.0;
            let sat_lo = self.last_u <= self.u_min && di < 0.0;
            if !(self.antiwindup && (sat_hi || sat_lo)) {
                self.integ += di;
            }
        }
        let v = self.bias + kp * e + self.integ - kd * self.dyf;
        let u = v.clamp(self.u_min, self.u_max);
        self.last_u = u;
        self.e_prev = e;
        self.y_prev = Some(meas);
        u
    }

    /// Resets dynamic gains and integrator back to initial state (`t = 0`).
    pub fn reset(&mut self) {
        self.integ = 0.0;
        self.y_prev = None;
        self.e_prev = 0.0;
        self.dyf = 0.0;
        self.last_u = self.bias.clamp(self.u_min, self.u_max);
        self.last_kp = self.kp_pts.first().copied().unwrap_or(1.0);
        self.last_ki = self.ki_pts.first().copied().unwrap_or(0.0);
        self.last_kd = self.kd_pts.first().copied().unwrap_or(0.0);
    }

    pub fn last_gains(&self) -> (f64, f64, f64) {
        (self.last_kp, self.last_ki, self.last_kd)
    }
}

// ------------------------------------------------------------------------------------------------
// 3-Phase Clarke-Park transforms
// ------------------------------------------------------------------------------------------------

/// Forward Clarke-Park transform $(a, b, c) \to (d, q, 0)$ at electrical angle `theta` [rad].
///
/// With cosine alignment ($d$-axis aligned with phase $a$ at $\theta = 0$):
/// * Amplitude-invariant (`power_invariant = false`): $k = 2/3$, $k_0 = 1/3$.
/// * Power-invariant (`power_invariant = true`): $k = \sqrt{2/3}$, $k_0 = 1/\sqrt{3}$ (orthogonal).
pub fn clarke_park_abc_to_dq0(a: f64, b: f64, c: f64, theta: f64, power_invariant: bool) -> [f64; 3] {
    let shift = 2.0 * PI / 3.0;
    let (s0, c0) = theta.sin_cos();
    let (s1, c1) = (theta - shift).sin_cos();
    let (s2, c2) = (theta + shift).sin_cos();
    if power_invariant {
        let k = (2.0_f64 / 3.0).sqrt();
        let k0 = (1.0_f64 / 3.0).sqrt();
        let d = k * (a * c0 + b * c1 + c * c2);
        let q = -k * (a * s0 + b * s1 + c * s2);
        let z = k0 * (a + b + c);
        [d, q, z]
    } else {
        let k = 2.0 / 3.0;
        let d = k * (a * c0 + b * c1 + c * c2);
        let q = -k * (a * s0 + b * s1 + c * s2);
        let z = (a + b + c) / 3.0;
        [d, q, z]
    }
}

/// Inverse Clarke-Park transform $(d, q, 0) \to (a, b, c)$ at electrical angle `theta` [rad].
pub fn clarke_park_dq0_to_abc(d: f64, q: f64, z: f64, theta: f64, power_invariant: bool) -> [f64; 3] {
    let shift = 2.0 * PI / 3.0;
    let (s0, c0) = theta.sin_cos();
    let (s1, c1) = (theta - shift).sin_cos();
    let (s2, c2) = (theta + shift).sin_cos();
    if power_invariant {
        let k = (2.0_f64 / 3.0).sqrt();
        let k0 = (1.0_f64 / 3.0).sqrt();
        let a = k * (d * c0 - q * s0) + k0 * z;
        let b = k * (d * c1 - q * s1) + k0 * z;
        let c = k * (d * c2 - q * s2) + k0 * z;
        [a, b, c]
    } else {
        let a = d * c0 - q * s0 + z;
        let b = d * c1 - q * s1 + z;
        let c = d * c2 - q * s2 + z;
        [a, b, c]
    }
}

// ------------------------------------------------------------------------------------------------
// Matrix & expression parsing helpers
// ------------------------------------------------------------------------------------------------

/// Parses a dense matrix from JSON (`[[0, 1], [-1, -0.2]]`) or MATLAB/semicolon syntax
/// (`"0 1; -1 -0.2"` or `"0, 1; -1, -0.2"`). Empty input yields an empty matrix.
pub fn parse_matrix(text: &str) -> Result<Vec<Vec<f64>>, String> {
    let s = text.trim();
    if s.is_empty() {
        return Ok(vec![]);
    }
    if s.starts_with('[') {
        if let Ok(m) = serde_json::from_str::<Vec<Vec<f64>>>(s) {
            return validate_matrix_rect(m);
        }
        if let Ok(v) = serde_json::from_str::<Vec<f64>>(s) {
            return Ok(vec![v]);
        }
        return Err(format!("invalid JSON matrix '{s}'"));
    }
    let mut rows = Vec::new();
    for raw_row in s.split(';') {
        let row_str = raw_row.trim();
        if row_str.is_empty() {
            continue;
        }
        let mut row = Vec::new();
        for tok in row_str.split(|c: char| c == ',' || c.is_whitespace()).filter(|t| !t.is_empty()) {
            let v: f64 = tok.parse().map_err(|_| format!("invalid matrix entry '{tok}'"))?;
            if !v.is_finite() {
                return Err(format!("non-finite matrix entry '{tok}'"));
            }
            row.push(v);
        }
        if !row.is_empty() {
            rows.push(row);
        }
    }
    validate_matrix_rect(rows)
}

fn validate_matrix_rect(rows: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>, String> {
    if rows.is_empty() {
        return Ok(rows);
    }
    let cols = rows[0].len();
    for (r, row) in rows.iter().enumerate() {
        if row.len() != cols {
            return Err(format!("matrix row {r} has {} column(s), expected {cols}", row.len()));
        }
    }
    Ok(rows)
}

fn parse_f64_list(text: &str) -> Result<Vec<f64>, String> {
    let s = text.trim();
    if s.is_empty() {
        return Ok(vec![]);
    }
    if s.starts_with('[') {
        return serde_json::from_str::<Vec<f64>>(s).map_err(|e| format!("invalid vector JSON: {e}"));
    }
    let mut out = Vec::new();
    for tok in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).filter(|t| !t.is_empty()) {
        let v: f64 = tok.parse().map_err(|_| format!("invalid number '{tok}'"))?;
        out.push(v);
    }
    Ok(out)
}

/// A parsed `ctl_math` custom expression with what its evaluation needs besides `u1`, `u2` and `t`:
/// the case parameters it refers to (value and unit text, resolved for the case of the run) and the
/// project tables / materials read by `table()` / `mat()`.
#[derive(Clone, Debug)]
pub struct CustomExpr {
    node: crate::expr::Node,
    params: Vec<(String, f64, String)>,
    tables: Vec<crate::materials::TableAsset>,
    materials: Vec<crate::materials::MaterialDef>,
}

impl CustomExpr {
    /// Parses `text` with the model expression engine ([`crate::expr`]), so the block supports every
    /// function the engine does (`sin` .. `atan2`, `sinh`/`cosh`/`tanh`, `floor`, `ceil`, `round`, `sign`,
    /// `min`, `max`, `pow`, `hypot`, comparisons `eq` .. `ge`, `if`, `table`, `mat`). Only structural
    /// problems are errors here: a syntax error, an unknown function (`unknown function foo()`), a wrong
    /// number of arguments, an unknown identifier, or a case parameter that has the name of a block
    /// variable (`u`, `u1`, `u2`, `t`). Problems that depend on the values (a `table()` argument outside its
    /// axis, `ln` of a negative number) show up when the block runs.
    pub fn compile(text: &str, project: &Project, case: usize) -> Result<CustomExpr, String> {
        let node = crate::expr::parse(text).map_err(|e| e.msg)?;
        let uses_assets = text.contains("table") || text.contains("mat(");
        let (tables, materials) = if uses_assets { (project.tables.clone(), project.materials.clone()) } else { (vec![], vec![]) };
        let mut ce = CustomExpr { node, params: vec![], tables, materials };
        let lk = project.cases.lookup(case);
        for name in crate::expr::names(text) {
            let block_var = matches!(name.as_str(), "u" | "u1" | "u2" | "t");
            match lk(&name) {
                Some(_) if block_var => return Err(format!("the case parameter '{name}' has the name of a block variable (u, u1, u2, t): rename the case parameter")),
                Some((v, u)) => ce.params.push((name, v, u)),
                None => {}
            }
        }
        let a = ce.analyze(0.0, 0.0, 0.0);
        if let Some(n) = a.unknown.first() {
            return Err(format!("unknown identifier '{n}' (use u1, u2, t, pi, e or a case parameter)"));
        }
        Ok(ce)
    }

    /// Lookup order: the block variables `u1` (or `u`), `u2`, `t`; the case parameters the expression refers
    /// to; the constant `e` (a case parameter named `e` wins).
    fn analyze(&self, u1: f64, u2: f64, t: f64) -> crate::expr::Analysis {
        let lookup = |name: &str| -> Option<(f64, String)> {
            match name {
                "u1" | "u" => Some((u1, String::new())),
                "u2" => Some((u2, String::new())),
                "t" => Some((t, String::new())),
                _ => self
                    .params
                    .iter()
                    .find(|p| p.0 == name)
                    .map(|p| (p.1, p.2.clone()))
                    .or_else(|| (name == "e").then(|| (std::f64::consts::E, String::new()))),
            }
        };
        let ctx = crate::expr::ExprContext { tables: &self.tables, materials: &self.materials };
        crate::expr::analyze_with_ctx(&self.node, &lookup, "", &ctx)
    }

    /// Value at `u1`, `u2` and time `t`; `Err` with the reason when the result is not finite (division by
    /// zero, `sqrt` or `ln` of a negative number, a `table()` argument outside its axis, ...).
    pub fn eval(&self, u1: f64, u2: f64, t: f64) -> Result<f64, String> {
        let a = self.analyze(u1, u2, t);
        if a.value.is_finite() {
            Ok(a.value)
        } else {
            Err(a.problems.first().cloned().unwrap_or_else(|| "division by zero, or sqrt / ln of a negative number".into()))
        }
    }
}

/// Evaluates a scalar math expression with variables `u1`, `u2`, `t`, `pi`, `e` and every function of
/// the model expression engine ([`crate::expr`]). Errors name the syntax problem, unknown function or
/// unknown identifier; a non-finite result is an error.
pub fn eval_math_expr(expr: &str, u1: f64, u2: f64, t: f64) -> Result<f64, String> {
    let node = crate::expr::parse(expr).map_err(|e| e.msg)?;
    let ce = CustomExpr { node, params: vec![], tables: vec![], materials: vec![] };
    let a = ce.analyze(u1, u2, t);
    if let Some(n) = a.unknown.first() {
        return Err(format!("unknown identifier '{n}'"));
    }
    if !a.value.is_finite() {
        return Err("the result is not a finite number".into());
    }
    Ok(a.value)
}

// ------------------------------------------------------------------------------------------------
// Dense linear solver for implicit trapezoidal state-space integration
// ------------------------------------------------------------------------------------------------

fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k][k].abs();
        for i in (k + 1)..n {
            let v = a[i][k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best < 1e-15 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let diag = a[k][k];
        for i in (k + 1)..n {
            let f = a[i][k] / diag;
            a[i][k] = 0.0;
            for j in (k + 1)..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

// ------------------------------------------------------------------------------------------------
// FSM parser & evaluator
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum CmpOp {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
}

#[derive(Clone, Debug)]
struct GuardAtom {
    var: String,
    op: CmpOp,
    val: f64,
}

#[derive(Clone, Debug)]
struct FsmTransition {
    from: usize,
    to: usize,
    guards: Vec<GuardAtom>,
}

fn parse_fsm_states(spec: &str) -> Result<Vec<(String, f64)>, String> {
    let mut out = Vec::new();
    for entry in spec.split([';', '\n']) {
        let e = entry.trim();
        if e.is_empty() {
            continue;
        }
        let (name, val_s) = e.split_once('=').ok_or_else(|| format!("FSM state '{e}' must be 'name=value'"))?;
        let name = name.trim().to_string();
        let val: f64 = val_s.trim().parse().map_err(|_| format!("FSM state '{name}' has invalid value '{val_s}'"))?;
        out.push((name, val));
    }
    if out.is_empty() {
        return Err("FSM must define at least one state ('name=value')".into());
    }
    Ok(out)
}

fn parse_fsm_transitions(spec: &str, states: &[(String, f64)]) -> Result<Vec<FsmTransition>, String> {
    let find_state = |s: &str| states.iter().position(|(n, _)| n == s);
    let mut out = Vec::new();
    for raw in spec.split([';', '\n']) {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let (arrow_part, cond_part) = match line.split_once("when") {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (line, ""),
        };
        let (src_s, dst_s) = arrow_part
            .split_once("->")
            .ok_or_else(|| format!("FSM transition '{line}' must contain '->'"))?;
        let from = find_state(src_s.trim()).ok_or_else(|| format!("FSM transition references unknown state '{}'", src_s.trim()))?;
        let to = find_state(dst_s.trim()).ok_or_else(|| format!("FSM transition references unknown state '{}'", dst_s.trim()))?;
        let mut guards = Vec::new();
        if !cond_part.is_empty() {
            for atom in cond_part.split("and") {
                let a = atom.trim();
                if a.is_empty() {
                    continue;
                }
                let (op, sym) = if a.contains(">=") {
                    (CmpOp::Ge, ">=")
                } else if a.contains("<=") {
                    (CmpOp::Le, "<=")
                } else if a.contains("==") {
                    (CmpOp::Eq, "==")
                } else if a.contains("!=") {
                    (CmpOp::Ne, "!=")
                } else if a.contains('>') {
                    (CmpOp::Gt, ">")
                } else if a.contains('<') {
                    (CmpOp::Lt, "<")
                } else {
                    return Err(format!("FSM guard '{a}' missing comparison operator (>, >=, <, <=, ==, !=)"));
                };
                let (lhs, rhs) = a.split_once(sym).ok_or_else(|| format!("invalid guard '{a}'"))?;
                let val: f64 = rhs.trim().parse().map_err(|_| format!("FSM guard '{a}' has invalid RHS '{}'", rhs.trim()))?;
                guards.push(GuardAtom { var: lhs.trim().to_string(), op, val });
            }
        }
        out.push(FsmTransition { from, to, guards });
    }
    Ok(out)
}

fn eval_guard(g: &GuardAtom, u1: f64, u2: f64, u3: f64, dwell: f64, t: f64) -> bool {
    let lhs = match g.var.as_str() {
        "u1" | "in1" | "u" => u1,
        "u2" | "in2" => u2,
        "u3" | "in3" => u3,
        "dwell" | "t_state" => dwell,
        "t" | "time" => t,
        _ => 0.0,
    };
    match g.op {
        CmpOp::Gt => lhs > g.val,
        CmpOp::Ge => lhs >= g.val,
        CmpOp::Lt => lhs < g.val,
        CmpOp::Le => lhs <= g.val,
        CmpOp::Eq => (lhs - g.val).abs() <= 1e-12,
        CmpOp::Ne => (lhs - g.val).abs() > 1e-12,
    }
}

// ------------------------------------------------------------------------------------------------
// Internal per-block state & SignalGraph runtime
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum FilterKind {
    Lp1 { tau: f64 },
    Hp1 { tau: f64 },
    ButtLp2 { wc: f64 },
    ButtHp2 { wc: f64 },
    Bp2 { wc: f64, q: f64 },
    Notch2 { wc: f64, q: f64 },
    LeadLag { tau1: f64, tau2: f64 },
}

#[derive(Clone, Debug)]
struct FilterState {
    kind: FilterKind,
    gain: f64,
    y0: f64,
    initialized: bool,
    u1: f64,
    u2: f64,
    y1: f64,
    y2: f64,
}

impl FilterState {
    fn step(&mut self, u: f64, dt: f64) -> f64 {
        if !self.initialized {
            self.initialized = true;
            self.u1 = u;
            self.u2 = u;
            self.y1 = self.y0;
            self.y2 = self.y0;
            return self.y0;
        }
        if dt <= 0.0 {
            return self.y1;
        }
        let c = 2.0 / dt;
        let y = match self.kind {
            FilterKind::Lp1 { tau } => {
                // H(s) = gain / (tau*s + 1)
                let (b1, b0, a1, a0) = (0.0, self.gain, tau.max(0.0), 1.0);
                tustin_1st(b1, b0, a1, a0, c, u, self.u1, self.y1)
            }
            FilterKind::Hp1 { tau } => {
                // H(s) = gain * tau*s / (tau*s + 1)
                let t = tau.max(0.0);
                let (b1, b0, a1, a0) = (self.gain * t, 0.0, t, 1.0);
                tustin_1st(b1, b0, a1, a0, c, u, self.u1, self.y1)
            }
            FilterKind::LeadLag { tau1, tau2 } => {
                // H(s) = gain * (tau1*s + 1) / (tau2*s + 1)
                let (b1, b0, a1, a0) = (self.gain * tau1.max(0.0), self.gain, tau2.max(0.0), 1.0);
                tustin_1st(b1, b0, a1, a0, c, u, self.u1, self.y1)
            }
            FilterKind::ButtLp2 { wc } => {
                let w2 = wc * wc;
                tustin_2nd(0.0, 0.0, self.gain * w2, 1.0, SQRT_2 * wc, w2, c, u, self.u1, self.u2, self.y1, self.y2)
            }
            FilterKind::ButtHp2 { wc } => {
                let w2 = wc * wc;
                tustin_2nd(self.gain, 0.0, 0.0, 1.0, SQRT_2 * wc, w2, c, u, self.u1, self.u2, self.y1, self.y2)
            }
            FilterKind::Bp2 { wc, q } => {
                let bw = wc / q.max(1e-6);
                let w2 = wc * wc;
                tustin_2nd(0.0, self.gain * bw, 0.0, 1.0, bw, w2, c, u, self.u1, self.u2, self.y1, self.y2)
            }
            FilterKind::Notch2 { wc, q } => {
                let bw = wc / q.max(1e-6);
                let w2 = wc * wc;
                tustin_2nd(self.gain, 0.0, self.gain * w2, 1.0, bw, w2, c, u, self.u1, self.u2, self.y1, self.y2)
            }
        };
        self.u2 = self.u1;
        self.u1 = u;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

fn tustin_1st(b1: f64, b0: f64, a1: f64, a0: f64, c: f64, u: f64, u1: f64, y1: f64) -> f64 {
    let d0 = a1 * c + a0;
    if d0.abs() < 1e-300 {
        return 0.0;
    }
    let n0 = b1 * c + b0;
    let n1 = b0 - b1 * c;
    let d1 = a0 - a1 * c;
    (n0 * u + n1 * u1 - d1 * y1) / d0
}

#[allow(clippy::too_many_arguments)]
fn tustin_2nd(b2: f64, b1: f64, b0: f64, a2: f64, a1: f64, a0: f64, c: f64, u: f64, u1: f64, u2: f64, y1: f64, y2: f64) -> f64 {
    let c2 = c * c;
    let d0 = a2 * c2 + a1 * c + a0;
    if d0.abs() < 1e-300 {
        return 0.0;
    }
    let n0 = b2 * c2 + b1 * c + b0;
    let n1 = 2.0 * (b0 - b2 * c2);
    let n2 = b2 * c2 - b1 * c + b0;
    let d1 = 2.0 * (a0 - a2 * c2);
    let d2 = a2 * c2 - a1 * c + a0;
    (n0 * u + n1 * u1 + n2 * u2 - d1 * y1 - d2 * y2) / d0
}

#[derive(Clone, Debug)]
struct StateSpaceState {
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
    d: Vec<Vec<f64>>,
    x0: Vec<f64>,
    x: Vec<f64>,
    u_prev: Vec<f64>,
    u_now: Vec<f64>,
    u_mid: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    x_tmp: Vec<f64>,
    y_buf: Vec<f64>,
    trapezoidal: bool,
    initialized: bool,
}

impl StateSpaceState {
    fn nx(&self) -> usize {
        self.x.len()
    }
    fn nu(&self) -> usize {
        self.b.first().map(|r| r.len()).or_else(|| self.d.first().map(|r| r.len())).unwrap_or(0)
    }
    fn ny(&self) -> usize {
        self.c.len().max(self.d.len())
    }
    fn eval_y_into(&mut self) {
        let ny = self.ny();
        self.y_buf.resize(ny, 0.0);
        for i in 0..ny {
            let mut s = 0.0;
            if let Some(row) = self.c.get(i) {
                for (j, &cij) in row.iter().enumerate() {
                    s += cij * self.x.get(j).copied().unwrap_or(0.0);
                }
            }
            if let Some(row) = self.d.get(i) {
                for (j, &dij) in row.iter().enumerate() {
                    s += dij * self.u_now.get(j).copied().unwrap_or(0.0);
                }
            }
            self.y_buf[i] = s;
        }
    }
    fn reset(&mut self) {
        self.x.copy_from_slice(&self.x0);
        self.u_prev.clear();
        self.initialized = false;
    }
    fn step_into(&mut self, u: &[f64], dt: f64) -> &[f64] {
        let nu = self.nu();
        self.u_now.resize(nu, 0.0);
        for j in 0..nu {
            self.u_now[j] = u.get(j).copied().unwrap_or(0.0);
        }
        if !self.initialized {
            self.initialized = true;
            self.u_prev.clone_from(&self.u_now);
            self.eval_y_into();
            return &self.y_buf;
        }
        if dt > 0.0 && !self.x.is_empty() {
            let nx = self.nx();
            if self.trapezoidal {
                // (I - dt/2 * A) x_{k+1} = (I + dt/2 * A) x_k + dt/2 * B (u_k + u_{k+1})
                let half = 0.5 * dt;
                let mut lhs = vec![vec![0.0; nx]; nx];
                let mut rhs = vec![0.0; nx];
                for i in 0..nx {
                    let mut r = self.x[i];
                    for j in 0..nx {
                        let aij = self.a.get(i).and_then(|row| row.get(j)).copied().unwrap_or(0.0);
                        lhs[i][j] = (if i == j { 1.0 } else { 0.0 }) - half * aij;
                        r += half * aij * self.x[j];
                    }
                    if let Some(brow) = self.b.get(i) {
                        for (j, &bij) in brow.iter().enumerate() {
                            let u0 = self.u_prev.get(j).copied().unwrap_or(0.0);
                            let u1 = self.u_now.get(j).copied().unwrap_or(0.0);
                            r += half * bij * (u0 + u1);
                        }
                    }
                    rhs[i] = r;
                }
                if let Some(xn) = solve_dense(lhs, rhs) {
                    self.x = xn;
                }
            } else {
                // RK4 with linear interpolation of u over [t_k, t_{k+1}]
                self.u_mid.resize(nu, 0.0);
                self.k1.resize(nx, 0.0);
                self.k2.resize(nx, 0.0);
                self.k3.resize(nx, 0.0);
                self.k4.resize(nx, 0.0);
                self.x_tmp.resize(nx, 0.0);
                for j in 0..nu {
                    self.u_mid[j] = 0.5 * (self.u_prev.get(j).copied().unwrap_or(0.0) + self.u_now[j]);
                }
                Self::deriv_into_parts(&self.a, &self.b, &self.x, &self.u_prev, &mut self.k1);
                for i in 0..nx {
                    self.x_tmp[i] = self.x[i] + 0.5 * dt * self.k1[i];
                }
                Self::deriv_into_parts(&self.a, &self.b, &self.x_tmp, &self.u_mid, &mut self.k2);
                for i in 0..nx {
                    self.x_tmp[i] = self.x[i] + 0.5 * dt * self.k2[i];
                }
                Self::deriv_into_parts(&self.a, &self.b, &self.x_tmp, &self.u_mid, &mut self.k3);
                for i in 0..nx {
                    self.x_tmp[i] = self.x[i] + dt * self.k3[i];
                }
                Self::deriv_into_parts(&self.a, &self.b, &self.x_tmp, &self.u_now, &mut self.k4);
                let h6 = dt / 6.0;
                for i in 0..nx {
                    self.x[i] += h6 * (self.k1[i] + 2.0 * self.k2[i] + 2.0 * self.k3[i] + self.k4[i]);
                }
            }
        }
        self.u_prev.clone_from(&self.u_now);
        self.eval_y_into();
        &self.y_buf
    }

    fn deriv_into_parts(
        a: &[Vec<f64>],
        b: &[Vec<f64>],
        x: &[f64],
        u: &[f64],
        dx: &mut [f64],
    ) {
        for (i, dxi) in dx.iter_mut().enumerate() {
            let mut s = 0.0;
            if let Some(row) = a.get(i) {
                for (j, &aij) in row.iter().enumerate() {
                    s += aij * x.get(j).copied().unwrap_or(0.0);
                }
            }
            if let Some(row) = b.get(i) {
                for (j, &bij) in row.iter().enumerate() {
                    s += bij * u.get(j).copied().unwrap_or(0.0);
                }
            }
            *dxi = s;
        }
    }
}

#[derive(Clone, Debug)]
struct DelayState {
    tau: f64,
    y0: f64,
    buf: VecDeque<(f64, f64)>,
}

impl DelayState {
    fn step(&mut self, t: f64, u: f64) -> f64 {
        if let Some(back) = self.buf.back_mut() {
            if (back.0 - t).abs() <= 1e-15 {
                back.1 = u;
            } else if t > back.0 {
                self.buf.push_back((t, u));
            }
        } else {
            self.buf.push_back((t, u));
        }
        if self.tau <= 0.0 {
            return u;
        }
        let t_query = t - self.tau;
        let first_t = self.buf.front().map(|p| p.0).unwrap_or(t);
        if t_query < first_t - 1e-15 {
            return self.y0;
        }
        // Keep one anchor sample at or before t_query.
        while self.buf.len() >= 2 && self.buf[1].0 <= t_query {
            self.buf.pop_front();
        }
        if self.buf.len() == 1 || t_query <= self.buf[0].0 {
            return self.buf[0].1;
        }
        let (t0, y0) = self.buf[0];
        let (t1, y1) = self.buf[1];
        let denom = t1 - t0;
        if denom.abs() <= 1e-300 {
            y1
        } else {
            let s = ((t_query - t0) / denom).clamp(0.0, 1.0);
            y0 + s * (y1 - y0)
        }
    }
}

#[derive(Clone, Debug)]
struct PllState {
    w_nom: f64,
    kp: f64,
    ki: f64,
    normalize: bool,
    v_min: f64,
    w_min: f64,
    w_max: f64,
    theta0: f64,
    theta: f64,
    omega: f64,
    integ: f64,
    vd: f64,
    vq: f64,
    initialized: bool,
}

impl PllState {
    fn reset(&mut self) {
        self.theta = self.theta0;
        self.omega = self.w_nom;
        self.integ = 0.0;
        self.vd = 0.0;
        self.vq = 0.0;
        self.initialized = false;
    }

    fn step(&mut self, va: f64, vb: f64, vc: f64, dt: f64) -> [f64; 5] {
        // Advance VCO phase across [t_{k-1}, t_k] so theta and (va, vb, vc) align at instant t_k.
        if self.initialized && dt > 0.0 {
            self.theta = (self.theta + self.omega * dt).rem_euclid(TAU);
        }
        let [vd, vq, _] = clarke_park_abc_to_dq0(va, vb, vc, self.theta, false);
        let mag = vd.hypot(vq).max(self.v_min);
        let err = if self.normalize { vq / mag } else { vq };
        if self.initialized && dt > 0.0 {
            let di = self.ki * err * dt;
            let w_try = self.w_nom + self.kp * err + self.integ + di;
            let sat_hi = w_try > self.w_max && di > 0.0;
            let sat_lo = w_try < self.w_min && di < 0.0;
            if !(sat_hi || sat_lo) {
                self.integ += di;
            }
        } else {
            self.initialized = true;
        }
        self.omega = (self.w_nom + self.kp * err + self.integ).clamp(self.w_min, self.w_max);
        self.vd = vd;
        self.vq = vq;
        [self.theta, self.omega, self.omega / TAU, self.vd, self.vq]
    }
}

#[derive(Clone, Debug)]
struct OnnxPolicyBlock {
    session: crate::opt::onnx_npu::OnnxModelSession,
    n_in: usize,
    n_out: usize,
    dt_policy: f64,
    action_scale: f64,
    action_min: f64,
    action_max: f64,
    delay_steps: usize,
    delay_buf: VecDeque<Vec<f64>>,
    held_out: Vec<f64>,
    raw_buf: Vec<f64>,
    act_buf: Vec<f64>,
    next_eval_t: f64,
    last_eval_t: Option<f64>,
    initialized: bool,
    error: Arc<Mutex<Option<String>>>,
}

impl OnnxPolicyBlock {
    fn reset(&mut self) {
        for slot in self.delay_buf.iter_mut() {
            slot.fill(0.0);
        }
        self.held_out.fill(0.0);
        self.next_eval_t = 0.0;
        self.last_eval_t = None;
        self.initialized = false;
        if let Ok(mut g) = self.error.lock() {
            *g = None;
        }
    }

    fn step_into(&mut self, t: f64, u: &[f64], out: &mut [f64]) {
        if self.error.lock().ok().is_some_and(|g| g.is_some()) {
            out[..self.n_out].copy_from_slice(&self.held_out[..self.n_out]);
            return;
        }
        let due = if !self.initialized {
            self.initialized = true;
            if self.dt_policy > 0.0 {
                self.next_eval_t = t + self.dt_policy;
            }
            true
        } else if self.dt_policy <= 0.0 {
            true
        } else if t + 1e-12 >= self.next_eval_t {
            let k = ((t - self.next_eval_t) / self.dt_policy).floor().max(0.0) as u64 + 1;
            self.next_eval_t += (k as f64) * self.dt_policy;
            true
        } else {
            false
        };

        if due {
            // When rate == 0 (dt_policy <= 0), deduplicate same-timestamp invocations (e.g.
            // sample(0.0) followed by step(0.0)) so delay_steps = d preserves exact d-tick delay.
            let advance_delay =
                self.dt_policy > 0.0 || self.last_eval_t.is_none_or(|lt| t > lt + 1e-15);
            match self.session.eval_into(u, &mut self.raw_buf) {
                Ok(()) => {
                    if self.raw_buf.len() < self.n_out {
                        if let Ok(mut g) = self.error.lock() {
                            *g = Some(format!(
                                "policy returned {} output(s), expected at least {}",
                                self.raw_buf.len(),
                                self.n_out
                            ));
                        }
                        out[..self.n_out].copy_from_slice(&self.held_out[..self.n_out]);
                        return;
                    }
                    self.act_buf.clear();
                    for &a in self.raw_buf.iter().take(self.n_out) {
                        let scaled = a * self.action_scale;
                        if !scaled.is_finite() {
                            if let Ok(mut g) = self.error.lock() {
                                *g = Some("policy produced non-finite scaled action".to_string());
                            }
                            out[..self.n_out].copy_from_slice(&self.held_out[..self.n_out]);
                            return;
                        }
                        self.act_buf.push(scaled.clamp(self.action_min, self.action_max));
                    }
                    if self.delay_steps == 0 {
                        self.held_out.copy_from_slice(&self.act_buf);
                    } else if advance_delay {
                        if let Some(mut oldest) = self.delay_buf.pop_front() {
                            std::mem::swap(&mut self.held_out, &mut oldest);
                            oldest.copy_from_slice(&self.act_buf);
                            self.delay_buf.push_back(oldest);
                        }
                    } else if self.last_eval_t.is_some_and(|lt| (t - lt).abs() <= 1e-15)
                        && let Some(back) = self.delay_buf.back_mut()
                    {
                        back.copy_from_slice(&self.act_buf);
                    }
                    self.last_eval_t = Some(t);
                }
                Err(e) => {
                    if let Ok(mut g) = self.error.lock() {
                        *g = Some(e);
                    }
                }
            }
        }
        out[..self.n_out].copy_from_slice(&self.held_out[..self.n_out]);
    }

    fn take_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|mut g| g.take())
    }
}

fn parse_channel_specs(spec: &str) -> Vec<String> {
    spec.split([';', '\n'])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_q_vec(text: &str, n_dof: usize) -> Result<Vec<f64>, String> {
    let mut v = parse_f64_list(text)?;
    for &val in &v {
        if !val.is_finite() {
            return Err("joint posture vector contains non-finite value".into());
        }
    }
    if v.is_empty() {
        return Ok(vec![0.0; n_dof]);
    }
    if v.len() == 1 && n_dof > 1 && v[0] == 0.0 {
        v.resize(n_dof, 0.0);
        return Ok(v);
    }
    if v.len() != n_dof {
        return Err(format!("expected {n_dof} joint value(s), got {}", v.len()));
    }
    Ok(v)
}

fn parse_vec3_opt(text: &str, label: &str, default: [f64; 3]) -> Result<[f64; 3], String> {
    if text.trim().is_empty() {
        return Ok(default);
    }
    let v = parse_f64_list(text)?;
    if v.len() != 3 || !v.iter().all(|x| x.is_finite()) {
        return Err(format!("{label} must contain 3 finite values (got {})", v.len()));
    }
    Ok([v[0], v[1], v[2]])
}

#[derive(Clone, Debug)]
struct RoboticsIkBlock {
    chain: crate::robotics::SerialChain,
    cfg: crate::robotics::IkConfig,
    rotvec_mode: bool,
    q0: Vec<f64>,
    q_state: Vec<f64>,
    q_nom: Vec<f64>,
    q_sensor_idx: Vec<Option<usize>>,
    default_pos: [f64; 3],
    error: Arc<Mutex<Option<String>>>,
}

impl RoboticsIkBlock {
    fn reset(&mut self) {
        self.q_state.copy_from_slice(&self.q0);
        if let Ok(mut g) = self.error.lock() {
            *g = None;
        }
    }

    fn step_into(
        &mut self,
        in_vals: &[f64; 6],
        in_present: &[bool; 6],
        sensor_vals: &[Option<f64>],
    ) -> (&[f64], f64, f64) {
        let n = self.chain.n_dof();
        if self.error.lock().ok().is_some_and(|g| g.is_some()) {
            return (&self.q_state[..n], 0.0, 0.0);
        }
        for (i, si_opt) in self.q_sensor_idx.iter().enumerate().take(n) {
            if let Some(si) = *si_opt
                && let Some(v) = sensor_vals[si]
                && v.is_finite()
            {
                let j = &self.chain.joints[i];
                self.q_state[i] = v.clamp(j.q_min, j.q_max);
            }
        }
        let target_pos = [
            if in_present[0] { in_vals[0] } else { self.default_pos[0] },
            if in_present[1] { in_vals[1] } else { self.default_pos[1] },
            if in_present[2] { in_vals[2] } else { self.default_pos[2] },
        ];
        let target_rot = if self.cfg.use_orientation {
            let r_in = [
                if in_present[3] { in_vals[3] } else { 0.0 },
                if in_present[4] { in_vals[4] } else { 0.0 },
                if in_present[5] { in_vals[5] } else { 0.0 },
            ];
            Some(if self.rotvec_mode {
                crate::robotics::rotvec_to_rot(r_in)
            } else {
                crate::robotics::euler_xyz_to_rot(r_in)
            })
        } else {
            None
        };
        match crate::robotics::solve_ik(
            &self.chain,
            target_pos,
            target_rot,
            &self.q_state,
            Some(&self.q_nom),
            &self.cfg,
        ) {
            Ok(res) => {
                self.q_state.copy_from_slice(&res.q);
                (&self.q_state[..n], res.pos_err_norm, res.rot_err_norm)
            }
            Err(e) => {
                if let Ok(mut g) = self.error.lock() {
                    *g = Some(e);
                }
                (&self.q_state[..n], 0.0, 0.0)
            }
        }
    }

    fn take_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|mut g| g.take())
    }
}

#[derive(Clone, Debug)]
struct RoboticsDiffIkBlock {
    chain: crate::robotics::SerialChain,
    cfg: crate::robotics::DiffIkConfig,
    q0: Vec<f64>,
    q_state: Vec<f64>,
    q_nom: Vec<f64>,
    q_sensor_idx: Vec<Option<usize>>,
    last_qd: Vec<f64>,
    initialized: bool,
    error: Arc<Mutex<Option<String>>>,
}

impl RoboticsDiffIkBlock {
    fn reset(&mut self) {
        self.q_state.copy_from_slice(&self.q0);
        self.last_qd.fill(0.0);
        self.initialized = false;
        if let Ok(mut g) = self.error.lock() {
            *g = None;
        }
    }

    fn step_into(
        &mut self,
        dt: f64,
        twist: &[f64; 6],
        sensor_vals: &[Option<f64>],
    ) -> &[f64] {
        let n = self.chain.n_dof();
        if self.error.lock().ok().is_some_and(|g| g.is_some()) {
            return &self.last_qd[..n];
        }
        if self.initialized && dt > 0.0 {
            for i in 0..n {
                let has_live = self
                    .q_sensor_idx
                    .get(i)
                    .copied()
                    .flatten()
                    .and_then(|si| sensor_vals[si])
                    .is_some_and(|v| v.is_finite());
                if !has_live {
                    let j = &self.chain.joints[i];
                    self.q_state[i] = (self.q_state[i] + self.last_qd[i] * dt).clamp(j.q_min, j.q_max);
                }
            }
        }
        self.initialized = true;
        for (i, si_opt) in self.q_sensor_idx.iter().enumerate().take(n) {
            if let Some(si) = *si_opt
                && let Some(v) = sensor_vals[si]
                && v.is_finite()
            {
                let j = &self.chain.joints[i];
                self.q_state[i] = v.clamp(j.q_min, j.q_max);
            }
        }
        if let Err(e) = crate::robotics::ik::solve_diff_ik_into(
            &self.chain,
            &self.q_state,
            twist,
            Some(&self.q_nom),
            &self.cfg,
            &mut self.last_qd[..n],
        ) && let Ok(mut g) = self.error.lock()
        {
            *g = Some(e);
        }
        &self.last_qd[..n]
    }

    fn take_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|mut g| g.take())
    }
}

#[derive(Clone, Debug)]
struct RoboticsOscBlock {
    chain: crate::robotics::SerialChain,
    cfg: crate::robotics::OscConfig,
    osc_state: crate::robotics::OscState,
    q0: Vec<f64>,
    q_buf: Vec<f64>,
    qd_buf: Vec<f64>,
    default_pos: [f64; 3],
    default_rot: [[f64; 3]; 3],
    default_force: [f64; 3],
    q_sensor_idx: Vec<Option<usize>>,
    qd_sensor_idx: Vec<Option<usize>>,
    f_sensor_idx: Vec<Option<usize>>,
    last_tau: Vec<f64>,
    error: Arc<Mutex<Option<String>>>,
}

impl RoboticsOscBlock {
    fn reset(&mut self) {
        self.osc_state = crate::robotics::OscState::default();
        self.last_tau.fill(0.0);
        if let Ok(mut g) = self.error.lock() {
            *g = None;
        }
    }

    fn step_into(
        &mut self,
        dt: f64,
        in_vals: &[f64; 7],
        in_present: &[bool; 7],
        sensor_vals: &[Option<f64>],
    ) -> (&[f64], f64, f64) {
        let n = self.chain.n_dof();
        if self.error.lock().ok().is_some_and(|g| g.is_some()) {
            return (&self.last_tau[..n], 0.0, 0.0);
        }
        self.q_buf.copy_from_slice(&self.q0);
        self.qd_buf.fill(0.0);
        for (i, si_opt) in self.q_sensor_idx.iter().enumerate().take(n) {
            if let Some(si) = *si_opt
                && let Some(v) = sensor_vals[si]
                && v.is_finite()
            {
                self.q_buf[i] = v;
            }
        }
        for (i, si_opt) in self.qd_sensor_idx.iter().enumerate().take(n) {
            if let Some(si) = *si_opt
                && let Some(v) = sensor_vals[si]
                && v.is_finite()
            {
                self.qd_buf[i] = v;
            }
        }
        let pos_d = [
            if in_present[0] { in_vals[0] } else { self.default_pos[0] },
            if in_present[1] { in_vals[1] } else { self.default_pos[1] },
            if in_present[2] { in_vals[2] } else { self.default_pos[2] },
        ];
        let mut force_d = self.default_force;
        if in_present[3] {
            let fd_val = in_vals[3];
            let s = self.cfg.selection;
            let dir = [
                (1.0 - s[0]) * self.default_force[0],
                (1.0 - s[1]) * self.default_force[1],
                (1.0 - s[2]) * self.default_force[2],
            ];
            let d_norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            if d_norm > 1e-12 {
                force_d = [fd_val * dir[0] / d_norm, fd_val * dir[1] / d_norm, fd_val * dir[2] / d_norm];
            } else {
                force_d = [fd_val * (1.0 - s[0]), fd_val * (1.0 - s[1]), fd_val * (1.0 - s[2])];
            }
        }
        let read_f = |idx: usize, port_slot: usize| -> f64 {
            if in_present[port_slot] {
                in_vals[port_slot]
            } else if let Some(Some(si)) = self.f_sensor_idx.get(idx) {
                sensor_vals[*si].unwrap_or(0.0)
            } else {
                0.0
            }
        };
        let force_meas = [read_f(0, 4), read_f(1, 5), read_f(2, 6)];
        let target = crate::robotics::OscTarget {
            pos_d,
            rot_d: self.default_rot,
            twist_d: [0.0; 6],
            accel_d: [0.0; 6],
            force_d,
        };
        match crate::robotics::osc::compute_osc_torque_into(
            &self.chain,
            &self.q_buf,
            &self.qd_buf,
            &target,
            force_meas,
            Some(&self.q0),
            &self.cfg,
            Some(&mut self.osc_state),
            dt,
            &mut self.last_tau[..n],
        ) {
            Ok((pos_err, _, force_err, _, _)) => {
                let pe = crate::robotics::featherstone::norm3(pos_err);
                let fe = crate::robotics::featherstone::norm3(force_err);
                (&self.last_tau[..n], pe, fe)
            }
            Err(e) => {
                if let Ok(mut g) = self.error.lock() {
                    *g = Some(e);
                }
                (&self.last_tau[..n], 0.0, 0.0)
            }
        }
    }

    fn take_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|mut g| g.take())
    }
}

#[derive(Clone, Debug)]
enum BlockImpl {
    Sensor {
        sensor_idx: Option<usize>,
        scale: f64,
        offset: f64,
        default_val: f64,
    },
    Actuator {
        target_idx: Option<usize>,
        scale: f64,
        offset: f64,
        u_min: f64,
        u_max: f64,
    },
    Gain {
        gain: f64,
        bias: f64,
    },
    Sum {
        s: [f64; 3],
        bias: f64,
    },
    Math {
        op: String,
        /// parsed custom expression (`op == "CustomExpr"`)
        custom: Option<CustomExpr>,
        eps: f64,
        /// the first non-finite result of the custom expression was reported
        warned: bool,
    },
    Filter(FilterState),
    StateSpace(StateSpaceState),
    Fmu(crate::fmu_import::FmuBlock),
    Rom(crate::rom::block::RomBlock),
    Wasm(crate::usercode::CtlWasmBlock),
    Onnx(OnnxPolicyBlock),
    Delay(DelayState),
    RateLimit {
        du_pos: f64,
        du_neg: f64,
        y0: f64,
        y: f64,
        init_from_input: bool,
        initialized: bool,
    },
    Saturate {
        u_min: f64,
        u_max: f64,
        knee: f64,
    },
    Relay {
        on_thresh: f64,
        off_thresh: f64,
        v_on: f64,
        v_off: f64,
        init_on: bool,
        on: bool,
    },
    Switch {
        thresh: f64,
        strict_gt: bool,
    },
    Mux {
        mode: String,
        w: [f64; 4],
        n_inputs: usize,
    },
    Lut1d {
        table_name: String,
        inline: Option<TableAsset>,
    },
    Lut2d {
        table_name: String,
        inline: Option<TableAsset>,
    },
    Lut3d {
        table_name: String,
        inline: Option<TableAsset>,
    },
    StateMachine {
        states: Vec<(String, f64)>,
        transitions: Vec<FsmTransition>,
        init_active: usize,
        active: usize,
        enter_t: f64,
        min_dwell: f64,
        transition_count: usize,
        initialized: bool,
    },
    PidGs(GainScheduledPid),
    Dq0 {
        inverse: bool,
        power_invariant: bool,
    },
    Pll(PllState),
    GridFault {
        v_peak: f64,
        omega: f64,
        phase0: f64,
        t_fault: f64,
        t_clear: f64,
        v_rem: f64,
        v_neg: f64,
        phase_jump: f64,
        has_wired_input: bool,
    },
    WirelessTx {
        tag: String,
    },
    WirelessRx {
        tag: String,
        default_val: f64,
    },
    RoboticsIk(RoboticsIkBlock),
    RoboticsDiffIk(RoboticsDiffIkBlock),
    RoboticsOsc(RoboticsOscBlock),
}

fn block_in_ports(kind: &str) -> &'static [&'static str] {
    match kind {
        "ctl_actuator" | "ctl_gain" | "ctl_filter" | "ctl_delay" | "ctl_rate_limit"
        | "ctl_saturate" | "ctl_relay" | "ctl_wireless_tx" => &["in"],
        "ctl_sum" | "ctl_lut3d" | "ctl_state_machine" => &["in1", "in2", "in3"],
        "ctl_math" | "ctl_lut2d" => &["in1", "in2"],
        "ctl_lut1d" => &["in1"],
        "ctl_state_space" => &["in1", "in2", "in3", "in4"],
        "ctl_fmu" | "ctl_rom" | "ctl_wasm" | "ctl_diff_ik" => {
            &["in1", "in2", "in3", "in4", "in5", "in6"]
        }
        "ctl_onnx" => &["in1", "in2", "in3", "in4", "in5", "in6", "in7", "in8"],
        "ctl_switch" => &["in_hi", "in_lo", "sel"],
        "ctl_mux" => &["in1", "in2", "in3", "in4", "sel"],
        "ctl_pid_gs" => &["sp", "meas", "sched"],
        "ctl_dq0" => &["in1", "in2", "in3", "theta"],
        "ctl_pll" => &["va", "vb", "vc"],
        "ctl_grid_fault" => &["va_in", "vb_in", "vc_in"],
        "ctl_ik" => &["tx", "ty", "tz", "rx", "ry", "rz"],
        "ctl_osc" => &["tx", "ty", "tz", "fd", "fx", "fy", "fz"],
        _ => &[],
    }
}

#[derive(Clone, Debug)]
struct SignalNode {
    comp_id: u32,
    comp_name: String,
    /// Pre-resolved input bindings: `(in_slot, src_node_idx, src_out_slot)`.
    in_bindings: Vec<(usize, usize, usize)>,
    /// Output port names aligned with `out_vals`.
    out_names: Vec<String>,
    /// Current output values per output port (ZOH memory for back-edges).
    out_vals: Vec<f64>,
    /// Initial output values at `t = 0` for [`SignalGraph::reset_state`].
    init_out_vals: Vec<f64>,
    /// Ordered channel specs for this block: (port_or_channel_name, unit).
    channel_specs: Vec<(String, String)>,
    /// Latest recorded channel values aligned with `channel_specs`.
    channel_vals: Vec<f64>,
    imp: BlockImpl,
}

/// Runtime graph of all wired and wireless E2 control blocks in a model.
#[derive(Clone, Debug)]
pub struct SignalGraph {
    nodes: Vec<SignalNode>,
    /// Topological evaluation order (acyclic prefix followed by deterministic cycle-broken tail).
    order: Vec<usize>,
    /// Named wireless signal bus updated during each [`SignalGraph::step`].
    wireless_bus: BTreeMap<String, f64>,
    /// Initial wireless bus values at `t = 0` for [`SignalGraph::reset_state`].
    init_wireless_bus: BTreeMap<String, f64>,
    /// Deduplicated `'Component | channel'` specs referenced by sensor / robotics blocks.
    sensor_specs: Vec<String>,
    /// Deduplicated `'Component | attribute'` targets driven by `ctl_actuator` blocks.
    actuator_targets: Vec<String>,
    /// Reusable scratch buffer for `BTreeMap` -> indexed sensor input lookup in [`SignalGraph::step`].
    scratch_sensor_vals: Vec<Option<f64>>,
    /// Reusable scratch buffer for indexed actuator writes in [`SignalGraph::step`].
    scratch_writes: Vec<(usize, f64)>,
    /// Names of blocks participating in an algebraic loop (resolved with 1-step ZOH delay).
    loop_blocks: Vec<String>,
    /// Run warnings raised while stepping (first non-finite custom expression of a block), see [`SignalGraph::take_warnings`].
    warnings: Vec<String>,
}

/// Helper reading a component parameter with fallback to [`block_defs`] defaults (works even
/// before `library.rs` registers `block_defs()`).
fn param_value(comp: &Component, key: &str, project: &Project, case: usize) -> Value {
    if comp.params.contains_key(key) {
        let p = P { comp, project, case };
        return p.get(key);
    }
    block_defs()
        .into_iter()
        .find(|d| d.kind == comp.kind)
        .and_then(|d| d.param(key).map(|pd| pd.default.clone()))
        .unwrap_or(Value::Num(0.0))
}

fn p_num(comp: &Component, key: &str, project: &Project, case: usize) -> Result<f64, String> {
    if comp.params.contains_key(key) {
        let p = P { comp, project, case };
        return p.num(key);
    }
    match param_value(comp, key, project, case) {
        Value::Num(v) => Ok(v),
        Value::Int(i) => Ok(i as f64),
        Value::Bool(b) => Ok(if b { 1.0 } else { 0.0 }),
        other => Err(format!("{}: attribute '{key}' is not a number ({})", comp.name, other.display())),
    }
}

fn p_bool(comp: &Component, key: &str, project: &Project, case: usize) -> bool {
    matches!(param_value(comp, key, project, case), Value::Bool(true))
}

fn p_text(comp: &Component, key: &str, project: &Project, case: usize) -> String {
    if comp.params.contains_key(key) {
        let p = P { comp, project, case };
        return p.text(key);
    }
    match param_value(comp, key, project, case) {
        Value::Text(s) | Value::Choice(s) => s,
        other => other.display(),
    }
}

/// Builds the runtime [`SignalGraph`] from all E2 control blocks in `project`.
/// Returns `Ok(None)` when the project contains no E2 control blocks.
pub fn build_signal_graph(project: &Project, case: usize) -> Result<Option<SignalGraph>, String> {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_block_kind(&c.kind)).collect();
    if comps.is_empty() {
        return Ok(None);
    }

    let id_to_idx: HashMap<u32, usize> = comps.iter().enumerate().map(|(i, c)| (c.id, i)).collect();
    let defs_map: HashMap<&str, CompDef> = block_defs().into_iter().map(|d| (d.kind, d)).collect();

    // Map each wired signal connection (owner/output -> connector/input).
    // Supports multi-drop fan-out from one output port to multiple input ports.
    let mut wired_inputs: Vec<BTreeMap<String, (usize, String)>> = vec![BTreeMap::new(); comps.len()];
    let is_out_port = |comp_idx: usize, iface: &str| -> bool {
        defs_map
            .get(comps[comp_idx].kind.as_str())
            .and_then(|d| d.interface(iface))
            .is_some_and(|i| i.domain == Domain::Signal && i.owner)
    };
    let is_in_port = |comp_idx: usize, iface: &str| -> bool {
        defs_map
            .get(comps[comp_idx].kind.as_str())
            .and_then(|d| d.interface(iface))
            .is_some_and(|i| i.domain == Domain::Signal && !i.owner)
    };
    for conn in &project.connections {
        let (Some(&ia), Some(&ib)) = (id_to_idx.get(&conn.a.comp), id_to_idx.get(&conn.b.comp)) else {
            continue;
        };
        let a_out = is_out_port(ia, &conn.a.interface);
        let b_in = is_in_port(ib, &conn.b.interface);
        let b_out = is_out_port(ib, &conn.b.interface);
        let a_in = is_in_port(ia, &conn.a.interface);
        if a_out && b_in {
            wired_inputs[ib].insert(conn.b.interface.clone(), (ia, conn.a.interface.clone()));
        } else if b_out && a_in {
            wired_inputs[ia].insert(conn.a.interface.clone(), (ib, conn.b.interface.clone()));
        }
    }
    // signal outputs of body sensors (`sens_*`): each wired output becomes a hidden channel-reading
    // node appended after the blocks
    let mut ext: Vec<(u32, String)> = vec![]; // (sensor component id, "Name | channel")
    for conn in &project.connections {
        for (src, dst) in [(&conn.a, &conn.b), (&conn.b, &conn.a)] {
            let (Some(&id), Some(sc)) = (id_to_idx.get(&dst.comp), project.comp(src.comp)) else {
                continue;
            };
            let Some(chan) = crate::sensors::signal_channel(&sc.kind, &src.interface)
                .or_else(|| crate::tendon::signal_channel(&sc.kind, &src.interface))
                .or_else(|| crate::hydroelastic::signal_channel(&sc.kind, &src.interface))
                .or_else(|| crate::mag::signal_channel(&sc.kind, &src.interface))
                .or_else(|| crate::circuit::signal_channel(&sc.kind, &src.interface))
            else {
                continue;
            };
            if !is_in_port(id, &dst.interface) {
                continue;
            }
            let spec = format!("{} | {}", sc.name, chan);
            let k = match ext.iter().position(|e| e.1 == spec) {
                Some(k) => k,
                None => {
                    ext.push((sc.id, spec));
                    ext.len() - 1
                }
            };
            wired_inputs[id].insert(dst.interface.clone(), (comps.len() + k, "out".to_string()));
        }
    }
    // Signal outputs of `ctl_*` blocks wired directly to an `el_dac` `sig_in` interface:
    // each connection becomes a hidden `BlockImpl::Actuator` node targeting `"DAC | sig_in"`.
    let mut dac_sinks: Vec<(u32, String, usize, String)> = vec![];
    for conn in &project.connections {
        for (src, dst) in [(&conn.a, &conn.b), (&conn.b, &conn.a)] {
            let (Some(&src_idx), Some(dc)) = (id_to_idx.get(&src.comp), project.comp(dst.comp)) else {
                continue;
            };
            if dc.kind != "el_dac" || dst.interface != "sig_in" || !is_out_port(src_idx, &src.interface) {
                continue;
            }
            if !dac_sinks.iter().any(|d| d.0 == dc.id) {
                dac_sinks.push((dc.id, dc.name.clone(), src_idx, src.interface.clone()));
            }
        }
    }

    let mut nodes = Vec::with_capacity(comps.len() + ext.len() + dac_sinks.len());
    let mut node_kinds: Vec<&str> = Vec::with_capacity(comps.len() + ext.len() + dac_sinks.len());
    let mut wireless_bus = BTreeMap::new();
    let mut sensor_specs: Vec<String> = Vec::new();
    let mut sensor_map: HashMap<String, usize> = HashMap::new();
    let mut intern_sensor = |spec: &str| -> Option<usize> {
        if spec.trim().is_empty() {
            return None;
        }
        if let Some(&idx) = sensor_map.get(spec) {
            return Some(idx);
        }
        let idx = sensor_specs.len();
        sensor_specs.push(spec.to_string());
        sensor_map.insert(spec.to_string(), idx);
        Some(idx)
    };
    let mut actuator_targets: Vec<String> = Vec::new();
    let mut target_map: HashMap<String, usize> = HashMap::new();
    let mut intern_target = |tgt: &str| -> Option<usize> {
        if tgt.trim().is_empty() {
            return None;
        }
        if let Some(&idx) = target_map.get(tgt) {
            return Some(idx);
        }
        let idx = actuator_targets.len();
        actuator_targets.push(tgt.to_string());
        target_map.insert(tgt.to_string(), idx);
        Some(idx)
    };

    for (idx, c) in comps.iter().enumerate() {
        let ctx = |e: String| format!("{}: {e}", c.name);
        let inputs = &wired_inputs[idx];
        let (imp, channel_specs, out_names, out_vals) = match c.kind.as_str() {
            "ctl_sensor" => {
                let default_val = p_num(c, "default_val", project, case)?;
                let meas = p_text(c, "meas", project, case);
                let sensor_idx = intern_sensor(&meas);
                (
                    BlockImpl::Sensor {
                        sensor_idx,
                        scale: p_num(c, "scale", project, case)?,
                        offset: p_num(c, "offset", project, case)?,
                        default_val,
                    },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![default_val],
                )
            }
            "ctl_actuator" => {
                let (u_min, u_max) = (p_num(c, "u_min", project, case)?, p_num(c, "u_max", project, case)?);
                if u_max < u_min {
                    return Err(ctx("u_max is below u_min".into()));
                }
                let target = p_text(c, "target", project, case);
                let target_idx = intern_target(&target);
                (
                    BlockImpl::Actuator {
                        target_idx,
                        scale: p_num(c, "scale", project, case)?,
                        offset: p_num(c, "offset", project, case)?,
                        u_min,
                        u_max,
                    },
                    vec![("command".into(), String::new())],
                    Vec::new(),
                    Vec::new(),
                )
            }
            "ctl_gain" => (
                BlockImpl::Gain {
                    gain: p_num(c, "gain", project, case)?,
                    bias: p_num(c, "bias", project, case)?,
                },
                vec![("out".into(), String::new())],
                vec!["out".into()],
                vec![0.0],
            ),
            "ctl_sum" => (
                BlockImpl::Sum {
                    s: [
                        p_num(c, "s1", project, case)?,
                        p_num(c, "s2", project, case)?,
                        p_num(c, "s3", project, case)?,
                    ],
                    bias: p_num(c, "bias", project, case)?,
                },
                vec![("out".into(), String::new())],
                vec!["out".into()],
                vec![0.0],
            ),
            "ctl_math" => (
                BlockImpl::Math {
                    op: p_text(c, "op", project, case),
                    custom: if p_text(c, "op", project, case) == "CustomExpr" {
                        Some(CustomExpr::compile(&p_text(c, "expr", project, case), project, case).map_err(|e| format!("{}: custom expression: {e}", c.name))?)
                    } else {
                        None
                    },
                    eps: p_num(c, "eps", project, case)?.abs().max(1e-30),
                    warned: false,
                },
                vec![("out".into(), String::new())],
                vec!["out".into()],
                vec![0.0],
            ),
            "ctl_filter" => {
                let ft = p_text(c, "filter_type", project, case);
                let gain = p_num(c, "gain", project, case)?;
                let y0 = p_num(c, "y0", project, case)?;
                let kind = match ft.as_str() {
                    "1st-order LP" => FilterKind::Lp1 { tau: p_num(c, "tau", project, case)?.max(0.0) },
                    "1st-order HP" => FilterKind::Hp1 { tau: p_num(c, "tau", project, case)?.max(0.0) },
                    "Butterworth LP 2nd" => FilterKind::ButtLp2 { wc: TAU * p_num(c, "fc", project, case)?.max(1e-9) },
                    "Butterworth HP 2nd" => FilterKind::ButtHp2 { wc: TAU * p_num(c, "fc", project, case)?.max(1e-9) },
                    "Bandpass 2nd" => FilterKind::Bp2 {
                        wc: TAU * p_num(c, "fc", project, case)?.max(1e-9),
                        q: p_num(c, "q", project, case)?.max(1e-6),
                    },
                    "Notch 2nd" => FilterKind::Notch2 {
                        wc: TAU * p_num(c, "fc", project, case)?.max(1e-9),
                        q: p_num(c, "q", project, case)?.max(1e-6),
                    },
                    "Lead-Lag" => FilterKind::LeadLag {
                        tau1: p_num(c, "tau1", project, case)?.max(0.0),
                        tau2: p_num(c, "tau2", project, case)?.max(0.0),
                    },
                    other => return Err(ctx(format!("unknown filter_type '{other}'"))),
                };
                (
                    BlockImpl::Filter(FilterState {
                        kind,
                        gain,
                        y0,
                        initialized: false,
                        u1: 0.0,
                        u2: 0.0,
                        y1: y0,
                        y2: y0,
                    }),
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![y0],
                )
            }
            "ctl_state_space" => {
                let a = parse_matrix(&p_text(c, "a_mat", project, case)).map_err(ctx)?;
                let b = parse_matrix(&p_text(c, "b_mat", project, case)).map_err(ctx)?;
                let cm = parse_matrix(&p_text(c, "c_mat", project, case)).map_err(ctx)?;
                let d = parse_matrix(&p_text(c, "d_mat", project, case)).map_err(ctx)?;
                let nx = a.len();
                if nx > 0 && a[0].len() != nx {
                    return Err(ctx(format!("A must be square, got {}×{}", nx, a[0].len())));
                }
                if !b.is_empty() && b.len() != nx {
                    return Err(ctx(format!("B has {} row(s), expected {nx}", b.len())));
                }
                if !cm.is_empty() && cm[0].len() != nx {
                    return Err(ctx(format!("C has {} column(s), expected {nx}", cm[0].len())));
                }
                let mut x0 = parse_f64_list(&p_text(c, "x0", project, case)).map_err(ctx)?;
                x0.resize(nx, 0.0);
                let trapezoidal = p_text(c, "method", project, case) == "Trapezoidal";
                let ny = cm.len().max(d.len()).clamp(1, 4);
                let mut ch = Vec::with_capacity(ny);
                let mut onames = Vec::with_capacity(ny);
                for k in 0..ny {
                    let pn = format!("out{}", k + 1);
                    ch.push((pn.clone(), String::new()));
                    onames.push(pn);
                }
                (
                    BlockImpl::StateSpace(StateSpaceState {
                        a,
                        b,
                        c: cm,
                        d,
                        x0: x0.clone(),
                        x: x0,
                        u_prev: vec![],
                        u_now: vec![],
                        u_mid: vec![],
                        k1: vec![],
                        k2: vec![],
                        k3: vec![],
                        k4: vec![],
                        x_tmp: vec![],
                        y_buf: vec![0.0; ny],
                        trapezoidal,
                        initialized: false,
                    }),
                    ch,
                    onames,
                    vec![0.0; ny],
                )
            }
            "ctl_fmu" => {
                let blk = crate::fmu_import::FmuBlock::new(
                    &p_text(c, "fmu", project, case),
                    &c.name,
                    &p_text(c, "in_vars", project, case),
                    &p_text(c, "out_vars", project, case),
                    &p_text(c, "start_values", project, case),
                    p_num(c, "step", project, case)?,
                    p_num(c, "tol", project, case)?,
                )
                .map_err(ctx)?;
                let n_out = blk.out_names.len();
                let mut ch = Vec::with_capacity(n_out);
                let mut onames = Vec::with_capacity(n_out);
                for k in 0..n_out {
                    let pn = format!("out{}", k + 1);
                    ch.push((pn.clone(), blk.out_units[k].clone()));
                    onames.push(pn);
                }
                (BlockImpl::Fmu(blk), ch, onames, vec![0.0; n_out])
            }
            "ctl_rom" => {
                let (probes, with_std) = (p_text(c, "probes", project, case), p_bool(c, "with_std", project, case));
                let blk = if p_text(c, "source", project, case) == crate::rom::couple::SOURCES[1] {
                    crate::rom::block::RomBlock::load_embedded(&p_text(c, "rom_data", project, case), &probes, with_std)
                } else {
                    crate::rom::block::RomBlock::load(&p_text(c, "rom", project, case), &probes, with_std)
                }
                .map_err(ctx)?;
                let n_out = blk.out_names.len();
                let mut ch = Vec::with_capacity(n_out);
                let mut onames = Vec::with_capacity(n_out);
                for k in 0..n_out {
                    let pn = format!("out{}", k + 1);
                    ch.push((pn.clone(), blk.out_units[k].clone()));
                    onames.push(pn);
                }
                (BlockImpl::Rom(blk), ch, onames, vec![0.0; n_out])
            }
            "ctl_wasm" => {
                let limits = crate::usercode::Limits { fuel_per_call: p_num(c, "fuel", project, case)?.max(1.0) as u64, ..Default::default() };
                let n_in = p_num(c, "n_in", project, case)?.round().max(0.0) as usize;
                let n_out = p_num(c, "n_out", project, case)?.round().max(1.0) as usize;
                let blk = crate::usercode::CtlWasmBlock::new(&p_text(c, "module", project, case), &p_text(c, "params", project, case), n_in, n_out, &limits).map_err(ctx)?;
                let mut ch = Vec::with_capacity(blk.n_out);
                let mut onames = Vec::with_capacity(blk.n_out);
                for k in 0..blk.n_out {
                    let pn = format!("out{}", k + 1);
                    ch.push((pn.clone(), String::new()));
                    onames.push(pn);
                }
                let n_out_actual = onames.len();
                (BlockImpl::Wasm(blk), ch, onames, vec![0.0; n_out_actual])
            }
            "ctl_onnx" => {
                let n_in_raw = p_num(c, "n_in", project, case)?.round() as i64;
                let n_out_raw = p_num(c, "n_out", project, case)?.round() as i64;
                if !(1..=CTL_ONNX_PORTS as i64).contains(&n_in_raw) {
                    return Err(ctx(format!("n_in ({n_in_raw}) must be between 1 and {CTL_ONNX_PORTS}")));
                }
                if !(1..=CTL_ONNX_PORTS as i64).contains(&n_out_raw) {
                    return Err(ctx(format!("n_out ({n_out_raw}) must be between 1 and {CTL_ONNX_PORTS}")));
                }
                let (n_in, n_out) = (n_in_raw as usize, n_out_raw as usize);
                let rate = p_num(c, "rate", project, case)?;
                if !rate.is_finite() || rate < 0.0 {
                    return Err(ctx(format!("rate ({rate}) must be finite and >= 0 Hz")));
                }
                let delay_raw = p_num(c, "delay_steps", project, case)?.round() as i64;
                if delay_raw < 0 {
                    return Err(ctx(format!("delay_steps ({delay_raw}) must be >= 0")));
                }
                let delay_steps = delay_raw as usize;
                let action_scale = p_num(c, "action_scale", project, case)?;
                if !action_scale.is_finite() {
                    return Err(ctx("action_scale must be finite".into()));
                }
                let action_min = p_num(c, "action_min", project, case)?;
                let action_max = p_num(c, "action_max", project, case)?;
                if action_max < action_min {
                    return Err(ctx(format!("action_max ({action_max}) is below action_min ({action_min})")));
                }

                let model_path = p_text(c, "model_path", project, case);
                let weights_json = p_text(c, "weights_json", project, case);
                let session = if !model_path.trim().is_empty() {
                    let resolved = resolve_onnx_path(&model_path).map_err(ctx)?;
                    crate::opt::onnx_npu::OnnxModelSession::load_file(&resolved).map_err(ctx)?
                } else if !weights_json.trim().is_empty() {
                    crate::opt::onnx_npu::OnnxModelSession::load_json_str(&weights_json).map_err(ctx)?
                } else {
                    return Err(ctx("no policy model: set 'model_path' (.onnx / .json) or inline 'weights_json'".into()));
                };

                if let Some(md) = session.input_dim()
                    && md != n_in
                {
                    return Err(ctx(format!("model expects {md} inputs, but n_in is {n_in}")));
                }
                if let Some(mo) = session.output_dim()
                    && mo < n_out
                {
                    return Err(ctx(format!("model produces {mo} outputs, but n_out is {n_out}")));
                }

                let dt_policy = if rate > 0.0 { 1.0 / rate } else { 0.0 };
                let delay_buf = VecDeque::from(vec![vec![0.0; n_out]; delay_steps]);
                let blk = OnnxPolicyBlock {
                    session,
                    n_in,
                    n_out,
                    dt_policy,
                    action_scale,
                    action_min,
                    action_max,
                    delay_steps,
                    delay_buf,
                    held_out: vec![0.0; n_out],
                    raw_buf: Vec::with_capacity(n_out),
                    act_buf: Vec::with_capacity(n_out),
                    next_eval_t: 0.0,
                    last_eval_t: None,
                    initialized: false,
                    error: Arc::new(Mutex::new(None)),
                };
                let mut ch = Vec::with_capacity(n_out);
                let mut onames = Vec::with_capacity(n_out);
                for k in 0..n_out {
                    let pn = format!("out{}", k + 1);
                    ch.push((pn.clone(), String::new()));
                    onames.push(pn);
                }
                (BlockImpl::Onnx(blk), ch, onames, vec![0.0; n_out])
            }
            "ctl_delay" => {
                let tau = p_num(c, "tau", project, case)?.max(0.0);
                let y0 = p_num(c, "y0", project, case)?;
                (
                    BlockImpl::Delay(DelayState { tau, y0, buf: VecDeque::new() }),
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![y0],
                )
            }
            "ctl_rate_limit" => {
                let du_pos = p_num(c, "du_pos", project, case)?;
                let du_neg = p_num(c, "du_neg", project, case)?;
                if du_neg > du_pos {
                    return Err(ctx("du_neg exceeds du_pos".into()));
                }
                let y0 = p_num(c, "y0", project, case)?;
                (
                    BlockImpl::RateLimit {
                        du_pos,
                        du_neg,
                        y0,
                        y: y0,
                        init_from_input: p_bool(c, "init_from_input", project, case),
                        initialized: false,
                    },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![y0],
                )
            }
            "ctl_saturate" => {
                let u_min = p_num(c, "u_min", project, case)?;
                let u_max = p_num(c, "u_max", project, case)?;
                if u_max < u_min {
                    return Err(ctx("u_max is below u_min".into()));
                }
                let knee = p_num(c, "knee", project, case)?.max(0.0);
                (
                    BlockImpl::Saturate { u_min, u_max, knee },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![0.0],
                )
            }
            "ctl_relay" => {
                let on_thresh = p_num(c, "on_thresh", project, case)?;
                let off_thresh = p_num(c, "off_thresh", project, case)?;
                let v_on = p_num(c, "v_on", project, case)?;
                let v_off = p_num(c, "v_off", project, case)?;
                let on = p_bool(c, "init_on", project, case);
                let init_v = if on { v_on } else { v_off };
                (
                    BlockImpl::Relay { on_thresh, off_thresh, v_on, v_off, init_on: on, on },
                    vec![("out".into(), String::new()), ("state".into(), "-".into())],
                    vec!["out".into()],
                    vec![init_v],
                )
            }
            "ctl_switch" => (
                BlockImpl::Switch {
                    thresh: p_num(c, "thresh", project, case)?,
                    strict_gt: p_text(c, "mode", project, case) == ">",
                },
                vec![("out".into(), String::new())],
                vec!["out".into()],
                vec![0.0],
            ),
            "ctl_mux" => (
                BlockImpl::Mux {
                    mode: p_text(c, "mode", project, case),
                    w: [
                        p_num(c, "w1", project, case)?,
                        p_num(c, "w2", project, case)?,
                        p_num(c, "w3", project, case)?,
                        p_num(c, "w4", project, case)?,
                    ],
                    n_inputs: (p_num(c, "n_inputs", project, case)?.round() as usize).clamp(1, 4),
                },
                vec![("out".into(), String::new())],
                vec!["out".into()],
                vec![0.0],
            ),
            "ctl_lut1d" => {
                let table_name = p_text(c, "table", project, case).trim().to_string();
                let extrap = ExtrapMode::parse(&p_text(c, "extrap", project, case));
                let xs = parse_f64_list(&p_text(c, "inline_x", project, case)).map_err(ctx)?;
                let ys = parse_f64_list(&p_text(c, "inline_y", project, case)).map_err(ctx)?;
                let inline = if !xs.is_empty() && xs.len() == ys.len() {
                    Some(TableAsset::new_1d(c.name.clone(), xs, ys, extrap).map_err(ctx)?)
                } else {
                    None
                };
                (
                    BlockImpl::Lut1d { table_name, inline },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![0.0],
                )
            }
            "ctl_lut2d" => {
                let table_name = p_text(c, "table", project, case).trim().to_string();
                let extrap = ExtrapMode::parse(&p_text(c, "extrap", project, case));
                let xs = parse_f64_list(&p_text(c, "inline_x", project, case)).map_err(ctx)?;
                let ys = parse_f64_list(&p_text(c, "inline_y", project, case)).map_err(ctx)?;
                let zmat = parse_matrix(&p_text(c, "inline_z", project, case)).map_err(ctx)?;
                let zflat: Vec<f64> = zmat.into_iter().flatten().collect();
                let inline = if !xs.is_empty() && !ys.is_empty() && zflat.len() == xs.len() * ys.len() {
                    Some(TableAsset::new_2d(c.name.clone(), xs, ys, zflat, extrap).map_err(ctx)?)
                } else {
                    None
                };
                (
                    BlockImpl::Lut2d { table_name, inline },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![0.0],
                )
            }
            "ctl_lut3d" => {
                let table_name = p_text(c, "table", project, case).trim().to_string();
                let extrap = ExtrapMode::parse(&p_text(c, "extrap", project, case));
                let raw = p_text(c, "inline_json", project, case);
                let inline = if raw.trim().is_empty() {
                    None
                } else {
                    let mut t: TableAsset = serde_json::from_str(raw.trim()).map_err(|e| ctx(format!("invalid 3D table JSON: {e}")))?;
                    t.extrap = extrap;
                    Some(t)
                };
                (
                    BlockImpl::Lut3d { table_name, inline },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![0.0],
                )
            }
            "ctl_state_machine" => {
                let states = parse_fsm_states(&p_text(c, "states", project, case)).map_err(ctx)?;
                let init_name = p_text(c, "initial_state", project, case);
                let active = states.iter().position(|(n, _)| n == init_name.trim()).unwrap_or(0);
                let transitions = parse_fsm_transitions(&p_text(c, "transitions", project, case), &states).map_err(ctx)?;
                let min_dwell = p_num(c, "min_dwell", project, case)?.max(0.0);
                let init_val = states[active].1;
                (
                    BlockImpl::StateMachine {
                        states,
                        transitions,
                        init_active: active,
                        active,
                        enter_t: 0.0,
                        min_dwell,
                        transition_count: 0,
                        initialized: false,
                    },
                    vec![
                        ("out".into(), String::new()),
                        ("state_id".into(), "-".into()),
                        ("dwell_time".into(), "s".into()),
                        ("transitions".into(), "-".into()),
                    ],
                    vec!["out".into(), "state_id".into()],
                    vec![init_val, active as f64],
                )
            }
            "ctl_pid_gs" => {
                let sched_pts = parse_f64_list(&p_text(c, "sched_pts", project, case)).map_err(ctx)?;
                let kp_pts = parse_f64_list(&p_text(c, "kp_pts", project, case)).map_err(ctx)?;
                let ki_pts = parse_f64_list(&p_text(c, "ki_pts", project, case)).map_err(ctx)?;
                let kd_pts = parse_f64_list(&p_text(c, "kd_pts", project, case)).map_err(ctx)?;
                let u_min = p_num(c, "u_min", project, case)?;
                let u_max = p_num(c, "u_max", project, case)?;
                if u_max < u_min {
                    return Err(ctx("u_max is below u_min".into()));
                }
                let mut pid = GainScheduledPid::new(
                    sched_pts,
                    kp_pts,
                    ki_pts,
                    kd_pts,
                    p_num(c, "kd_tau", project, case)?,
                    p_num(c, "bias", project, case)?,
                    u_min,
                    u_max,
                    p_bool(c, "antiwindup", project, case),
                );
                pid.kp_table = p_text(c, "kp_table", project, case).trim().to_string();
                pid.ki_table = p_text(c, "ki_table", project, case).trim().to_string();
                pid.kd_table = p_text(c, "kd_table", project, case).trim().to_string();
                let init_u = pid.last_u;
                (
                    BlockImpl::PidGs(pid),
                    vec![
                        ("out".into(), String::new()),
                        ("kp_eff".into(), String::new()),
                        ("ki_eff".into(), String::new()),
                        ("kd_eff".into(), String::new()),
                    ],
                    vec!["out".into()],
                    vec![init_u],
                )
            }
            "ctl_dq0" => {
                let inverse = p_text(c, "mode", project, case) == DQ0_MODES[1];
                let power_invariant = p_text(c, "scaling", project, case) == DQ0_SCALES[1];
                (
                    BlockImpl::Dq0 { inverse, power_invariant },
                    vec![
                        ("out1".into(), String::new()),
                        ("out2".into(), String::new()),
                        ("out3".into(), String::new()),
                    ],
                    vec!["out1".into(), "out2".into(), "out3".into()],
                    vec![0.0; 3],
                )
            }
            "ctl_pll" => {
                let f_nom = p_num(c, "f_nom", project, case)?.max(1e-3);
                let f_min = p_num(c, "f_min", project, case)?.max(0.0);
                let f_max = p_num(c, "f_max", project, case)?.max(f_min + 1e-3);
                let theta0 = p_num(c, "theta0", project, case)?.rem_euclid(TAU);
                let pll = PllState {
                    w_nom: TAU * f_nom,
                    kp: p_num(c, "kp", project, case)?,
                    ki: p_num(c, "ki", project, case)?,
                    normalize: p_bool(c, "normalize", project, case),
                    v_min: p_num(c, "v_min", project, case)?.max(1e-9),
                    w_min: TAU * f_min,
                    w_max: TAU * f_max,
                    theta0,
                    theta: theta0,
                    omega: TAU * f_nom,
                    integ: 0.0,
                    vd: 0.0,
                    vq: 0.0,
                    initialized: false,
                };
                (
                    BlockImpl::Pll(pll),
                    vec![
                        ("theta".into(), "rad".into()),
                        ("omega".into(), "rad/s".into()),
                        ("freq".into(), "Hz".into()),
                        ("vd".into(), "V".into()),
                        ("vq".into(), "V".into()),
                    ],
                    vec!["theta".into(), "omega".into(), "freq".into(), "vd".into(), "vq".into()],
                    vec![theta0, TAU * f_nom, f_nom, 0.0, 0.0],
                )
            }
            "ctl_grid_fault" => {
                let has_wired_input = inputs.contains_key("va_in") && inputs.contains_key("vb_in") && inputs.contains_key("vc_in");
                (
                    BlockImpl::GridFault {
                        v_peak: p_num(c, "v_peak", project, case)?,
                        omega: TAU * p_num(c, "freq", project, case)?,
                        phase0: p_num(c, "phase0_deg", project, case)?.to_radians(),
                        t_fault: p_num(c, "t_fault", project, case)?,
                        t_clear: p_num(c, "t_clear", project, case)?,
                        v_rem: p_num(c, "v_rem", project, case)?,
                        v_neg: p_num(c, "v_neg", project, case)?,
                        phase_jump: p_num(c, "phase_jump_deg", project, case)?.to_radians(),
                        has_wired_input,
                    },
                    vec![
                        ("va".into(), "V".into()),
                        ("vb".into(), "V".into()),
                        ("vc".into(), "V".into()),
                        ("fault_active".into(), "-".into()),
                    ],
                    vec!["va".into(), "vb".into(), "vc".into(), "fault_active".into()],
                    vec![0.0; 4],
                )
            }
            "ctl_wireless_tx" => {
                let tag = p_text(c, "tag", project, case).trim().to_string();
                wireless_bus.entry(tag.clone()).or_insert(0.0);
                (BlockImpl::WirelessTx { tag }, vec![("tx".into(), String::new())], Vec::new(), Vec::new())
            }
            "ctl_wireless_rx" => {
                let tag = p_text(c, "tag", project, case).trim().to_string();
                let default_val = p_num(c, "default_val", project, case)?;
                wireless_bus.entry(tag.clone()).or_insert(default_val);
                (
                    BlockImpl::WirelessRx { tag, default_val },
                    vec![("out".into(), String::new())],
                    vec!["out".into()],
                    vec![default_val],
                )
            }
            "ctl_ik" => {
                let n_dof_raw = p_num(c, "n_dof", project, case)?.round() as i64;
                if !(1..=crate::robotics::MAX_DOF as i64).contains(&n_dof_raw) {
                    return Err(ctx(format!("n_dof ({n_dof_raw}) must be between 1 and {}", crate::robotics::MAX_DOF)));
                }
                let n_dof = n_dof_raw as usize;
                let preset = p_text(c, "preset", project, case);
                let chain_json = p_text(c, "chain_json", project, case);
                let chain = crate::robotics::SerialChain::from_preset_or_json(&preset, &chain_json, n_dof).map_err(ctx)?;
                let mut q0 = parse_q_vec(&p_text(c, "q0", project, case), n_dof).map_err(ctx)?;
                for (i, qv) in q0.iter_mut().enumerate() {
                    let j = &chain.joints[i];
                    *qv = qv.clamp(j.q_min, j.q_max);
                }
                let q_meas = parse_channel_specs(&p_text(c, "q_meas", project, case));
                if q_meas.len() > n_dof {
                    return Err(ctx(format!("q_meas specifies {} channels for {n_dof}-DOF chain", q_meas.len())));
                }
                let q_sensor_idx = q_meas.iter().map(|s| intern_sensor(s)).collect();
                let fk0 = chain.fk(&q0).map_err(ctx)?;
                let damping = p_num(c, "damping", project, case)?;
                let max_iters_raw = p_num(c, "max_iters", project, case)?.round() as i64;
                let tol = p_num(c, "tol", project, case)?;
                let posture_weight = p_num(c, "posture_weight", project, case)?;
                if !damping.is_finite() || damping < 0.0 || max_iters_raw < 1 || !tol.is_finite() || tol <= 0.0 || !posture_weight.is_finite() || posture_weight < 0.0 {
                    return Err(ctx("invalid IK numeric parameters (damping >= 0, max_iters >= 1, tol > 0, posture_weight >= 0)".into()));
                }
                let cfg = crate::robotics::IkConfig {
                    use_orientation: p_bool(c, "use_orientation", project, case),
                    damping,
                    max_iters: max_iters_raw as usize,
                    tol,
                    posture_weight,
                    rot_weight: 1.0,
                };
                let rotvec_mode = p_text(c, "rot_mode", project, case) == IK_ROT_MODES[1];
                let mut ch = Vec::with_capacity(n_dof + 2);
                let mut onames = Vec::with_capacity(crate::robotics::MAX_DOF);
                let mut ovals = Vec::with_capacity(crate::robotics::MAX_DOF);
                for k in 0..crate::robotics::MAX_DOF {
                    let pn = format!("out{}", k + 1);
                    let init_v = q0.get(k).copied().unwrap_or(0.0);
                    onames.push(pn.clone());
                    ovals.push(init_v);
                    if k < n_dof {
                        ch.push((pn, chain.joints[k].joint_type.unit().into()));
                    }
                }
                ch.push(("pos_err".into(), "m".into()));
                ch.push(("rot_err".into(), "rad".into()));
                let blk = RoboticsIkBlock {
                    chain,
                    cfg,
                    rotvec_mode,
                    q0: q0.clone(),
                    q_state: q0.clone(),
                    q_nom: q0,
                    q_sensor_idx,
                    default_pos: fk0.tcp_pos,
                    error: Arc::new(Mutex::new(None)),
                };
                (BlockImpl::RoboticsIk(blk), ch, onames, ovals)
            }
            "ctl_diff_ik" => {
                let n_dof_raw = p_num(c, "n_dof", project, case)?.round() as i64;
                if !(1..=crate::robotics::MAX_DOF as i64).contains(&n_dof_raw) {
                    return Err(ctx(format!("n_dof ({n_dof_raw}) must be between 1 and {}", crate::robotics::MAX_DOF)));
                }
                let n_dof = n_dof_raw as usize;
                let preset = p_text(c, "preset", project, case);
                let chain_json = p_text(c, "chain_json", project, case);
                let chain = crate::robotics::SerialChain::from_preset_or_json(&preset, &chain_json, n_dof).map_err(ctx)?;
                let mut q0 = parse_q_vec(&p_text(c, "q0", project, case), n_dof).map_err(ctx)?;
                for (i, qv) in q0.iter_mut().enumerate() {
                    let j = &chain.joints[i];
                    *qv = qv.clamp(j.q_min, j.q_max);
                }
                let q_meas = parse_channel_specs(&p_text(c, "q_meas", project, case));
                if q_meas.len() > n_dof {
                    return Err(ctx(format!("q_meas specifies {} channels for {n_dof}-DOF chain", q_meas.len())));
                }
                let q_sensor_idx = q_meas.iter().map(|s| intern_sensor(s)).collect();
                let damping = p_num(c, "damping", project, case)?;
                let null_gain = p_num(c, "posture_weight", project, case)?;
                if !damping.is_finite() || damping < 0.0 || !null_gain.is_finite() {
                    return Err(ctx("invalid differential IK parameters".into()));
                }
                let cfg = crate::robotics::DiffIkConfig {
                    use_orientation: p_bool(c, "use_orientation", project, case),
                    damping,
                    null_gain,
                    clamp_vel_limits: p_bool(c, "clamp_vel", project, case),
                };
                let mut ch = Vec::with_capacity(n_dof);
                let mut onames = Vec::with_capacity(crate::robotics::MAX_DOF);
                for k in 0..crate::robotics::MAX_DOF {
                    let pn = format!("out{}", k + 1);
                    onames.push(pn.clone());
                    if k < n_dof {
                        ch.push((pn, chain.joints[k].joint_type.vel_unit().into()));
                    }
                }
                let blk = RoboticsDiffIkBlock {
                    chain,
                    cfg,
                    q0: q0.clone(),
                    q_state: q0.clone(),
                    q_nom: q0,
                    q_sensor_idx,
                    last_qd: vec![0.0; n_dof],
                    initialized: false,
                    error: Arc::new(Mutex::new(None)),
                };
                (BlockImpl::RoboticsDiffIk(blk), ch, onames, vec![0.0; crate::robotics::MAX_DOF])
            }
            "ctl_osc" => {
                let n_dof_raw = p_num(c, "n_dof", project, case)?.round() as i64;
                if !(1..=crate::robotics::MAX_DOF as i64).contains(&n_dof_raw) {
                    return Err(ctx(format!("n_dof ({n_dof_raw}) must be between 1 and {}", crate::robotics::MAX_DOF)));
                }
                let n_dof = n_dof_raw as usize;
                let preset = p_text(c, "preset", project, case);
                let chain_json = p_text(c, "chain_json", project, case);
                let chain = crate::robotics::SerialChain::from_preset_or_json(&preset, &chain_json, n_dof).map_err(ctx)?;
                let q0 = parse_q_vec(&p_text(c, "q0", project, case), n_dof).map_err(ctx)?;
                let fk0 = chain.fk(&q0).map_err(ctx)?;
                let selection = parse_vec3_opt(&p_text(c, "selection", project, case), "selection", [1.0, 1.0, 1.0]).map_err(ctx)?;
                let default_pos = parse_vec3_opt(&p_text(c, "x_target", project, case), "x_target", fk0.tcp_pos).map_err(ctx)?;
                let r_target = parse_vec3_opt(&p_text(c, "r_target", project, case), "r_target", [0.0, 0.0, 0.0]).map_err(ctx)?;
                let default_force = parse_vec3_opt(&p_text(c, "f_target", project, case), "f_target", [0.0, 0.0, 0.0]).map_err(ctx)?;
                let q_meas = parse_channel_specs(&p_text(c, "q_meas", project, case));
                let qd_meas = parse_channel_specs(&p_text(c, "qd_meas", project, case));
                let f_meas = parse_channel_specs(&p_text(c, "f_meas", project, case));
                if q_meas.len() > n_dof || qd_meas.len() > n_dof || f_meas.len() > 3 {
                    return Err(ctx("q_meas / qd_meas / f_meas channel count exceeds dimension".into()));
                }
                let q_sensor_idx = q_meas.iter().map(|s| intern_sensor(s)).collect();
                let qd_sensor_idx = qd_meas.iter().map(|s| intern_sensor(s)).collect();
                let f_sensor_idx = f_meas.iter().map(|s| intern_sensor(s)).collect();
                let kp_pos = p_num(c, "kp_pos", project, case)?;
                let kd_pos = p_num(c, "kd_pos", project, case)?;
                let kp_rot = p_num(c, "kp_rot", project, case)?;
                let kd_rot = p_num(c, "kd_rot", project, case)?;
                let kp_force = p_num(c, "kp_force", project, case)?;
                let ki_force = p_num(c, "ki_force", project, case)?;
                let kd_vel_force = p_num(c, "kd_vel_force", project, case)?;
                let damping = p_num(c, "damping", project, case)?;
                let posture_kp = p_num(c, "posture_kp", project, case)?;
                let posture_kd = p_num(c, "posture_kd", project, case)?;
                let tau_limit = p_num(c, "tau_limit", project, case)?;
                if !tau_limit.is_finite() || tau_limit <= 0.0 || !damping.is_finite() || damping < 0.0 {
                    return Err(ctx("OSC tau_limit must be > 0 and damping >= 0".into()));
                }
                let cfg = crate::robotics::OscConfig {
                    selection,
                    use_orientation: p_bool(c, "use_orientation", project, case),
                    kp_pos: [kp_pos; 3],
                    kd_pos: [kd_pos; 3],
                    kp_rot: [kp_rot; 3],
                    kd_rot: [kd_rot; 3],
                    kp_force: [kp_force; 3],
                    ki_force: [ki_force; 3],
                    kd_vel_force: [kd_vel_force; 3],
                    damping,
                    posture_kp,
                    posture_kd,
                    compensate_coriolis: p_bool(c, "compensate_coriolis", project, case),
                    measured_is_reaction: p_bool(c, "measured_is_reaction", project, case),
                    force_integral_limit: 1e4,
                    tau_limit,
                };
                let mut ch = Vec::with_capacity(n_dof + 2);
                let mut onames = Vec::with_capacity(crate::robotics::MAX_DOF);
                for k in 0..crate::robotics::MAX_DOF {
                    let pn = format!("out{}", k + 1);
                    onames.push(pn.clone());
                    if k < n_dof {
                        ch.push((pn, chain.joints[k].joint_type.effort_unit().into()));
                    }
                }
                ch.push(("pos_err_norm".into(), "m".into()));
                ch.push(("force_err_norm".into(), "N".into()));
                let blk = RoboticsOscBlock {
                    chain,
                    cfg,
                    osc_state: crate::robotics::OscState::default(),
                    q0: q0.clone(),
                    q_buf: q0,
                    qd_buf: vec![0.0; n_dof],
                    default_pos,
                    default_rot: crate::robotics::euler_xyz_to_rot(r_target),
                    default_force,
                    q_sensor_idx,
                    qd_sensor_idx,
                    f_sensor_idx,
                    last_tau: vec![0.0; n_dof],
                    error: Arc::new(Mutex::new(None)),
                };
                (BlockImpl::RoboticsOsc(blk), ch, onames, vec![0.0; crate::robotics::MAX_DOF])
            }
            _ => continue,
        };

        let nch = channel_specs.len();
        node_kinds.push(c.kind.as_str());
        nodes.push(SignalNode {
            comp_id: c.id,
            comp_name: c.name.clone(),
            in_bindings: Vec::new(),
            out_names,
            init_out_vals: out_vals.clone(),
            out_vals,
            channel_specs,
            channel_vals: vec![0.0; nch],
            imp,
        });
    }
    if !ext.is_empty() && nodes.len() != comps.len() {
        return Err("control blocks: sensor signal wiring needs one node per block".into());
    }
    for (cid, spec) in &ext {
        let sensor_idx = intern_sensor(spec);
        node_kinds.push("ctl_sensor");
        nodes.push(SignalNode {
            comp_id: *cid,
            comp_name: spec.clone(),
            in_bindings: Vec::new(),
            out_names: vec!["out".to_string()],
            init_out_vals: vec![0.0],
            out_vals: vec![0.0],
            channel_specs: vec![],
            channel_vals: vec![],
            imp: BlockImpl::Sensor { sensor_idx, scale: 1.0, offset: 0.0, default_val: 0.0 },
        });
    }
    for (dac_id, dac_name, src_idx, src_port) in &dac_sinks {
        let target_spec = format!("{dac_name} | sig_in");
        let target_idx = intern_target(&target_spec);
        let in_bindings = nodes[*src_idx]
            .out_names
            .iter()
            .position(|p| p == src_port)
            .map(|slot| vec![(0, *src_idx, slot)])
            .unwrap_or_default();
        node_kinds.push("ctl_actuator");
        nodes.push(SignalNode {
            comp_id: *dac_id,
            comp_name: target_spec,
            in_bindings,
            out_names: vec![],
            init_out_vals: vec![],
            out_vals: vec![],
            channel_specs: vec![],
            channel_vals: vec![],
            imp: BlockImpl::Actuator {
                target_idx,
                scale: 1.0,
                offset: 0.0,
                u_min: -1e12,
                u_max: 1e12,
            },
        });
    }

    // Resolve wired inputs into pre-indexed (in_slot, src_node_idx, src_out_slot) bindings.
    for (dst, wired) in wired_inputs.iter().enumerate() {
        let port_list = block_in_ports(node_kinds[dst]);
        let mut bindings = Vec::with_capacity(wired.len());
        for (in_port, (src_idx, src_port)) in wired {
            if let Some(in_slot) = port_list.iter().position(|&p| p == in_port)
                && let Some(src_out_slot) = nodes[*src_idx].out_names.iter().position(|p| p == src_port)
            {
                bindings.push((in_slot, *src_idx, src_out_slot));
            }
        }
        nodes[dst].in_bindings = bindings;
    }

    // Build directed dependency graph (wired + wireless tag hops) for Kahn topological sort.
    let n = nodes.len();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];

    // Wired edges: source block -> consumer block (delay blocks break algebraic loops because
    // y(t) depends strictly on past u(t - tau) when tau > 0, so incoming edges to a positive-tau
    // delay do not create algebraic cycles).
    for (dst, node) in nodes.iter().enumerate() {
        let breaks_loop = matches!(&node.imp, BlockImpl::Delay(d) if d.tau > 0.0);
        if breaks_loop {
            continue;
        }
        for &(_, src, _) in &node.in_bindings {
            if src != dst && adj[src].insert(dst) {
                indeg[dst] += 1;
            }
        }
    }

    // Wireless edges: every WirelessTx(tag) -> every WirelessRx(tag)
    let mut tx_by_tag: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, node) in nodes.iter().enumerate() {
        if let BlockImpl::WirelessTx { tag } = &node.imp {
            tx_by_tag.entry(tag.as_str()).or_default().push(i);
        }
    }
    for (dst, node) in nodes.iter().enumerate() {
        if let BlockImpl::WirelessRx { tag, .. } = &node.imp
            && let Some(txs) = tx_by_tag.get(tag.as_str())
        {
            for &src in txs {
                if src != dst && adj[src].insert(dst) {
                    indeg[dst] += 1;
                }
            }
        }
    }

    // Deterministic Kahn topological sort (lowest node index first via BTreeSet).
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.insert(v);
            }
        }
    }

    // Any remaining nodes are part of an algebraic loop: append deterministically by comp_id
    // (back-edges read previous step's ZOH output without panicking).
    let mut loop_blocks = Vec::new();
    if order.len() < n {
        let placed: BTreeSet<usize> = order.iter().copied().collect();
        let mut rem: Vec<usize> = (0..n).filter(|i| !placed.contains(i)).collect();
        rem.sort_by_key(|&i| nodes[i].comp_id);
        for i in rem {
            loop_blocks.push(nodes[i].comp_name.clone());
            order.push(i);
        }
    }

    let scratch_sensor_vals = vec![None; sensor_specs.len()];
    let scratch_writes = Vec::with_capacity(actuator_targets.len());
    let init_wireless_bus = wireless_bus.clone();
    Ok(Some(SignalGraph {
        nodes,
        order,
        wireless_bus,
        init_wireless_bus,
        sensor_specs,
        actuator_targets,
        scratch_sensor_vals,
        scratch_writes,
        loop_blocks,
        warnings: Vec::new(),
    }))
}

impl SignalGraph {
    /// Channel metadata `(component, channel_name, unit)` in the exact order returned by [`SignalGraph::record_frame`].
    pub fn channels(&self) -> Vec<(String, String, String)> {
        let mut out = Vec::new();
        for n in &self.nodes {
            for (ch, unit) in &n.channel_specs {
                out.push((n.comp_name.clone(), ch.clone(), unit.clone()));
            }
        }
        out
    }

    /// Snapshot of all current block channel values aligned 1-to-1 with [`SignalGraph::channels`].
    pub fn record_frame(&self) -> Vec<f64> {
        let mut out = Vec::new();
        self.record_frame_into(&mut out);
        out
    }

    /// Writes all current block channel values into `out`, reusing `out`'s allocation.
    pub fn record_frame_into(&self, out: &mut Vec<f64>) {
        out.clear();
        for n in &self.nodes {
            out.extend_from_slice(&n.channel_vals);
        }
    }

    /// List of `'Component | channel'` specs required by all `ctl_sensor` and robotics feedback blocks in this graph.
    pub fn sensor_specs(&self) -> Vec<String> {
        self.sensor_specs.clone()
    }

    /// Borrowed slice of deduplicated `'Component | channel'` sensor specs indexed by `step_indexed`.
    pub fn sensor_specs_slice(&self) -> &[String] {
        &self.sensor_specs
    }

    /// List of `'Component | attribute'` targets driven by `ctl_actuator` blocks in this graph.
    pub fn actuator_targets(&self) -> Vec<String> {
        self.actuator_targets.clone()
    }

    /// Borrowed slice of deduplicated `'Component | attribute'` targets indexed by `step_indexed`.
    pub fn actuator_targets_slice(&self) -> &[String] {
        &self.actuator_targets
    }

    /// Run warnings raised since the last call (for the run log).
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }

    /// Errors the FMUs of `ctl_fmu` blocks reported since the last call (a block with an error holds its outputs).
    pub fn take_errors(&self) -> Vec<String> {
        self.nodes
            .iter()
            .filter_map(|n| match &n.imp {
                BlockImpl::Fmu(f) => f.take_error().map(|e| format!("{}: {e}", n.comp_name)),
                BlockImpl::Wasm(w) => w.take_error().map(|e| format!("{}: {e}", n.comp_name)),
                BlockImpl::Onnx(o) => o.take_error().map(|e| format!("{}: {e}", n.comp_name)),
                BlockImpl::RoboticsIk(b) => b.take_error().map(|e| format!("{}: {e}", n.comp_name)),
                BlockImpl::RoboticsDiffIk(b) => b.take_error().map(|e| format!("{}: {e}", n.comp_name)),
                BlockImpl::RoboticsOsc(b) => b.take_error().map(|e| format!("{}: {e}", n.comp_name)),
                _ => None,
            })
            .collect()
    }

    /// Current wireless signal bus contents (`tag -> value`).
    pub fn wireless_bus(&self) -> &BTreeMap<String, f64> {
        &self.wireless_bus
    }

    /// Latest value of output port `port` on component `comp`.
    pub fn output_of(&self, comp: &str, port: &str) -> Option<f64> {
        let node = self.nodes.iter().find(|n| n.comp_name == comp)?;
        let slot = node.out_names.iter().position(|p| p == port)?;
        node.out_vals.get(slot).copied()
    }

    /// Pre-resolves `(node_idx, out_slot)` for `comp` / `port` for O(1) lookup in [`Self::output_at_slot`].
    pub(crate) fn resolve_output_slot(&self, comp: &str, port: &str) -> Option<(usize, usize)> {
        let (node_idx, node) = self.nodes.iter().enumerate().find(|(_, n)| n.comp_name == comp)?;
        let slot = node.out_names.iter().position(|p| p == port)?;
        Some((node_idx, slot))
    }

    /// O(1) lookup of an output slot previously resolved with [`Self::resolve_output_slot`].
    #[inline]
    pub(crate) fn output_at_slot(&self, node_idx: usize, out_slot: usize) -> Option<f64> {
        self.nodes.get(node_idx)?.out_vals.get(out_slot).copied()
    }

    /// True if any algebraic loop (wired or wireless) was detected and broken with 1-step ZOH delay.
    pub fn has_algebraic_loop(&self) -> bool {
        !self.loop_blocks.is_empty()
    }

    /// Component names participating in algebraic loops.
    pub fn loop_blocks(&self) -> &[String] {
        &self.loop_blocks
    }

    /// Returns `true` if this graph contains external FMU or WASM blocks lacking in-place state reset.
    pub fn has_unresettable_blocks(&self) -> bool {
        self.nodes
            .iter()
            .any(|n| matches!(n.imp, BlockImpl::Fmu(_) | BlockImpl::Wasm(_)))
    }

    /// Resets all stateful control blocks, delay lines, robotics warm-starts, ONNX latency buffers,
    /// wireless bus values, and ZOH node outputs back to their `t = 0` initial state.
    pub fn reset_state(&mut self) {
        self.warnings.clear();
        for (tag, val) in self.wireless_bus.iter_mut() {
            if let Some(&init_v) = self.init_wireless_bus.get(tag) {
                *val = init_v;
            }
        }
        for node in &mut self.nodes {
            node.out_vals.copy_from_slice(&node.init_out_vals);
            node.channel_vals.fill(0.0);
            match &mut node.imp {
                BlockImpl::Math { warned, .. } => *warned = false,
                BlockImpl::Filter(fs) => {
                    fs.initialized = false;
                    fs.u1 = 0.0;
                    fs.u2 = 0.0;
                    fs.y1 = fs.y0;
                    fs.y2 = fs.y0;
                }
                BlockImpl::StateSpace(ss) => ss.reset(),
                BlockImpl::Rom(rb) => rb.reset(),
                BlockImpl::Onnx(ob) => ob.reset(),
                BlockImpl::Delay(ds) => ds.buf.clear(),
                BlockImpl::RateLimit { y0, y, initialized, .. } => {
                    *y = *y0;
                    *initialized = false;
                }
                BlockImpl::Relay { init_on, on, .. } => *on = *init_on,
                BlockImpl::StateMachine {
                    init_active,
                    active,
                    enter_t,
                    transition_count,
                    initialized,
                    ..
                } => {
                    *active = *init_active;
                    *enter_t = 0.0;
                    *transition_count = 0;
                    *initialized = false;
                }
                BlockImpl::PidGs(pid) => pid.reset(),
                BlockImpl::Pll(pll) => pll.reset(),
                BlockImpl::RoboticsIk(blk) => blk.reset(),
                BlockImpl::RoboticsDiffIk(blk) => blk.reset(),
                BlockImpl::RoboticsOsc(blk) => blk.reset(),
                BlockImpl::Sensor { .. }
                | BlockImpl::Actuator { .. }
                | BlockImpl::Gain { .. }
                | BlockImpl::Sum { .. }
                | BlockImpl::Fmu(_)
                | BlockImpl::Wasm(_)
                | BlockImpl::Saturate { .. }
                | BlockImpl::Switch { .. }
                | BlockImpl::Mux { .. }
                | BlockImpl::Lut1d { .. }
                | BlockImpl::Lut2d { .. }
                | BlockImpl::Lut3d { .. }
                | BlockImpl::Dq0 { .. }
                | BlockImpl::GridFault { .. }
                | BlockImpl::WirelessTx { .. }
                | BlockImpl::WirelessRx { .. } => {}
            }
        }
    }

    /// Evaluates every block in topological order using pre-indexed sensor values (aligned with
    /// [`Self::sensor_specs_slice`]) and pushes `(actuator_target_idx, command)` into `out_writes`
    /// with zero heap allocations.
    pub fn step_indexed(
        &mut self,
        t: f64,
        dt: f64,
        sensor_vals: &[Option<f64>],
        tables: &BTreeMap<String, TableAsset>,
        out_writes: &mut Vec<(usize, f64)>,
    ) {
        out_writes.clear();
        let SignalGraph {
            nodes,
            order,
            wireless_bus,
            warnings,
            ..
        } = self;

        for &idx in order.iter() {
            // Read wired inputs for this block into stack slots (previous-step ZOH on back-edges).
            let mut in_buf = [0.0f64; 16];
            let mut in_present = [false; 16];
            for &(in_slot, src_idx, src_out_slot) in &nodes[idx].in_bindings {
                in_buf[in_slot] = nodes[src_idx].out_vals[src_out_slot];
                in_present[in_slot] = true;
            }

            let node = &mut nodes[idx];
            match &mut node.imp {
                BlockImpl::Sensor { sensor_idx, scale, offset, default_val, .. } => {
                    let raw = sensor_idx
                        .and_then(|si| sensor_vals.get(si).copied().flatten())
                        .unwrap_or(*default_val);
                    let y = *scale * raw + *offset;
                    node.out_vals[0] = y;
                    if !node.channel_vals.is_empty() {
                        node.channel_vals[0] = y;
                    }
                }
                BlockImpl::Actuator { target_idx, scale, offset, u_min, u_max, .. } => {
                    let y = (*scale * in_buf[0] + *offset).clamp(*u_min, *u_max);
                    if let Some(t_idx) = *target_idx {
                        out_writes.push((t_idx, y));
                    }
                    if !node.channel_vals.is_empty() {
                        node.channel_vals[0] = y;
                    }
                }
                BlockImpl::Gain { gain, bias } => {
                    let y = *gain * in_buf[0] + *bias;
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Sum { s, bias } => {
                    let y = s[0] * in_buf[0] + s[1] * in_buf[1] + s[2] * in_buf[2] + *bias;
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Math { op, custom, eps, warned } => {
                    let u1 = in_buf[0];
                    let u2 = in_buf[1];
                    let y = match op.as_str() {
                        "Multiply" => u1 * u2,
                        "Divide" => {
                            let d = if u2.abs() < *eps {
                                if u2 < 0.0 { -*eps } else { *eps }
                            } else {
                                u2
                            };
                            u1 / d
                        }
                        "Abs" => u1.abs(),
                        "Sqrt" => u1.max(0.0).sqrt(),
                        "Sin" => u1.sin(),
                        "Cos" => u1.cos(),
                        "Exp" => u1.clamp(-700.0, 700.0).exp(),
                        "Ln" => u1.max(*eps).ln(),
                        "Pow" => u1.powf(u2),
                        "Min" => u1.min(u2),
                        "Max" => u1.max(u2),
                        "Hypot" => u1.hypot(u2),
                        "CustomExpr" => match custom.as_ref().map(|ce| ce.eval(u1, u2, t)) {
                            Some(Ok(v)) => v,
                            Some(Err(why)) => {
                                if !*warned {
                                    *warned = true;
                                    warnings.push(format!("{}: the custom expression is not finite at t = {t:.4} s ({why}): the output is 0 for such samples", node.comp_name));
                                }
                                0.0
                            }
                            None => 0.0,
                        },
                        _ => u1,
                    };
                    let y = if y.is_finite() { y } else { 0.0 };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Filter(fs) => {
                    let y = fs.step(in_buf[0], dt);
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::StateSpace(ss) => {
                    let ys = ss.step_into(&in_buf[..4], dt);
                    for k in 0..node.channel_vals.len() {
                        let yk = ys.get(k).copied().unwrap_or(0.0);
                        node.out_vals[k] = yk;
                        node.channel_vals[k] = yk;
                    }
                }
                BlockImpl::Fmu(fb) => {
                    let ys = fb.step(dt, &in_buf[..fb.in_names.len()]);
                    for (k, &y) in ys.iter().enumerate().take(node.out_vals.len()) {
                        node.out_vals[k] = y;
                        node.channel_vals[k] = y;
                    }
                }
                BlockImpl::Rom(rb) => {
                    let ys = rb.step(dt, &in_buf[..rb.n_in]);
                    for (k, &y) in ys.iter().enumerate().take(node.out_vals.len()) {
                        node.out_vals[k] = y;
                        node.channel_vals[k] = y;
                    }
                }
                BlockImpl::Wasm(wb) => {
                    let ys = wb.step(t, dt, &in_buf[..wb.n_in]);
                    for (k, &y) in ys.iter().enumerate().take(node.out_vals.len()) {
                        node.out_vals[k] = y;
                        node.channel_vals[k] = y;
                    }
                }
                BlockImpl::Onnx(ob) => {
                    let n_in = ob.n_in;
                    let n_out = ob.n_out;
                    ob.step_into(t, &in_buf[..n_in], &mut node.out_vals[..n_out]);
                    node.channel_vals[..n_out].copy_from_slice(&node.out_vals[..n_out]);
                }
                BlockImpl::Delay(ds) => {
                    let y = ds.step(t, in_buf[0]);
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::RateLimit { du_pos, du_neg, y, init_from_input, initialized, .. } => {
                    let u = in_buf[0];
                    if !*initialized {
                        *initialized = true;
                        if *init_from_input {
                            *y = u;
                        }
                    } else if dt > 0.0 {
                        let lo = *y + *du_neg * dt;
                        let hi = *y + *du_pos * dt;
                        *y = u.clamp(lo, hi);
                    }
                    node.out_vals[0] = *y;
                    node.channel_vals[0] = *y;
                }
                BlockImpl::Saturate { u_min, u_max, knee } => {
                    let y = smooth_saturate(in_buf[0], *u_min, *u_max, *knee);
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Relay { on_thresh, off_thresh, v_on, v_off, on, .. } => {
                    let u = in_buf[0];
                    if !*on && u >= *on_thresh {
                        *on = true;
                    } else if *on && u <= *off_thresh {
                        *on = false;
                    }
                    let y = if *on { *v_on } else { *v_off };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                    node.channel_vals[1] = if *on { 1.0 } else { 0.0 };
                }
                BlockImpl::Switch { thresh, strict_gt } => {
                    let sel = in_buf[2];
                    let hi = if *strict_gt { sel > *thresh } else { sel >= *thresh };
                    let y = if hi { in_buf[0] } else { in_buf[1] };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Mux { mode, w, n_inputs } => {
                    let cnt = (*n_inputs).clamp(1, 4);
                    let y = match mode.as_str() {
                        "Indexed select" => {
                            let i = (in_buf[4].round() as isize - 1).clamp(0, (cnt - 1) as isize) as usize;
                            in_buf[i]
                        }
                        "Average" => in_buf[..cnt].iter().sum::<f64>() / cnt as f64,
                        "Min" => in_buf[..cnt].iter().copied().fold(f64::INFINITY, f64::min),
                        "Max" => in_buf[..cnt].iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        _ => w[0] * in_buf[0] + w[1] * in_buf[1] + w[2] * in_buf[2] + w[3] * in_buf[3],
                    };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Lut1d { table_name, inline } => {
                    let u1 = in_buf[0];
                    let y = if !table_name.is_empty() {
                        tables.get(table_name.as_str()).or(inline.as_ref()).map(|tb| tb.eval_1d(u1)).unwrap_or(0.0)
                    } else {
                        inline.as_ref().map(|tb| tb.eval_1d(u1)).unwrap_or(0.0)
                    };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Lut2d { table_name, inline } => {
                    let (u1, u2) = (in_buf[0], in_buf[1]);
                    let y = if !table_name.is_empty() {
                        tables.get(table_name.as_str()).or(inline.as_ref()).map(|tb| tb.eval_2d(u1, u2)).unwrap_or(0.0)
                    } else {
                        inline.as_ref().map(|tb| tb.eval_2d(u1, u2)).unwrap_or(0.0)
                    };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::Lut3d { table_name, inline } => {
                    let (u1, u2, u3) = (in_buf[0], in_buf[1], in_buf[2]);
                    let y = if !table_name.is_empty() {
                        tables.get(table_name.as_str()).or(inline.as_ref()).map(|tb| tb.eval_3d(u1, u2, u3)).unwrap_or(0.0)
                    } else {
                        inline.as_ref().map(|tb| tb.eval_3d(u1, u2, u3)).unwrap_or(0.0)
                    };
                    node.out_vals[0] = y;
                    node.channel_vals[0] = y;
                }
                BlockImpl::StateMachine {
                    states,
                    transitions,
                    active,
                    enter_t,
                    min_dwell,
                    transition_count,
                    initialized,
                    ..
                } => {
                    if !*initialized {
                        *initialized = true;
                        *enter_t = t;
                    }
                    let dwell = (t - *enter_t).max(0.0);
                    let (u1, u2, u3) = (in_buf[0], in_buf[1], in_buf[2]);
                    if dwell + 1e-12 >= *min_dwell {
                        for tr in transitions.iter() {
                            if tr.from == *active && tr.guards.iter().all(|g| eval_guard(g, u1, u2, u3, dwell, t)) {
                                *active = tr.to;
                                *enter_t = t;
                                *transition_count += 1;
                                break;
                            }
                        }
                    }
                    let val = states[*active].1;
                    let sid = *active as f64;
                    let dwell_now = (t - *enter_t).max(0.0);
                    node.out_vals[0] = val;
                    node.out_vals[1] = sid;
                    node.channel_vals[0] = val;
                    node.channel_vals[1] = sid;
                    node.channel_vals[2] = dwell_now;
                    node.channel_vals[3] = *transition_count as f64;
                }
                BlockImpl::PidGs(pid) => {
                    let u = pid.step(in_buf[0], in_buf[1], in_buf[2], dt, tables);
                    let (kp, ki, kd) = pid.last_gains();
                    node.out_vals[0] = u;
                    node.channel_vals[0] = u;
                    node.channel_vals[1] = kp;
                    node.channel_vals[2] = ki;
                    node.channel_vals[3] = kd;
                }
                BlockImpl::Dq0 { inverse, power_invariant } => {
                    let y = if *inverse {
                        clarke_park_dq0_to_abc(in_buf[0], in_buf[1], in_buf[2], in_buf[3], *power_invariant)
                    } else {
                        clarke_park_abc_to_dq0(in_buf[0], in_buf[1], in_buf[2], in_buf[3], *power_invariant)
                    };
                    node.out_vals[..3].copy_from_slice(&y);
                    node.channel_vals[..3].copy_from_slice(&y);
                }
                BlockImpl::Pll(pll) => {
                    let out = pll.step(in_buf[0], in_buf[1], in_buf[2], dt);
                    node.out_vals[..5].copy_from_slice(&out);
                    node.channel_vals[..5].copy_from_slice(&out);
                }
                BlockImpl::GridFault {
                    v_peak,
                    omega,
                    phase0,
                    t_fault,
                    t_clear,
                    v_rem,
                    v_neg,
                    phase_jump,
                    has_wired_input,
                } => {
                    let active = t >= *t_fault && t <= *t_clear;
                    let shift = 2.0 * PI / 3.0;
                    let [va, vb, vc] = if *has_wired_input {
                        let [ia, ib, ic] = [in_buf[0], in_buf[1], in_buf[2]];
                        if !active {
                            [ia, ib, ic]
                        } else {
                            let th = *omega * t + *phase0;
                            let [vd, vq, v0] = clarke_park_abc_to_dq0(ia, ib, ic, th, false);
                            let pos = clarke_park_dq0_to_abc(*v_rem * vd, *v_rem * vq, v0, th + *phase_jump, false);
                            let mag = vd.hypot(vq);
                            let neg = [
                                *v_neg * mag * th.cos(),
                                *v_neg * mag * (th + shift).cos(),
                                *v_neg * mag * (th - shift).cos(),
                            ];
                            [pos[0] + neg[0], pos[1] + neg[1], pos[2] + neg[2]]
                        }
                    } else {
                        let th = *omega * t + *phase0;
                        let (rem, neg, pj) = if active { (*v_rem, *v_neg, *phase_jump) } else { (1.0, 0.0, 0.0) };
                        let th_p = th + pj;
                        [
                            *v_peak * (rem * th_p.cos() + neg * th.cos()),
                            *v_peak * (rem * (th_p - shift).cos() + neg * (th + shift).cos()),
                            *v_peak * (rem * (th_p + shift).cos() + neg * (th - shift).cos()),
                        ]
                    };
                    let fflag = if active { 1.0 } else { 0.0 };
                    let vals = [va, vb, vc, fflag];
                    node.out_vals[..4].copy_from_slice(&vals);
                    node.channel_vals[..4].copy_from_slice(&vals);
                }
                BlockImpl::WirelessTx { tag } => {
                    let v = in_buf[0];
                    if let Some(slot) = wireless_bus.get_mut(tag.as_str()) {
                        *slot = v;
                    } else {
                        wireless_bus.insert(tag.clone(), v);
                    }
                    node.channel_vals[0] = v;
                }
                BlockImpl::WirelessRx { tag, default_val } => {
                    let v = wireless_bus.get(tag.as_str()).copied().unwrap_or(*default_val);
                    node.out_vals[0] = v;
                    node.channel_vals[0] = v;
                }
                BlockImpl::RoboticsIk(blk) => {
                    let in_6: [f64; 6] = [in_buf[0], in_buf[1], in_buf[2], in_buf[3], in_buf[4], in_buf[5]];
                    let pres_6: [bool; 6] = [in_present[0], in_present[1], in_present[2], in_present[3], in_present[4], in_present[5]];
                    let (q_out, pe, re) = blk.step_into(&in_6, &pres_6, sensor_vals);
                    let n_dof = q_out.len();
                    node.out_vals[..n_dof].copy_from_slice(q_out);
                    node.out_vals[n_dof..crate::robotics::MAX_DOF].fill(0.0);
                    node.channel_vals[..n_dof].copy_from_slice(q_out);
                    node.channel_vals[n_dof] = pe;
                    node.channel_vals[n_dof + 1] = re;
                }
                BlockImpl::RoboticsDiffIk(blk) => {
                    let twist = [in_buf[0], in_buf[1], in_buf[2], in_buf[3], in_buf[4], in_buf[5]];
                    let qd_out = blk.step_into(dt, &twist, sensor_vals);
                    let n_dof = qd_out.len();
                    node.out_vals[..n_dof].copy_from_slice(qd_out);
                    node.out_vals[n_dof..crate::robotics::MAX_DOF].fill(0.0);
                    node.channel_vals[..n_dof].copy_from_slice(qd_out);
                }
                BlockImpl::RoboticsOsc(blk) => {
                    let in_7: [f64; 7] = [in_buf[0], in_buf[1], in_buf[2], in_buf[3], in_buf[4], in_buf[5], in_buf[6]];
                    let pres_7: [bool; 7] = [in_present[0], in_present[1], in_present[2], in_present[3], in_present[4], in_present[5], in_present[6]];
                    let (tau_out, pe, fe) = blk.step_into(dt, &in_7, &pres_7, sensor_vals);
                    let n_dof = tau_out.len();
                    node.out_vals[..n_dof].copy_from_slice(tau_out);
                    node.out_vals[n_dof..crate::robotics::MAX_DOF].fill(0.0);
                    node.channel_vals[..n_dof].copy_from_slice(tau_out);
                    node.channel_vals[n_dof] = pe;
                    node.channel_vals[n_dof + 1] = fe;
                }
            }
        }
    }

    /// Evaluates every block in topological order at simulation time `t` [s] with step size `dt` [s],
    /// returning actuator writes (`target_spec -> command_value`).
    pub fn step(
        &mut self,
        t: f64,
        dt: f64,
        sensor_reads: &BTreeMap<String, f64>,
        tables: &BTreeMap<String, TableAsset>,
    ) -> BTreeMap<String, f64> {
        self.scratch_sensor_vals.resize(self.sensor_specs.len(), None);
        for (i, spec) in self.sensor_specs.iter().enumerate() {
            self.scratch_sensor_vals[i] = sensor_reads.get(spec.as_str()).copied();
        }
        let mut writes = std::mem::take(&mut self.scratch_writes);
        let mut svals = std::mem::take(&mut self.scratch_sensor_vals);
        self.step_indexed(t, dt, &svals, tables, &mut writes);
        let mut actuator_writes = BTreeMap::new();
        for &(t_idx, y) in &writes {
            actuator_writes.insert(self.actuator_targets[t_idx].clone(), y);
        }
        svals.fill(None);
        self.scratch_sensor_vals = svals;
        self.scratch_writes = writes;
        actuator_writes
    }
}

/// Hard clamp (`knee <= 0`) or C¹-smooth hyperbolic-tangent saturation (`knee > 0`) on `[u_min, u_max]`.
pub fn smooth_saturate(u: f64, u_min: f64, u_max: f64, knee: f64) -> f64 {
    if knee <= 0.0 || u_max <= u_min {
        return u.clamp(u_min, u_max);
    }
    let mid = 0.5 * (u_min + u_max);
    let half = 0.5 * (u_max - u_min);
    let r = knee.min(half);
    let h_lin = (half - r).max(0.0);
    let d = u - mid;
    if d.abs() <= h_lin {
        u
    } else {
        mid + d.signum() * (h_lin + r * ((d.abs() - h_lin) / r).tanh())
    }
}

fn split_spec(s: &str) -> Option<(String, String)> {
    let (a, b) = s.split_once('|')?;
    let (a, b) = (a.trim(), b.trim());
    (!a.is_empty() && !b.is_empty()).then(|| (a.to_string(), b.to_string()))
}

fn choice_of_comp(comp: &Component, key: &str) -> String {
    match comp.params.get(key) {
        Some(Value::Choice(s)) => s.clone(),
        _ => crate::library::def(&comp.kind)
            .and_then(|d| d.param(key))
            .map(|p| p.default.display())
            .unwrap_or_default(),
    }
}

fn check_actuator_target(project: &Project, s: &str) -> Result<(), String> {
    if s.trim().is_empty() {
        return Ok(());
    }
    let (c, a) = split_spec(s).ok_or_else(|| format!("driven input '{s}' is not 'Component | attribute'"))?;
    let comp = project
        .components
        .iter()
        .find(|x| x.name == c)
        .ok_or_else(|| format!("driven input: no component '{c}'"))?;
    if !crate::control::TARGETS.iter().any(|(k, key, _)| *k == comp.kind && *key == a) {
        let list: Vec<String> = crate::control::TARGETS
            .iter()
            .map(|(k, key, d)| format!("{} | {key} ({d})", crate::library::def(k).map(|d| d.name).unwrap_or(k)))
            .collect();
        return Err(format!("driven input '{s}': attribute '{a}' of a {} cannot be driven; possible inputs: {}", comp.kind, list.join("; ")));
    }
    let refuse = |why: &str| Err(format!("driven input '{s}': {why}"));
    match comp.kind.as_str() {
        "motor_rot" | "motor_lin" if matches!(choice_of_comp(comp, "mode").as_str(), "Angle" | "Position") => {
            return refuse(&format!(
                "the {} is in {} control, whose set-point is a trajectory: choose Speed or {} control to drive it",
                comp.kind,
                choice_of_comp(comp, "mode"),
                if comp.kind == "motor_rot" { "Torque" } else { "Force" }
            ));
        }
        "gas_valve" if choice_of_comp(comp, "control") != crate::gas::defs::VALVE_CTRL[0] => {
            return refuse("the valve takes its opening from the crank angle; set 'Opening from' to Time function");
        }
        "gas_throttle" if choice_of_comp(comp, "control") != crate::gas::defs::THROTTLE_CTRL[0] => {
            return refuse("the throttle follows the ECU command; set 'Position from' to Position over time");
        }
        _ => {}
    }
    Ok(())
}

/// Validation checks for all E2 control blocks in `project`.
pub fn validate_blocks(project: &Project, out: &mut Vec<Issue>) {
    let defs_map: HashMap<&str, CompDef> = block_defs().into_iter().map(|d| (d.kind, d)).collect();
    // Detect multi-wire fan-in on any scalar signal input port (Domain::Signal && !owner).
    let mut fan_in: BTreeMap<(u32, String), Vec<String>> = BTreeMap::new();
    for conn in &project.connections {
        for (dst, src) in [(&conn.a, &conn.b), (&conn.b, &conn.a)] {
            let Some(dc) = project.comp(dst.comp) else { continue };
            if !is_block_kind(&dc.kind) {
                continue;
            }
            let is_in = defs_map
                .get(dc.kind.as_str())
                .and_then(|d| d.interface(&dst.interface))
                .is_some_and(|i| i.domain == Domain::Signal && !i.owner);
            if is_in {
                let src_label = match project.comp(src.comp) {
                    Some(sc) => format!("{}.{}", sc.name, src.interface),
                    None => format!("#{}.{}", src.comp, src.interface),
                };
                fan_in.entry((dst.comp, dst.interface.clone())).or_default().push(src_label);
            }
        }
    }
    for ((comp_id, iface), sources) in fan_in {
        if sources.len() > 1 {
            out.push(Issue {
                error: true,
                comp: Some(comp_id),
                conn: None,
                msg: format!(
                    "signal input '{iface}' has {} wires ({}): a scalar signal input accepts only one source (use a Signal Sum or Signal Mux to combine multiple signals)",
                    sources.len(),
                    sources.join(", ")
                ),
            });
        }
    }

    let mut tx_tags: BTreeSet<String> = BTreeSet::new();
    for c in project.components.iter().filter(|c| c.kind == "ctl_wireless_tx") {
        let tag = p_text(c, "tag", project, 0).trim().to_string();
        if tag.is_empty() {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "wireless transmitter tag cannot be empty".into() });
        } else {
            tx_tags.insert(tag);
        }
    }
    for c in project.components.iter().filter(|c| is_block_kind(&c.kind)) {
        match c.kind.as_str() {
            "ctl_sensor" => {
                let meas = p_text(c, "meas", project, 0);
                if meas.trim().is_empty() {
                    out.push(Issue {
                        error: false,
                        comp: Some(c.id),
                        conn: None,
                        msg: "no measured channel ('Component | channel'): the sensor outputs default_val".into(),
                    });
                } else if let Some((mc, _)) = split_spec(&meas) {
                    if !project.components.iter().any(|x| x.name == mc) {
                        out.push(Issue {
                            error: true,
                            comp: Some(c.id),
                            conn: None,
                            msg: format!("measured channel: no component '{mc}'"),
                        });
                    }
                } else {
                    out.push(Issue {
                        error: true,
                        comp: Some(c.id),
                        conn: None,
                        msg: format!("measured channel '{meas}' is not 'Component | channel'"),
                    });
                }
            }
            "ctl_actuator" => {
                if let (Ok(lo), Ok(hi)) = (p_num(c, "u_min", project, 0), p_num(c, "u_max", project, 0))
                    && hi < lo
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("u_max ({hi}) is below u_min ({lo})") });
                }
                let target = p_text(c, "target", project, 0);
                if target.trim().is_empty() {
                    out.push(Issue {
                        error: false,
                        comp: Some(c.id),
                        conn: None,
                        msg: "no driven input ('Component | attribute'): the actuator does nothing".into(),
                    });
                } else if let Err(e) = check_actuator_target(project, &target) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                } else if let Some(tgt_key) = split_spec(&target) {
                    let others: Vec<&str> = project
                        .components
                        .iter()
                        .filter(|x| {
                            x.id != c.id
                                && matches!(x.kind.as_str(), "ctl_pid" | "ctl_actuator")
                                && split_spec(&p_text(x, "target", project, 0)).as_ref() == Some(&tgt_key)
                        })
                        .map(|x| x.name.as_str())
                        .collect();
                    if !others.is_empty() {
                        out.push(Issue {
                            error: true,
                            comp: Some(c.id),
                            conn: None,
                            msg: format!(
                                "driven input '{}' is also driven by another controller or actuator ({}): one driver per input (remove or retarget one of them)",
                                target.trim(),
                                others.join(", ")
                            ),
                        });
                    }
                }
            }
            "ctl_wireless_rx" => {
                let tag = p_text(c, "tag", project, 0).trim().to_string();
                if tag.is_empty() {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "wireless receiver tag cannot be empty".into() });
                } else if !tx_tags.contains(&tag) {
                    out.push(Issue {
                        error: false,
                        comp: Some(c.id),
                        conn: None,
                        msg: format!("no Wireless Signal Transmitter publishes tag '{tag}': receiver will hold default_val"),
                    });
                }
            }
            "ctl_math" if p_text(c, "op", project, 0) == "CustomExpr" => {
                if let Err(e) = CustomExpr::compile(&p_text(c, "expr", project, 0), project, 0) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("custom expression: {e}") });
                }
            }
            "ctl_delay" => {
                if let Ok(tau) = p_num(c, "tau", project, 0)
                    && tau < 0.0
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "transport delay τ must be non-negative".into() });
                }
            }
            "ctl_saturate" | "ctl_pid_gs" => {
                if let (Ok(lo), Ok(hi)) = (p_num(c, "u_min", project, 0), p_num(c, "u_max", project, 0))
                    && hi < lo
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("u_max ({hi}) is below u_min ({lo})") });
                }
            }
            "ctl_rate_limit" => {
                if let (Ok(neg), Ok(pos)) = (p_num(c, "du_neg", project, 0), p_num(c, "du_pos", project, 0))
                    && neg > pos
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("du_neg ({neg}) exceeds du_pos ({pos})") });
                }
            }
            "ctl_fmu" => {
                let fmu = p_text(c, "fmu", project, 0);
                if fmu.trim().is_empty() {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "no FMU file: set 'FMU file' to an .fmu (FMI 2.0 / 3.0 Co-Simulation) or to 'builtin:lag1'".into() });
                } else if !fmu.trim().to_ascii_lowercase().starts_with("builtin:")
                    && let Err(e) = crate::fmu_import::resolve_fmu_path(&fmu)
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                }
                let n_in = crate::fmu_import::split_names(&p_text(c, "in_vars", project, 0)).len();
                let n_out = crate::fmu_import::split_names(&p_text(c, "out_vars", project, 0)).len();
                if n_in > crate::fmu_import::FMU_BLOCK_PORTS || n_out > crate::fmu_import::FMU_BLOCK_PORTS {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("at most {} input and {} output variables are supported", crate::fmu_import::FMU_BLOCK_PORTS, crate::fmu_import::FMU_BLOCK_PORTS) });
                }
            }
            "ctl_rom" if p_text(c, "source", project, 0) == crate::rom::couple::SOURCES[1] => {
                let probes = p_text(c, "probes", project, 0);
                if let Err(e) = crate::rom::block::RomBlock::load_embedded(&p_text(c, "rom_data", project, 0), &probes, p_bool(c, "with_std", project, 0)) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                }
            }
            "ctl_rom" => {
                let f = p_text(c, "rom", project, 0);
                if f.trim().is_empty() {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "no ROM file: set 'ROM file' to a .omprom written by the ROM tools".into() });
                } else if let Err(e) = crate::rom::block::resolve_rom_path(&f) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                }
            }
            "ctl_wasm" => {
                let m = p_text(c, "module", project, 0);
                if m.trim().is_empty() {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "no user-code module: set 'User-code module' to a .wasm / .wat file or 'builtin:pi'".into() });
                } else if let Err(e) = crate::usercode::UserModule::load(&m, &Default::default()) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e.to_string() });
                }
                if let Err(e) = crate::usercode::parse_params(&p_text(c, "params", project, 0)) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                }
            }
            "ctl_onnx" => {
                let n_in = p_num(c, "n_in", project, 0).ok().map(|v| v.round() as i64).unwrap_or(2);
                let n_out = p_num(c, "n_out", project, 0).ok().map(|v| v.round() as i64).unwrap_or(1);
                if !(1..=CTL_ONNX_PORTS as i64).contains(&n_in) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("n_in ({n_in}) must be between 1 and {CTL_ONNX_PORTS}") });
                }
                if !(1..=CTL_ONNX_PORTS as i64).contains(&n_out) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("n_out ({n_out}) must be between 1 and {CTL_ONNX_PORTS}") });
                }
                if let Ok(r) = p_num(c, "rate", project, 0)
                    && (!r.is_finite() || r < 0.0)
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("policy update rate ({r}) must be >= 0 Hz") });
                }
                if let Ok(d) = p_num(c, "delay_steps", project, 0)
                    && d.round() < 0.0
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "delay_steps must be >= 0".into() });
                }
                if let (Ok(lo), Ok(hi)) = (p_num(c, "action_min", project, 0), p_num(c, "action_max", project, 0))
                    && hi < lo
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("action_max ({hi}) is below action_min ({lo})") });
                }
                let mp = p_text(c, "model_path", project, 0);
                let wj = p_text(c, "weights_json", project, 0);
                let sess_res = if !mp.trim().is_empty() {
                    resolve_onnx_path(&mp).and_then(|p| crate::opt::onnx_npu::OnnxModelSession::load_file(&p))
                } else if !wj.trim().is_empty() {
                    crate::opt::onnx_npu::OnnxModelSession::load_json_str(&wj)
                } else {
                    Err("no policy model: set 'model_path' to a .onnx or .json file, or provide inline 'weights_json'".into())
                };
                match sess_res {
                    Err(e) => out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e }),
                    Ok(sess) => {
                        if let Some(md) = sess.input_dim()
                            && md as i64 != n_in
                        {
                            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("model expects {md} inputs, but n_in is {n_in}") });
                        }
                        if let Some(mo) = sess.output_dim()
                            && (mo as i64) < n_out
                        {
                            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("model produces {mo} outputs, but n_out is {n_out}") });
                        }
                    }
                }
            }
            "ctl_state_space" => {
                if let Err(e) = parse_matrix(&p_text(c, "a_mat", project, 0)) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("invalid A matrix: {e}") });
                }
            }
            "ctl_state_machine" => match parse_fsm_states(&p_text(c, "states", project, 0)) {
                Err(e) => out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e }),
                Ok(states) => {
                    if let Err(e) = parse_fsm_transitions(&p_text(c, "transitions", project, 0), &states) {
                        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                    }
                }
            },
            "ctl_ik" | "ctl_diff_ik" | "ctl_osc" => validate_robotics_block(c, project, out),
            _ => {}
        }
    }
}

fn validate_channel_list(
    c: &Component,
    key: &str,
    max_len: usize,
    project: &Project,
    out: &mut Vec<Issue>,
) {
    let specs = parse_channel_specs(&p_text(c, key, project, 0));
    if specs.len() > max_len {
        out.push(Issue {
            error: true,
            comp: Some(c.id),
            conn: None,
            msg: format!("{key} specifies {} channels, maximum allowed is {max_len}", specs.len()),
        });
    }
    for s in specs {
        if let Some((mc, _)) = split_spec(&s) {
            if !project.components.iter().any(|x| x.name == mc) {
                out.push(Issue {
                    error: true,
                    comp: Some(c.id),
                    conn: None,
                    msg: format!("{key}: no component '{mc}'"),
                });
            }
        } else {
            out.push(Issue {
                error: true,
                comp: Some(c.id),
                conn: None,
                msg: format!("{key} entry '{s}' is not 'Component | channel'"),
            });
        }
    }
}

fn validate_robotics_block(c: &Component, project: &Project, out: &mut Vec<Issue>) {
    let n_dof_raw = p_num(c, "n_dof", project, 0).ok().map(|v| v.round() as i64).unwrap_or(2);
    if !(1..=crate::robotics::MAX_DOF as i64).contains(&n_dof_raw) {
        out.push(Issue {
            error: true,
            comp: Some(c.id),
            conn: None,
            msg: format!("n_dof ({n_dof_raw}) must be between 1 and {}", crate::robotics::MAX_DOF),
        });
        return;
    }
    let n_dof = n_dof_raw as usize;
    let preset = p_text(c, "preset", project, 0);
    let chain_json = p_text(c, "chain_json", project, 0);
    if let Err(e) = crate::robotics::SerialChain::from_preset_or_json(&preset, &chain_json, n_dof) {
        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
    }
    if let Err(e) = parse_q_vec(&p_text(c, "q0", project, 0), n_dof) {
        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("q0: {e}") });
    }
    if let Ok(d) = p_num(c, "damping", project, 0)
        && (!d.is_finite() || d < 0.0)
    {
        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "damping λ must be >= 0".into() });
    }
    validate_channel_list(c, "q_meas", n_dof, project, out);

    match c.kind.as_str() {
        "ctl_ik" => {
            if let Ok(mi) = p_num(c, "max_iters", project, 0)
                && mi.round() < 1.0
            {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "max_iters must be >= 1".into() });
            }
            if let Ok(t) = p_num(c, "tol", project, 0)
                && (!t.is_finite() || t <= 0.0)
            {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "tol must be > 0".into() });
            }
            if let Ok(pw) = p_num(c, "posture_weight", project, 0)
                && (!pw.is_finite() || pw < 0.0)
            {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "posture_weight must be >= 0".into() });
            }
        }
        "ctl_diff_ik" => {
            if let Ok(pw) = p_num(c, "posture_weight", project, 0)
                && !pw.is_finite()
            {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "posture_weight must be finite".into() });
            }
        }
        "ctl_osc" => {
            validate_channel_list(c, "qd_meas", n_dof, project, out);
            validate_channel_list(c, "f_meas", 3, project, out);
            match parse_vec3_opt(&p_text(c, "selection", project, 0), "selection", [1.0, 1.0, 1.0]) {
                Err(e) => out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e }),
                Ok(s) => {
                    if s.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
                        out.push(Issue {
                            error: true,
                            comp: Some(c.id),
                            conn: None,
                            msg: "selection entries [sx, sy, sz] must lie in [0, 1]".into(),
                        });
                    }
                }
            }
            for (k, def) in [("x_target", [0.0; 3]), ("r_target", [0.0; 3]), ("f_target", [0.0; 3])] {
                if let Err(e) = parse_vec3_opt(&p_text(c, k, project, 0), k, def) {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: e });
                }
            }
            if let Ok(tl) = p_num(c, "tau_limit", project, 0)
                && (!tl.is_finite() || tl <= 0.0)
            {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: "tau_limit must be > 0".into() });
            }
            for gk in ["kp_pos", "kd_pos", "kp_rot", "kd_rot", "kp_force", "ki_force", "kd_vel_force", "posture_kp", "posture_kd"] {
                if let Ok(v) = p_num(c, gk, project, 0)
                    && (!v.is_finite() || v < 0.0)
                {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("{gk} must be >= 0") });
                }
            }
        }
        _ => {}
    }
}

// ------------------------------------------------------------------------------------------------
// Swappable Fidelity Subassemblies (helper types & resolution logic for subassembly.rs)
// ------------------------------------------------------------------------------------------------

/// Alternative fidelity implementation of a [`crate::subassembly::SubDef`] (e.g. `"detailed"`,
/// `"map"`, `"rt"`) sharing the same boundary port names as the base definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubVariant {
    #[serde(default)]
    pub description: String,
    pub components: Vec<Component>,
    #[serde(default)]
    pub connections: Vec<Connection>,
    #[serde(default)]
    pub notes: Vec<Note>,
    pub next_id: u32,
    #[serde(default)]
    pub ports: Vec<SubPort>,
    #[serde(default)]
    pub params: Vec<SubParam>,
}

/// Swappable-fidelity variant catalog attached to a [`crate::subassembly::SubDef`].
///
/// An instance selects a variant via its `"fidelity"` attribute:
/// * `Value::Choice("map")` or `Value::Text("map")` -> uses `variants["map"]`.
/// * `Value::Param("motor_fidelity")` -> resolves `ChoiceCaseParam` for the active `case` index.
/// * Absent or `"default"` -> uses `default_fidelity` (or base `SubDef` contents when empty).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SwappableFidelitySpec {
    #[serde(default)]
    pub default_fidelity: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub variants: BTreeMap<String, SubVariant>,
}

impl SwappableFidelitySpec {
    /// Sorted list of available fidelity variant names.
    pub fn variant_names(&self) -> Vec<String> {
        self.variants.keys().cloned().collect()
    }

    /// Resolves the active fidelity name and matching [`SubVariant`] (if any) for instance `inst`
    /// under `cases` at case index `case`. Returns `Ok((name, None))` when the base `SubDef`
    /// implementation should be used.
    pub fn resolve_fidelity<'a>(
        &'a self,
        inst: &Component,
        cases: &CaseSetup,
        case: usize,
    ) -> Result<(String, Option<&'a SubVariant>), String> {
        let requested = match inst.params.get("fidelity") {
            Some(Value::Choice(s)) | Some(Value::Text(s)) => s.trim().to_string(),
            Some(Value::Param(pname)) => cases
                .choice_value(pname.trim(), case)
                .map(|s| s.trim().to_string())
                .ok_or_else(|| format!("{}: fidelity case parameter '[{}]' is not defined in Case Setup", inst.name, pname.trim()))?,
            None => self.default_fidelity.trim().to_string(),
            Some(other) => other.display(),
        };
        if requested.is_empty() || requested.eq_ignore_ascii_case("default") {
            if !self.default_fidelity.is_empty()
                && let Some(v) = self.variants.get(&self.default_fidelity)
            {
                return Ok((self.default_fidelity.clone(), Some(v)));
            }
            return Ok(("default".into(), None));
        }
        match self.variants.get(&requested) {
            Some(v) => Ok((requested, Some(v))),
            None => {
                let avail: Vec<&str> = self.variants.keys().map(|k| k.as_str()).collect();
                Err(format!(
                    "{}: unknown fidelity variant '{}' (available: {})",
                    inst.name,
                    requested,
                    if avail.is_empty() { "default".into() } else { avail.join(", ") }
                ))
            }
        }
    }

    /// Verifies that every variant exposes all boundary ports of `base_ports` so swapping fidelity
    /// never leaves parent connections dangling. Returns human-readable error strings (empty = valid).
    pub fn check_port_compatibility(&self, base_ports: &[SubPort]) -> Vec<String> {
        let base_names: BTreeSet<&str> = base_ports.iter().map(|p| p.name.as_str()).collect();
        let mut errs = Vec::new();
        for (vname, var) in &self.variants {
            let v_names: BTreeSet<&str> = var.ports.iter().map(|p| p.name.as_str()).collect();
            for missing in base_names.difference(&v_names) {
                errs.push(format!("variant '{vname}' is missing required boundary port '{missing}'"));
            }
        }
        errs
    }
}

// ------------------------------------------------------------------------------------------------
// Unit tests
// ------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Case, ChoiceCaseParam, InterfaceRef};

    fn make_comp(id: u32, kind: &str, name: &str, params: Vec<(&str, Value)>) -> Component {
        Component {
            id,
            kind: kind.into(),
            name: name.into(),
            pos: [0.0, 0.0],
            params: params.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: Default::default(),
            cad_link: None,
        }
    }

    fn wire(a: u32, ai: &str, b: u32, bi: &str) -> Connection {
        Connection {
            a: InterfaceRef { comp: a, interface: ai.into() },
            b: InterfaceRef { comp: b, interface: bi.into() },
            pts: vec![],
            ends: None,
            auto_sides: true,
            free_segs: vec![],
        }
    }

    #[test]
    fn filter_lp1_step_response_matches_exact() {
        let tau = 0.1;
        let mut p = Project::default();
        p.components.push(make_comp(1, "ctl_sensor", "Step", vec![("meas", Value::Text("step".into()))]));
        p.components.push(make_comp(
            2,
            "ctl_filter",
            "LP",
            vec![
                ("filter_type", Value::Choice("1st-order LP".into())),
                ("tau", Value::Num(tau)),
                ("gain", Value::Num(1.0)),
                ("y0", Value::Num(0.0)),
            ],
        ));
        p.connections.push(wire(1, "out", 2, "in"));

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let reads = BTreeMap::from([("step".into(), 1.0)]);
        let tables = BTreeMap::new();
        let dt = 0.001;
        g.step(0.0, dt, &reads, &tables);
        for k in 1..=300 {
            let t = k as f64 * dt;
            g.step(t, dt, &reads, &tables);
            if k == 100 || k == 200 || k == 300 {
                let y = g.output_of("LP", "out").unwrap();
                let exact = 1.0 - (-t / tau).exp();
                assert!((y - exact).abs() < 1e-4, "t={t}: got {y}, exact {exact}");
            }
        }
    }

    #[test]
    fn delay_block_exact_transport_lag() {
        let tau = 0.05;
        let mut p = Project::default();
        p.components.push(make_comp(1, "ctl_sensor", "Src", vec![("meas", Value::Text("u".into()))]));
        p.components.push(make_comp(
            2,
            "ctl_delay",
            "Delay",
            vec![("tau", Value::Num(tau)), ("y0", Value::Num(-2.0))],
        ));
        p.connections.push(wire(1, "out", 2, "in"));

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let tables = BTreeMap::new();
        let dt = 0.007; // non-divisor of tau to exercise linear interpolation
        for k in 0..=40 {
            let t = k as f64 * dt;
            let u = 3.0 * t + 1.0; // linear ramp: linear interpolation is exact!
            let reads = BTreeMap::from([("u".into(), u)]);
            g.step(t, dt, &reads, &tables);
            let y = g.output_of("Delay", "out").unwrap();
            let expected = if t < tau - 1e-12 { -2.0 } else { 3.0 * (t - tau) + 1.0 };
            assert!((y - expected).abs() < 1e-11, "t={t}: got {y}, expected {expected}");
        }
    }

    #[test]
    fn state_space_spring_mass_damper_matches_analytic() {
        // m=1, c=0.4, k=4 => wn=2, zeta=0.1, wd=wn*sqrt(1-zeta^2)
        // x0 = [1, 0], u = 0 => x(t) = exp(-zeta*wn*t) * (cos(wd*t) + (zeta/sqrt(1-zeta^2))*sin(wd*t))
        let mut p = Project::default();
        p.components.push(make_comp(
            1,
            "ctl_state_space",
            "SMD",
            vec![
                ("a_mat", Value::Text("0 1; -4 -0.4".into())),
                ("b_mat", Value::Text("0; 1".into())),
                ("c_mat", Value::Text("1 0".into())),
                ("d_mat", Value::Text("0".into())),
                ("x0", Value::Text("1, 0".into())),
                ("method", Value::Choice("RK4".into())),
            ],
        ));
        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let reads = BTreeMap::new();
        let tables = BTreeMap::new();
        let dt = 0.01;
        let wn = 2.0_f64;
        let zeta = 0.1_f64;
        let wd = wn * (1.0 - zeta * zeta).sqrt();
        for k in 0..=200 {
            let t = k as f64 * dt;
            g.step(t, dt, &reads, &tables);
            let y = g.output_of("SMD", "out1").unwrap();
            let exact = (-zeta * wn * t).exp() * ((wd * t).cos() + (zeta / (1.0 - zeta * zeta).sqrt()) * (wd * t).sin());
            assert!((y - exact).abs() < 1e-6, "t={t}: got {y}, exact {exact}");
        }
    }

    #[test]
    fn dq0_roundtrip_amplitude_and_power_invariant() {
        let abc = [120.0, -45.5, 18.25]; // unbalanced with zero-sequence component
        for &theta in &[0.0, 0.37, 1.85, 4.92] {
            for &pi_mode in &[false, true] {
                let dq0 = clarke_park_abc_to_dq0(abc[0], abc[1], abc[2], theta, pi_mode);
                let back = clarke_park_dq0_to_abc(dq0[0], dq0[1], dq0[2], theta, pi_mode);
                for k in 0..3 {
                    assert!((back[k] - abc[k]).abs() < 1e-12, "mismatch at k={k}, theta={theta}, pi={pi_mode}");
                }
                if pi_mode {
                    let norm_abc: f64 = abc.iter().map(|v| v * v).sum();
                    let norm_dq0: f64 = dq0.iter().map(|v| v * v).sum();
                    assert!((norm_abc - norm_dq0).abs() < 1e-10, "power invariance failed");
                }
            }
        }
    }

    #[test]
    fn srf_pll_locks_onto_60hz_grid() {
        let mut p = Project::default();
        p.components.push(make_comp(
            1,
            "ctl_grid_fault",
            "Grid",
            vec![
                ("v_peak", Value::Num(325.0)),
                ("freq", Value::Num(60.0)),
                ("phase0_deg", Value::Num(30.0)),
                ("t_fault", Value::Num(10.0)),
                ("t_clear", Value::Num(11.0)),
            ],
        ));
        p.components.push(make_comp(
            2,
            "ctl_pll",
            "PLL",
            vec![
                ("f_nom", Value::Num(59.0)), // slight initial frequency offset
                ("kp", Value::Num(180.0)),
                ("ki", Value::Num(16000.0)),
                ("theta0", Value::Num(0.0)),
            ],
        ));
        p.connections.push(wire(1, "va", 2, "va"));
        p.connections.push(wire(1, "vb", 2, "vb"));
        p.connections.push(wire(1, "vc", 2, "vc"));

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let reads = BTreeMap::new();
        let tables = BTreeMap::new();
        let dt = 1e-4;
        for k in 0..=2000 {
            g.step(k as f64 * dt, dt, &reads, &tables);
        }
        let freq = g.output_of("PLL", "freq").unwrap();
        let vd = g.output_of("PLL", "vd").unwrap();
        let vq = g.output_of("PLL", "vq").unwrap();
        assert!((freq - 60.0).abs() < 0.05, "PLL freq did not lock to 60 Hz: {freq}");
        assert!((vd - 325.0).abs() < 1.0, "PLL vd mismatch: {vd}");
        assert!(vq.abs() < 1.0, "PLL vq did not regulate to 0: {vq}");
    }

    #[test]
    fn wireless_bus_broadcast_and_cycle_breaking() {
        // Acyclic broadcast: Sensor -> Tx("speed") -> Rx("speed") -> Gain(2) -> Actuator
        let mut p = Project::default();
        p.components.push(make_comp(1, "ctl_sensor", "S", vec![("meas", Value::Text("w".into()))]));
        p.components.push(make_comp(2, "ctl_wireless_tx", "Tx", vec![("tag", Value::Text("speed".into()))]));
        p.components.push(make_comp(3, "ctl_wireless_rx", "Rx", vec![("tag", Value::Text("speed".into()))]));
        p.components.push(make_comp(4, "ctl_gain", "G", vec![("gain", Value::Num(2.0))]));
        p.components.push(make_comp(5, "ctl_actuator", "A", vec![("target", Value::Text("Pump | speed".into()))]));
        p.connections.push(wire(1, "out", 2, "in"));
        p.connections.push(wire(3, "out", 4, "in"));
        p.connections.push(wire(4, "out", 5, "in"));

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        assert!(!g.has_algebraic_loop());
        let writes = g.step(0.0, 0.01, &BTreeMap::from([("w".into(), 5.0)]), &BTreeMap::new());
        assert!((writes["Pump | speed"] - 10.0).abs() < 1e-12);

        // Cyclic wireless loop: Rx("fb") -> Gain(0.5) -> Sum(+1) -> Tx("fb") (breaks cleanly with ZOH)
        let mut pc = Project::default();
        pc.components.push(make_comp(1, "ctl_wireless_rx", "Rx", vec![("tag", Value::Text("fb".into())), ("default_val", Value::Num(0.0))]));
        pc.components.push(make_comp(2, "ctl_gain", "Half", vec![("gain", Value::Num(0.5)), ("bias", Value::Num(1.0))]));
        pc.components.push(make_comp(3, "ctl_wireless_tx", "Tx", vec![("tag", Value::Text("fb".into()))]));
        pc.connections.push(wire(1, "out", 2, "in"));
        pc.connections.push(wire(2, "out", 3, "in"));

        let mut gc = build_signal_graph(&pc, 0).unwrap().unwrap();
        assert!(gc.has_algebraic_loop());
        for k in 0..30 {
            gc.step(k as f64 * 0.01, 0.01, &BTreeMap::new(), &BTreeMap::new());
        }
        // Fixed point of y = 0.5*y + 1 is y = 2.0
        assert!((gc.wireless_bus()["fb"] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn auto_tune_pid_zn_and_tyreus_luyben() {
        let (ku, tu) = relay_feedback_ultimate(1.0, 4.0 / (PI * 10.0), 2.0).unwrap();
        assert!((ku - 10.0).abs() < 1e-12);
        let zn = auto_tune_pid_zn(ku, tu, TuningRule::ZieglerNicholsClassic).unwrap();
        assert!((zn.kp - 6.0).abs() < 1e-12);
        assert!((zn.ti - 1.0).abs() < 1e-12);
        assert!((zn.ki - 6.0).abs() < 1e-12);
        assert!((zn.td - 0.25).abs() < 1e-12);
        assert!((zn.kd - 1.5).abs() < 1e-12);

        let tl = auto_tune_pid_zn(ku, tu, TuningRule::TyreusLuybenPid).unwrap();
        assert!((tl.kp - 10.0 / 2.2).abs() < 1e-12);
        assert!((tl.ti - 4.4).abs() < 1e-12);
    }

    #[test]
    fn lut_1d_2d_3d_and_fsm_and_swappable_fidelity() {
        let t1 = TableAsset::new_1d("t1", vec![0.0, 2.0], vec![10.0, 20.0], ExtrapMode::Linear).unwrap();
        assert!((t1.eval_1d(1.0) - 15.0).abs() < 1e-12);
        assert!((t1.eval_1d(3.0) - 25.0).abs() < 1e-12);

        let t2 = TableAsset::new_2d("t2", vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 2.0, 4.0, 6.0], ExtrapMode::Clamp).unwrap();
        assert!((t2.eval_2d(0.5, 0.5) - 3.0).abs() < 1e-12);

        let t3 = TableAsset::new_3d(
            "t3",
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            ExtrapMode::Clamp,
        )
        .unwrap();
        assert!((t3.eval_3d(0.5, 0.5, 0.5) - 3.5).abs() < 1e-12);

        // Swappable fidelity resolution with CaseSetup choice param
        let mut cases = CaseSetup::default();
        cases.cases = vec![
            Case { name: "Fast".into(), active: true },
            Case { name: "Detailed".into(), active: true },
        ];
        cases.choice_params.push(ChoiceCaseParam {
            name: "fid".into(),
            description: String::new(),
            options: vec!["map".into(), "detailed".into()],
            values: vec!["map".into(), "detailed".into()],
        });
        let mut spec = SwappableFidelitySpec { default_fidelity: "map".into(), variants: BTreeMap::new() };
        let port = SubPort { name: "shaft".into(), comp: 1, interface: "s".into(), side: Some(Side::Right) };
        for name in ["map", "detailed"] {
            spec.variants.insert(
                name.into(),
                SubVariant {
                    description: name.into(),
                    components: vec![],
                    connections: vec![],
                    notes: vec![],
                    next_id: 2,
                    ports: vec![port.clone()],
                    params: vec![],
                },
            );
        }
        assert!(spec.check_port_compatibility(&[port]).is_empty());
        let inst = make_comp(10, "subassembly", "Motor", vec![("fidelity", Value::Param("fid".into()))]);
        assert_eq!(spec.resolve_fidelity(&inst, &cases, 0).unwrap().0, "map");
        assert_eq!(spec.resolve_fidelity(&inst, &cases, 1).unwrap().0, "detailed");
    }

    #[test]
    fn ctl_onnx_decimation_clipping_and_latency_buffer() {
        // Linear 2->2 policy: a0 = 2*u1 - u2, a1 = u1 + 0.5*u2 + 1.0
        let weights = r#"{
            "layers": [{
                "weights": [[2.0, -1.0], [1.0, 0.5]],
                "bias": [0.0, 1.0],
                "activation": "linear"
            }]
        }"#;

        let mut p = Project::default();
        p.components.push(make_comp(1, "ctl_sensor", "S1", vec![("meas", Value::Text("u1".into()))]));
        p.components.push(make_comp(2, "ctl_sensor", "S2", vec![("meas", Value::Text("u2".into()))]));
        p.components.push(make_comp(
            3,
            "ctl_onnx",
            "Policy",
            vec![
                ("weights_json", Value::Text(weights.into())),
                ("n_in", Value::Int(2)),
                ("n_out", Value::Int(2)),
                ("rate", Value::Num(50.0)), // dt_policy = 0.02 s
                ("delay_steps", Value::Int(2)),
                ("action_scale", Value::Num(0.5)),
                ("action_min", Value::Num(-1.5)),
                ("action_max", Value::Num(1.5)),
            ],
        ));
        p.connections.push(wire(1, "out", 3, "in1"));
        p.connections.push(wire(2, "out", 3, "in2"));

        let mut issues = Vec::new();
        validate_blocks(&p, &mut issues);
        let policy_issues: Vec<_> = issues.iter().filter(|i| i.comp == Some(3)).collect();
        assert!(policy_issues.is_empty(), "unexpected ctl_onnx validation issues: {policy_issues:?}");

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let tables = BTreeMap::new();
        let dt = 0.005; // 200 Hz sim vs 50 Hz policy (eval every 4 steps: k = 0, 4, 8, 12)

        // Expected scaled & clipped actions at policy ticks:
        // tick 0 (k=0): u=(1, 0) -> raw=(2, 2) -> *0.5=(1.0, 1.0)
        // tick 1 (k=4): u=(2, 0) -> raw=(4, 3) -> *0.5=(2.0, 1.5) -> clip=(1.5, 1.5)
        // tick 2 (k=8): u=(-3, 0) -> raw=(-6, -2) -> *0.5=(-3.0, -1.0) -> clip=(-1.5, -1.0)
        // With delay_steps=2:
        //   k=0..3  (tick 0): emits [0.0, 0.0]
        //   k=4..7  (tick 1): emits [0.0, 0.0]
        //   k=8..11 (tick 2): emits tick 0 = [1.0, 1.0]
        //   k=12    (tick 3): emits tick 1 = [1.5, 1.5]
        let u_by_tick = [1.0, 2.0, -3.0, 0.0];
        for k in 0..=12 {
            let tick = k / 4;
            let reads = BTreeMap::from([("u1".into(), u_by_tick[tick]), ("u2".into(), 0.0)]);
            g.step(k as f64 * dt, dt, &reads, &tables);
            assert!(g.take_errors().is_empty());
            let y1 = g.output_of("Policy", "out1").unwrap();
            let y2 = g.output_of("Policy", "out2").unwrap();
            let (e1, e2) = match tick {
                0 | 1 => (0.0, 0.0),
                2 => (1.0, 1.0),
                3 => (1.5, 1.5),
                _ => unreachable!(),
            };
            assert!((y1 - e1).abs() < 1e-12, "k={k}: y1={y1} vs {e1}");
            assert!((y2 - e2).abs() < 1e-12, "k={k}: y2={y2} vs {e2}");
        }
    }

    #[test]
    fn ctl_ik_diff_ik_and_osc_signal_graph() {
        let mut p = Project::default();
        // Planar 2R arm (L1 = 0.5, L2 = 0.4) target via ctl_ik
        p.components.push(make_comp(1, "ctl_sensor", "Tx", vec![("meas", Value::Text("tx".into()))]));
        p.components.push(make_comp(2, "ctl_sensor", "Ty", vec![("meas", Value::Text("ty".into()))]));
        p.components.push(make_comp(
            3,
            "ctl_ik",
            "IK",
            vec![
                ("preset", Value::Choice("Planar 2R".into())),
                ("n_dof", Value::Int(2)),
                ("q0", Value::Text("0.2, 0.4".into())),
                ("tol", Value::Num(1e-8)),
                ("max_iters", Value::Int(50)),
            ],
        ));
        p.connections.push(wire(1, "out", 3, "tx"));
        p.connections.push(wire(2, "out", 3, "ty"));

        // Diff IK tracking linear velocity [vx, vy]
        p.components.push(make_comp(4, "ctl_sensor", "Vx", vec![("meas", Value::Text("vx".into()))]));
        p.components.push(make_comp(
            5,
            "ctl_diff_ik",
            "DiffIK",
            vec![
                ("preset", Value::Choice("Planar 2R".into())),
                ("n_dof", Value::Int(2)),
                ("use_orientation", Value::Bool(false)),
                ("q0", Value::Text("0.3, 0.7".into())),
                ("damping", Value::Num(1e-6)),
            ],
        ));
        p.connections.push(wire(4, "out", 5, "in1"));

        // OSC hybrid control in z-force / xy-motion with wired sensor_contact-style force
        p.components.push(make_comp(6, "ctl_sensor", "Fz", vec![("meas", Value::Text("fz".into()))]));
        p.components.push(make_comp(
            7,
            "ctl_osc",
            "OSC",
            vec![
                ("preset", Value::Choice("3R Spatial".into())),
                ("n_dof", Value::Int(3)),
                ("selection", Value::Text("1, 1, 0".into())),
                ("f_target", Value::Text("0, 0, 20".into())),
                ("q0", Value::Text("0.1, 0.4, -0.5".into())),
                ("posture_kp", Value::Num(0.0)),
                ("posture_kd", Value::Num(0.0)),
                ("damping", Value::Num(1e-8)),
            ],
        ));
        p.connections.push(wire(6, "out", 7, "fz"));

        let mut issues = Vec::new();
        validate_blocks(&p, &mut issues);
        let robotics_issues: Vec<_> = issues
            .iter()
            .filter(|i| matches!(i.comp, Some(3 | 5 | 7)))
            .collect();
        assert!(robotics_issues.is_empty(), "unexpected robotics validation issues: {robotics_issues:?}");

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let tables = BTreeMap::new();
        let chain2 = crate::robotics::SerialChain::preset("Planar 2R", 2).unwrap();
        let fk_tgt = chain2.fk(&[0.5, 0.8]).unwrap();
        let reads = BTreeMap::from([
            ("tx".into(), fk_tgt.tcp_pos[0]),
            ("ty".into(), fk_tgt.tcp_pos[1]),
            ("vx".into(), 0.25),
            ("fz".into(), 20.0),
        ]);
        g.step(0.0, 0.01, &reads, &tables);
        assert!(g.take_errors().is_empty());

        let q1 = g.output_of("IK", "out1").unwrap();
        let q2 = g.output_of("IK", "out2").unwrap();
        let fk_sol = chain2.fk(&[q1, q2]).unwrap();
        assert!((fk_sol.tcp_pos[0] - fk_tgt.tcp_pos[0]).abs() < 1e-6);
        assert!((fk_sol.tcp_pos[1] - fk_tgt.tcp_pos[1]).abs() < 1e-6);

        let qd1 = g.output_of("DiffIK", "out1").unwrap();
        let qd2 = g.output_of("DiffIK", "out2").unwrap();
        let j2 = chain2.task_jacobian(&[0.3, 0.7]).unwrap();
        let vx_out = j2.cols[0][0] * qd1 + j2.cols[1][0] * qd2;
        assert!((vx_out - 0.25).abs() < 1e-6);

        // Second step verifies internal state integration q += qd * dt in DiffIK
        g.step(0.01, 0.01, &reads, &tables);
        assert!(g.take_errors().is_empty());
        let qd1_b = g.output_of("DiffIK", "out1").unwrap();
        let qd2_b = g.output_of("DiffIK", "out2").unwrap();
        let j2_b = chain2.task_jacobian(&[0.3 + qd1 * 0.01, 0.7 + qd2 * 0.01]).unwrap();
        let vx_out_b = j2_b.cols[0][0] * qd1_b + j2_b.cols[1][0] * qd2_b;
        assert!((vx_out_b - 0.25).abs() < 1e-6);

        let tau_osc = [
            g.output_of("OSC", "out1").unwrap(),
            g.output_of("OSC", "out2").unwrap(),
            g.output_of("OSC", "out3").unwrap(),
        ];
        let chain3 = crate::robotics::SerialChain::preset("3R Spatial", 3).unwrap();
        let q_osc = [0.1, 0.4, -0.5];
        let fk3 = chain3.fk(&q_osc).unwrap();
        let mut f_ext = vec![[0.0; 6]; 3];
        f_ext[2] = crate::robotics::SerialChain::wrench_at_world_point(fk3.tcp_pos, [0.0, 0.0, 20.0], [0.0; 3]);
        let qdd_eq = chain3.aba_with_ext(&q_osc, &[0.0; 3], &tau_osc, &f_ext).unwrap();
        assert!(qdd_eq.iter().all(|v| v.abs() < 1e-9), "OSC equilibrium failed: {qdd_eq:?}");
    }

    #[test]
    fn ctl_onnx_zero_rate_t0_double_tick_preserves_delay_and_resets() {
        let weights = r#"{
            "layers": [{
                "weights": [[1.0]],
                "bias": [0.0],
                "activation": "linear"
            }]
        }"#;
        let mut p = Project::default();
        p.components.push(make_comp(1, "ctl_sensor", "S", vec![("meas", Value::Text("u".into()))]));
        p.components.push(make_comp(
            2,
            "ctl_onnx",
            "Pol",
            vec![
                ("weights_json", Value::Text(weights.into())),
                ("n_in", Value::Int(1)),
                ("n_out", Value::Int(1)),
                ("rate", Value::Num(0.0)),
                ("delay_steps", Value::Int(2)),
            ],
        ));
        p.connections.push(wire(1, "out", 2, "in1"));

        let mut g = build_signal_graph(&p, 0).unwrap().unwrap();
        let tables = BTreeMap::new();
        // Simulate sample(0.0) followed by step(0.0) at t = 0.0
        g.step(0.0, 0.0, &BTreeMap::from([("u".into(), 10.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 0.0).abs() < 1e-12);
        g.step(0.0, 0.0, &BTreeMap::from([("u".into(), 10.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 0.0).abs() < 1e-12);
        g.step(0.01, 0.01, &BTreeMap::from([("u".into(), 20.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 0.0).abs() < 1e-12);
        // At step 2 (t = 0.02), the action from t = 0.0 (10.0) emerges — exact 2-tick delay!
        g.step(0.02, 0.01, &BTreeMap::from([("u".into(), 30.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 10.0).abs() < 1e-12);

        // Reset restores exact t = 0 state
        g.reset_state();
        g.step(0.0, 0.0, &BTreeMap::from([("u".into(), 5.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 0.0).abs() < 1e-12);
        g.step(0.01, 0.01, &BTreeMap::from([("u".into(), 6.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 0.0).abs() < 1e-12);
        g.step(0.02, 0.01, &BTreeMap::from([("u".into(), 7.0)]), &tables);
        assert!((g.output_of("Pol", "out1").unwrap() - 5.0).abs() < 1e-12);
    }
}
