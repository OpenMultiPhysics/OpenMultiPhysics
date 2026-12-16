//! Documentation hooks (`specific_help` and `channel_notes`) for the `control` domain (`ctl_*`
//! excluding kinds owned by `life`, `plc`, `robotics`, and `sensors`).

/// Per-attribute help overrides for `control` components.
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("ctl_sensor" | "ctl_actuator", "offset") => "Offset added after the scaling: y = scale·x + offset.",
        ("ctl_filter", "q") => "Quality factor Q of the band-pass or notch filter: bandwidth ≈ f_c / Q.",
        ("ctl_switch", "mode") => {
            "Comparison of the control input with the threshold: >= switches at equality, > only above it."
        }
        ("ctl_mux", "mode") => {
            "How the inputs are combined: weighted sum, indexed select, average, minimum or maximum."
        }
        ("ctl_dq0", "mode") => "Direction of the transform: abc → dq0 (Park / Clarke) or dq0 → abc.",
        ("ctl_pll", "f_min" | "f_max") => "Limit of the estimated grid frequency (Hz) of the phase-locked loop.",
        _ => return None,
    })
}

/// Component documentation notes for `control` components (returns `None` for `ctl_*` kinds owned
/// by other domains such as `life`, `plc`, `robotics`, and `sensors`).
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        "ctl_fmu" => Some(
            "Runs a Functional Mock-up Unit (FMI 2.0 or 3.0 Co-Simulation, from any tool or exported by OpenMultiPhysics, see [[manual:FMI: FMU export and import (Co-Simulation)]]) inside the control signal graph. Up to six wired inputs set Real input variables of the FMU and up to six wired outputs return Real output variables.\n\n\
- Variables: 'Input variables' and 'Output variables' list names of Real variables of the FMU, separated by ';'. in1, in2, … set the first, second, … input variable and out1, out2, … return the output variables. A missing file or variable is a model error that lists the variables of the FMU.\n\
- Start values and parameters: 'name=value; name=value', applied before the initialization mode is left. The type of the variable decides how the value is read (Real, Integer, Boolean as true / false, String), so string parameters select FMU variants.\n\
- Timing: at every sample of the signal graph (every study step) the block sets the inputs of that instant, advances the FMU from the previous sample with the inputs held, and returns the outputs at the new time; the initialization mode is left at the first sample. 'Communication step' > 0 steps the FMU less often and holds its outputs in between. The component that uses an output holds it for the next step.\n\
- File: an .fmu archive; a relative path is looked up in the working folder and in OMP_FMU_DIR. 'builtin:lag1' is a built-in first-order lag y' = (k·u − y)/τ with parameters tau, k and the String parameter mode (lag or passthrough), to try the block out.\n\
- Example: [[example:ctl_fmu_actuator_lag]].",
        ),
        "ctl_rom" => Some(
            "Runs a reduced-order model trained with OpenMultiPhysics (a .omprom file, or its JSON embedded in the model with 'ROM source' = Embedded in the model) inside the control signal graph. Up to six inputs and six outputs.\n\n\
- Dynamic ROM (operator inference dx/dt = c + A·x + H·(x⊗x) + B·u, or a DMD operator): advances its reduced state over every sample with the wired inputs in1, in2, … held and returns its outputs on out1, out2, ….\n\
- Parametric field ROM: maps its inputs (the design parameters, in the order and units of the ROM) to the field values at the indices listed in 'Field probe indices' (empty: the first values); with 'With standard deviation' the standard deviation of every probe follows on the next outputs.\n\
- File: a relative path is looked up in the working folder and in OMP_ROM_DIR. ROMs are trained from saved results with `omp-cli rom train` (see `omp-cli rom -h`). A ROM is only as good as its training data: use it inside the range of inputs, parameters and operating states it was trained on.\n\
- Examples: [[example:ctl_rom_wall_virtual_sensor]] (the ROM estimates wall heat flows from two thermometers), [[example:rom_thermal_wall]], [[example:rom_heat_spreader_cases]] (training set of a field ROM).",
        ),
        "ctl_wasm" => Some(
            "Runs a user-code module (plugin ABI 1) inside the control signal graph: up to six wired inputs and six outputs. At every sample the module's omp_step gets [t, dt, u1 … un] and returns [y1 … ym]; its state lives in the module. The entry points, the sandbox and the other uses of user code are described in the chapter 'User code and WebAssembly' of the user manual (omp/README.md).\n\n\
- Module: a WebAssembly module (.wasm, or WAT text .wat) or, only with OMP_ALLOW_NATIVE_USERCODE=1, a native plugin (.so / .dylib / .dll). A relative path is looked up in the working folder and in OMP_USERCODE_DIR. 'builtin:pi' is a built-in PI controller with the parameters 'kp, ki, u_min, u_max' and the inputs set-point and measurement.\n\
- Parameters: numbers separated by ',' or ';' passed to omp_init. 'Wired inputs' (0 … 6) are passed to omp_step after [t, dt]; 'Outputs' (1 … 6) is the number of values omp_step returns.\n\
- Sandbox: a WebAssembly module has no imports (no files, network, clock or environment), at most 16 MiB of memory and a fuel budget per call ('Fuel per step', about one unit per executed instruction): a module that uses it up stops the run with a 'fuel exhausted' error. A trap or a non-finite output also stops the run, naming the module and the entry point. Native plugins are not sandboxed.\n\
- Example: [[example:ctl_wasm_pi_thermal]] (analytic check).",
        ),
        "ctl_onnx" => Some(
            "Runs a neural / reinforcement-learning control policy inside the control signal graph: up to eight wired observation inputs (in1 … in8) and eight action outputs (out1 … out8).\n\n\
- Model: accepts either a float32/float64 ONNX model (.onnx, loaded dynamically via libonnxruntime with no compile-time binary dependency) or pure-Rust JSON MLP weights (.json file in 'Policy model file', or inline 'Inline MLP weights (JSON)', requiring no external runtime). Relative paths search the working folder and OMP_ONNX_DIR.\n\
- Timing & latency: 'Policy update rate' (Hz) decimates inference to T_p = 1/rate with zero-order hold between ticks (0 evaluates every step). 'Latency delay steps' adds a discrete z^-d FIFO ring buffer (zero-initialized) in policy ticks for sim-to-real inference and actuator delay.\n\
- Action limits: every raw policy output is scaled and clamped as y = clamp(action_scale · a, action_min, action_max). Non-finite outputs or runtime errors stop the run cleanly.",
        ),
        "ctl_ik" => Some(
            "Solves damped Levenberg–Marquardt nonlinear inverse kinematics for a serial articulated chain up to 8-DOF (revolute and prismatic joints).\n\n\
- Wiring: inputs tx, ty, tz [m] and optional orientation rx, ry, rz [rad] (Euler XYZ / Cardan Z-Y-X by default, or SO(3) rotation vector); outputs out1 … out8 give joint targets [rad or m].\n\
- Chain & state: supply a JSON chain spec in 'Kinematic chain (JSON)' or pick a built-in preset ('Planar 2R', '3R Spatial', '6R Articulated'). Warm-starts internally from 'q0' or from live joint channels in 'q_meas' ('Component | channel; ...') while respecting joint limits and null-space posture regularization ('posture_weight').",
        ),
        "ctl_diff_ik" => Some(
            "Maps desired operational-space TCP twist in1 … in6 = [vx, vy, vz, wx, wy, wz] [m/s, rad/s] to joint velocity commands out1 … out8 [rad/s or m/s] via damped least squares: q̇ = J†_λ ẋ_d + (I − J†_λ J) k_null (q0 − q).\n\n\
- State: reads live joint positions from 'q_meas' when set, or integrates internal joint state q_{k+1} = clamp(q_k + q̇·Δt, q_min, q_max) from 'q0'.",
        ),
        "ctl_osc" => Some(
            "Operational-space hybrid force/motion controller (Khatib 1987) using Featherstone CRBA/RNEA inertia and task-space inertia decoupling Λ = (J M⁻¹ Jᵀ + λ² I)⁻¹.\n\n\
- Hybrid selection: 'Motion selection [sx, sy, sz]' assigns each Cartesian axis in [0, 1] (1 = motion control tracking tx/ty/tz, 0 = force control tracking fd / f_target).\n\
- Wiring: wire target position (tx, ty, tz) [m], desired force (fd) [N], and measured contact force (fx, fy, fz) [N] directly from sensor_contact; read joint positions and velocities via 'q_meas' and 'qd_meas' ('Component | channel; ...'); outputs joint efforts out1 … out8 [N·m or N].\n\
- Sign convention: with 'Measured force is reaction ON robot' enabled (default, matching sensor_contact), positive f_target / fd regulates positive contact reaction force acting on the end-effector.",
        ),
        _ if crate::library::is_kind_family(kind, "control") => Some(super::notes(kind)),
        _ => None,
    }
}
