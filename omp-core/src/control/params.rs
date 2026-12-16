//! Typed parameter schemas (`define_params!`) for control components (`ctl_*`).
//!
//! Each struct is the single source of truth for both [`crate::comp_def::CompDef::params`]
//! (`param_defs()`) and case-parameter-aware assembly/validation reads (`try_read` / `read`).

use super::blocks::{DQ0_MODES, DQ0_SCALES, EXTRAP_MODES, FILTER_TYPES, MATH_OPS, MUX_MODES, SS_METHODS, SWITCH_MODES};
use super::{ACTIONS, BELOW_MIN};
use crate::model::FnSpec;
use std::f64::consts::FRAC_1_SQRT_2;

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_pid`.
    pub struct CtlPidParams {
        meas: text("Measured channel", "Signals", "")
            .help("Output channel of the model as 'Component | channel', as listed in the Plots tab (e.g. 'Cabin | temperature'); the part after '|' may be shortened as long as it is unique."),
        sp: func("Setpoint", "Signals", "t [s]", "unit of the channel", FnSpec::Const { v: 293.15 })
            .help("Target value r(t) of the measured channel as a function of time t [s], in the same units as the measured channel."),
        target: text("Driven input", "Signals", "")
            .help("Input driven by the output, as 'Component | attribute': a Heat Flow Source 'P' (W), a Coolant Flow 'speed' (fraction of full speed), a Fixed Temperature 'T' (K), a Convection 'h' (W/(m²·K), between lumped nodes), a Voltage or Current Source 'dc' (V / A; the source becomes a DC source with that value), a Refrigerant Compressor 'rpm' (drive 'Speed over time'; its start-up time constant still applies, the output limits set the speed range), an Expansion Valve 'opening' (fraction of the design flow area; replaces the valve's own controller), a gas Orifice 'open', Valve 'f' or Throttle 'pos', the reference of a FOC / DC Drive / V/Hz Controller ('ref' / 'f_ref'), the set-point 'fn' of a Rotary Motor or Linear Actuator in Speed, Torque or Force control (not Angle / Position), the 'speed' of a Speed Motor or the 'torque' of a Torque Source / Applied Torque. All of these are listed in the component notes."),
        action: choice("Action", "Signals", ACTIONS, ACTIONS[0])
            .help("Direct: the error is setpoint − measurement (a heater raising a temperature). Reverse: measurement − setpoint (a cooler or fan lowering it)."),
        kp: num("Proportional gain K_p", "Gains", "output/unit", 1.0)
            .help("Proportional gain multiplying the control error e = ±(r − y) [driven-input units per measured-channel unit]. Larger values speed up response but can cause overshoot or oscillation."),
        ki: num("Integral gain K_i", "Gains", "output/(unit·s)", 0.0)
            .help("K_p / T_i. Zero: no integral action."),
        kd: num("Derivative gain K_d", "Gains", "output·s/unit", 0.0)
            .help("K_p·T_d, acting on the measurement (no derivative kick on setpoint steps): −K_d·dy/dt for direct action, +K_d·dy/dt for reverse action, dy/dt from the last two samples. Raw difference quotient unless the filter below is set: a noisy measurement needs a filter time constant of a few steps."),
        kd_tau: num("Derivative filter time constant", "Gains", "s", 0.0)
            .help("First-order low-pass on the derivative of the measurement, exp(−h/τ) per sample of length h. 0: no filter."),
        bias: num("Output bias", "Gains", "output", 0.0)
            .help("Constant added to the output (feed-forward / operating point)."),
        u_min: num("Output minimum", "Limits", "output", 0.0)
            .help("Lower saturation limit on the controller output u [driven-input units]. When 'Below the output minimum' is Switch off, this acts as the minimum running level above the off value."),
        u_max: num("Output maximum", "Limits", "output", 1e9)
            .help("Upper saturation limit on the controller output u [driven-input units]. Must be at least u_min."),
        antiwindup: boolean("Anti-windup (stop integrating at the limits)", "Limits", true)
            .help("Clamping anti-windup: freezes integral accumulation whenever the output is saturated at u_min or u_max and the error pushes it further into saturation."),
        below_min: choice("Below the output minimum", "Limits", BELOW_MIN, BELOW_MIN[0])
            .help("Hold minimum: the output never drops below u_min (a variable-speed machine keeps running at its minimum speed). Switch off: when the demand (unclamped controller output) falls below u_min − switch-off margin the output is set to the off value; it restarts when the demand has recovered to u_min + restart margin and the minimum off time has passed, like an inverter compressor, pump or fan drive that cannot run below its minimum speed. Needs an output minimum above the off value."),
        off_value: num("Output while switched off", "Limits", "output", 0.0)
            .when("below_min", &["Switch off"])
            .help("Exact output while the controller is switched off (0: compressor stopped, pump off). Must be below the output minimum."),
        off_margin: num("Switch-off margin below u_min", "Limits", "output", 0.0)
            .when("below_min", &["Switch off"])
            .help("Switches off when the demand is below u_min − margin. Together with the restart margin it is the hysteresis band: (switch-off margin + restart margin) / K_p in units of the error. With 0 for both and no minimum times the machine may switch at every sample."),
        on_margin: num("Restart margin above u_min", "Limits", "output", 0.0)
            .when("below_min", &["Switch off"])
            .help("Restarts when the demand has risen to u_min + margin. 0: restart exactly when the minimum output is what the loop demands (the output then starts at u_min)."),
        min_off: num("Minimum off time", "Limits", "s", 0.0)
            .when("below_min", &["Switch off"])
            .help("A stopped machine is not restarted before this time has passed (compressor anti-short-cycle timer, typically 180 s). 0: no restriction. Counted in samples: rounded up to the sampling time."),
        min_on: num("Minimum on time", "Limits", "s", 0.0)
            .when("below_min", &["Switch off"])
            .help("A running machine is not stopped before this time has passed (typically 60 s for a compressor). 0: no restriction; the machine then runs at the minimum output in the meantime."),
        ts: num("Sampling time (0: every Run Setup step)", "Timing", "s", 0.0)
            .help("Discrete controller sampling period T_s [s] (zero-order hold between samples). Set 0 to sample at every Run Setup step; choose T_s well below the closed-loop time constants."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_sensor`.
    pub struct CtlSensorParams {
        meas: text("Measured channel", "Signals", "")
            .help("Channel to read as 'Component | channel'."),
        scale: num("Scale factor", "Scaling", "-", 1.0)
            .help("Multiplicative scale applied to the sampled channel before adding offset: y = scale·x + offset."),
        offset: num("Offset", "Scaling", "-", 0.0),
        default_val: num("Initial / fallback value", "Scaling", "-", 0.0)
            .help("Output emitted at t = 0 or when the measured channel is unavailable or non-finite (before scaling is bypassed)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_actuator`.
    pub struct CtlActuatorParams {
        target: text("Driven input", "Signals", "")
            .help("Target input as 'Component | attribute' (same targets as PID Controller)."),
        scale: num("Scale factor", "Scaling", "-", 1.0)
            .help("Multiplicative scale applied to the wired input signal before adding offset and clamping: y = clamp(scale·u + offset, u_min, u_max)."),
        offset: num("Offset", "Scaling", "-", 0.0),
        u_min: num("Output minimum", "Limits", "-", -1e12)
            .help("Lower saturation limit applied to the driven command in target-attribute units."),
        u_max: num("Output maximum", "Limits", "-", 1e12)
            .help("Upper saturation limit applied to the driven command in target-attribute units (must be >= u_min)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_gain`.
    pub struct CtlGainParams {
        gain: num("Gain K", "Main", "-", 1.0)
            .help("Scalar multiplier K [-] applied to the input signal in y = K·u + b."),
        bias: num("Bias b", "Main", "-", 0.0)
            .help("Constant additive offset b [-] added after scaling in y = K·u + b."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_sum`.
    pub struct CtlSumParams {
        s1: num("Sign / weight s1", "Main", "-", 1.0)
            .help("Scalar weight s1 [-] multiplying input in1 in y = s1·u1 + s2·u2 + s3·u3 + bias."),
        s2: num("Sign / weight s2", "Main", "-", 1.0)
            .help("Scalar weight s2 [-] multiplying input in2 (set −1 for subtraction u1 − u2)."),
        s3: num("Sign / weight s3", "Main", "-", 0.0)
            .help("Scalar weight s3 [-] multiplying input in3 (0 ignores in3)."),
        bias: num("Bias", "Main", "-", 0.0)
            .help("Constant offset [-] added to the weighted sum of inputs."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_math`.
    pub struct CtlMathParams {
        op: choice("Operation", "Main", MATH_OPS, MATH_OPS[0])
            .help("Algebraic or transcendental function applied to in1 (and in2 for binary ops: Multiply, Divide, Pow, Min, Max, Hypot), or CustomExpr for a general expression of u1, u2 and t."),
        expr: text("Custom expression", "Main", "u1")
            .when("op", &["CustomExpr"])
            .help("Expression of u1 (or u), u2, t, pi, e and case parameters with + - * / ^ and the model expression functions: sqrt, abs, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, exp, ln, log10, floor, ceil, round, sign, min, max, pow, hypot, comparisons eq/ne/lt/gt/le/ge (1 or 0), if(cond, a, b), table(\"name\", x...) and mat(\"material\", \"property\", T). A syntax error or unknown name is a model-check error; a non-finite result (division by zero, ln of a negative number) outputs 0."),
        eps: num("Safe floor ε", "Numerics", "-", 1e-12)
            .help("Denominator / domain floor for Divide, Sqrt and Ln."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_filter`.
    pub struct CtlFilterParams {
        filter_type: choice("Filter type", "Main", FILTER_TYPES, FILTER_TYPES[0])
            .help("Continuous-time transfer-function topology discretized with the Tustin bilinear transform: 1st-order LP/HP, 2nd-order Butterworth LP/HP, 2nd-order Bandpass/Notch, or Lead-Lag."),
        tau: num("Time constant τ", "Main", "s", 0.1)
            .when("filter_type", &["1st-order LP", "1st-order HP"])
            .help("1st-order time constant τ = 1 / (2π·f_c)."),
        fc: num("Cutoff / center frequency f_c", "Main", "Hz", 10.0)
            .when("filter_type", &["Butterworth LP 2nd", "Butterworth HP 2nd", "Bandpass 2nd", "Notch 2nd"])
            .help("Corner (−3 dB) frequency for 2nd-order Butterworth LP/HP or center frequency [Hz] (> 0) for 2nd-order Bandpass/Notch filters."),
        q: num("Quality factor Q", "Main", "-", FRAC_1_SQRT_2)
            .when("filter_type", &["Bandpass 2nd", "Notch 2nd"]),
        tau1: num("Lead time constant τ1", "Main", "s", 0.1)
            .when("filter_type", &["Lead-Lag"])
            .help("Numerator (zero) time constant τ1 [s] in the Lead-Lag transfer function H(s) = K·(1 + τ1·s)/(1 + τ2·s) (τ1 > τ2 gives phase lead)."),
        tau2: num("Lag time constant τ2", "Main", "s", 0.02)
            .when("filter_type", &["Lead-Lag"])
            .help("Denominator (pole) time constant τ2 [s] (> 0) in H(s) = K·(1 + τ1·s)/(1 + τ2·s) (τ2 > τ1 gives phase lag)."),
        gain: num("DC / passband gain K", "Main", "-", 1.0)
            .help("Overall passband (or DC for LP/Lead-Lag) gain multiplier K [-] scaling the filter transfer function."),
        y0: num("Initial output y0", "Initial state", "-", 0.0)
            .help("Initial output value y0 [-] used to initialize the filter history at t = 0."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_state_space`.
    pub struct CtlStateSpaceParams {
        a_mat: text("Matrix A (n×n)", "Matrices", "-1")
            .help("Square n×n state dynamics matrix A [1/s] in dx/dt = A·x + B·u; enter as JSON ([[0,1],[-1,-0.2]]) or semicolon-separated rows ('0 1; -1 -0.2')."),
        b_mat: text("Matrix B (n×m)", "Matrices", "1")
            .help("Input matrix B (n rows by m <= 4 columns) mapping wired inputs in1..inm into state derivatives dx/dt = A·x + B·u."),
        c_mat: text("Matrix C (p×n)", "Matrices", "1")
            .help("Output matrix C (p <= 4 rows by n columns) mapping state x to wired outputs out1..outp in y = C·x + D·u."),
        d_mat: text("Matrix D (p×m)", "Matrices", "0")
            .help("Feedthrough matrix D (p rows by m columns) mapping wired inputs directly to outputs in y = C·x + D·u (enter 0 for strictly proper systems)."),
        x0: text("Initial state x0", "Initial state", "0")
            .help("Initial state vector x(0) of length n (comma-, space-, or semicolon-separated; a single scalar fills all states)."),
        method: choice("Integration method", "Numerics", SS_METHODS, SS_METHODS[0])
            .help("Time-stepping scheme for dx/dt = A·x + B·u: explicit 4th-order Runge-Kutta (RK4) or A-stable implicit Trapezoidal (Crank-Nicolson) for stiff dynamics."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_fmu`.
    pub struct CtlFmuParams {
        fmu: file("FMU file", "FMU", "Functional Mock-up Unit, FMI 2.0 or 3.0 Co-Simulation (a relative path is looked up in the working folder and in OMP_FMU_DIR; 'builtin:lag1' is built in)", &["fmu"])
            .help("Path to an FMI 2.0 or 3.0 Co-Simulation .fmu archive (relative paths search the working directory and OMP_FMU_DIR); 'builtin:lag1' selects the built-in first-order lag."),
        in_vars: text("Input variables", "FMU", "")
            .help("Names of Real variables of the FMU that the wired inputs in1, in2, ... set, separated by ';' (for example 'u' or 'Heater | Heat flow; Valve | Opening'). Inputs of the FMU that are not listed keep their start values."),
        out_vars: text("Output variables", "FMU", "")
            .help("Names of Real variables the outputs out1, out2, ... return, separated by ';'."),
        start_values: text("Start values and parameters", "FMU", "")
            .help("'name=value; name=value' applied before the initialization mode is left. The variable's type decides how the value is read: Real, Integer, Boolean (true / false) or String (optionally in quotes), so a String parameter switches a model variant of the FMU."),
        step: num("Communication step", "Numerics", "s", 0.0)
            .help("0: the FMU is stepped at every sample of the signal graph (every Run Setup step). A larger value steps it every that many seconds (the outputs are held in between, the inputs are taken at the communication points)."),
        tol: num("Relative tolerance", "Numerics", "-", 0.0)
            .help("Passed to the FMU in the experiment setup. 0: the FMU's default."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_rom`.
    pub struct CtlRomParams {
        source: choice("ROM source", "ROM", crate::rom::couple::SOURCES, crate::rom::couple::SOURCES[0])
            .help("File: a .omprom written by the ROM tools (omp::rom). Embedded: the ROM's JSON is stored in the model itself (attribute 'Embedded ROM'), so that the model carries it."),
        rom: file("ROM file", "ROM", "Reduced-order model written by omp::rom (.omprom; a relative path is looked up in the working folder and in OMP_ROM_DIR)", &["omprom", "json"])
            .when("source", &["File"])
            .help("Path to a reduced-order model (.omprom or .json) exported by omp::rom; relative paths search the working folder and OMP_ROM_DIR."),
        rom_data: text("Embedded ROM (JSON)", "ROM", "")
            .when("source", &["Embedded in the model"])
            .help("A ROM as written by omp::rom: the JSON text of a .omprom file (a reduced dynamical system or a parametric field ROM)."),
        probes: text("Field probe indices", "ROM", "")
            .help("Field ROM only: indices of the field values returned on out1, out2, ... separated by ';' (empty: the first values)."),
        with_std: boolean("With standard deviation", "ROM", false)
            .help("Field ROM only: the standard deviation of every probe follows the probe values on the next outputs."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_wasm`.
    pub struct CtlWasmParams {
        module: file("User-code module", "Module", "WebAssembly module (.wasm or WAT text .wat), or a native plugin (.so / .dylib / .dll, only with OMP_ALLOW_NATIVE_USERCODE=1); 'builtin:pi' is built in. A relative path is looked up in the working folder and in OMP_USERCODE_DIR", &["wasm", "wat"])
            .help("Path to a sandboxed WebAssembly (.wasm / .wat) module or native plugin (requires OMP_ALLOW_NATIVE_USERCODE=1); 'builtin:pi' runs the built-in PI controller. Relative paths search the working folder and OMP_USERCODE_DIR."),
        params: text("Parameters", "Module", "")
            .help("Numbers separated by ',' or ';' passed to the module's omp_init, e.g. '40, 4, 0, 1500'."),
        n_in: num("Wired inputs", "Module", "-", 2.0)
            .help("0..6: in1.. are passed to omp_step after [t, dt]."),
        n_out: num("Outputs", "Module", "-", 1.0)
            .help("1..6: the number of values omp_step returns (out1..)."),
        fuel: num("Fuel per step", "Limits", "-", 1.0e7)
            .help("About one per executed instruction; a module that uses it up stops the run with a 'fuel exhausted' error."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_onnx`.
    pub struct CtlOnnxParams {
        model_path: file("Policy model file", "Model", "ONNX policy (.onnx, via dynamic ONNX Runtime) or pure-Rust JSON MLP weights (.json). Relative paths search the working folder and OMP_ONNX_DIR. Leave empty to use inline 'weights_json'.", &["onnx", "json"])
            .help("Path to an ONNX policy (.onnx, loaded via dynamic ONNX Runtime) or pure-Rust JSON MLP weights (.json); relative paths search the working folder and OMP_ONNX_DIR. Leave empty to use inline 'weights_json'."),
        weights_json: text("Inline MLP weights (JSON)", "Model", "")
            .help("Inline pure-Rust MLP JSON: {\"layers\":[{\"weights\":[ [...] ],\"bias\":[...],\"activation\":\"tanh\"|\"relu\"|\"sigmoid\"|\"silu\"|\"elu\"|\"gelu\"|\"linear\"}],\"obs_mean\":[...],\"obs_std\":[...],\"act_scale\":[...],\"act_bias\":[...]}. Used when 'model_path' is empty (works without libonnxruntime)."),
        n_in: int("Observation inputs", "Model", 2)
            .help("1..8: wired inputs in1..inN passed to the policy."),
        n_out: int("Action outputs", "Model", 1)
            .help("1..8: policy outputs emitted on out1..outM."),
        rate: num("Policy update rate", "Timing", "Hz", 0.0)
            .help("Policy inference rate [Hz]. 0 evaluates at every simulation step; > 0 evaluates every 1/rate seconds and holds outputs (ZOH) in between."),
        delay_steps: int("Latency delay steps", "Timing", 0)
            .help("Discrete inference/actuator delay in policy ticks (0 = no delay; d > 0 emits the action computed d policy ticks earlier, zero-initialized)."),
        action_scale: num("Action scale", "Action", "-", 1.0)
            .help("Multiplicative scale applied to raw policy outputs before clamping: y = clamp(action_scale * a, action_min, action_max)."),
        action_min: num("Action lower limit", "Action", "-", -1e12)
            .help("Lower saturation limit applied to every scaled output."),
        action_max: num("Action upper limit", "Action", "-", 1e12)
            .help("Upper saturation limit applied to every scaled output."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_delay`.
    pub struct CtlDelayParams {
        tau: num("Delay time τ", "Main", "s", 0.1)
            .help("Pure transport delay duration τ [s] (>= 0) in y(t) = u(t − τ); 0 passes the input through without delay."),
        y0: num("Initial output (t < τ)", "Initial state", "-", 0.0)
            .help("Constant output value y0 [-] emitted during the initial fill interval t < τ before delayed input samples arrive."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_rate_limit`.
    pub struct CtlRateLimitParams {
        du_pos: num("Rising slew rate limit", "Limits", "1/s", 10.0)
            .help("Maximum positive rate of change dy/dt [signal units/s] (>= 0) allowed when the output is increasing."),
        du_neg: num("Falling slew rate limit", "Limits", "1/s", -10.0)
            .help("Maximum negative rate of change dy/dt [signal units/s] (<= 0) allowed when the output is decreasing."),
        y0: num("Initial output y0", "Initial state", "-", 0.0)
            .help("Initial output value y0 [-] at t = 0 when 'Initialize y0 from first input' is disabled."),
        init_from_input: boolean("Initialize y0 from first input", "Initial state", true)
            .help("When enabled, snaps the output at the first sample to the initial input u(0) instead of ramping from y0."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_saturate`.
    pub struct CtlSaturateParams {
        u_min: num("Lower limit u_min", "Limits", "-", -1.0)
            .help("Lower saturation bound u_min [-] on the output signal (must be <= u_max)."),
        u_max: num("Upper limit u_max", "Limits", "-", 1.0)
            .help("Upper saturation bound u_max [-] on the output signal (must be >= u_min)."),
        knee: num("Smooth tanh knee width (0: hard clamp)", "Limits", "-", 0.0)
            .help("Transition band width [-] inside [u_min, u_max] for C¹-smooth tanh saturation with unity core slope (0 = sharp hard clamp)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_relay`.
    pub struct CtlRelayParams {
        on_thresh: num("Switch-on threshold", "Thresholds", "-", 1.0)
            .help("Input level above or at which an OFF relay switches ON (u >= on_thresh -> output v_on); should be >= off_thresh for hysteresis."),
        off_thresh: num("Switch-off threshold", "Thresholds", "-", -1.0)
            .help("Input level below or at which an ON relay switches OFF (u <= off_thresh -> output v_off); difference on_thresh − off_thresh is the hysteresis deadband."),
        v_on: num("Output when ON", "Outputs", "-", 1.0)
            .help("Signal value [-] emitted while the relay is in the ON state."),
        v_off: num("Output when OFF", "Outputs", "-", 0.0)
            .help("Signal value [-] emitted while the relay is in the OFF state."),
        init_on: boolean("Initially ON", "Initial state", false)
            .help("Initial relay state at t = 0 before the first threshold crossing (true = starts ON at v_on, false = starts OFF at v_off)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_switch`.
    pub struct CtlSwitchParams {
        thresh: num("Threshold", "Main", "-", 0.5)
            .help("Switching threshold compared against control input 'sel': routes in_hi when sel satisfies the condition (>= or >), otherwise routes in_lo."),
        mode: choice("Condition", "Main", SWITCH_MODES, SWITCH_MODES[0]),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_mux`.
    pub struct CtlMuxParams {
        mode: choice("Combine mode", "Main", MUX_MODES, MUX_MODES[0]),
        w1: num("Weight w1", "Weights", "-", 1.0)
            .when("mode", &["Weighted sum"])
            .help("Scalar weight w1 [-] multiplying input in1 in Weighted sum mode."),
        w2: num("Weight w2", "Weights", "-", 0.0)
            .when("mode", &["Weighted sum"])
            .help("Scalar weight w2 [-] multiplying input in2 in Weighted sum mode."),
        w3: num("Weight w3", "Weights", "-", 0.0)
            .when("mode", &["Weighted sum"])
            .help("Scalar weight w3 [-] multiplying input in3 in Weighted sum mode."),
        w4: num("Weight w4", "Weights", "-", 0.0)
            .when("mode", &["Weighted sum"])
            .help("Scalar weight w4 [-] multiplying input in4 in Weighted sum mode."),
        n_inputs: num("Active input count (1–4)", "Main", "-", 4.0)
            .help("Number of active inputs (1..4) considered by Indexed select (clamps sel to 1..n_inputs), Average, Min and Max modes."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_lut1d`.
    pub struct CtlLut1dParams {
        table: text("Table asset name", "Table", "")
            .help("Name of a 1D TableAsset (overrides inline breakpoints when found)."),
        inline_x: text("Inline x breakpoints", "Table", "0, 1")
            .help("Comma- or space-separated strictly increasing input axis breakpoints x_0, x_1, ... used when no TableAsset is matched."),
        inline_y: text("Inline y values", "Table", "0, 1")
            .help("Comma- or space-separated output values y_0, y_1, ... matching the length of inline_x."),
        extrap: choice("Extrapolation", "Table", EXTRAP_MODES, EXTRAP_MODES[0])
            .help("Behavior outside the breakpoint range: Clamp holds the nearest endpoint value; Linear extrapolates using the end-segment slope."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_lut2d`.
    pub struct CtlLut2dParams {
        table: text("Table asset name", "Table", "")
            .help("Name of a 2D TableAsset (overrides inline grid when found)."),
        inline_x: text("Inline axis 1 (x)", "Table", "0, 1")
            .help("Comma- or space-separated strictly increasing breakpoints along axis 1 (mapped to in1)."),
        inline_y: text("Inline axis 2 (y)", "Table", "0, 1")
            .help("Comma- or space-separated strictly increasing breakpoints along axis 2 (mapped to in2)."),
        inline_z: text("Inline z grid (rows by x)", "Table", "0, 1; 1, 2")
            .help("Row-major output grid z(x, y) with rows (one per x breakpoint) separated by ';' and columns (along y) separated by ',' or spaces."),
        extrap: choice("Extrapolation", "Table", EXTRAP_MODES, EXTRAP_MODES[0])
            .help("Behavior outside either axis range: Clamp holds boundary values; Linear extrapolates bilinearly from the boundary cell."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_lut3d`.
    pub struct CtlLut3dParams {
        table: text("Table asset name", "Table", "")
            .help("Name of a 3D TableAsset."),
        inline_json: text("Inline 3D table JSON", "Table", "")
            .help("JSON object {\"axes\":[[x...],[y...],[z...]],\"values\":[...]} with strictly increasing axes and nx·ny·nz values in row-major order (used when no TableAsset is matched)."),
        extrap: choice("Extrapolation", "Table", EXTRAP_MODES, EXTRAP_MODES[0])
            .help("Behavior outside any axis domain: Clamp holds boundary values; Linear extrapolates trilinearly from the boundary cell."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_state_machine`.
    pub struct CtlStateMachineParams {
        states: text("States ('name=val; ...')", "FSM", "idle=0; active=1")
            .help("Semicolon-separated state definitions 'name=value' mapping each state name to the numeric signal emitted on 'out' (assigned 0-based state_id in listed order)."),
        initial_state: text("Initial state", "FSM", "idle")
            .help("Name of the active state at t = 0 (must match one of the state names defined in 'states')."),
        transitions: text("Transition rules", "FSM", "idle -> active when u1 > 0.5; active -> idle when u1 < 0.2")
            .help("Semicolon- or newline-separated rules: 'src -> dst when <cond>' with comparisons on u1, u2, u3, dwell, t joined by 'and'."),
        min_dwell: num("Global minimum dwell time", "FSM", "s", 0.0)
            .help("Minimum time [s] (>= 0) the machine must remain in a state after entering before any outgoing transition can fire (prevents rapid chattering)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_pid_gs`.
    pub struct CtlPidGsParams {
        sched_pts: text("Scheduling breakpoints s", "Schedule", "0, 1")
            .help("Strictly increasing breakpoints of the scheduling variable 'sched' used to linearly interpolate inline K_p, K_i and K_d gain schedules."),
        kp_pts: text("K_p(s) values", "Schedule", "1, 1")
            .help("Proportional gain values K_p(s) corresponding to 'sched_pts' (overridden if 'kp_table' names a valid TableAsset)."),
        ki_pts: text("K_i(s) values", "Schedule", "0, 0")
            .help("Integral gain values K_i(s) [1/s] corresponding to 'sched_pts' (overridden if 'ki_table' names a valid TableAsset)."),
        kd_pts: text("K_d(s) values", "Schedule", "0, 0")
            .help("Derivative gain values K_d(s) [s] corresponding to 'sched_pts' (overridden if 'kd_table' names a valid TableAsset)."),
        kp_table: text("K_p TableAsset (optional)", "Schedule", "")
            .help("Optional 1D TableAsset name supplying K_p(sched) in place of inline 'kp_pts'."),
        ki_table: text("K_i TableAsset (optional)", "Schedule", "")
            .help("Optional 1D TableAsset name supplying K_i(sched) in place of inline 'ki_pts'."),
        kd_table: text("K_d TableAsset (optional)", "Schedule", "")
            .help("Optional 1D TableAsset name supplying K_d(sched) in place of inline 'kd_pts'."),
        kd_tau: num("Derivative filter τ_f", "Gains", "s", 0.01)
            .help("First-order low-pass filter time constant τ_f [s] on the measurement derivative dy/dt (0 = unfiltered difference quotient)."),
        bias: num("Output bias", "Gains", "-", 0.0)
            .help("Constant feed-forward offset [-] added to the PID output before clamping to [u_min, u_max]."),
        u_min: num("Output minimum", "Limits", "-", -1e9)
            .help("Lower saturation limit u_min [-] on the controller output 'out' (must be <= u_max)."),
        u_max: num("Output maximum", "Limits", "-", 1e9)
            .help("Upper saturation limit u_max [-] on the controller output 'out' (must be >= u_min)."),
        antiwindup: boolean("Anti-windup", "Limits", true)
            .help("Clamping anti-windup: pauses integral accumulation when the output sits at u_min or u_max and the error drives it further into saturation."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_dq0`.
    pub struct CtlDq0Params {
        mode: choice("Direction", "Main", DQ0_MODES, DQ0_MODES[0]),
        scaling: choice("Scaling", "Main", DQ0_SCALES, DQ0_SCALES[0])
            .help("Amplitude-invariant (k = 2/3, k0 = 1/3) preserves peak phase amplitude in dq0; Power-invariant (k = √(2/3), k0 = 1/√3) is orthogonal and preserves instantaneous 3-phase power."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_pll`.
    pub struct CtlPllParams {
        f_nom: num("Nominal frequency f_nom", "Main", "Hz", 60.0)
            .help("Nominal grid frequency f_nom [Hz] (> 0) providing the feed-forward angular speed ω_nom = 2π·f_nom of the PLL oscillator."),
        kp: num("Loop filter K_p", "Gains", "rad/(s·pu)", 180.0)
            .help("Proportional gain K_p [rad/(s·pu)] of the SRF-PLL PI loop filter regulating v_q to zero (sets tracking bandwidth and damping)."),
        ki: num("Loop filter K_i", "Gains", "rad/(s²·pu)", 16000.0)
            .help("Integral gain K_i [rad/(s²·pu)] of the SRF-PLL PI loop filter eliminating steady-state frequency and phase error."),
        normalize: boolean("Normalize v_q by voltage magnitude", "Gains", true)
            .help("Divides the phase error v_q by max(√(v_d² + v_q²), v_min) so loop dynamics stay independent of grid voltage sag/swell amplitude."),
        v_min: num("Minimum magnitude floor", "Gains", "V", 1e-3)
            .help("Lower voltage magnitude clamp [V] (> 0) preventing division by zero during deep voltage sags when normalization is enabled."),
        f_min: num("Minimum frequency", "Limits", "Hz", 40.0),
        f_max: num("Maximum frequency", "Limits", "Hz", 80.0),
        theta0: num("Initial phase θ0", "Initial state", "rad", 0.0)
            .help("Initial estimated electrical phase angle θ(0) [rad] wrapped into [0, 2π) at t = 0."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_grid_fault`.
    pub struct CtlGridFaultParams {
        v_peak: num("Nominal phase peak voltage", "Grid", "V", 325.27)
            .help("Nominal phase-to-neutral peak voltage [V] of the internal 3-phase generator when va_in/vb_in/vc_in are unwired (325.27 V ≈ 230 V_rms)."),
        freq: num("Grid frequency", "Grid", "Hz", 60.0)
            .help("Fundamental grid frequency [Hz] used by the internal 3-phase generator and the dq0 reference angle during fault modulation."),
        phase0_deg: num("Initial phase angle", "Grid", "deg", 0.0)
            .help("Initial electrical phase angle [deg] of phase A at t = 0 (cos(ω·t + phase0))."),
        t_fault: num("Fault start time t_fault", "Fault", "s", 0.1)
            .help("Simulation time [s] when the fault window begins (fault_active switches to 1 for t_fault <= t <= t_clear)."),
        t_clear: num("Fault clear time t_clear", "Fault", "s", 0.25)
            .help("Simulation time [s] when the fault clears and nominal voltage is restored."),
        v_rem: num("Remaining positive-sequence fraction", "Fault", "-", 0.2)
            .help("< 1 for LVRT sag, > 1 for HVRT swell."),
        v_neg: num("Negative-sequence fraction", "Fault", "-", 0.0)
            .help("Per-unit negative-sequence voltage component [-] superimposed during the fault window to model asymmetric/unbalanced faults (0 = balanced)."),
        phase_jump_deg: num("Phase jump Δφ during fault", "Fault", "deg", 0.0)
            .help("Sudden positive-sequence phase-angle shift Δφ [deg] applied throughout the fault window [t_fault, t_clear]."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_wireless_tx`.
    pub struct CtlWirelessTxParams {
        tag: text("Bus tag", "Bus", "sig_1")
            .help("Channel name on the wireless signal bus; any Wireless Signal Receiver with the same tag receives this signal in topological order."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `ctl_wireless_rx`.
    pub struct CtlWirelessRxParams {
        tag: text("Bus tag", "Bus", "sig_1")
            .help("Channel name on the wireless signal bus matching a Wireless Signal Transmitter's tag."),
        default_val: num("Default / initial value", "Bus", "-", 0.0)
            .help("Value [-] emitted on 'out' before any matching transmitter has published (or when no transmitter shares this tag)."),
    }
}
