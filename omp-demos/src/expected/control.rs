//! Expected values of the control-signal examples (topic "Control systems").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- Signal Math reference bench: x = 2, y = -3, z = 3, constant outputs
    ex("ctl_math_operator_reference", 0, "Mul", "out", Stat::Final, -6.0, Tol::Rel(1e-6), "x y for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Div", "out", Stat::Final, -0.666666667, Tol::Rel(1e-6), "x / y for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Abs", "out", Stat::Final, 3.0, Tol::Rel(1e-6), "|y| for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Sqrt", "out", Stat::Final, 1.41421356, Tol::Rel(1e-6), "sqrt(x) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Sin", "out", Stat::Final, 0.909297427, Tol::Rel(1e-6), "sin(x) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Cos", "out", Stat::Final, -0.416146837, Tol::Rel(1e-6), "cos(x) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Exp", "out", Stat::Final, 7.3890561, Tol::Rel(1e-6), "exp(x) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Ln", "out", Stat::Final, 1.09861229, Tol::Rel(1e-6), "ln(z) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Pow", "out", Stat::Final, 8.0, Tol::Rel(1e-6), "x^z for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Min", "out", Stat::Final, -3.0, Tol::Rel(1e-6), "min(x, y) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Max", "out", Stat::Final, 2.0, Tol::Rel(1e-6), "max(x, y) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Hypot", "out", Stat::Final, 3.60555128, Tol::Rel(1e-6), "sqrt(x^2 + y^2) for x = 2, y = -3, z = 3"),
    ex("ctl_math_operator_reference", 0, "Expr", "out", Stat::Final, -2.98566547, Tol::Rel(1e-6), "u1 u2 + sin(t) hypot(u1, u2) with the time of the previous 10 ms step, t = 0.99 s"),
    // --- filters at 50 Hz, window 0.3 to 0.5 s (10 cycles, after the Q = 5 filters settle): amplitude = half the peak-to-peak; 1 % covers the Tustin warping at 10 kHz sampling
    ex("ctl_filter_types_dq0_roundtrip", 0, "HP1", "out", Stat::PeakToPeak(0.3, 0.5), 1.414214, Tol::Rel(0.01), "peak-to-peak of the 50 Hz amplitude: first-order high-pass at its corner: 1/sqrt(2)"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "LP2", "out", Stat::PeakToPeak(0.3, 0.5), 1.414214, Tol::Rel(0.01), "peak-to-peak of the 50 Hz amplitude: Butterworth low-pass at f_c: 1/sqrt(2)"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "HP2", "out", Stat::PeakToPeak(0.3, 0.5), 1.414214, Tol::Rel(0.01), "peak-to-peak of the 50 Hz amplitude: Butterworth high-pass at f_c: 1/sqrt(2)"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "BP2", "out", Stat::PeakToPeak(0.3, 0.5), 2.000000, Tol::Rel(0.01), "peak-to-peak of the 50 Hz amplitude: band-pass at its centre: 1"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "Lead", "out", Stat::PeakToPeak(0.3, 0.5), 3.552984, Tol::Rel(0.01), "peak-to-peak of the 50 Hz amplitude: lead-lag: sqrt(1 + (w tau1)^2) / sqrt(1 + (w tau2)^2)"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "Notch", "out", Stat::PeakToPeak(0.3, 0.5), 0.0, Tol::Abs(2e-3), "notch at its centre frequency: amplitude below 1e-3"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "VmagPow", "out", Stat::Final, 122.474487, Tol::Rel(1e-6), "power-invariant dq0 magnitude of a 100 V peak balanced set: 100 sqrt(3/2)"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "ParkAmp", "out2", Stat::MaxAbs, 100.0, Tol::Rel(1e-6), "amplitude-invariant Park transform: the 100 V peak lands on one axis"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "ParkAmp", "out1", Stat::MaxAbs, 0.0, Tol::Abs(1e-6), "the other axis stays at zero"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "ErrA", "out", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "abc -> dq0 -> abc round trip reproduces phase A"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "ErrB", "out", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "abc -> dq0 -> abc round trip reproduces phase B"),
    ex("ctl_filter_types_dq0_roundtrip", 0, "ErrC", "out", Stat::MaxAbs, 0.0, Tol::Abs(1e-9), "abc -> dq0 -> abc round trip reproduces phase C"),
    // --- thermostat: tau = C / G = 50 s, full-power asymptote 400 K; warm-up to 335 K takes tau ln(100 / 65) = 21.54 s; relay on-time tau ln(65 / 55) = 8.35 s, off-time tau ln(45 / 35) = 12.57 s, period 20.92 s
    ex("ctl_thermostat_relay_state_machine", 0, "Plant", "temperature", Stat::CrossUp(335.0), 21.5391, Tol::Abs(0.3), "first-order warm-up from 300 K towards 400 K (0.1 s output step, state machine switches a step later)"),
    ex("ctl_thermostat_relay_state_machine", 0, "Plant", "temperature", Stat::Period(40.0), 20.9184, Tol::Rel(0.03), "limit cycle between 335 K and 345 K"),
    ex("ctl_thermostat_relay_state_machine", 0, "Plant", "temperature", Stat::Max, 345.0, Tol::Abs(0.2), "relay switches off at +5 K above the 340 K set point"),
    // --- gain-scheduled PID on a 500 J/K mass with a 10 W/K loss: steady state T = T_sp = 350 K and the heater delivers G (T - T_amb) = 500 W
    ex("ctl_wired_cascade_and_wireless", 0, "Plant", "temperature", Stat::Final, 350.0, Tol::Abs(0.1), "integral action holds the set point"),
    ex("ctl_wired_cascade_and_wireless", 0, "Heater", "heat flow", Stat::Final, 500.0, Tol::Rel(0.01), "energy balance: G (T - T_amb) = 10 W/K x 50 K"),
    // --- three-phase PLL, 60 Hz, 230 V rms (325.27 V peak), 50 % sag from 0.1 to 0.2 s
    ex("ctl_grid_pll_lvrt_dq0", 0, "PLL", "freq", Stat::Final, 60.0, Tol::Abs(0.01), "the PLL locks to the grid frequency"),
    ex("ctl_grid_pll_lvrt_dq0", 0, "PLL", "vd", Stat::Final, 325.2691, Tol::Rel(1e-3), "locked: v_d = V_peak = 230 sqrt(2)"),
    ex("ctl_grid_pll_lvrt_dq0", 0, "PLL", "vq", Stat::Final, 0.0, Tol::Abs(0.01), "locked: v_q = 0"),
    ex("ctl_grid_pll_lvrt_dq0", 0, "PLL", "vd", Stat::Min, 162.6346, Tol::Rel(0.01), "50 % positive-sequence sag: v_d falls to half"),
    ex("ctl_grid_pll_lvrt_dq0", 0, "Vbus", "current", Stat::Final, 32.5269, Tol::Rel(1e-3), "v_d across 10 ohm"),
    // --- lookup tables on ramps u = 2 (t - 0.01), 1.5 (t - 0.01), t - 0.01 (one 10 ms step lag): at t = 0.5 s u = (0.98, 0.735, 0.49), inside the tables
    ex("ctl_lookup_tables_extrapolation_cases", 0, "Table1D", "out", Stat::At(0.5), 3.8800, Tol::Rel(1e-4), "1 + 6 (0.98 - 0.5) inside the table"),
    ex("ctl_lookup_tables_extrapolation_cases", 1, "Table1D", "out", Stat::At(0.5), 3.8800, Tol::Rel(1e-4), "1 + 6 (0.98 - 0.5) inside the table"),
    ex("ctl_lookup_tables_extrapolation_cases", 0, "Table2D", "out", Stat::At(0.5), 4.8559, Tol::Rel(1e-4), "2 u1 + u2 + 3 u1 u2 inside the table"),
    ex("ctl_lookup_tables_extrapolation_cases", 1, "Table2D", "out", Stat::At(0.5), 4.8559, Tol::Rel(1e-4), "2 u1 + u2 + 3 u1 u2 inside the table"),
    ex("ctl_lookup_tables_extrapolation_cases", 0, "Table3D", "out", Stat::At(0.5), 5.8800, Tol::Rel(1e-4), "4 u1 + 2 u2 + u3 inside the table"),
    ex("ctl_lookup_tables_extrapolation_cases", 1, "Table3D", "out", Stat::At(0.5), 5.8800, Tol::Rel(1e-4), "4 u1 + 2 u2 + u3 inside the table"),
    // end of the run, u = (1.98, 1.485, 0.99): clamp holds the edge value (case 0), linear continues the outermost cell (case 1)
    ex("ctl_lookup_tables_extrapolation_cases", 0, "Table1D", "out", Stat::Final, 4.0000, Tol::Rel(1e-4), "clamp: edge value 4"),
    ex("ctl_lookup_tables_extrapolation_cases", 1, "Table1D", "out", Stat::Final, 9.8800, Tol::Rel(1e-4), "linear extrapolation: 4 + 6 (1.98 - 1)"),
    ex("ctl_lookup_tables_extrapolation_cases", 0, "Table2D", "out", Stat::Final, 6.0000, Tol::Rel(1e-4), "clamp: edge value 6"),
    ex("ctl_lookup_tables_extrapolation_cases", 1, "Table2D", "out", Stat::Final, 14.2659, Tol::Rel(1e-4), "linear extrapolation: 2 u1 + u2 + 3 u1 u2"),
    ex("ctl_lookup_tables_extrapolation_cases", 0, "Table3D", "out", Stat::Final, 6.9900, Tol::Rel(1e-4), "clamp: clamped corner: 4 + 2 + 0.99"),
    ex("ctl_lookup_tables_extrapolation_cases", 1, "Table3D", "out", Stat::Final, 11.8800, Tol::Rel(1e-4), "linear extrapolation: 4 u1 + 2 u2 + u3"),
    // --- signal graph without a plant: outputs at the last sample are the values of the previous step, t = 3.95 s (A = 2 sin 2 pi t, B = t, C = 1)
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Mux Weighted sum", "out", Stat::Final, -0.643034, Tol::Abs(1e-5), "A + 0.5 B - 2 C"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Mux Average", "out", Stat::Final, 1.443989, Tol::Abs(1e-5), "(A + B + C) / 3"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Mux Min", "out", Stat::Final, -0.618034, Tol::Abs(1e-5), "min(A, B, C)"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Mux Max", "out", Stat::Final, 3.950000, Tol::Abs(1e-5), "max(A, B, C)"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Switch >=", "out", Stat::Final, 10.0, Tol::Abs(1e-9), "selector 2 >= threshold 2 picks the high input"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Switch >", "out", Stat::Final, -10.0, Tol::Abs(1e-9), "strict > picks the low input"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Lag RK4", "out1", Stat::Final, 0.9996293, Tol::Abs(1e-5), "x' = -2 x + 2 u: 1 - exp(-2 t) at t = 3.95 s"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Lag trapezoidal", "out1", Stat::Final, 0.9996317, Tol::Abs(1e-5), "trapezoidal rule: 1 - ((1 - a h / 2) / (1 + a h / 2))^n, n = 79"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Osc trapezoidal", "out1", Stat::Final, 0.870138, Tol::Abs(1e-4), "trapezoidal rule rotates the state by 2 atan(w h / 2) per step: cos(79 theta)"),
    ex("ctl_signal_combiners_switch_conditions_trapezoidal_state_space", 0, "Osc RK4", "out1", Stat::Final, 0.951057, Tol::Abs(3e-3), "cos(2 pi 3.95); RK4 at h = 0.05 s accumulates a phase error of about 2e-3 over 79 steps"),
    // --- Smith predictor on e^(-s) / (s + 1) with PI (2, 2): the delay is removed from the loop, the output settles at the set point 1 without overshoot
    ex("ctl_smith_predictor_dead_time", 1, "YMeas", "out", Stat::Final, 1.0, Tol::Abs(0.01), "unit set-point step is reached"),
    ex("ctl_smith_predictor_dead_time", 1, "YMeas", "out", Stat::Max, 1.0, Tol::Abs(0.01), "no overshoot with the nominal model"),
];
