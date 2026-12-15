#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Signal combiners, threshold switch and state-space integrators of the control signal graph, driven by analytic signals. Reference: Ogata, Modern Control Engineering (state-space solution; trapezoidal rule is the Cayley map, A-stable and norm-preserving for an undamped oscillator).
pub fn build() -> Project {
    let mut b = B::new(
        "Signal combiners, switch conditions and state-space methods (control test bench)",
        concat!(
            "Signal-graph test bench without a plant. Three signals are generated from the time t: A = 2 sin(2 pi t), B = t and C = 1. Four Signal Mux blocks combine the first three inputs with the modes 'Weighted sum' (w = 1, 0.5, -2), 'Average', 'Min' and 'Max'. Two Signal Switch blocks compare a constant selector 2 with the threshold 2 and pick +10 or -10: the condition '>=' selects the high input (10), the strict '>' the low input (-10). Four State-Space blocks integrate a first-order lag (x' = -2 x + 2 u, y = x, u = 1) and an undamped oscillator (omega = 2 pi, x0 = (1, 0), outputs x and v/omega) with the RK4 and the Trapezoidal method at the fixed step 0.05 s, 4 s.
",
            "Analytic checks (the signal graph is evaluated once per step and holds its values, so every output at a sample is the value of the previous step): the mux outputs equal A + 0.5 B - 2 C, (A + B + C)/3, min(A, B, C) and max(A, B, C) at every sample (largest difference 0, final values -0.643, 1.444, -0.618, 3.950). Switch outputs 10 and -10. The trapezoidal lag follows y_n = 1 - ((1 - a h/2)/(1 + a h/2))^n exactly (a = 2, h = 0.05, difference 7e-16), the RK4 lag the exponential 1 - exp(-2 t) (final 0.99963 against 0.99963). For the oscillator the trapezoidal rule keeps the radius sqrt(x^2 + (v/omega)^2) at exactly 1 (simulated 0.99999999 at 4 s) and advances the phase 2 atan(omega h/2) = 0.31161 rad per step instead of 0.31416, so x(4 s) = cos(79 * 0.31161) = 0.8701 (simulated 0.8701, the exact oscillator gives 0.951); RK4 advances the phase accurately (0.31413 rad) but damps the amplitude by |R(i omega h)| = 0.999993 per step, i.e. a radius of 0.99948 after 79 steps (simulated 0.99948).",
        ),
    );
    let signal_a = b.add(
        "ctl_math",
        "Signal A",
        60.0,
        60.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("2*sin(2*pi*t)")),
        ],
    );
    let signal_b = b.add(
        "ctl_math",
        "Signal B",
        60.0,
        200.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("t")),
        ],
    );
    let signal_c = b.add(
        "ctl_math",
        "Signal C",
        60.0,
        340.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("1")),
        ],
    );
    let mux_weighted_sum = b.add(
        "ctl_mux",
        "Mux Weighted sum",
        320.0,
        40.0,
        &[
            ("mode", ch("Weighted sum")),
            ("n_inputs", n(3.0)),
            ("w1", n(1.0)),
            ("w2", n(0.5)),
            ("w3", n(-2.0)),
            ("w4", n(0.0)),
        ],
    );
    let mux_average = b.add(
        "ctl_mux",
        "Mux Average",
        320.0,
        150.0,
        &[
            ("mode", ch("Average")),
            ("n_inputs", n(3.0)),
        ],
    );
    let mux_min = b.add(
        "ctl_mux",
        "Mux Min",
        320.0,
        260.0,
        &[
            ("mode", ch("Min")),
            ("n_inputs", n(3.0)),
        ],
    );
    let mux_max = b.add(
        "ctl_mux",
        "Mux Max",
        320.0,
        370.0,
        &[
            ("mode", ch("Max")),
            ("n_inputs", n(3.0)),
        ],
    );
    let level = b.add(
        "ctl_math",
        "Level",
        60.0,
        520.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("2")),
        ],
    );
    let switch = b.add(
        "ctl_switch",
        "Switch >=",
        320.0,
        520.0,
        &[
            ("thresh", n(2.0)),
            ("mode", ch(">=")),
        ],
    );
    let switch2 = b.add(
        "ctl_switch",
        "Switch >",
        320.0,
        640.0,
        &[
            ("thresh", n(2.0)),
            ("mode", ch(">")),
        ],
    );
    let hi = b.add(
        "ctl_math",
        "Hi",
        60.0,
        640.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("10")),
        ],
    );
    let lo = b.add(
        "ctl_math",
        "Lo",
        60.0,
        760.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("-10")),
        ],
    );
    let lag_rk4 = b.add(
        "ctl_state_space",
        "Lag RK4",
        620.0,
        60.0,
        &[
            ("a_mat", txt("-2")),
            ("b_mat", txt("2")),
            ("c_mat", txt("1")),
            ("d_mat", txt("0")),
            ("x0", txt("0")),
            ("method", ch("RK4")),
        ],
    );
    let lag_trapezoidal = b.add(
        "ctl_state_space",
        "Lag trapezoidal",
        620.0,
        160.0,
        &[
            ("a_mat", txt("-2")),
            ("b_mat", txt("2")),
            ("c_mat", txt("1")),
            ("d_mat", txt("0")),
            ("x0", txt("0")),
            ("method", ch("Trapezoidal")),
        ],
    );
    let osc_rk4 = b.add(
        "ctl_state_space",
        "Osc RK4",
        620.0,
        300.0,
        &[
            ("a_mat", txt("0 1; -39.4784176 0")),
            ("b_mat", txt("0; 0")),
            ("c_mat", txt("1 0; 0 0.15915494")),
            ("d_mat", txt("0; 0")),
            ("x0", txt("1 0")),
            ("method", ch("RK4")),
        ],
    );
    let osc_trapezoidal = b.add(
        "ctl_state_space",
        "Osc trapezoidal",
        620.0,
        400.0,
        &[
            ("a_mat", txt("0 1; -39.4784176 0")),
            ("b_mat", txt("0; 0")),
            ("c_mat", txt("1 0; 0 0.15915494")),
            ("d_mat", txt("0; 0")),
            ("x0", txt("1 0")),
            ("method", ch("Trapezoidal")),
        ],
    );
    b.con(signal_a, "out", mux_weighted_sum, "in1");
    b.con(signal_b, "out", mux_weighted_sum, "in2");
    b.con(signal_c, "out", mux_weighted_sum, "in3");
    b.con(signal_a, "out", mux_average, "in1");
    b.con(signal_b, "out", mux_average, "in2");
    b.con(signal_c, "out", mux_average, "in3");
    b.con(signal_a, "out", mux_min, "in1");
    b.con(signal_b, "out", mux_min, "in2");
    b.con(signal_c, "out", mux_min, "in3");
    b.con(signal_a, "out", mux_max, "in1");
    b.con(signal_b, "out", mux_max, "in2");
    b.con(signal_c, "out", mux_max, "in3");
    b.con(hi, "out", switch, "in_hi");
    b.con(lo, "out", switch, "in_lo");
    b.con(level, "out", switch, "sel");
    b.con(hi, "out", switch2, "in_hi");
    b.con(lo, "out", switch2, "in_lo");
    b.con(level, "out", switch2, "sel");
    b.con(signal_c, "out", lag_rk4, "in1");
    b.con(signal_c, "out", lag_trapezoidal, "in1");
    b.con(signal_c, "out", osc_rk4, "in1");
    b.con(signal_c, "out", osc_trapezoidal, "in1");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 4.0;
s.dt = 0.05;
s.out_dt = 0.05;
    b.p
}
