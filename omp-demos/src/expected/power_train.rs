//! Expected values of the power-train examples (topic "Power train").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- rotary line: bevel gearbox ratio r = 0.5, 2 N m on the input shaft (0.01 kg m^2), output shaft 0.02 kg m^2, flywheel 0.05 kg m^2:
    // (I_in / r + r (I_out + I_fly)) dw_out/dt = T gives dw_out/dt = 2 / 0.055 = 36.364 rad/s^2, w_out(1 s) = 36.364 rad/s, w_in = w_out / r.
    ex(
        "driveline_bevel_motors",
        0,
        "OutShaft",
        "speed",
        Stat::Final,
        36.3636,
        Tol::Rel(1e-3),
        "output speed after 1 s from the reduced inertia",
    ),
    ex("driveline_bevel_motors", 0, "InShaft", "speed", Stat::Final, 72.7273, Tol::Rel(1e-3), "input speed w_out / r"),
    ex(
        "driveline_bevel_motors",
        0,
        "Flywheel",
        "angular velocity x",
        Stat::Final,
        36.3636,
        Tol::Rel(1e-3),
        "the flywheel turns with the output shaft",
    ),
    // --- linear line: a = T / (I + m) = 10 / (1 + 2) = 3.333 m/s^2, x(1 s) = 1.6667 m (the description reports 1.668 m, the implicit step).
    ex(
        "driveline_bevel_motors",
        0,
        "SlideShaft",
        "speed",
        Stat::Final,
        3.33333,
        Tol::Rel(1e-3),
        "v = T t / (I + m) at 1 s",
    ),
    ex(
        "driveline_bevel_motors",
        0,
        "Carriage",
        "position x",
        Stat::Final,
        1.66667,
        Tol::Rel(2e-3),
        "x = a t^2 / 2 at 1 s",
    ),
    // --- motor-driven gearbox with ratio -0.25 at 50 rad/s: the output turns at -12.5 rad/s.
    ex(
        "shaft_gearbox",
        0,
        "OutputShaft",
        "speed",
        Stat::Final,
        -12.5,
        Tol::Rel(1e-3),
        "w_out = ratio w_in = -0.25 * 50 rad/s",
    ),
    // --- three inertias J = diag(1.2, 0.4, 0.8) kg m^2 on torsion springs, K = [[70, -20, 0], [-20, 30, -10], [0, -10, 10]] 1e3 N m/rad:
    // f_i = sqrt(eig(J^-1 K)) / (2 pi) = 12.8648, 31.9231 and 50.0940 Hz (eigenvalues of J^-1 K computed independently).
    ex(
        "torsional_modal",
        0,
        "Modal",
        "frequency",
        Stat::ModeFreq(0),
        12.8648,
        Tol::Rel(1e-4),
        "first torsional natural frequency",
    ),
    ex(
        "torsional_modal",
        0,
        "Modal",
        "frequency",
        Stat::ModeFreq(1),
        31.9231,
        Tol::Rel(1e-4),
        "second torsional natural frequency",
    ),
    ex(
        "torsional_modal",
        0,
        "Modal",
        "frequency",
        Stat::ModeFreq(2),
        50.0940,
        Tol::Rel(1e-4),
        "third torsional natural frequency",
    ),
];
