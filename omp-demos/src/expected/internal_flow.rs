//! Expected values of the finite-volume flow examples (topic "Internal flow (finite volume)"). The values are read from the
//! result metrics of the flow component (`Stat::Metric`, `comp` = component, `channel` = metric name).
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- two-fluid bubble column: in the developed flow the slip is the terminal velocity of one bubble and each phase conserves its
    // volume flow, so the hold-up solves j_d / alpha - j_c / (1 - alpha) = u_r (Zuber and Findlay 1965, C_0 = 1).
    // 2 mm bubbles, j_c = 0.1 m/s, j_d = 0.02 m/s, Schiller-Naumann drag: 3/4 C_D rho_c u_r^2 / d = (rho_c - rho_d) g gives u_r = 0.20813 m/s, alpha = 0.063510
    ex("twofluid_bubble_column", 0, "Bubble column", "terminal slip (single bubble)", Stat::Metric, 0.20813, Tol::Rel(1e-3), "terminal velocity with Schiller-Naumann drag, d = 2 mm"),
    ex("twofluid_bubble_column", 0, "Bubble column", "gas hold-up (upper half)", Stat::Metric, 0.063510, Tol::Rel(2e-3), "drift-flux hold-up for u_r = 0.20813 m/s"),
    // Stokes regime, j_d = 5 mm/s: u_r = (rho_c - rho_d) g d^2 / (18 mu): 5.4326 mm/s (100 um, alpha = 0.045378) and 1.3581 mm/s (50 um, alpha = 0.047039)
    ex("twofluid_stokes_drag_no_slip_cases", 0, "Bubble column", "terminal slip (single bubble)", Stat::Metric, 5.43256e-3, Tol::Rel(1e-3), "Stokes terminal velocity of a 100 um bubble"),
    ex("twofluid_stokes_drag_no_slip_cases", 0, "Bubble column", "gas hold-up (upper half)", Stat::Metric, 0.045378, Tol::Rel(2e-3), "drift-flux hold-up, 100 um bubbles"),
    ex("twofluid_stokes_drag_no_slip_cases", 1, "Bubble column", "terminal slip (single bubble)", Stat::Metric, 1.35814e-3, Tol::Rel(1e-3), "Stokes terminal velocity of a 50 um bubble"),
    ex("twofluid_stokes_drag_no_slip_cases", 1, "Bubble column", "gas hold-up (upper half)", Stat::Metric, 0.047039, Tol::Rel(2e-3), "drift-flux hold-up, 50 um bubbles"),
    // Schiller-Naumann drag, 100 um: u_r = 4.9718 mm/s (8.5 % below Stokes), alpha = 0.045560
    ex(
        "twofluid_stokes_drag_no_slip_cases",
        2,
        "Bubble column",
        "terminal slip (single bubble)",
        Stat::Metric,
        4.97177e-3,
        Tol::Rel(1e-3),
        "terminal velocity with C_D = 24 / Re (1 + 0.15 Re^0.687), 100 um",
    ),
    ex("twofluid_stokes_drag_no_slip_cases", 2, "Bubble column", "gas hold-up (upper half)", Stat::Metric, 0.045560, Tol::Rel(2e-3), "drift-flux hold-up, Schiller-Naumann drag"),
    // --- lid-driven cavity, Re = 100 (Ghia, Ghia and Shin 1982): minimum centreline u/U = -0.2109; second-order schemes (cases 0, 1, 3, 4) stay within 0.01 of the tabulated profiles.
    ex("fvm_cavity_discretisation_cases", 0, "Cavity", "minimum u / U on the vertical centreline", Stat::Metric, -0.2109, Tol::Rel(0.01), "Ghia 1982, Re = 100: linear upwind, SIMPLEC"),
    ex("fvm_cavity_discretisation_cases", 0, "Cavity", "max |u/U − Ghia 1982| (vertical centreline)", Stat::Metric, 0.0, Tol::Abs(0.01), "deviation from the Ghia table, linear upwind"),
    ex("fvm_cavity_discretisation_cases", 0, "Cavity", "max |v/U − Ghia 1982| (horizontal centreline)", Stat::Metric, 0.0, Tol::Abs(0.01), "deviation from the Ghia table, linear upwind"),
    ex("fvm_cavity_discretisation_cases", 1, "Cavity", "max |u/U − Ghia 1982| (vertical centreline)", Stat::Metric, 0.0, Tol::Abs(0.01), "deviation from the Ghia table, central differences"),
    ex(
        "fvm_cavity_discretisation_cases",
        3,
        "Cavity",
        "max |u/U − Ghia 1982| (vertical centreline)",
        Stat::Metric,
        0.0,
        Tol::Abs(0.01),
        "deviation from the Ghia table, SIMPLE with central differences and CG + AMG",
    ),
    ex(
        "fvm_cavity_discretisation_cases",
        4,
        "Cavity",
        "max |u/U − Ghia 1982| (vertical centreline)",
        Stat::Metric,
        0.0,
        Tol::Abs(0.01),
        "deviation from the Ghia table, SIMPLE with the direct pressure solver",
    ),
    ex("fvm_cavity_discretisation_cases", 0, "Cavity", "mass imbalance (max cell, relative)", Stat::Metric, 0.0, Tol::Abs(1e-9), "every cell conserves mass to 1e-11 of its throughput"),
    ex("fvm_cavity_discretisation_cases", 4, "Cavity", "mass imbalance (max cell, relative)", Stat::Metric, 0.0, Tol::Abs(1e-9), "every cell conserves mass (direct pressure solver)"),
    // --- Couette start-up, nu = 1e-3 m^2/s, H = 10 mm, U = 1 m/s: u/U = (1 - y/H) - sum 2/(n pi) sin(n pi y/H) exp(-n^2 pi^2 nu t / H^2); mid-gap at t = 0.02 s (nu t / H^2 = 0.2) is 0.4116 m/s.
    // The impulsive start leaves a time-stepping error of -3.8 % (Euler) and -2.6 % (BDF2) at dt = 0.5 ms: 5 %.
    ex("fvm_couette_startup_moving_wall", 0, "Couette", "u probe", Stat::Metric, 0.4116, Tol::Rel(0.05), "start-up series at mid-gap, t = 0.02 s, Euler"),
    ex("fvm_couette_startup_moving_wall", 1, "Couette", "u probe", Stat::Metric, 0.4116, Tol::Rel(0.05), "start-up series at mid-gap, t = 0.02 s, BDF2"),
    ex("fvm_couette_startup_moving_wall", 0, "Couette", "mass imbalance (max cell, relative)", Stat::Metric, 0.0, Tol::Abs(1e-12), "mass conserved in every cell to round-off"),
    // --- developing flow in a channel, plane Poiseuille: u_max = 1.5 U on the symmetry plane; wall case G = 20 mm: -dp/dx = 12 mu U / G^2 = 30 Pa/m over 0.3 m plus the inlet development 0.67 rho U^2 / 2 = 0.34 Pa: 9.34 Pa
    ex("fvm_half_channel_symmetry_cases", 0, "Half channel", "u probe", Stat::Metric, 1.5, Tol::Rel(0.02), "centre-plane velocity of plane Poiseuille flow, 1.5 U (the probe is at x = 0.28 m)"),
    ex("fvm_half_channel_symmetry_cases", 1, "Half channel", "pressure drop inlet-outlet", Stat::Metric, 9.34, Tol::Rel(0.03), "12 mu U L / G^2 + 0.34 Pa of inlet development"),
    ex("fvm_half_channel_symmetry_cases", 0, "Half channel", "inlet mass flow", Stat::Metric, 0.02, Tol::Rel(1e-6), "rho U H per metre of depth"),
    ex("fvm_half_channel_symmetry_cases", 0, "Half channel", "mass imbalance (max cell, relative)", Stat::Metric, 0.0, Tol::Abs(1e-12), "every cell conserves mass"),
    // --- heated channel, 500 W/m^2 on both walls, 0.2 m/s, 1 m long: wall heat flow 2 q'' L = 1000 W per metre of depth, bulk temperature 400 K + 250 K x / L,
    // centre line T_b - 0.139 q'' (H/2) / k = 637.5 - 23.2 = 614.3 K at x = 0.95 m (constant-flux parallel plates, Shah and London)
    ex("fvm_heated_channel_radiation_quadrature", 0, "Heated channel", "wall heat flow into the fluid", Stat::Metric, 1000.0, Tol::Rel(1e-3), "2 q'' L (global wall heat balance)"),
    ex("fvm_heated_channel_radiation_quadrature", 0, "Heated channel", "T probe", Stat::Metric, 614.3, Tol::Rel(0.005), "T_b - 0.139 q'' (H/2) / k at x = 0.95 m"),
    // with radiation the walls re-radiate what they absorb: the total wall heat flow stays 2 q'' L, the radiative wall flux is zero and the radiation power balance closes
    ex("fvm_heated_channel_radiation_quadrature", 1, "Heated channel", "total wall heat flow (conduction + radiation)", Stat::Metric, 1000.0, Tol::Rel(1e-3), "walls re-radiate what they absorb (S4)"),
    ex("fvm_heated_channel_radiation_quadrature", 2, "Heated channel", "total wall heat flow (conduction + radiation)", Stat::Metric, 1000.0, Tol::Rel(1e-3), "walls re-radiate what they absorb (S8)"),
    ex(
        "fvm_heated_channel_radiation_quadrature",
        1,
        "Heated channel",
        "radiation power balance error",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-2),
        "net emission of the medium equals the net flux into the boundaries (S4)",
    ),
    ex(
        "fvm_heated_channel_radiation_quadrature",
        2,
        "Heated channel",
        "radiation power balance error",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-2),
        "net emission of the medium equals the net flux into the boundaries (S8)",
    ),
    // --- venturi channel, inlet 2 m/s, 40 mm high: inlet volume flow 0.08 m^2/s
    ex("fvm_venturi_cavitation_models", 0, "Venturi", "inlet volume flow", Stat::Metric, 0.08, Tol::Rel(1e-6), "U H per metre of depth"),
    // --- discrete adjoint shape sensitivity on a 3 m x 1 m laminar channel (Re = 50) with a cos^2 bottom bump of height a = -5, 0, +5 mm (cases 0, 1, 2):
    // central finite difference (J(+5 mm) - J(-5 mm)) / 0.01 m must equal the discrete adjoint derivative dJ/d(bump_h) at a = 0 within O(h^2) truncation (~1e-3),
    // and at a = 0 the derivatives with respect to bump position x0 and width w vanish identically.
    ex(
        "fvm_bump_adjoint",
        1,
        "Channel with bump",
        "d(adjoint pressure drop inlet-outlet)/d(bump_h)",
        Stat::CaseFdOverDeriv {
            lo: 0,
            hi: 2,
            delta: 0.01,
            obj_channel: "adjoint pressure drop inlet-outlet",
            inner: &Stat::Metric,
        },
        1.0,
        Tol::Rel(2e-3),
        "central FD (J(+5 mm) - J(-5 mm)) / 0.01 m equals discrete adjoint dJ/d(bump_h) at a = 0",
    ),
    ex(
        "fvm_bump_adjoint",
        1,
        "Channel with bump",
        "d(adjoint wall force x (pressure + viscous))/d(bump_h)",
        Stat::CaseFdOverDeriv {
            lo: 0,
            hi: 2,
            delta: 0.01,
            obj_channel: "adjoint wall force x (pressure + viscous)",
            inner: &Stat::Metric,
        },
        1.0,
        Tol::Rel(2e-3),
        "central FD (F_x(+5 mm) - F_x(-5 mm)) / 0.01 m equals discrete adjoint dF_x/d(bump_h) at a = 0",
    ),
    ex(
        "fvm_bump_adjoint",
        1,
        "Channel with bump",
        "d(adjoint pressure drop inlet-outlet)/d(bump_x0)",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-10),
        "flat wall (a = 0): sensitivity to bump centre x0 vanishes identically",
    ),
    ex(
        "fvm_bump_adjoint",
        1,
        "Channel with bump",
        "d(adjoint pressure drop inlet-outlet)/d(bump_w)",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-10),
        "flat wall (a = 0): sensitivity to bump width w vanishes identically",
    ),
    ex("fvm_bump_adjoint", 1, "Channel with bump", "mass imbalance (max cell, relative)", Stat::Metric, 0.0, Tol::Abs(1e-12), "every cell conserves mass to round-off"),
];
