//! Expected values of the electrical-circuit and electrostatics examples (topics "Electrical circuits" and "Electrostatics").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- RC step response: V = 5 V, R = 1 kOhm, C = 1 uF (tau = 1 ms), t_end = 5 ms:
    // V_C(t) = 5 (1 - exp(-t / tau)) -> at t = 1 ms: 3.16060 V; at t = 5 ms: 4.96631 V; E_C(5 ms) = 0.5 C V_C^2 = 12.332 uJ.
    ex(
        "el_rc_step",
        0,
        "C1",
        "voltage",
        Stat::At(1e-3),
        3.160603,
        Tol::Rel(2e-3),
        "RC step V_0 (1 - exp(-1)) at t = tau",
    ),
    ex(
        "el_rc_step",
        0,
        "C1",
        "voltage",
        Stat::Final,
        4.966310,
        Tol::Rel(1e-3),
        "RC step V_0 (1 - exp(-5)) at t = 5 tau",
    ),
    ex(
        "el_rc_step",
        0,
        "C1",
        "energy",
        Stat::Final,
        1.233212e-5,
        Tol::Rel(2e-3),
        "stored capacitor energy 1/2 C V_C^2",
    ),
    // --- series RLC step response: V = 10 V, R = 10 ohm, L = 1 mH, C = 10 uF:
    // omega_0 = 1/sqrt(L C) = 10000 rad/s, zeta = R / (2 sqrt(L/C)) = 0.5, overshoot = exp(-pi zeta / sqrt(1 - zeta^2)) = 0.16303 -> V_peak = 11.6303 V;
    // final energy E_C = 0.5 C V^2 = 500 uJ; total energy supplied = C V^2 = 1000 uJ (half stored, half dissipated in R).
    ex(
        "el_rlc_step",
        0,
        "C1",
        "voltage",
        Stat::Max,
        11.630335,
        Tol::Rel(2e-3),
        "underdamped RLC peak overshoot V_0 (1 + exp(-pi zeta / sqrt(1 - zeta^2)))",
    ),
    ex(
        "el_rlc_step",
        0,
        "C1",
        "voltage",
        Stat::Final,
        10.0,
        Tol::Rel(1e-4),
        "steady-state capacitor voltage equals 10 V source",
    ),
    ex(
        "el_rlc_step",
        0,
        "C1",
        "energy",
        Stat::Final,
        0.5 * 1e-5 * 100.0,
        Tol::Rel(1e-4),
        "steady stored energy 1/2 C V^2 = 0.5 mJ",
    ),
    ex(
        "el_rlc_step",
        0,
        "V1",
        "energy delivered",
        Stat::Final,
        1e-5 * 100.0,
        Tol::Rel(1e-3),
        "step-response energy theorem: source delivers C V^2 = 1.0 mJ (half stored, half dissipated)",
    ),
    // --- 24 V -> 12 V buck converter (D = 0.5, R_load = 2.4 ohm): ideal V_out = D V_in = 12 V, P_out = 60 W;
    // with MOSFET R_ds,on and Schottky forward drop (~0.4 V), P_out ~ 58.2 W (within 4 % of ideal).
    ex(
        "el_buck",
        0,
        "Iout",
        "average power",
        Stat::Metric,
        58.2,
        Tol::Rel(2e-2),
        "buck converter load power with conduction/diode drops (~11.82 V into 2.4 ohm)",
    ),
    // --- 12 V -> 24 V boost converter (D = 0.5, R_load = 10 ohm): ideal V_out = V_in / (1 - D) = 24 V, I_in = 4.8 A.
    ex(
        "el_boost",
        0,
        "L1",
        "current",
        Stat::Mean(2e-4, 4e-4),
        4.8,
        Tol::Rel(4e-2),
        "boost average inductor current I_L = V_out^2 / (V_in R_load) ~ 4.8 A",
    ),
    // --- coaxial cable electrostatics (r_i = 0.45 mm, r_o = 1.47 mm, eps_r = 2.25, V_0 = 1 V):
    // Jackson §1.13: V(r) = V_0 ln(r_o / r) / ln(r_o / r_i) -> V(0.9 mm) = 0.414460 V;
    // C' = 2 pi eps_0 eps_r / ln(r_o / r_i) = 105.741 pF/m; inner + outer electrode charges sum to zero.
    ex(
        "pde_coax_electrostatics",
        0,
        "Coax",
        "V probe",
        Stat::Metric,
        0.414458,
        Tol::Rel(2e-4),
        "coaxial potential V_0 ln(r_o / r) / ln(r_o / r_i) at r = 0.9 mm",
    ),
    ex(
        "pde_coax_electrostatics",
        0,
        "Coax",
        "capacitance inner–outer",
        Stat::Metric,
        1.057411e-10,
        Tol::Rel(2e-4),
        "coaxial capacitance per metre 2 pi eps_0 eps_r / ln(r_o / r_i)",
    ),
    ex(
        "pde_coax_electrostatics",
        0,
        "Coax",
        "net electrode charge",
        Stat::SumChannels(&[("Coax", "charge inner"), ("Coax", "charge outer")], &Stat::Metric),
        0.0,
        Tol::Abs(1e-18),
        "Gauss's law in charge-free dielectric: Q_inner + Q_outer = 0",
    ),
    // --- 3D FE electrostatics (Laplace case 0): Q_+ + Q_0 = 0 (charge neutrality) and W = 1/2 C V^2.
    ex(
        "electrostatics",
        0,
        "Dielectric",
        "sum of electrode charges",
        Stat::SumChannels(&[("Plus21V", "charge Q"), ("Ground0V", "charge Q")], &Stat::Final),
        0.0,
        Tol::Abs(1e-18),
        "charge conservation on a Laplace capacitor: Q_+ + Q_0 = 0",
    ),
];
