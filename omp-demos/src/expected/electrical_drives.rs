//! Expected values of the electric-drive examples (topic "Electrical drives").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- PM DC generator braking a flywheel (J = 2e-3 kg m^2, omega_0 = 200 rad/s, R_a = 1 ohm, L_a = 2 mH, k = 0.1 V s/rad, R_L = 4 ohm):
    // electrical time constant L_a / (R_a + R_L) = 0.4 ms << mechanical tau = J (R_a + R_L) / k^2 = 1.0 s:
    // omega(3 s) = 200 exp(-3) = 9.957 rad/s (inductance slows decay by ~1 %), load energy = R_L / (R_a + R_L) * (E_0 - E_f) = 31.92 J.
    ex(
        "el_dc_generator_brake",
        0,
        "Flywheel",
        "speed",
        Stat::Final,
        9.957414,
        Tol::Rel(2e-2),
        "exponential regenerative braking omega_0 exp(-t / tau) with tau = J (R_a + R_L) / k^2 = 1 s",
    ),
    ex(
        "el_dc_generator_brake",
        0,
        "LoadCurrent",
        "energy",
        Stat::Final,
        31.92068,
        Tol::Rel(2e-2),
        "energy balance: load resistor absorbs R_L / (R_a + R_L) = 80 % of lost flywheel KE",
    ),
    // --- PMSM FOC in torque mode driving a 0.05 kg m^2 flywheel with T = 5 N m from 0.01 to 0.30 s (duration 0.29 s):
    // alpha = T / J = 100 rad/s^2 -> omega(0.30 s) = 29.0 rad/s, held constant thereafter.
    ex(
        "el_pmsm_torque_flywheel",
        0,
        "Flywheel",
        "speed",
        Stat::Final,
        29.0,
        Tol::Rel(5e-3),
        "Newton rotation: omega = (T / J) dt = (5 / 0.05) * 0.29 = 29 rad/s",
    ),
    ex(
        "el_pmsm_torque_flywheel",
        0,
        "Motor",
        "electromagnetic torque",
        Stat::Mean(0.05, 0.25),
        5.0,
        Tol::Rel(5e-3),
        "FOC torque loop tracks 5 N m command",
    ),
    // --- two identical PMSM drives sharing one 0.10 kg m^2 flywheel, each commanding 5 N m from 0.01 to 0.30 s:
    // sum of both motor torques = 10 N m, accelerating the flywheel at (10 / 0.10) = 100 rad/s^2 to 29 rad/s.
    ex(
        "drive_two_pmsm_one_shaft",
        0,
        "Flywheel",
        "sum of MotorA and MotorB torques",
        Stat::SumChannels(
            &[("MotorA", "electromagnetic torque"), ("MotorB", "electromagnetic torque")],
            &Stat::Mean(0.05, 0.25),
        ),
        10.0,
        Tol::Rel(5e-3),
        "superposition on shared shaft: T_A + T_B = 5 + 5 = 10 N m",
    ),
    ex(
        "drive_two_pmsm_one_shaft",
        0,
        "Flywheel",
        "speed",
        Stat::Final,
        29.0,
        Tol::Rel(5e-3),
        "shared-shaft acceleration (T_A + T_B) / J * 0.29 s = 29 rad/s",
    ),
    // --- PMSM FOC speed control settling to 1500 rpm = 50 pi = 157.080 rad/s.
    ex(
        "el_pmsm_foc",
        0,
        "MotorShaft",
        "speed",
        Stat::Final,
        50.0 * std::f64::consts::PI,
        Tol::Rel(2e-3),
        "FOC speed loop tracks 1500 rpm (50 pi rad/s)",
    ),
    // --- 2.2 kW 2-pole-pair 50 Hz induction machine on a 400 V grid decelerating a flywheel from 164.9 rad/s (super-synchronous):
    // settles to synchronous speed omega_s = 2 pi f / p = 50 pi = 157.08 rad/s; balanced 3-phase currents sum to zero (KCL).
    ex(
        "drive_induction_generator_flywheel",
        0,
        "Flywheel",
        "speed",
        Stat::Final,
        50.0 * std::f64::consts::PI,
        Tol::Rel(2e-3),
        "unloaded grid-tied induction machine settles to synchronous speed 2 pi f / p",
    ),
    ex(
        "drive_induction_generator_flywheel",
        0,
        "Machine",
        "sum of 3-phase stator currents",
        Stat::SumChannels(
            &[("Machine", "current a"), ("Machine", "current b"), ("Machine", "current c")],
            &Stat::MaxAbs,
        ),
        0.0,
        Tol::Abs(1e-6),
        "Kirchhoff current law for floating-neutral wye stator: i_a + i_b + i_c = 0",
    ),
    // --- solenoid coil (R_0 = 4 ohm at 25 C, alpha = 0.00393 /K) on 12 V supply, C = 10 J/K, R_th = 2 K/W:
    // initial Joule power V^2 / R_0 = 36 W; at t = 40 s, power P = V^2 / (R_0 (1 + alpha dT)) with dT = 53.24 K -> 29.77 W.
    ex(
        "drive_solenoid_heat",
        0,
        "Solenoid",
        "power",
        Stat::Max,
        36.0,
        Tol::Rel(2e-3),
        "initial cold Joule dissipation V^2 / R_0 = 144 / 4 = 36 W",
    ),
    ex(
        "drive_solenoid_heat",
        0,
        "Coil",
        "temperature (°C)",
        Stat::Final,
        78.24,
        Tol::Rel(5e-3),
        "electro-thermal ODE C dT/dt = V^2 / R(T) - (T - T_amb) / R_th at t = 40 s",
    ),
    // --- 400 V DC-link two-level 3-phase SPWM inverter (5 kHz carrier, ideal switches, 50 Hz) feeding a star 10 ohm + 20 mH load:
    // Mohan, Undeland & Robbins (Power Electronics, ch. 8): |Z| = sqrt(10^2 + (2 pi 50 * 0.02)^2) = 11.8101 ohm;
    // linear-range fundamental peak I = m V_dc / (2 |Z|) = 5.0804, 10.1608, 15.2412 A -> RMS = I / sqrt(2) = 3.5924, 7.1848, 10.7772 A for m = 0.3, 0.6, 0.9.
    // Over [0.06, 0.10] s (two complete 50 Hz cycles), 5 kHz PWM ripple adds < 0.1 % to RMS; KCL enforces i_a + i_b + i_c = 0.
    ex(
        "el_inverter3_ideal_switch_modulation_index_cases",
        0,
        "La",
        "current",
        Stat::Rms(0.06, 0.10),
        3.59238,
        Tol::Rel(2e-3),
        "SPWM fundamental RMS phase current m V_dc / (2 sqrt(2) |R + j w L|) at m = 0.3",
    ),
    ex(
        "el_inverter3_ideal_switch_modulation_index_cases",
        1,
        "La",
        "current",
        Stat::Rms(0.06, 0.10),
        7.18477,
        Tol::Rel(2e-3),
        "SPWM fundamental RMS phase current at m = 0.6",
    ),
    ex(
        "el_inverter3_ideal_switch_modulation_index_cases",
        2,
        "La",
        "current",
        Stat::Rms(0.06, 0.10),
        10.77715,
        Tol::Rel(2e-3),
        "SPWM fundamental RMS phase current at m = 0.9",
    ),
    ex(
        "el_inverter3_ideal_switch_modulation_index_cases",
        0,
        "StarLoad",
        "sum of 3-phase load currents",
        Stat::SumChannels(&[("La", "current"), ("Lb", "current"), ("Lc", "current")], &Stat::MaxAbs),
        0.0,
        Tol::Abs(1e-6),
        "Kirchhoff current law at floating star neutral: i_a + i_b + i_c = 0",
    ),
];
