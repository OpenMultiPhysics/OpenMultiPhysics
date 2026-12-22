//! Expected values of the electrical-circuit and electrostatics examples (topics "Electrical circuits" and "Electrostatics").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- RC step response: V = 5 V, R = 1 kOhm, C = 1 uF (tau = 1 ms), t_end = 5 ms:
    // V_C(t) = 5 (1 - exp(-t / tau)) -> at t = 1 ms: 3.16060 V; at t = 5 ms: 4.96631 V; E_C(5 ms) = 0.5 C V_C^2 = 12.332 uJ.
    ex("el_rc_step", 0, "C1", "voltage", Stat::At(1e-3), 3.160603, Tol::Rel(2e-3), "RC step V_0 (1 - exp(-1)) at t = tau"),
    ex("el_rc_step", 0, "C1", "voltage", Stat::Final, 4.966310, Tol::Rel(1e-3), "RC step V_0 (1 - exp(-5)) at t = 5 tau"),
    ex("el_rc_step", 0, "C1", "energy", Stat::Final, 1.233212e-5, Tol::Rel(2e-3), "stored capacitor energy 1/2 C V_C^2"),
    // --- series RLC step response: V = 10 V, R = 10 ohm, L = 1 mH, C = 10 uF:
    // omega_0 = 1/sqrt(L C) = 10000 rad/s, zeta = R / (2 sqrt(L/C)) = 0.5, overshoot = exp(-pi zeta / sqrt(1 - zeta^2)) = 0.16303 -> V_peak = 11.6303 V;
    // final energy E_C = 0.5 C V^2 = 500 uJ; total energy supplied = C V^2 = 1000 uJ (half stored, half dissipated in R).
    ex("el_rlc_step", 0, "C1", "voltage", Stat::Max, 11.630335, Tol::Rel(2e-3), "underdamped RLC peak overshoot V_0 (1 + exp(-pi zeta / sqrt(1 - zeta^2)))"),
    ex("el_rlc_step", 0, "C1", "voltage", Stat::Final, 10.0, Tol::Rel(1e-4), "steady-state capacitor voltage equals 10 V source"),
    ex("el_rlc_step", 0, "C1", "energy", Stat::Final, 0.5 * 1e-5 * 100.0, Tol::Rel(1e-4), "steady stored energy 1/2 C V^2 = 0.5 mJ"),
    ex("el_rlc_step", 0, "V1", "energy delivered", Stat::Final, 1e-5 * 100.0, Tol::Rel(1e-3), "step-response energy theorem: source delivers C V^2 = 1.0 mJ (half stored, half dissipated)"),
    // --- 24 V -> 12 V buck converter (D = 0.5, R_load = 2.4 ohm): ideal V_out = D V_in = 12 V, P_out = 60 W;
    // with MOSFET R_ds,on and Schottky forward drop (~0.4 V), P_out ~ 58.2 W (within 4 % of ideal).
    ex("el_buck", 0, "Iout", "average power", Stat::Metric, 58.2, Tol::Rel(2e-2), "buck converter load power with conduction/diode drops (~11.82 V into 2.4 ohm)"),
    // --- 12 V -> 24 V boost converter (D = 0.5, R_load = 10 ohm): ideal V_out = V_in / (1 - D) = 24 V, I_in = 4.8 A.
    ex("el_boost", 0, "L1", "current", Stat::Mean(2e-4, 4e-4), 4.8, Tol::Rel(4e-2), "boost average inductor current I_L = V_out^2 / (V_in R_load) ~ 4.8 A"),
    // --- coaxial cable electrostatics (r_i = 0.45 mm, r_o = 1.47 mm, eps_r = 2.25, V_0 = 1 V):
    // Jackson §1.13: V(r) = V_0 ln(r_o / r) / ln(r_o / r_i) -> V(0.9 mm) = 0.414460 V;
    // C' = 2 pi eps_0 eps_r / ln(r_o / r_i) = 105.741 pF/m; inner + outer electrode charges sum to zero.
    ex("pde_coax_electrostatics", 0, "Coax", "V probe", Stat::Metric, 0.414458, Tol::Rel(2e-4), "coaxial potential V_0 ln(r_o / r) / ln(r_o / r_i) at r = 0.9 mm"),
    ex("pde_coax_electrostatics", 0, "Coax", "capacitance inner–outer", Stat::Metric, 1.057411e-10, Tol::Rel(2e-4), "coaxial capacitance per metre 2 pi eps_0 eps_r / ln(r_o / r_i)"),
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
    // --- sinusoidal current source (0.1 A peak) into parallel RC (100 ohm, 10 uF; f_c = 159.155 Hz) at f = 50, 159.155, 500 Hz:
    // Nilsson & Riedel (Electric Circuits, ch. 9): |Z| = R / sqrt(1 + (2 pi f R C)^2) -> V_pk = 9.54028, 7.07107, 3.03314 V;
    // V_rms = V_pk / sqrt(2) = 6.74600, 5.00000, 2.14476 V; PeakToPeak = 2 V_pk.
    ex("el_isource_sine_parallel_rc_impedance_cases", 0, "R", "voltage", Stat::Rms(0.06, 0.10), 6.74600, Tol::Rel(1e-3), "parallel RC steady-state RMS voltage I R / sqrt(2 (1 + (w R C)^2)) at 50 Hz"),
    ex(
        "el_isource_sine_parallel_rc_impedance_cases",
        1,
        "R",
        "voltage",
        Stat::PeakToPeak(0.06, 0.10),
        2.0 * 7.07107,
        Tol::Rel(1e-3),
        "parallel RC steady-state peak-to-peak voltage at corner frequency 159.155 Hz (2 * 10 / sqrt(2))",
    ),
    ex("el_isource_sine_parallel_rc_impedance_cases", 2, "R", "voltage", Stat::Rms(0.06, 0.10), 2.14476, Tol::Rel(1e-3), "parallel RC steady-state RMS voltage at 500 Hz"),
    // --- 50 Hz 100 V peak source into 2:1 transformer (L1 = 2 H, k = 0.99, R1 = 0.5 ohm, R2 = 0.1 ohm, R_L = 25 ohm) with CCVS, CCCS and VCCS:
    // coupled-winding phasor solution: |I1| = 0.99613 A (RMS 0.70437 A), |I2| = 1.94763 A (RMS 1.37718 A), |V2| = 48.6908 V (RMS 34.4296 V);
    // sense outputs over two 50 Hz cycles [0.02, 0.06] s: Rs1 (10 ohm * i1) = 7.0437 V RMS, Rs2 (0.5 * i2 * 10 ohm) = 6.8859 V RMS, Rs3 (0.01 S * v2 * 100 ohm) = 34.4296 V RMS.
    ex("el_transformer_dependent_sources", 0, "Rload", "voltage", Stat::Rms(0.02, 0.06), 34.4296, Tol::Rel(1e-3), "coupled-winding phasor secondary load voltage |V2| / sqrt(2)"),
    ex("el_transformer_dependent_sources", 0, "Rload", "current", Stat::Rms(0.02, 0.06), 1.37718, Tol::Rel(1e-3), "coupled-winding phasor secondary current |I2| / sqrt(2)"),
    ex("el_transformer_dependent_sources", 0, "Rs1", "voltage", Stat::Rms(0.02, 0.06), 7.04371, Tol::Rel(1e-3), "CCVS primary current sense 10 ohm * |I1| / sqrt(2)"),
    ex("el_transformer_dependent_sources", 0, "Rs2", "voltage", Stat::Rms(0.02, 0.06), 6.88592, Tol::Rel(1e-3), "CCCS secondary current mirror 0.5 * 10 ohm * |I2| / sqrt(2)"),
    ex("el_transformer_dependent_sources", 0, "Rs3", "voltage", Stat::Rms(0.02, 0.06), 34.4296, Tol::Rel(1e-3), "VCCS transconductance buffer 0.01 S * 100 ohm * |V2| / sqrt(2)"),
    // --- 6.5-inch loudspeaker driver AC sweep (Re = 5.6 ohm, Le = 0.6 mH, Bl = 7.4 T m, Mms = 18.5 g, Rms = 1.1 N s/m, Kms = 1540 N/m):
    // Thiele-Small impedance Z(w) = Re + j w Le + Bl^2 / (Rms + j (w Mms - Kms / w)):
    // mechanical resonance f_s = sqrt(Kms / Mms) / (2 pi) = 45.919 Hz, |Z(f_s)| = 55.382 ohm, minimum 5.6345 ohm at 371 Hz, 6.5028 ohm at 1 kHz, 19.5736 ohm at 5 kHz.
    ex_spec("el_loudspeaker", 0, "Impedance", "|Z|", Stat::Max, 55.3821, Tol::Rel(2e-3), "Thiele-Small resonance impedance peak |Re + j w_s Le + Bl^2 / Rms| at f_s"),
    ex_spec("el_loudspeaker", 0, "Impedance", "Z phase", Stat::CrossDown(0.0), 45.9192, Tol::Rel(2e-3), "zero-phase mechanical resonance frequency f_s = sqrt(Kms / Mms) / (2 pi)"),
    ex_spec("el_loudspeaker", 0, "Impedance", "|Z|", Stat::At(371.0), 5.6345, Tol::Rel(1e-3), "Thiele-Small impedance minimum above resonance at 371 Hz"),
    ex_spec("el_loudspeaker", 0, "Impedance", "|Z|", Stat::At(5000.0), 19.5736, Tol::Rel(1e-3), "voice-coil inductive impedance |Re + j w Le + Z_mot| at 5 kHz"),
    // --- CCM flyback converter (Vin = 24 V, D = 0.4, n = sqrt(800/200) = 2, Vf = 0.7 V, k = 0.998, Rload = 32 ohm):
    // volt-second balance gives ideal V_out = n Vin D / (1 - D) - Vf = 31.3 V (winding/switch R and leakage overlap lower mean to 30.23 V, -3.4 %),
    // off-state switch peak V_ds,off = Vin / (1 - D) = 40.0 V (steady off-state plateau 39.47 V, startup peak 39.97 V), and average switch drain voltage <V_ds> = Vin = 24.0 V.
    ex(
        "el_flyback_coupled_inductors",
        0,
        "Rload",
        "voltage",
        Stat::Mean(0.017, 0.020),
        31.3,
        Tol::Rel(4e-2),
        "flyback volt-second output n Vin D / (1 - D) - Vf (winding R and leakage overlap lower by 3.4 %)",
    ),
    ex("el_flyback_coupled_inductors", 0, "Q1", "voltage Vds", Stat::Max, 40.0, Tol::Rel(2e-2), "ideal CCM off-state switch voltage Vin / (1 - D) = 24 / 0.6 = 40 V"),
    ex(
        "el_flyback_coupled_inductors",
        0,
        "Q1",
        "voltage Vds",
        Stat::Mean(0.017, 0.020),
        24.0,
        Tol::Rel(2e-2),
        "primary magnetizing volt-second balance: steady average switch voltage equals Vin = 24 V",
    ),
];
