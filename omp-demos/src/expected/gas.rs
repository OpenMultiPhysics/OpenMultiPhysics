//! Expected values of the 1D gas-dynamics and gas-wave acoustics examples
//! (topics "Gas dynamics" and "Exhaust acoustics").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- 1 m horn (20 mm closed throat to 200 mm pressure-release mouth, air at 300 K, c = 347.8 m/s, 0.5 Hz sweep):
    // Webster's horn equation: exponential horn (m = ln(100)/L = 4.605 1/m, cutoff f_c = 127 Hz) first resonance
    // solving 2 kappa cos(kappa L) + m sin(kappa L) = 0 is 181.99 Hz; conical horn (r1 = 1/9 m) solving
    // k r1 cos(k L) + sin(k L) = 0 is 157.00 Hz. Input impedance phase crosses 0 deg downward at each resonance
    // (0.5 Hz tolerance equals one frequency-grid step).
    ex_spec("gas_horn_profiles_cutoff_cases", 0, "Source", "input impedance phase", Stat::CrossDown(0.0), 181.99, Tol::Abs(0.5), "Webster exponential horn first resonance above 127 Hz cutoff"),
    ex_spec(
        "gas_horn_profiles_cutoff_cases",
        1,
        "Source",
        "input impedance phase",
        Stat::CrossDown(0.0),
        181.99,
        Tol::Abs(0.5),
        "area-table exponential horn matches analytic exponential horn first resonance",
    ),
    ex_spec("gas_horn_profiles_cutoff_cases", 2, "Source", "input impedance phase", Stat::CrossDown(0.0), 157.00, Tol::Abs(0.5), "Webster conical horn first resonance k r_1 cos(k L) + sin(k L) = 0"),
    // --- 0.5 m, 100 mm bore quarter-wave air pipe (300 K, c = 347.8 m/s, 0.25 Hz sweep, a = 50 mm):
    // f_1 = c / (4 (L + delta)) with delta = 0.6133 a (unflanged, Levine & Schwinger 1948) -> 163.85 Hz,
    // delta = 0.8216 a (flanged, Norris & Sheng 1989) -> 160.70 Hz, delta = 0 (pressure release) -> 173.90 Hz;
    // low-ka radiation resistance ratio (flanged / unflanged = 2 (f_fl / f_unfl)^2) gives peak pressure ratio 1.923
    // (4 % tolerance covers the higher-order (ka)^4 radiation-resistance term and 0.25 Hz sampling).
    ex_spec(
        "gas_open_end_terminations_quarter_wave_cases",
        0,
        "Source",
        "input impedance phase",
        Stat::CrossDown(0.0),
        163.85,
        Tol::Abs(0.5),
        "unflanged quarter-wave resonance c / (4 (L + 0.6133 a))",
    ),
    ex_spec("gas_open_end_terminations_quarter_wave_cases", 1, "Source", "input impedance phase", Stat::CrossDown(0.0), 160.70, Tol::Abs(0.5), "flanged quarter-wave resonance c / (4 (L + 0.8216 a))"),
    ex_spec(
        "gas_open_end_terminations_quarter_wave_cases",
        2,
        "Source",
        "input impedance phase",
        Stat::CrossDown(0.0),
        173.90,
        Tol::Abs(0.5),
        "ideal pressure-release quarter-wave resonance c / (4 L)",
    ),
    ex_spec(
        "gas_open_end_terminations_quarter_wave_cases",
        0,
        "Source",
        "pressure amplitude",
        Stat::CaseRatio(1, &Stat::Max),
        1.9227,
        Tol::Rel(4e-2),
        "unflanged / flanged peak pressure ratio from radiation resistance 2 (f_fl / f_unfl)^2",
    ),
    // --- compressible pipe wall models (5 m, 20 mm air pipes between 1.2 bar / 300 K and 1.0 bar; closed Blasius ring from 60 m/s):
    // adiabatic Fanno flow (Shapiro ch. 6): f = 0.025 -> 25.87 g/s, Blasius smooth wall -> 29.78 g/s;
    // 400 K Dittus-Boelter heated pipe -> T_out = 395 K;
    // closed ring spin-down du/dt = -(0.158/D)(rho D/mu)^-1/4 u^7/4 -> u(0.4 s) = 2.944 m/s,
    // viscous heating dT = (u_0^2 - u^2) / (2 c_v) = 2.50 K -> T_final = 302.50 K.
    ex("gas_pipe_friction_wall_heat_models", 0, "Pipe Darcy", "mass flow a", Stat::Final, 0.02587, Tol::Rel(5e-3), "adiabatic Fanno flow (Shapiro ch. 6) for f L / D = 6.25"),
    ex("gas_pipe_friction_wall_heat_models", 0, "Pipe Blasius", "mass flow a", Stat::Final, 0.02978, Tol::Rel(5e-3), "adiabatic Fanno flow with smooth-wall Blasius friction"),
    ex("gas_pipe_friction_wall_heat_models", 0, "Pipe heated", "temperature b", Stat::Final, 395.0, Tol::Abs(1.0), "Dittus-Boelter NTU wall heating T_w - (T_w - T_in) exp(-NTU) at T_w = 400 K"),
    ex("gas_pipe_friction_wall_heat_models", 0, "Duct ring", "velocity a", Stat::Final, 2.944, Tol::Rel(1e-2), "closed-ring Blasius spin-down u(0.4 s) = (u_0^-3/4 + 0.75 K t)^-4/3"),
    ex("gas_pipe_friction_wall_heat_models", 0, "Duct ring", "temperature a", Stat::Final, 302.50, Tol::Abs(0.1), "dissipated kinetic energy heating T_0 + (u_0^2 - u^2) / (2 c_v)"),
    // --- Moore-Greitzer compressor surge, plenum-volume cases B = 0.15, 0.3, 0.6, 1.2, 2.4; linearised B_crit = Phi/(2 Psi) = 0.31
    ex(
        "gas_compressor_surge_greitzer_b_cases",
        0,
        "Compressor",
        "mass flow",
        Stat::Mean(5.0, 6.0),
        0.0425,
        Tol::Rel(0.05),
        "B = 0.15 < B_crit = Phi/(2 Psi) = 0.31: stable stalled operation, no oscillation",
    ),
    ex("gas_compressor_surge_greitzer_b_cases", 0, "Plenum", "pressure (bar)", Stat::PeakToPeak(5.0, 6.0), 0.0, Tol::Abs(0.005), "no pressure ripple on the stalled branch"),
    ex("gas_compressor_surge_greitzer_b_cases", 2, "Compressor", "mass flow", Stat::Min, -0.097, Tol::Abs(0.04), "B = 0.6 > B_crit: deep surge with flow reversal"),
    ex(
        "gas_compressor_surge_greitzer_b_cases",
        2,
        "Compressor",
        "mass flow",
        Stat::Period(4.0),
        0.0172,
        Tol::Rel(0.2),
        "surge period (58 Hz) below the Helmholtz frequency a sqrt(A/(V L))/(2 pi) = 69 Hz",
    ),
    ex("gas_compressor_surge_greitzer_b_cases", 4, "Compressor", "mass flow", Stat::Period(4.0), 0.133, Tol::Rel(0.2), "B = 2.4: slow deep surge (7.5 Hz) against Helmholtz 17 Hz"),
    ex("gas_compressor_surge_greitzer_b_cases", 0, "Compressor", "corrected speed", Stat::Mean(5.0, 6.0), 30000.0, Tol::Rel(0.01), "constant 30000 rpm at T01 = 288.15 K"),
    ex("gas_compressor_surge_greitzer_b_cases", 0, "Compressor", "surge margin", Stat::Mean(5.0, 6.0), -0.77, Tol::Abs(0.1), "stalled branch Phi = 0.0425/(1.2*2e-3*157) = 0.11 against 2W = 0.5"),
];
