//! Expected values of the combustion, flame, chemical equilibrium, gas-dynamics and propulsion examples
//! (topics "Combustion", "Equilibrium", "Ignition", "Reactors", "Flames", "Gas dynamics", "Propulsion",
//! "Thermodynamic properties" and "Transport properties").
//! Examples that invoke Cantera are tagged `Need::Cantera`.
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- Sod (1978) 1D shock tube (air, p_L = 1 bar / rho_L = 1 kg/m^3, p_R = 0.1 bar / rho_R = 0.125 kg/m^3, gamma = 1.4):
    // exact Riemann solution plateau pressure p* = 0.30313 bar = 30313 Pa.
    ex("gas_shock_tube", 0, "Driven", "pressure @ 0.1 m", Stat::Final, 30313.0, Tol::Rel(5e-3), "Sod (1978) Riemann problem post-shock plateau pressure p* = 30.313 kPa"),
    // --- adiabatic blowdown of a 10 L air tank (10 bar, 300 K) through a 5 mm orifice (C_d = 0.8) to 1 atm (101.325 kPa):
    // initial choked mass flow m_dot_0 = C_d A p_0 sqrt(gamma / (R T_0)) (2 / (gamma + 1))^((gamma + 1)/(2 (gamma - 1))) = 0.03659 kg/s;
    // isentropic end temperature T_f = T_0 (p_amb / p_0)^((gamma - 1)/gamma) = 155.87 K (temperature-dependent c_p gives 155.3 K).
    ex("gas_blowdown", 0, "Orifice", "mass flow", Stat::Max, 0.03659, Tol::Rel(5e-3), "choked isentropic orifice mass flow at 10 bar, 300 K"),
    ex("gas_blowdown", 0, "Tank", "pressure", Stat::Final, 101325.0, Tol::Rel(1e-3), "tank equilibrates to 1 atm ambient pressure"),
    ex("gas_blowdown", 0, "Tank", "temperature", Stat::Final, 155.970, Tol::Rel(1e-2), "isentropic expansion cooling T_0 (p_amb / p_0)^((gamma - 1) / gamma)"),
    // --- constant-volume adiabatic stoichiometric H2-air auto-ignition (1100 K, 10 bar, GRI-Mech 3.0):
    // closed reactor conserves mass exactly; equilibrium T ~ 3116 K, p ~ 25.0 bar (NASA CEA / Cantera UV equilibrium).
    ex_need(Need::Cantera, "gas_cv_ignition", 0, "Reactor", "mass", Stat::PeakToPeak(0.0, 3e-3), 0.0, Tol::Abs(1e-9), "closed reactor mass conservation"),
    ex_need(Need::Cantera, "gas_cv_ignition", 0, "Reactor", "temperature", Stat::Final, 3116.0, Tol::Rel(1e-2), "stoichiometric H2-air constant-volume adiabatic equilibrium temperature at 1100 K, 10 bar"),
    // --- constant-pressure stoichiometric H2-air ignition reactor (1100 K, 1 atm, GRI-Mech 3.0):
    // isobaric constraint p = 101325 Pa; adiabatic HP equilibrium temperature ~ 2726 K.
    ex_need(Need::Cantera, "chem_reactor_h2", 0, "Reactor", "p_final", Stat::Metric, 101325.0, Tol::Rel(1e-5), "constant-pressure reactor holds 1 atm"),
    ex_need(Need::Cantera, "chem_reactor_h2", 0, "Reactor", "T_final", Stat::Metric, 2726.0, Tol::Rel(1e-2), "stoichiometric H2-air HP equilibrium temperature from 1100 K"),
    // --- CH4-air adiabatic flame temperature sweep (1 atm, 300 K, GRI-Mech 3.0):
    // Turns (An Introduction to Combustion, Ch. 2): HP peak T_ad ~ 2232 K slightly rich (phi = 1.05); UV explosion peak ~ 2602 K.
    ex_need(Need::Cantera, "chem_flame_temperature", 0, "Flame HP", "T_max", Stat::Metric, 2232.0, Tol::Rel(5e-3), "CH4-air HP adiabatic flame temperature peak (Turns / NASA CEA)"),
    ex_need(Need::Cantera, "chem_flame_temperature", 0, "Flame HP", "φ at T_max", Stat::Metric, 1.05, Tol::Abs(0.06), "dissociation shifts peak flame temperature slightly rich (~1.05)"),
    ex_need(Need::Cantera, "chem_flame_temperature", 0, "Explosion UV", "T_max", Stat::Metric, 2602.0, Tol::Rel(5e-3), "CH4-air UV constant-volume explosion temperature peak"),
    // --- air thermodynamic properties at 300 K (1 atm, Cantera NASA polynomials):
    // dry air standard values (NIST / Incropera & DeWitt): c_p = 1005 J/(kg K), gamma = 1.400, sound speed a = 347.2 m/s.
    ex_need(Need::Cantera, "chem_thermo_properties", 0, "Air frozen", "cp at 300 K", Stat::Metric, 1005.0, Tol::Rel(5e-3), "standard dry air c_p at 300 K"),
    ex_need(Need::Cantera, "chem_thermo_properties", 0, "Air frozen", "γ at 300 K", Stat::Metric, 1.400, Tol::Rel(2e-3), "diatomic ideal-gas heat capacity ratio gamma at 300 K"),
    ex_need(Need::Cantera, "chem_thermo_properties", 0, "Air frozen", "sound speed at 300 K", Stat::Metric, 347.2, Tol::Rel(2e-3), "speed of sound sqrt(gamma R T) for air at 300 K"),
    // --- air transport properties at 300 K (1 atm, Cantera kinetic theory):
    // standard dry air (Incropera & DeWitt Table A.4): mu = 1.846e-5 Pa s, k = 0.0263 W/(m K), Pr = 0.707.
    ex_need(Need::Cantera, "chem_transport_air", 0, "Air", "μ at 300 K", Stat::Metric, 1.85e-5, Tol::Rel(2e-2), "kinetic-theory dynamic viscosity of air at 300 K"),
    ex_need(Need::Cantera, "chem_transport_air", 0, "Air", "λ at 300 K", Stat::Metric, 0.0263, Tol::Rel(2e-2), "kinetic-theory thermal conductivity of air at 300 K"),
    ex_need(Need::Cantera, "chem_transport_air", 0, "Air", "Pr at 300 K", Stat::Metric, 0.707, Tol::Rel(2e-2), "Prandtl number of air at 300 K"),
    // --- H2-air ignition, premixed laminar flame speed and counterflow diffusion flame (composition-form equivalence check):
    // stoichiometric H2-air at 1 atm, 300 K (Law, Combustion Physics): S_L ~ 2.34 m/s, T_ad ~ 2388 K; Fuel-air, Mole and Mass forms agree.
    ex_curve_need(Need::Cantera, "chem_composition_forms_h2_ignition_flame", 0, "Flame Fuel-air", "S_L", Stat::At(300.0), 2.34, Tol::Rel(2e-2), "stoichiometric H2-air laminar flame speed at 300 K, 1 atm (GRI-Mech 3.0)"),
    ex_curve_need(Need::Cantera, "chem_composition_forms_h2_ignition_flame", 0, "Flame Fuel-air", "T_ad", Stat::At(300.0), 2388.0, Tol::Rel(5e-3), "stoichiometric H2-air adiabatic flame temperature at 300 K"),
    ex_need(Need::Cantera, "chem_composition_forms_h2_ignition_flame", 0, "Flame Mole", "S_L,max", Stat::Metric, 5.342, Tol::Rel(1e-2), "H2-air laminar flame speed at 500 K (Mole form matches Fuel-air)"),
    // --- 1D freely propagating laminar flame speed sweep (CH4-air and H2-air at 1 atm, 300 K):
    // Turns / Law / Vagelopoulos & Egolfopoulos (1998): CH4-air S_L,max ~ 0.38 m/s near phi = 1.05..1.10; H2-air S_L,max ~ 3.1 m/s near phi = 1.6.
    ex_need(Need::Cantera, "chem_flame_speed", 0, "CH4-air", "S_L,max", Stat::Metric, 0.384, Tol::Rel(3e-2), "CH4-air peak laminar flame speed at 1 atm, 300 K"),
    ex_need(Need::Cantera, "chem_flame_speed", 0, "H2-air", "S_L,max", Stat::Metric, 3.13, Tol::Rel(3e-2), "H2-air peak laminar flame speed at 1 atm, 300 K"),
    // --- H2/O2 rocket nozzle (70 bar chamber, Cantera frozen & shifting equilibrium vs ideal rocket theory):
    // Sutton & Biblarz (Rocket Propulsion Elements): H2/O2 vacuum Isp ~ 440..450 s, c* ~ 2320..2360 m/s.
    ex_need(Need::Cantera, "rocket_nozzle", 0, "Nozzle (frozen)", "specific impulse (vacuum)", Stat::Metric, 440.0, Tol::Rel(2e-2), "H2/O2 frozen-flow vacuum Isp (Sutton & Biblarz)"),
    ex_need(Need::Cantera, "rocket_nozzle", 0, "Nozzle (shifting equilibrium)", "characteristic velocity c*", Stat::Metric, 2360.0, Tol::Rel(2e-2), "H2/O2 shifting-equilibrium characteristic velocity c*"),
];
