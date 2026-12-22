//! Expected values of the refrigeration and heat-pump cycle examples (topic "Refrigeration").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- R-1233zd(E) high-temperature heat pump (75 C waste water, 110 C process water, UA = 1 kW/K, IHX eps = 0.5):
    // thermostatic valve and condenser-subcooling closure enforce 5.0 K evaporator superheat and 5.0 K condenser subcooling.
    // (Note: the standard-cycle 60/125 C hand check in the description uses fixed saturation temperatures rather than the UA-coupled water temperatures.)
    ex("ref_r1233zd_high_temp_heat_pump", 0, "Evaporator", "outlet superheat", Stat::Final, 5.0, Tol::Abs(1e-3), "thermostatic expansion valve superheat setpoint 5.0 K"),
    ex("ref_r1233zd_high_temp_heat_pump", 0, "Condenser", "outlet subcooling", Stat::Final, 5.0, Tol::Abs(1e-3), "condenser subcooling closure setpoint 5.0 K"),
    // --- R-134a water-to-water heat pump with equal-percentage EEV (C_d A_max = 3 mm^2, rangeability R = 30, 5 K superheat, 3 K subcooling):
    // case 0 (counter flow): stroke x = 0.43415 -> C_d A = 3 (30^x - 1) / 29 = 0.3495 mm^2, COP_h = 6.442;
    // case 1 (parallel flow): stroke x = 0.40826 -> C_d A = 3 (30^x - 1) / 29 = 0.3113 mm^2, COP_h = 5.690,
    // condenser water outlet T_in + Q_cond / (m c_p) = 303.15 + 2258.5 / (0.15 * 4180) = 306.75 K.
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        0,
        "Valve",
        "flow area C_d·A",
        Stat::Final,
        0.349465,
        Tol::Rel(5e-3),
        "equal-percentage valve law C_d A = 3 (30^0.43415 - 1) / 29 = 0.3495 mm^2 (counter flow)",
    ),
    ex("ref_r134a_parallel_flow_eev_equal_percentage", 0, "Compressor", "COP heating", Stat::Metric, 6.442, Tol::Rel(5e-3), "R-134a counter-flow heat-pump cycle heating COP"),
    ex("ref_r134a_parallel_flow_eev_equal_percentage", 0, "Evaporator", "outlet superheat", Stat::Final, 5.0, Tol::Abs(1e-3), "electronic expansion valve superheat setpoint 5.0 K (counter flow)"),
    ex("ref_r134a_parallel_flow_eev_equal_percentage", 0, "Condenser", "outlet subcooling", Stat::Final, 3.0, Tol::Abs(1e-3), "condenser subcooling closure setpoint 3.0 K (counter flow)"),
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        1,
        "Valve",
        "flow area C_d·A",
        Stat::Final,
        0.311282,
        Tol::Rel(5e-3),
        "equal-percentage valve law C_d A = 3 (30^0.40826 - 1) / 29 = 0.3113 mm^2 (parallel flow)",
    ),
    ex("ref_r134a_parallel_flow_eev_equal_percentage", 1, "Compressor", "COP heating", Stat::Metric, 5.690, Tol::Rel(5e-3), "R-134a parallel-flow heat-pump cycle heating COP"),
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        1,
        "Condenser",
        "secondary outlet temperature",
        Stat::Final,
        303.15 + 2258.5 / (0.15 * 4180.0),
        Tol::Rel(1e-3),
        "condenser water energy balance T_in + Q_cond / (m c_p) = 306.75 K (parallel flow)",
    ),
    // --- steam Rankine cycle, 80 bar / 500 C into 0.1 bar (water tables): h1 = 3399, x2s = 0.810, turbine work 1078 kJ/kg
    // (h2 = 2321, x2 = 0.890), pump work 10.1 kJ/kg, heat in 3202 kJ/kg: thermal efficiency 0.334 (ideal 0.394), net power 1.07 MW
    ex("ref_steam_rankine_cycle", 0, "FeedPump", "thermal efficiency", Stat::Metric, 0.334, Tol::Rel(3e-2), "eta = (w_t - w_p) / q_in = (1078 - 10.1) / 3202 from the water tables"),
    ex("ref_steam_rankine_cycle", 0, "FeedPump", "net power", Stat::Metric, 1.068e6, Tol::Rel(4e-2), "net power = mass flow * (w_t - w_p)"),
    ex("ref_orc_waste_heat_r1233zd", 0, "FeedPump", "Carnot efficiency (source and sink inlet)", Stat::Final, 0.3072, Tol::Rel(2e-3), "1 - T_sink / T_source = 1 - 293.15 / 423.15"),
    ex(
        "ref_orc_waste_heat_r1233zd",
        0,
        "Turbine",
        "inlet pressure",
        Stat::Final,
        14.17e5,
        Tol::Rel(3e-2),
        "Stodola cone law p_in = hypot(m_dot sqrt(T_in) / K_st, p_cond) with swept-volume m_dot = eta_v rho_suc V_disp N = 0.1204 kg/s (Akasaka & Lemmon 2022 R-1233zd(E) rho_suc = 1267 kg/m^3 at ~22 C, T_in = 412 K, p_cond = 1.3 bar)",
    ),
    ex(
        "ref_orc_waste_heat_r1233zd",
        0,
        "Boiler",
        "saturation temperature",
        Stat::Final,
        387.5,
        Tol::Abs(2.5),
        "R-1233zd(E) saturation temperature at Stodola pressure 14.17 bar from Lee-Kesler / Akasaka & Lemmon (2022) vapor-pressure correlation (T_c = 439.60 K, p_c = 3.6237 MPa, omega = 0.3025)",
    ),
    ex(
        "ref_orc_waste_heat_r1233zd",
        0,
        "Turbine",
        "shaft power",
        Stat::Final,
        4.63e3,
        Tol::Rel(7e-2),
        "m_dot * eta_is * dh_s from swept-volume m_dot = 0.1204 kg/s, design eta_is = 0.75, and Peng-Robinson real-gas isentropic enthalpy drop dh_s = 51.3 kJ/kg (14.17 bar / 412 K -> 1.3 bar, Z1 = 0.79, c_p0 = 950 J/(kg K))",
    ),
    ex(
        "ref_orc_waste_heat_r1233zd",
        0,
        "FeedPump",
        "thermal efficiency",
        Stat::Final,
        0.135,
        Tol::Abs(0.015),
        "(P_turbine - P_pump) / Q_in = (4.63 - 0.18) kW / 33.0 kW from independent R-1233zd(E) cycle state points (Watson latent heat + Rackett/PR EOS)",
    ),
    ex(
        "ref_orc_waste_heat_r1233zd",
        1,
        "Boiler",
        "saturation temperature",
        Stat::Final,
        362.5,
        Tol::Abs(3.0),
        "part load (pump 900 rpm, swept-volume m_dot = 0.0722 kg/s, Stodola p_in = 8.26 bar): R-1233zd(E) evaporating saturation temperature from Lee-Kesler / Akasaka & Lemmon (2022)",
    ),
];
