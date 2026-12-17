//! Expected values of the refrigeration and heat-pump cycle examples (topic "Refrigeration").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- R-1233zd(E) high-temperature heat pump (75 C waste water, 110 C process water, UA = 1 kW/K, IHX eps = 0.5):
    // thermostatic valve and condenser-subcooling closure enforce 5.0 K evaporator superheat and 5.0 K condenser subcooling.
    // (Note: the standard-cycle 60/125 C hand check in the description uses fixed saturation temperatures rather than the UA-coupled water temperatures.)
    ex(
        "ref_r1233zd_high_temp_heat_pump",
        0,
        "Evaporator",
        "outlet superheat",
        Stat::Final,
        5.0,
        Tol::Abs(1e-3),
        "thermostatic expansion valve superheat setpoint 5.0 K",
    ),
    ex(
        "ref_r1233zd_high_temp_heat_pump",
        0,
        "Condenser",
        "outlet subcooling",
        Stat::Final,
        5.0,
        Tol::Abs(1e-3),
        "condenser subcooling closure setpoint 5.0 K",
    ),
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
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        0,
        "Compressor",
        "COP heating",
        Stat::Metric,
        6.442,
        Tol::Rel(5e-3),
        "R-134a counter-flow heat-pump cycle heating COP",
    ),
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        0,
        "Evaporator",
        "outlet superheat",
        Stat::Final,
        5.0,
        Tol::Abs(1e-3),
        "electronic expansion valve superheat setpoint 5.0 K (counter flow)",
    ),
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        0,
        "Condenser",
        "outlet subcooling",
        Stat::Final,
        3.0,
        Tol::Abs(1e-3),
        "condenser subcooling closure setpoint 3.0 K (counter flow)",
    ),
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
    ex(
        "ref_r134a_parallel_flow_eev_equal_percentage",
        1,
        "Compressor",
        "COP heating",
        Stat::Metric,
        5.690,
        Tol::Rel(5e-3),
        "R-134a parallel-flow heat-pump cycle heating COP",
    ),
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
];
