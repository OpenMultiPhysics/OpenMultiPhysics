//! Expected values of the engine and valvetrain examples (topic "Engines").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- camless valve actuator: with the valve held open the actuator force (25 - 5) bar x 150 mm^2 = 300 N balances the spring (preload 100 N, 30 N/mm): x = 200 / 30 = 6.667 mm.
    // The first-order spool lag overshoots by 0.4 % (peak lift 6.694 mm): 1 %.
    ex("vt_camless_actuator_crankshaft_timing", 0, "Valve A", "lift", Stat::Max, 200.0 / 30.0, Tol::Rel(0.01), "held lift (F_act - F_pre) / k at 1500 rpm, shaft-timed actuator"),
    ex("vt_camless_actuator_crankshaft_timing", 1, "Valve A", "lift", Stat::Max, 200.0 / 30.0, Tol::Rel(0.01), "held lift at 3000 rpm, shaft-timed actuator"),
    ex("vt_camless_actuator_crankshaft_timing", 0, "Valve B", "lift", Stat::Max, 200.0 / 30.0, Tol::Rel(0.01), "held lift at 1500 rpm, speed-function actuator"),
    // the shaft angle after 0.1 s is omega t
    ex("vt_camless_actuator_crankshaft_timing", 0, "Crankshaft", "angle", Stat::Final, 2.0 * 3.141592653589793 * 1500.0 / 60.0 * 0.1, Tol::Rel(1e-3), "omega t at 1500 rpm"),
    ex("vt_camless_actuator_crankshaft_timing", 1, "Crankshaft", "angle", Stat::Final, 2.0 * 3.141592653589793 * 3000.0 / 60.0 * 0.1, Tol::Rel(1e-3), "omega t at 3000 rpm"),
    ex("vt_camless_actuator_crankshaft_timing", 2, "Crankshaft", "angle", Stat::Final, 2.0 * 3.141592653589793 * 4500.0 / 60.0 * 0.1, Tol::Rel(1e-3), "omega t at 4500 rpm"),
    // springs: linear and tabulated (same line) 6.667 mm; coil bind: 250 N at the 5 mm bind, the remaining 50 N at 330 N/mm: x = 5 + 50 / 330 = 5.152 mm (peak 1.3 % higher)
    ex("vt_camless_actuator_spring_types", 0, "Valve Coil", "maximum lift", Stat::Metric, 200.0 / 30.0, Tol::Rel(0.01), "held lift of the linear spring"),
    ex("vt_camless_actuator_spring_types", 0, "Valve Table", "maximum lift", Stat::Metric, 200.0 / 30.0, Tol::Rel(0.01), "the tabulated spring is the same line"),
    ex("vt_camless_actuator_spring_types", 0, "Valve CoilBind", "maximum lift", Stat::Metric, 5.0 + 50.0 / 330.0, Tol::Rel(0.02), "coil bind: 5 mm + 50 N / 330 N/mm"),
    // --- closed oil column as a hydraulic lever: x_valve = x_tappet a_in / a_out, peak lift 5 mm (1:1) and 10 mm (2:1); the oil compressibility and the valve tip compliance take 0.1 % and 0.4 %
    ex("vt_closed_oil_column_lift_ratio", 0, "Valve 1to1", "maximum lift", Stat::Metric, 5.0, Tol::Rel(0.01), "incompressible column, 1:1"),
    ex("vt_closed_oil_column_lift_ratio", 0, "Valve 2to1", "maximum lift", Stat::Metric, 10.0, Tol::Rel(0.01), "incompressible column, 2:1"),
    ex("vt_closed_oil_column_lift_ratio", 0, "Valve 2to1", "kinematic maximum lift", Stat::Metric, 10.0, Tol::Rel(1e-6), "5 mm cam lift x 200 / 100"),
    // --- two-stroke cylinder, 10 mg of methane (LHV 50 MJ/kg): fuel energy per cycle 1.0e-5 kg x 50.0 MJ/kg = 500 J
    ex("gas_two_stroke_direct_injection_hohenberg", 0, "Cylinder", "fuel energy supplied per cycle", Stat::Metric, 500.0, Tol::Rel(2e-3), "m_f LHV = 1.0e-5 kg x 50.0 MJ/kg"),
    // --- direct injection of propane, 20 mg per cycle (Westbrook-Dryer one-step burn): all of it burns, the heat per mass injected is the lower heating value 46.35 MJ/kg,
    // so the heat released per cycle is 927 J; the 20 us samples of the injector flow integrate to 97 % of the pulse (4 %); when the fuel burns as it enters (end of injection 0 deg)
    // the peak heat release rate is the injection rate times the heating value, 0.02 kg/s x 46.35 MJ/kg = 927 kW.
    ex_need(Need::Cantera, "gas_direct_injector_one_step_burn_cases", 0, "Injector", "fuel per cycle", Stat::Final, 20.0, Tol::Abs(1e-6), "injected mass per cycle, mg"),
    ex_need(
        Need::Cantera,
        "gas_direct_injector_one_step_burn_cases",
        0,
        "Cylinder",
        "heat release rate",
        Stat::Mean(0.0, 0.08),
        927.0 / 0.08,
        Tol::Rel(0.04),
        "cycle-integrated heat release = m_f LHV (end of injection -40 deg)",
    ),
    ex_need(
        Need::Cantera,
        "gas_direct_injector_one_step_burn_cases",
        4,
        "Cylinder",
        "heat release rate",
        Stat::Mean(0.0, 0.08),
        927.0 / 0.08,
        Tol::Rel(0.04),
        "cycle-integrated heat release = m_f LHV (end of injection 0 deg)",
    ),
    ex_need(
        Need::Cantera,
        "gas_direct_injector_one_step_burn_cases",
        4,
        "Cylinder",
        "heat release rate",
        Stat::Max,
        927e3,
        Tol::Rel(0.01),
        "mixing-controlled burn: peak = injection rate x LHV = 0.02 kg/s x 46.35 MJ/kg",
    ),
    // --- turbocharged 2.0 L four-cylinder at 3000 rpm, reference case: steady full load 3.5-5.0 s after the tip-in
    ex("gas_turbo_engine_boost_control_cases", 0, "Plenum", "pressure (bar)", Stat::Mean(3.5, 5.0), 1.70, Tol::Rel(0.03), "wastegate PID holds the plenum at its 1.7 bar setpoint at full load"),
    ex(
        "gas_turbo_engine_boost_control_cases",
        0,
        "Compressor",
        "flow coefficient",
        Stat::Mean(3.5, 5.0),
        0.645,
        Tol::Rel(0.04),
        "operating point on the Moore-Greitzer characteristic, 29 % above the surge line Phi = 2W = 0.5",
    ),
    ex("gas_turbo_engine_boost_control_cases", 0, "Compressor", "power", Stat::Mean(3.5, 5.0), 5334.0, Tol::Rel(0.05), "compressor power m_dot c_p dT = 0.0825 kg/s * 1005 J/(kg K) * 64 K"),
    ex(
        "gas_turbo_engine_boost_control_cases",
        0,
        "Turbine",
        "power",
        Stat::Mean(3.5, 5.0),
        5614.0,
        Tol::Rel(0.05),
        "steady rotor power balance: turbine power = compressor power + bearing drag c w^2 (0.28 kW)",
    ),
    ex(
        "gas_turbo_engine_boost_control_cases",
        1,
        "Compressor",
        "mass flow",
        Stat::Min,
        -0.03,
        Tol::Abs(0.03),
        "without the anti-surge valve the compressor flow reverses (surge) at light load and at tip-out",
    ),
    ex("gas_turbo_engine_boost_control_cases", 0, "Compressor", "surge margin", Stat::Mean(3.5, 5.0), 0.29, Tol::Abs(0.03), "(Phi - 2W)/(2W) = (0.645 - 0.5)/0.5"),
    ex("gas_turbo_engine_boost_control_cases", 0, "Turbine", "mechanical loss", Stat::Mean(3.5, 5.0), 281.0, Tol::Rel(0.1), "bearing loss c_drag w^3 = 1.7e-10 * (113000 rpm = 11834 rad/s)^3"),
];
