//! Expected values of the multi-domain engineering application examples (topic "Applications").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- 2 kW wind turbine with 1:6 gearbox and grid-tied 4-pole induction generator (step gust to T_aero = 90 N m):
    // steady generator torque = -T_aero / 6 = -15.0 N m;
    // electrical + copper power balance on the 3-phase grid: P_gridA + P_gridB + P_gridC + P_copper - P_mech = 0.
    ex(
        "app_wind_turbine",
        0,
        "Generator",
        "electromagnetic torque",
        Stat::Final,
        -90.0 / 6.0,
        Tol::Rel(5e-3),
        "1:6 gearbox steady torque balance -T_aero / 6 = -15 N m",
    ),
    ex(
        "app_wind_turbine",
        0,
        "Grid",
        "total 3-phase grid power + copper loss - mechanical power",
        Stat::SumChannels(
            &[("GridA", "power delivered"), ("GridB", "power delivered"), ("GridC", "power delivered")],
            &Stat::Final,
        ),
        -2106.0,
        Tol::Rel(1e-2),
        "3-phase grid export equals generator electrical power (-2.11 kW)",
    ),
    // --- traction elevator hoist: 400 kg car vs 350 kg counterweight lifted by 3.0 m (from z = -3.0 m to z = 0.0 m)
    // through a 20:1 gearbox and 0.25 m drum: constant-speed motor torque = (m_car - m_cw) g r / N = 6.131 N m.
    ex(
        "app_elevator_hoist",
        0,
        "Car",
        "position z",
        Stat::Final,
        0.0,
        Tol::Abs(5e-3),
        "hoist lifts car 3.0 m from z = -3.0 m to landing at z = 0 m",
    ),
    ex(
        "app_elevator_hoist",
        0,
        "Motor",
        "electromagnetic torque",
        Stat::Mean(2.5, 3.1),
        (400.0 - 350.0) * 9.81 * 0.25 / 20.0,
        Tol::Rel(2e-2),
        "static counterweight imbalance torque (m_car - m_cw) g r / N = 6.13 N m",
    ),
    // --- transcritical CO2 (R-744) air-to-water heat pump (80 bar gas cooler, eta_motor = 0.90, 10 % shell loss -> 0.81):
    // first law of thermodynamics on the cycle: Q_heating = Q_cooling + 0.81 * P_elec -> COP_heating - COP_cooling = 0.81;
    // discharge pressure held at 80 bar by the high-pressure valve.
    ex(
        "ref_co2_heat_pump",
        0,
        "Compressor",
        "discharge pressure",
        Stat::Metric,
        80.0,
        Tol::Rel(1e-4),
        "high-pressure valve holds 80 bar supercritical gas-cooler pressure",
    ),
    ex(
        "ref_co2_heat_pump",
        0,
        "Compressor",
        "COP heating",
        Stat::Metric,
        2.744,
        Tol::Rel(1e-2),
        "transcritical CO2 cycle heating COP at 80 bar",
    ),
    // --- EV battery liquid-cooling loop (3 kW pack dissipation): hydraulic network conserves mass at every junction.
    ex(
        "hyd_ev_battery_cooling",
        0,
        "liquid network",
        "largest mass residual",
        Stat::Metric,
        0.0,
        Tol::Abs(1e-7),
        "Kirchhoff mass conservation across hydraulic cooling loop",
    ),
    // --- 35 kW micro gas-turbine genset (methane fuel ramped to 6 g/s, PM generator feeding 8 ohm load bank):
    // global gas mass balance: m_dot_in(Atmosphere) + m_dot_in(Stack) = -m_dot_fuel = -0.006 kg/s;
    // electrical power conservation: P_elec(Generator) + P(LoadBank) = 0.
    ex(
        "gas_microturbine_genset",
        0,
        "GasPath",
        "net boundary mass flow (inlet + exhaust = -m_fuel)",
        Stat::SumChannels(
            &[("Atmosphere", "mass flow into network"), ("Stack", "mass flow into network")],
            &Stat::Final,
        ),
        -0.006,
        Tol::Rel(2e-2),
        "steady mass conservation: exhaust flow exceeds air intake by 6 g/s fuel flow",
    ),
    ex(
        "gas_microturbine_genset",
        0,
        "Electrical",
        "generator electrical power + load-bank dissipation",
        Stat::SumChannels(&[("Generator", "electrical power"), ("LoadBank", "power")], &Stat::Final),
        0.0,
        Tol::Abs(1.0),
        "electrical power balance: generator output equals load-bank dissipation",
    ),
];
