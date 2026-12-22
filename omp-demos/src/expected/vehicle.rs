//! Expected values of the Chrono::Vehicle examples (topic "Vehicle"). Runs take seconds to a minute: `Need::Slow`.
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- sedan on a circle of radius R = 30 m at 13 m/s, path-follower driver; the three tire models (cases 0..2) must hold the speed and the circle.
    ex_need(Need::Slow, "sedan_tire_models_cornering_cases", 0, "Sedan", "speed", Stat::Mean(5.0, 10.0), 13.0, Tol::Rel(0.01), "speed controller holds the 13 m/s set point (TMeasy)"),
    ex_need(Need::Slow, "sedan_tire_models_cornering_cases", 1, "Sedan", "speed", Stat::Mean(5.0, 10.0), 13.0, Tol::Rel(0.01), "speed controller holds the 13 m/s set point (TMsimple)"),
    ex_need(Need::Slow, "sedan_tire_models_cornering_cases", 2, "Sedan", "speed", Stat::Mean(5.0, 10.0), 13.0, Tol::Rel(0.01), "speed controller holds the 13 m/s set point (Pacejka)"),
    // the circle spans 2 R = 60 m in y; the path follower overshoots or undershoots the radius by a few tenths of a metre
    ex_need(Need::Slow, "sedan_tire_models_cornering_cases", 0, "Sedan", "position y", Stat::PeakToPeak(0.0, 10.0), 2.0 * 30.0, Tol::Rel(0.02), "circle of radius R = 30 m spans 2 R in y (TMeasy)"),
    ex_need(Need::Slow, "sedan_tire_models_cornering_cases", 1, "Sedan", "position y", Stat::PeakToPeak(0.0, 10.0), 2.0 * 30.0, Tol::Rel(0.02), "circle of radius R = 30 m spans 2 R in y (TMsimple)"),
    ex_need(Need::Slow, "sedan_tire_models_cornering_cases", 2, "Sedan", "position y", Stat::PeakToPeak(0.0, 10.0), 2.0 * 30.0, Tol::Rel(0.02), "circle of radius R = 30 m spans 2 R in y (Pacejka)"),
    // --- truck, full throttle: Chrono's constant-power engine, T = min(T_max, P_max / omega), T_max = 890 N m, P_max = 188 kW (case 1 'Simple', case 0 torque map)
    ex_need(Need::Slow, "truck_engine_templates_cases", 1, "Truck", "engine torque", Stat::Max, 890.0, Tol::Rel(1e-3), "T = min(T_max, P_max / omega): 890 N m at the start"),
    ex_need(
        Need::Slow,
        "truck_engine_templates_cases",
        1,
        "Truck",
        "engine power",
        Stat::Max,
        188000.0,
        Tol::Rel(1e-3),
        "constant-power engine: P = P_max beyond the corner speed P_max / T_max = 211 rad/s",
    ),
    ex_need(Need::Slow, "truck_engine_templates_cases", 1, "Truck", "engine power", Stat::Mean(2.0, 10.0), 188000.0, Tol::Rel(0.01), "P = P_max at all times after the first second"),
    // --- utility vehicle, rear-wheel drive: the front wheels carry no drive torque
    ex_need(Need::Slow, "gator_driveline_rwd_cases", 0, "Gator", "wheel 1L drive torque", Stat::MaxAbs, 0.0, Tol::Abs(1e-6), "RWD: front wheel not driven"),
    ex_need(Need::Slow, "gator_driveline_rwd_cases", 0, "Gator", "wheel 1R drive torque", Stat::MaxAbs, 0.0, Tol::Abs(1e-6), "RWD: front wheel not driven"),
    ex_need(Need::Slow, "gator_driveline_rwd_cases", 1, "Gator", "wheel 1L drive torque", Stat::MaxAbs, 0.0, Tol::Abs(1e-6), "'Simple' rear driveline: front wheel not driven"),
    // --- MAN 5t truck (9.65 t) + 1 t payload = 10.65 t total weight: W = m g = 104.5 kN carried across the 4 tires;
    // payload mount carries m_p g = 9.81 kN vertically once stopped (4..5 s)
    ex_need(
        Need::Slow,
        "truck_payload",
        0,
        "Truck",
        "sum of 4 wheel Fz",
        Stat::SumChannels(
            &[
                ("Truck", "wheel 1L tire force Fz"),
                ("Truck", "wheel 1R tire force Fz"),
                ("Truck", "wheel 2L tire force Fz"),
                ("Truck", "wheel 2R tire force Fz"),
            ],
            &Stat::Mean(0.5, 4.5),
        ),
        104500.0,
        Tol::Rel(0.02),
        "Newton vertical balance: sum of all 4 tire loads equals total vehicle + payload weight (10.65 t * g)",
    ),
    ex_need(Need::Slow, "truck_payload", 0, "Mount", "bushing Fz (local)", Stat::Final, -9810.0, Tol::Rel(0.01), "static payload weight -m_p g = -1000 * 9.81 N after stopping"),
    // --- sedan coast-down with brake released: Simple (case 0) and Shafts (case 1) brake templates must carry zero torque
    // and match throughout the 4 s coast-down; sum of the 4 wheel vertical loads equals vehicle weight (1683 kg * g = 16.51 kN)
    ex_need(
        Need::Slow,
        "sedan_coastdown_brake_templates_cases",
        0,
        "Sedan",
        "sum of 4 wheel Fz",
        Stat::SumChannels(
            &[
                ("Sedan", "wheel 1L tire force Fz"),
                ("Sedan", "wheel 1R tire force Fz"),
                ("Sedan", "wheel 2L tire force Fz"),
                ("Sedan", "wheel 2R tire force Fz"),
            ],
            &Stat::Mean(0.5, 4.0),
        ),
        16510.0,
        Tol::Rel(0.02),
        "Newton vertical balance: sum of all 4 tire loads equals sedan weight (1683 kg * g)",
    ),
    ex_need(
        Need::Slow,
        "sedan_coastdown_brake_templates_cases",
        1,
        "Sedan",
        "speed",
        Stat::CaseMaxAbsDiff(0),
        0.0,
        Tol::Abs(1e-4),
        "released brake carries zero torque: Shafts and Simple templates coast down identically (< 2e-5 m/s)",
    ),
];
