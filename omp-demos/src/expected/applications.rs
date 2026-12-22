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
    // --- EV battery liquid-cooling loop (fast-charged pack, about 3 kW of cell heat): hydraulic network conserves mass at every junction.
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
    // --- two-shaft turboshaft with a free power turbine: base load 20 kW (5.5-6.9 s), 30 kW step (8.5-10.9 s)
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "PowerShaft",
        "speed",
        Stat::Mean(5.5, 6.9),
        2600.0,
        Tol::Rel(0.01),
        "governor holds the free power turbine at its 2600 rad/s setpoint at the base load",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "PowerShaft",
        "speed",
        Stat::Mean(8.5, 10.9),
        2599.0,
        Tol::Rel(0.01),
        "integral action: no steady-state speed offset at the 30 kW step load",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "Compressor",
        "pressure ratio",
        Stat::Mean(5.5, 6.9),
        2.40,
        Tol::Rel(0.04),
        "gas-generator operating point; equals the product of the HP (1.75) and power turbine (1.37) expansion ratios",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "Combustor",
        "temperature",
        Stat::Mean(5.5, 6.9),
        915.0,
        Tol::Rel(0.05),
        "turbine inlet temperature at the base load: fuel energy 201 kW = shaft 20 kW + exhaust sensible heat",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "FuelValve",
        "mass flow",
        Stat::Mean(5.5, 6.9),
        0.00402,
        Tol::Rel(0.05),
        "fuel flow at the base load (4.0 g/s of methane, 10 % thermal efficiency at 20 kW)",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "FuelValve",
        "mass flow",
        Stat::Mean(8.5, 10.9),
        0.00487,
        Tol::Rel(0.05),
        "fuel flow at the 30 kW step load (+21 % fuel for +50 % power: the gas generator speeds up)",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "HPTurbine",
        "power",
        Stat::Mean(5.5, 6.9),
        37550.0,
        Tol::Rel(0.03),
        "gas-generator shaft balance: HP turbine power = compressor power = m cp dT = 0.346 kg/s * 1005 J/(kg K) * 107 K",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "PowerTurbine",
        "power",
        Stat::Mean(5.5, 6.9),
        19900.0,
        Tol::Rel(0.03),
        "power-shaft balance: free turbine power = generator output 19.9 kW + 0.07 kW copper loss",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "Compressor",
        "surge margin",
        Stat::Mean(5.5, 6.9),
        0.39,
        Tol::Abs(0.04),
        "(Phi - 2W)/(2W) = (0.557 - 0.4)/0.4",
    ),
    ex(
        "gas_turboshaft_free_power_turbine",
        0,
        "Electrical",
        "generator power + loads",
        Stat::SumChannels(
            &[("Generator", "electrical power"), ("BaseLoad", "power"), ("StepLoad", "power")],
            &Stat::Final,
        ),
        0.0,
        Tol::Abs(5.0),
        "electrical power balance at 16 s (step load off)",
    ),
    // --- 2.5D chiplet Si-on-ABF bilayer (quarter model, 24 x 24 mm plate, 0.10 mm TSV-homogenized Si on 0.80 mm ABF,
    // 0.4 mm Hexa 8 mesh). Case 1 raises both layers uniformly by 40 K from the stress-free 310 K: Timoshenko / CLT
    // (compute_multilayer_warpage) gives kappa = 0.6764 1/m and the corner (12, 12 mm), r = 12 sqrt(2) mm from the pinned
    // centre, rises w = kappa r^2 / 2 = 97.40 um. The FE gives 90.19 um (-7.4 %), the linear Hexa 8 shear-locking deficit,
    // which falls with h^2 (corner bow 63.1 / 74.3 / 79.2 / 90.2 / 93.4 um at 1.2 / 0.8 / 0.6 / 0.4 / 0.3 mm,
    // Richardson 0.4 -> 0.3 mm: 97.6 um). Tolerance 10 % covers the 0.4 mm deficit with a 2.6 % margin and fails if the
    // tie, a roller or the layer data are wrong (a missing tie gives no bow, a wrong sign gives -97 um).
    ex_need(
        Need::Slow,
        "pcb_chiplet_2p5d_tsv_thermal_warpage",
        1,
        "WarpageProbe",
        "area mean displacement z",
        Stat::Final,
        97.4025e-6,
        Tol::Rel(0.10),
        "Timoshenko / CLT bilayer: w_corner = kappa r^2 / 2 with kappa = 0.6764 1/m for +40 K (FE 90.2 um at 0.4 mm, Hex8 locking)",
    ),
    // Case 0 (cyclic workload): BowTheory = 2.435e-6 m/K * (mean ABF temperature - 310 K) is the CLT corner bow of the
    // actual stack temperature (peak 38.3 um for a 15.7 K rise); BowSensor is the FE corner bow with the same one-step
    // delay. The residual peaks at 2.81 um (7.3 % of the theory peak, the same locking deficit as above); tolerance
    // 4 um = 10 % of the theory peak.
    ex_need(
        Need::Slow,
        "pcb_chiplet_2p5d_tsv_thermal_warpage",
        0,
        "BowResidual",
        "out",
        Stat::MaxAbs,
        0.0,
        Tol::Abs(4.0e-6),
        "FE corner bow minus CLT bow of the stack temperature, peak 38 um (residual 2.8 um = locking deficit)",
    ),
];
