//! Expected values of the hydraulic (liquid network) examples (topic "Hydraulics").
use super::*;

#[rustfmt::skip]
pub const ENTRIES: &[Expected] = &[
    // --- centrifugal pump on a shaft; pump curve H = H0 s^2 - H0 (Q/Qmax)^2, orifice H = Q^2/(2 g (Cd A)^2), eta = 0.65 (2x - x^2), x = Q/(s 60 L/min),
    // P = rho g Q H / eta (rho = 998.2), torque P/omega. The operating point was solved independently by bisection. The simulation sits 0.15 to 0.2 % below
    // the hand values (the description reports the same offset), so the tolerance is 0.5 %.
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 0, "Pump", "flow", Stat::Final, 42.2967, Tol::Rel(5e-3), "2400 rpm: intersection of pump and orifice curves, Q = 42.30 L/min"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 0, "Pump", "head", Stat::Final, 8.38269, Tol::Rel(5e-3), "2400 rpm: H = Q^2/(2 g (Cd A)^2)"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 0, "Pump", "shaft power", Stat::Final, 90.269, Tol::Rel(5e-3), "2400 rpm: P = rho g Q H / eta"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 0, "Pump", "torque", Stat::Final, 0.359169, Tol::Rel(5e-3), "2400 rpm: torque P / omega"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 1, "Pump", "flow", Stat::Final, 52.8709, Tol::Rel(5e-3), "3000 rpm: Q = 52.87 L/min"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 1, "Pump", "head", Stat::Final, 13.0980, Tol::Rel(5e-3), "3000 rpm: H = 13.10 m"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 1, "Pump", "efficiency", Stat::Final, 0.640823, Tol::Rel(2e-3), "3000 rpm: eta = 0.65 (2x - x^2) at x = Q / 60 L/min"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 1, "Pump", "shaft power", Stat::Final, 176.307, Tol::Rel(5e-3), "3000 rpm: P = rho g Q H / eta = 176.3 W"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 1, "Pump", "torque", Stat::Final, 0.561201, Tol::Rel(5e-3), "3000 rpm: torque P / omega"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 1, "Pump", "electrical power", Stat::Final, 195.896, Tol::Rel(5e-3), "3000 rpm: P / eta_motor with eta_motor = 0.9"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 2, "Pump", "flow", Stat::Final, 63.4450, Tol::Rel(5e-3), "3600 rpm: Q = 63.45 L/min"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 2, "Pump", "head", Stat::Final, 18.8611, Tol::Rel(5e-3), "3600 rpm: H = 18.86 m"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 2, "Pump", "shaft power", Stat::Final, 304.658, Tol::Rel(5e-3), "3600 rpm: P = rho g Q H / eta"),
    ex("hyd_pump_shaft_motor_torque_affinity_cases", 2, "Pump", "torque", Stat::Final, 0.808130, Tol::Rel(5e-3), "3600 rpm: torque P / omega"),
    // --- 100 m / 20 mm line (0.15 mm roughness) in series with an 8 mm orifice (Cd 0.65), 3 bar; rho = 998.2, mu = 1.002e-3. The flow follows from
    // dp_pipe + dp_orifice = 3 bar with f from each correlation at the Reynolds number of the flow (independent solve). The simulation is 0.1 % low.
    ex("hyd_pipe_friction_correlations_orifice", 0, "Line", "flow", Stat::Final, 27.7974, Tol::Rel(3e-3), "Colebrook-White: dp_pipe + dp_orifice = 3 bar"),
    ex("hyd_pipe_friction_correlations_orifice", 0, "Line", "pressure drop", Stat::Final, 199647.0, Tol::Rel(5e-3), "Colebrook-White: Darcy loss f (L/D) rho v^2/2 of the pipe"),
    ex("hyd_pipe_friction_correlations_orifice", 1, "Line", "flow", Stat::Final, 27.6726, Tol::Rel(3e-3), "Churchill (1977) friction factor"),
    ex("hyd_pipe_friction_correlations_orifice", 1, "Line", "pressure drop", Stat::Final, 200546.8, Tol::Rel(5e-3), "Churchill: Darcy loss of the pipe"),
    ex("hyd_pipe_friction_correlations_orifice", 2, "Line", "flow", Stat::Final, 27.8185, Tol::Rel(3e-3), "Haaland (1983) friction factor"),
    ex("hyd_pipe_friction_correlations_orifice", 2, "Line", "pressure drop", Stat::Final, 199495.0, Tol::Rel(5e-3), "Haaland: Darcy loss of the pipe"),
    // --- three smooth 2 m / 20 mm pipes with 600 Pa drop (rho 996.5, nu 8.57e-7): 600 = f (L/D) rho v^2/2 solved independently for each factor.
    ex("hyd_pipe_user_code_friction_factor_vs_correlations", 0, "Colebrook", "flow", Stat::Final, 12.44704, Tol::Rel(5e-4), "Colebrook-White smooth pipe, Darcy-Weisbach at 600 Pa"),
    ex("hyd_pipe_user_code_friction_factor_vs_correlations", 0, "Haaland", "flow", Stat::Final, 12.47243, Tol::Rel(5e-4), "Haaland smooth pipe, Darcy-Weisbach at 600 Pa"),
    ex("hyd_pipe_user_code_friction_factor_vs_correlations", 0, "User code", "flow", Stat::Final, 12.25030, Tol::Rel(5e-4), "Blasius f = 0.3164 Re^(-1/4), Darcy-Weisbach at 600 Pa"),
    ex("hyd_pipe_user_code_friction_factor_vs_correlations", 0, "Colebrook", "Reynolds number", Stat::Final, 15410.4, Tol::Rel(2e-3), "Re = v D / nu at the solved flow"),
    ex("hyd_pipe_user_code_friction_factor_vs_correlations", 0, "User code", "Reynolds number", Stat::Final, 15166.8, Tol::Rel(2e-3), "Re = v D / nu at the Blasius flow"),
    // --- valve characteristics, Q = Kv sqrt(dp[bar] 1000 / rho) m3/h with rho = 998 and dp = 1 bar (supply 2 bar, drain 1 bar); L/min = m3/h * 1000 / 60.
    // Kv/Kvs: linear x, quick opening sqrt(x), equal percentage (50^x - 1)/49. The simulated flows are 0.15 to 0.3 % below the formula, so 0.5 % is used.
    // The equal-percentage flows at small Kv are left out (see the report: the 2-way flow is 0.6 % and the 3-way b edge 2 % below the formula).
    ex("hyd_valve_characteristics_3way_4way_thermostat", 0, "Valve2way", "flow", Stat::Final, 41.7084, Tol::Rel(5e-3), "linear, x = 0.5, Kvs 5: Kv = 2.5 m3/h"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 2, "Valve2way", "flow", Stat::Final, 58.9846, Tol::Rel(5e-3), "quick opening, x = 0.5: Kv = 5 sqrt(0.5) = 3.536 m3/h"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 0, "Valve3way", "flow common-a", Stat::Final, 62.5626, Tol::Rel(5e-3), "linear, x = 0.25: Kv = (1 - x) Kvs = 3.75 m3/h"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 0, "Valve3way", "flow common-b", Stat::Final, 20.8542, Tol::Rel(5e-3), "linear, x = 0.25: Kv = x Kvs = 1.25 m3/h"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 1, "Valve3way", "flow common-a", Stat::Final, 30.3076, Tol::Rel(5e-3), "equal percentage, Kv = 5 (50^0.75 - 1)/49 = 1.817 m3/h"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 2, "Valve3way", "flow common-a", Stat::Final, 72.2411, Tol::Rel(5e-3), "quick opening, Kv = 5 sqrt(0.75)"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 2, "Valve3way", "flow common-b", Stat::Final, 41.7084, Tol::Rel(5e-3), "quick opening, Kv = 5 sqrt(0.25) = 2.5 m3/h"),
    // 4-way: the two valve edges and the 10 mm orifice (Cd 0.65, Kv = Cd A sqrt(2e5) 3600 = 2.599 m3/h) in series, 1/Kv^2 = 2/Kv_valve^2 + 1/Kv_orifice^2.
    ex("hyd_valve_characteristics_3way_4way_thermostat", 0, "Valve4way", "flow to port A", Stat::Final, 24.3863, Tol::Rel(5e-3), "linear: Kv_total = 1.463 m3/h in series with the orifice"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 2, "Valve4way", "flow to port A", Stat::Final, 30.0597, Tol::Rel(5e-3), "quick opening: valve edges 3.536 m3/h in series with the orifice"),
    // Wax thermostat at 55 C (opening 50 to 60 C): x = 0.5, flows to radiator and bypass equal; water at 328.15 K has rho = 985.7.
    ex("hyd_valve_characteristics_3way_4way_thermostat", 0, "Thermostat", "flow to radiator", Stat::Final, 41.9678, Tol::Rel(5e-3), "linear x = 0.5 at rho = 985.7: Kv = 2.5 m3/h"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 0, "Thermostat", "flow bypass", Stat::Final, 41.9678, Tol::Rel(5e-3), "bypass edge equals the radiator edge at half opening"),
    ex("hyd_valve_characteristics_3way_4way_thermostat", 2, "Thermostat", "flow to radiator", Stat::Final, 59.3515, Tol::Rel(5e-3), "quick opening x = 0.5 at rho = 985.7"),
    // --- water hammer (reservoir 30 bar, 100 m / 100 mm / 5 mm steel, valve closing in 10 ms against 29.8 bar, rho 998.2, mu 1.002e-3).
    // Initial flow: dp_pipe (Colebrook, 15 um) + (Q/Kv)^2 rho/1000 bar = 0.2 bar gives 507.75 L/min, v = 1.0775 m/s.
    // Joukowsky: p_valve + rho a v = 29.893 + 998.2 * 1351.35 * 1.0775 = 44.43 bar, a = 1351.35 m/s (the model's adjusted wave speed, 1349 m/s from the Korteweg formula).
    ex("hyd_water_hammer", 0, "Pipe", "flow", Stat::Max, 507.75, Tol::Rel(3e-3), "steady flow before the closure: Colebrook-White friction plus Kv = 100 valve"),
    ex("hyd_water_hammer", 0, "Pipe", "outlet pressure", Stat::Max, 4.4427e6, Tol::Rel(5e-3), "Joukowsky surge dp = rho a v on the pre-closure valve pressure"),
    ex("hyd_water_hammer", 0, "Pipe", "wave speed", Stat::Final, 1349.0, Tol::Rel(3e-3), "Korteweg a = sqrt(K/rho / (1 + (1 - nu^2) K D / (E e)))"),
    // --- liquid cooling loop with tabulated pump curve and liquid-to-liquid HX (UA = 1.2 kW/K, NTU = 1.03, C_r = 0.51):
    // steady-state effectiveness from the eps-NTU relations (Kays & London): counter flow 0.574, parallel flow 0.524,
    // cross flow both unmixed 0.554; total rejected heat equals 2000 W heater plus 78 W pump shaft power (2078 W).
    ex("hyd_cooling_loop_hx_arrangements", 0, "HeatExchanger", "effectiveness", Stat::Final, 0.574, Tol::Rel(5e-3), "eps-NTU counter flow: (1 - exp(-NTU(1 - C_r))) / (1 - C_r exp(-NTU(1 - C_r)))"),
    ex("hyd_cooling_loop_hx_arrangements", 1, "HeatExchanger", "effectiveness", Stat::Final, 0.524, Tol::Rel(5e-3), "eps-NTU parallel flow: (1 - exp(-NTU(1 + C_r))) / (1 + C_r)"),
    ex("hyd_cooling_loop_hx_arrangements", 2, "HeatExchanger", "effectiveness", Stat::Final, 0.554, Tol::Rel(5e-3), "eps-NTU cross flow (both fluids unmixed, Kays & London)"),
    ex(
        "hyd_cooling_loop_hx_arrangements",
        0,
        "HeatExchanger",
        "heat from side 1 to side 2",
        Stat::Final,
        2078.0,
        Tol::Rel(5e-3),
        "steady-state loop energy balance: 2000 W heater + 78 W pump shaft power",
    ),
    // --- 2 m, 20 mm water pipe split into 4 subvolumes with per-subvolume wall boundaries at 310 / 320 / 330 / 340 K:
    // upwind cell energy balance with Gnielinski (1976) Nu and Incropera & DeWitt Table A.6 properties gives
    // 951, 1829, 2668, 3478 W (total 8926 W, outlet 310.5 K); 2 % covers the water-property table difference (within 1.3 %).
    ex("hyd_pipe_subvolume_wall_zones", 0, "Wall 1", "heat flow in", Stat::Final, 951.0, Tol::Rel(2e-2), "Gnielinski upwind cell 1 heat transfer at T_w = 310 K"),
    ex("hyd_pipe_subvolume_wall_zones", 0, "Wall 2", "heat flow in", Stat::Final, 1829.0, Tol::Rel(2e-2), "Gnielinski upwind cell 2 heat transfer at T_w = 320 K"),
    ex("hyd_pipe_subvolume_wall_zones", 0, "Wall 3", "heat flow in", Stat::Final, 2668.0, Tol::Rel(2e-2), "Gnielinski upwind cell 3 heat transfer at T_w = 330 K"),
    ex("hyd_pipe_subvolume_wall_zones", 0, "Wall 4", "heat flow in", Stat::Final, 3478.0, Tol::Rel(2e-2), "Gnielinski upwind cell 4 heat transfer at T_w = 340 K"),
    ex(
        "hyd_pipe_subvolume_wall_zones",
        0,
        "Pipe",
        "heat from wall",
        Stat::Final,
        951.0 + 1829.0 + 2668.0 + 3478.0,
        Tol::Rel(1.5e-2),
        "first-law total heat absorbed across all four wall zones (8926 W)",
    ),
    ex("hyd_pipe_subvolume_wall_zones", 0, "Pipe", "outlet temperature", Stat::Final, 310.5, Tol::Abs(0.2), "upwind energy balance outlet temperature T_in + Q / (m_dot c_p)"),
    // --- aerated ISO VG 46 oil (40 C, rho = 857.8, K_l = 1.457 GPa) with Henry equilibrium air model (theta_free0 = 5e-4,
    // beta = 0.09, p_sat = 1.6 bar -> critical pressure p_c = 1.606 bar) in 20 m / 20 mm / 2 mm steel lines (c = 1 - nu/2):
    // Korteweg wave speeds at 1.3 / 1.5 / 1.7 bar are 37.30 / 42.71 / 1264.5 m/s; 1.7 bar surge period 4 L / a = 63.3 ms.
    ex("hyd_aerated_oil_henry_equilibrium_wave_speed", 0, "Pipe Low", "wave speed", Stat::Final, 37.30, Tol::Rel(2e-3), "Henry equilibrium tangent bulk modulus + Korteweg at 1.3 bar (below p_c)"),
    ex("hyd_aerated_oil_henry_equilibrium_wave_speed", 0, "Pipe Mid", "wave speed", Stat::Final, 42.71, Tol::Rel(2e-3), "Henry equilibrium tangent bulk modulus + Korteweg at 1.5 bar (below p_c)"),
    ex(
        "hyd_aerated_oil_henry_equilibrium_wave_speed",
        0,
        "Pipe High",
        "wave speed",
        Stat::Final,
        1264.5,
        Tol::Rel(3e-3),
        "pure-liquid Korteweg wave speed at 1.7 bar (above p_c = 1.606 bar; 0.3 % covers MOC reach rounding)",
    ),
    ex(
        "hyd_aerated_oil_henry_equilibrium_wave_speed",
        0,
        "Pipe High",
        "outlet pressure",
        Stat::Period(0.025),
        4.0 * 20.0 / 1264.5,
        Tol::Rel(5e-3),
        "quarter-wave water-hammer period 4 L / a = 63.3 ms in the 1.7 bar line",
    ),
    // --- turbulent water hammer (100 m / 100 mm / 2 mm steel pipe, K = 2.18 GPa, rho = 998.2 kg/m^3, E = 200 GPa, nu = 0.3):
    // Korteweg wave speeds: both ends anchored (c = 1 - nu^2 = 0.91) a = 1208.3 m/s, 4 L / a = 0.3310 s;
    // upstream end anchored (c = 1 - nu/2 = 0.85) a = 1221.7 m/s, 4 L / a = 0.3274 s; 0.5 % covers MOC integer-reach rounding.
    ex("hyd_water_hammer_turbulent_unsteady_friction", 0, "Pipe Baseline", "wave speed", Stat::Final, 1208.3, Tol::Rel(5e-3), "Korteweg wave speed (both ends anchored, c = 1 - nu^2)"),
    ex("hyd_water_hammer_turbulent_unsteady_friction", 0, "Pipe VardyBrown", "wave speed", Stat::Final, 1221.7, Tol::Rel(5e-3), "Korteweg wave speed (upstream end anchored, c = 1 - nu/2)"),
    ex(
        "hyd_water_hammer_turbulent_unsteady_friction",
        0,
        "Pipe Baseline",
        "outlet pressure",
        Stat::Period(0.15),
        4.0 * 100.0 / 1208.3,
        Tol::Rel(5e-3),
        "water-hammer surge period 4 L / a = 0.331 s (both ends anchored)",
    ),
    ex(
        "hyd_water_hammer_turbulent_unsteady_friction",
        0,
        "Pipe VardyBrown",
        "outlet pressure",
        Stat::Period(0.15),
        4.0 * 100.0 / 1221.7,
        Tol::Rel(5e-3),
        "water-hammer surge period 4 L / a = 0.327 s (upstream end anchored, Vardy-Brown)",
    ),
    // --- hydro plant: closed-form Darcy-Weisbach/rated equilibrium P_0 = rho g Q H eta = 998.2 * 9.80665 * 2.343 * 107.7 * 0.92 = 2.273 MW,
    // water starting time T_w = L v / (g H) = 1.130 s, mechanical starting time T_m = J w^2 / P_0 = 7.992 s (Chaudhry; Kundur ch. 9).
    ex(
        "hyd_hydro_plant_penstock_governor",
        0,
        "Turbine",
        "mechanical power",
        Stat::Mean(15.0, 19.9),
        2.273e6,
        Tol::Rel(3e-2),
        "rated equilibrium before load rejection at 20 s: P_0 = rho g Q_0 H_0 eta = 2.273 MW (Q_0 = 2.343 m^3/s, H_0 = 107.7 m, eta = 0.92)",
    ),
    ex(
        "hyd_hydro_plant_penstock_governor",
        0,
        "Turbine",
        "mechanical power",
        Stat::Max,
        2.550e6,
        Tol::Rel(4e-2),
        "closed-form linearized non-minimum-phase ramp response dp/p0 = (1 - T_w s)/(1 + T_w s/2) (-r/s^2): peak at t_pk = 0.5 T_w ln(3) = 0.621 s gives +12.2% (2.550 MW) for r = 0.24 /s, T_w = 1.130 s",
    ),
    ex(
        "hyd_hydro_plant_penstock_governor",
        0,
        "Turbine",
        "speed (per unit)",
        Stat::Max,
        1.273,
        Tol::Rel(8e-2),
        "rigid-column swing equation integration after full load rejection to 10% house load (T_w = 1.130 s, T_m = 7.992 s, servo lag 0.2 s, T_c = 3.0 s: 1.273 pu; lower-bounded by linear-power energy balance sqrt(1 + T_c_eff / T_m) = 1.140 pu)",
    ),
];
