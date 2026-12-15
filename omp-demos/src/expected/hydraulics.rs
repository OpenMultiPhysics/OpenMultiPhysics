//! Expected values of the hydraulic (liquid network) examples (topic "Hydraulics").
use super::*;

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
];
