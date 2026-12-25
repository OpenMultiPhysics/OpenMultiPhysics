use crate::prelude::*;

/// Two-shaft turboshaft: gas generator (compressor, combustor, HP turbine) and a free power turbine on its own shaft
/// driving a DC generator into resistive loads, with a fuel-valve governor on the power-turbine speed.
///
/// Brayton cycle check: the compressor temperature rise is ΔT = T₀₁·(PR^((γ−1)/γ) − 1)/η_c = 288.15 K ·
/// (2.396^0.2857 − 1)/0.764 = 107 K (T₀₂ = 395 K), compressor power ṁ·c_p·ΔT = 0.346 · 1005 · 107 = 37.2 kW
/// (reported 37.5 kW); the gas-generator shaft balance P_HPT = P_C holds within 0.1 % (37.55 kW against 37.53
/// kW); the power-shaft balance is P_PT = P_generator + copper loss = 19.9 kW + 0.07 kW; the combustor adds
/// ṁ·c_p·(T₄ − T₀₂) ≈ 0.350 · 1.07 kJ/(kg·K) · 520 K = 195 kW against the fuel energy ṁ_f·LHV = 4.02 g/s · 50
/// MJ/kg = 201 kW (3 %); stack temperature 768 K against 915 K − 93 K (HP turbine, from 37.5 kW) − 51 K (power
/// turbine, from 19.9 kW) = 771 K. The specific shaft power is 19.9 kW / 0.346 kg/s = 57 kJ per kg of air, the
/// thermal efficiency 19.9 / 201 = 9.9 % (ideal air-standard Brayton cycle at PR 2.4: 1 − PR^(−0.2857) = 22 %;
/// component efficiencies of 0.76-0.79 and the low cycle temperature ratio T₄/T₀₁ = 3.2 take most of it).
pub fn build() -> Project {
    let mut b = B::new(
        "Two-shaft turboshaft - free power turbine, generator load step and speed governor",
        "How well does a two-shaft turbine hold its generator speed through a 10 kW load step, and how close does the compressor come to surge? Watch both shaft speeds, the compressor map with its operating trajectory, the governor output and the load powers.\n\n\
Turboshaft engine (≈ 20-30 kW shaft power, methane): ambient air at 15 °C → inlet duct → centrifugal compressor → combustor → high-pressure turbine → free power turbine → exhaust duct → stack. The compressor and the HP turbine form the gas generator on the GasGenerator shaft (4·10⁻⁴ kg·m², started by a 3 N·m starter for 1 s from 60 000 rpm); the free power turbine (tip radius 0.12 m, swallowing area 20 cm²) turns the separate PowerShaft (0.05 kg·m², 2600 rad/s = 24 830 rpm) that drives a DC generator (k = 0.2 V·s, R_a = 50 mΩ) into a 13.5 Ω base load bank (≈ 20 kW at 2600 rad/s); a 27 Ω step load joins through a breaker at 7 s and leaves at 11 s (+10 kW, then −10 kW). Fuel comes from a methane supply (pump pressure ramped from 1.2 bar to 12 bar between 0.5 and 2.5 s) through a check-valve fuel valve (4 mm port, C_d 0.7) into the combustor; the Governor (PI on the PowerShaft speed, K_p = 0.004 per rad/s, K_i = 0.003 per rad, setpoint 2600 rad/s, output limited to 0.1-0.6 as the idle stop and the maximum-fuel stop) drives the valve opening. The free turbine is aerodynamically coupled to the gas generator only: a load increase slows the power turbine, the governor opens the valve, the fuel flow raises the turbine inlet temperature and the gas-generator speed (more air, higher pressure) until the power turbine is back at its setpoint.\n\n\
Expected at the base load (6-7 s, steady): gas generator 90 700 rpm, compressor pressure ratio 2.40 at 0.346 kg/s (η_c 0.76, flow coefficient Φ = 0.557, i.e. 39 % above the surge line Φ = 2·W = 0.4), turbine inlet temperature 915 K, HP turbine pressure ratio 1.75 and free-turbine pressure ratio 1.37 (their product equals the compressor pressure ratio 2.40, the exhaust returns to ambient), 4.02 g/s fuel at a valve opening of 0.225, generator output 19.9 kW at 518 V and 38 A.\n\n\
At the 30 kW load (8-10 s): 98 700 rpm, compressor pressure ratio 2.70 at 0.375 kg/s, turbine inlet temperature 984 K, 4.87 g/s fuel at an opening of 0.273 (+21 % fuel for +50 % power: the gas generator accelerates and the cycle efficiency rises to 12.2 %), generator 29.7 kW; the power-turbine speed dips to 2587 rad/s (−0.5 %) at the step in, overshoots to 2613 rad/s (+0.5 %) at the step out and is back within 3 rad/s after about 1.1 s, with no steady-state offset (integral action).\n\n\
The start-up (0-3 s): fuel starts to flow at about 0.55 s when the pump pressure passes the combustor pressure (the check valve blocks the backflow before), the combustor passes 800 K at 1 s, the governor holds the valve at its maximum stop (0.6) until the power turbine catches up, and the power-turbine speed dips to 2478 rad/s (−4.7 %) while the generator load is already on, then settles within 1 % by 2.5 s.\n\n\
Checks (base load): compressor power 37.2 kW by hand (reported 37.5 kW); P_HPT = P_C within 0.1 %; combustor heat 195 kW against 201 kW of fuel energy (3 %); stack 768 K against 771 K from the turbine temperature drops; thermal efficiency 9.9 % against 22 % for the ideal air-standard Brayton cycle at PR 2.4. Limits: the DC generator stands in for the high-speed alternator with its rectifier; the mechanical loss of both turbines is zero here (the attributes eta_mech = 1 and c_drag = 0 can add bearing loss).",
    );
    // ---------------------------------------------------------------- gas path (row y = 200, left to right)
    let amb = b.add("gas_ambient", "Atmosphere", 60.0, 200.0, &[("T", fc(288.15))]);
    let inlet = b.add(
        "gas_pipe",
        "InletDuct",
        200.0,
        200.0,
        &[
            ("length", n(0.2)),
            ("T0", n(288.15)),
            ("d_a", n(0.1)),
            ("d_b", n(0.1)),
            ("ncells", i(10)),
            ("friction", ch("Frictionless")),
        ],
    );
    let comp = b.add(
        "gas_compressor",
        "Compressor",
        380.0,
        200.0,
        &[
            ("r_tip", n(0.045)),
            ("area", n(1.2e-3)),
            ("len", n(0.1)),
            ("psi0", n(0.3)),
            ("H", n(0.5)),
            ("W", n(0.2)),
            ("eta_max", n(0.78)),
            ("phi_opt", n(0.5)),
            ("phi_w", n(0.4)),
        ],
    );
    let cmb = b.add(
        "gas_combustor",
        "Combustor",
        560.0,
        200.0,
        &[
            ("v", n(3e-3)),
            ("T0", n(288.15)),
            ("fuel_in", txt("CH4")),
            ("fuel_flow", fc(0.0)),
            ("chem", ch("Equilibrium (fast chemistry)")),
        ],
    );
    let hpt = b.add(
        "gas_turbine",
        "HPTurbine",
        740.0,
        200.0,
        &[("area", n(1.1e-3)), ("cd", n(1.0)), ("r_tip", n(0.045)), ("eta_max", n(0.82)), ("bsr_opt", n(0.65))],
    );
    let pt = b.add(
        "gas_turbine",
        "PowerTurbine",
        920.0,
        200.0,
        &[("area", n(2.0e-3)), ("cd", n(1.0)), ("r_tip", n(0.12)), ("eta_max", n(0.85)), ("bsr_opt", n(0.65))],
    );
    let ex = b.add(
        "gas_pipe",
        "ExhaustDuct",
        1100.0,
        200.0,
        &[
            ("length", n(0.3)),
            ("T0", n(288.15)),
            ("d_a", n(0.12)),
            ("d_b", n(0.12)),
            ("ncells", i(10)),
            ("friction", ch("Frictionless")),
        ],
    );
    let stack = b.add("gas_ambient", "Stack", 1260.0, 200.0, &[("T", fc(288.15))]);
    b.con(amb, "node", inlet, "a");
    b.con(inlet, "b", comp, "in");
    b.con(comp, "out", cmb, "in");
    b.con(cmb, "out", hpt, "in");
    b.con(hpt, "out", pt, "in");
    b.con(pt, "out", ex, "a");
    b.con(ex, "b", stack, "node");
    b.add("gas_setup", "GasSetup", 60.0, 340.0, &[("T_amb", n(288.15)), ("species_out", txt("O2, CO2"))]);
    // ---------------------------------------------------------------- fuel supply and governor (above the combustor)
    let supply = b.add(
        "gas_ambient",
        "FuelSupply",
        250.0,
        40.0,
        &[
            ("comp", ch("Mole fractions")),
            ("x", txt("CH4:1")),
            ("T", fc(300.0)),
            ("p", f(FnSpec::Table { pts: vec![[0.0, 1.2e5], [0.5, 1.2e5], [2.5, 12.0e5], [20.0, 12.0e5]] })),
        ],
    );
    let valve = b.add(
        "gas_valve",
        "FuelValve",
        420.0,
        40.0,
        &[("d", n(0.004)), ("cd", n(0.7)), ("control", ch("Time function")), ("f", fc(0.22)), ("check", yes())],
    );
    b.con(supply, "node", valve, "a");
    b.con(valve, "b", cmb, "in");
    b.add(
        "ctl_pid",
        "Governor",
        420.0,
        -120.0,
        &[
            ("meas", txt("PowerShaft | speed")),
            ("sp", fc(2600.0)),
            ("target", txt("FuelValve | f")),
            ("action", ch(omp_core::control::ACTIONS[0])),
            ("kp", n(0.004)),
            ("ki", n(0.003)),
            ("bias", n(0.22)),
            ("u_min", n(0.1)),
            ("u_max", n(0.6)),
        ],
    );
    // ---------------------------------------------------------------- gas-generator shaft (row y = 380, under the compressor and HP turbine)
    let spool = b.add(
        "shaft",
        "GasGenerator",
        450.0,
        380.0,
        &[("inertia", n(4e-4)), ("speed0", n(60000.0 * std::f64::consts::PI / 30.0))],
    );
    let starter = b.add(
        "applied_torque",
        "Starter",
        250.0,
        380.0,
        &[("torque", f(FnSpec::Table { pts: vec![[0.0, 3.0], [1.0, 3.0], [1.1, 0.0], [20.0, 0.0]] }))],
    );
    b.con(comp, "shaft", spool, "shaft");
    b.con(hpt, "shaft", spool, "shaft");
    b.con(starter, "shaft", spool, "shaft");
    // ---------------------------------------------------------------- power shaft, generator and loads (right of the power turbine)
    let pshaft = b.add("shaft", "PowerShaft", 880.0, 380.0, &[("inertia", n(0.05)), ("speed0", n(2600.0))]);
    let generator = b.add(
        "el_dc_motor",
        "Generator",
        1130.0,
        380.0,
        &[
            ("preset", ch("Custom")),
            ("ra", n(0.05)),
            ("la", n(5e-5)),
            ("k", n(0.2)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.con(pt, "shaft", pshaft, "shaft");
    b.con(generator, "shaft", pshaft, "shaft");
    let base = b.add("el_resistor", "BaseLoad", 1340.0, 310.0, &[("r", n(13.5))]);
    let step = b.add("el_resistor", "StepLoad", 1340.0, 430.0, &[("r", n(27.0))]);
    let brk =
        b.add("el_switch", "StepBreaker", 1490.0, 430.0, &[("r_on", n(1e-3)), ("g_off", n(1e-9)), ("vth", n(2.5))]);
    let cmd = b.add(
        "el_vsource",
        "StepCommand",
        1640.0,
        430.0,
        &[
            ("wave", ch("Function")),
            (
                "fn",
                f(FnSpec::Table {
                    pts: vec![[0.0, 0.0], [7.0, 0.0], [7.001, 5.0], [11.0, 5.0], [11.001, 0.0], [20.0, 0.0]],
                }),
            ),
        ],
    );
    let gnd = b.add("el_ground", "GND", 1490.0, 560.0, &[]);
    b.con(generator, "p", base, "p");
    b.con(generator, "p", step, "p");
    b.con(base, "n", gnd, "p");
    b.con(step, "n", brk, "d");
    b.con(brk, "s", gnd, "p");
    b.con(cmd, "p", brk, "g");
    b.con(cmd, "n", gnd, "p");
    b.con(generator, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 16.0;
    s.dt = 1e-4;
    s.out_dt = 0.01;
    b.p
}
