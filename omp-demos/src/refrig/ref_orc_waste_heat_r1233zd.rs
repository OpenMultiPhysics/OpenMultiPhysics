use crate::prelude::*;

/// Organic Rankine cycle (R-1233zd(E)) that turns 150 °C / 120 °C waste heat into electricity: feed pump,
/// boiler, turbine and generator on one shaft, water-cooled condenser (Transient study, two cases).
///
/// Hand check: the evaporating saturation temperature at the Stodola pressure is ≈ 114 °C (case 1) and ≈ 91 °C
/// (case 2); the heat input is ṁ·(c_p,l·(T_evap − T_pump) + h_fg + c_p,v·ΔT_sh) ≈ 0.119 kg/s × 270 kJ/kg ≈ 32 kW
/// (case 1; run 33.5 kW); the turbine inlet is hotter and its outlet pressure lower than at the design point, so
/// the isentropic drop is ≈ 49 kJ/kg (case 1; 39 kJ/kg in case 2) instead of 35 kJ/kg, and the turbine delivers
/// ṁ·η·Δh_s = 0.119 kg/s × 0.75 × 49 kJ/kg ≈ 4.4 kW against ≈ 0.19 kW for the pump, so the thermal efficiency η =
/// (P_turbine − P_pump)/Q_in is about 12.5 % (case 1; case 2: 2.0 kW and 10 %), far below the Carnot efficiency 1
/// − T_sink/T_source = 31 % and below the Curzon-Ahlborn limit 1 − √(T_sink/T_source) = 17 % of the same inlet
/// temperatures (both are channels of the pump).
pub fn build() -> Project {
    let mut b = B::new(
        "Organic Rankine cycle with R-1233zd(E) - waste heat to electricity, turbine and generator on one shaft",
        "How much electricity can a small organic Rankine cycle make from 150 °C and 120 °C waste heat, and how does it behave at part load? Read the thermal efficiency against the Carnot limit, the shaft speed and the cycle diagrams. Read the pump's net power, thermal efficiency, back-work ratio, Carnot and Curzon-Ahlborn efficiencies, the turbine's pressures, outlet temperature (superheated: dry fluid), outlet quality, isentropic efficiency and shaft power, the boiler's outlet superheat, the generator's electrical power and the p–h and T–s diagrams in the Curves tab.\n\n\
A feed pump (4 cm³ per revolution) pushes R-1233zd(E) (a dry, low-pressure HCFO, critical point 166.5 °C / 36 bar, Akasaka & Lemmon 2022 equation of state) through a counter-flow boiler (UA = 4 kW/K) heated by 0.5 kg/s of thermal oil (c_p = 2.1 kJ/(kg·K)), a radial turbine and a counter-flow water-cooled condenser (UA = 3 kW/K, 1.5 kg/s of water entering at 20 °C, 3 K subcooling at the pump inlet). There is no expansion valve: the pump imposes the mass flow and the turbine swallows it at the high pressure given by Stodola's cone law ṁ√T/p = K·√(1 − (p_out/p_in)²), fixed by the design point 0.12 kg/s, 14 bar, 400 K, 2 bar (isentropic drop ≈ 35 kJ/kg, η_is = 0.75 at the design speed 6000 rpm, falling with the velocity ratio as η = η_d·[2ν/ν_d − (ν/ν_d)²]). All turbine speeds, the shaft and the generator are given at the generator shaft behind a lossless 6.7:1 gear, so 6000 rpm here is about 40 000 rpm at the radial wheel (a wheel directly at 6000 rpm would need a tip radius near 0.35 m for this enthalpy drop). The turbine drives a 0.02 kg·m² shaft and a permanent-magnet DC generator (k = 0.5 V·s, R_a = 0.5 Ω) into a 30 Ω load; its driving torque P/ω is finite at stall, so the set spins up on its own to the speed where the load torque k²ω/(R_a + R) equals the turbine torque: about 6980 rpm (case 1) and 4750 rpm (case 2).\n\n\
Two cases: (1) 150 °C oil with the pump at 1500 rpm (ṁ ≈ 0.12 kg/s, the design flow, so the high pressure is the design 14 bar) and (2) 120 °C oil with the pump slowed to 900 rpm (ṁ ≈ 0.07 kg/s, high pressure ≈ 8 bar), the way a plant operates at part load: the pump speed follows the source temperature because the evaporating temperature must stay below it.\n\n\
Checks: heat input about 32 kW by hand (run 33.5 kW, case 1); turbine about 4.4 kW against 0.19 kW for the pump, thermal efficiency about 12.5 % (case 2: 2.0 kW and 10 %), far below the Carnot efficiency of 31 % and the Curzon-Ahlborn limit of 17 % at the same inlet temperatures (both are channels of the pump). The electrical output is the turbine power less the copper loss R_a·i² (≈ 1.5 %). The cycle is quasi-steady (no refrigerant storage), so the transient is the spin-up of the shaft. A recuperator (Internal Heat Exchanger: hot side after the turbine, cold side after the pump) raises the efficiency of dry-fluid cycles further; wire it in to try.",
    );
    // ---------------------------------------------------------------- working-fluid loop (clockwise)
    let pump = b.add(
        "ref_pump",
        "FeedPump",
        150.0,
        420.0,
        &[
            ("fluid", ch("R-1233zd(E)")),
            ("perf", ch("Displacement (positive-displacement pump)")),
            ("disp", n(4.0)),
            ("eta_v", n(0.95)),
            ("eta_is", n(0.65)),
            ("eta_motor", n(0.9)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(3.0)),
            ("drive", ch("Speed over time")),
            ("rpm", Value::Param("n_pump".into())),
        ],
    );
    let boiler = b.add(
        "ref_evaporator",
        "Boiler",
        150.0,
        100.0,
        &[
            ("ua", n(4000.0)),
            ("ua1", n(0.7)),
            ("nseg", i(30)),
            ("vol", n(2.0)),
            ("flow", n(0.5)),
            ("cp", n(2100.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", Value::Param("T_hot".into())),
        ],
    );
    let turbine = b.add(
        "ref_turbine",
        "Turbine",
        750.0,
        100.0,
        &[
            ("mdot_d", n(0.12)),
            ("p_in_d", n(14.0)),
            ("t_in_d", n(400.0)),
            ("p_out_d", n(2.0)),
            ("stodola", ch("Temperature form (ṁ·√T/p)")),
            ("eta_is", n(0.75)),
            ("eta_model", ch("Velocity-ratio curve")),
            ("c_nu", n(1.0)),
            ("rpm_d", n(6000.0)),
            ("drive", ch("Shaft (shaft interface)")),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        750.0,
        420.0,
        &[
            ("ua", n(3000.0)),
            ("ua1", n(0.7)),
            ("nseg", i(30)),
            ("vol", n(2.0)),
            ("flow", n(1.5)),
            ("cp", n(4180.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", f(FnSpec::Const { v: 293.15 })),
        ],
    );
    b.con(pump, "out", boiler, "in");
    b.con(boiler, "out", turbine, "in");
    b.con(turbine, "out", cond, "in");
    b.con(cond, "out", pump, "in");
    // ---------------------------------------------------------------- shaft, generator and load
    let spool = b.add("shaft", "Shaft", 1050.0, 100.0, &[("inertia", n(0.02))]);
    let gen_ = b.add(
        "el_dc_motor",
        "Generator",
        1050.0,
        280.0,
        &[("preset", ch("Custom")), ("ra", n(0.5)), ("la", n(1e-3)), ("k", n(0.5))],
    );
    let load = b.add("el_resistor", "Load", 1350.0, 280.0, &[("r", n(30.0))]);
    let gnd = b.add("el_ground", "GND", 1350.0, 440.0, &[]);
    b.con(turbine, "shaft", spool, "shaft");
    b.con(gen_, "shaft", spool, "shaft");
    b.con(gen_, "p", load, "p");
    b.con(load, "n", gnd, "p");
    b.con(gen_, "n", gnd, "p");
    // ---------------------------------------------------------------- cases: hot-source temperature and pump speed
    let (t_hot, n_pump) = ([423.15, 393.15], [1500.0, 900.0]);
    b.p.cases.cases = vec![
        Case::new("150 C oil, pump 1500 rpm"),
        Case::new("120 C oil, pump 900 rpm"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "T_hot".into(),
            unit: "K".into(),
            description: "thermal oil inlet temperature".into(),
            values: t_hot.to_vec(),
        },
        CaseParam {
            name: "n_pump".into(),
            unit: "rpm".into(),
            description: "feed pump speed".into(),
            values: n_pump.to_vec(),
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 15.0;
    s.dt = 0.02;
    s.out_dt = 0.1;
    b.p
}
