use crate::prelude::*;

/// Industrial high-temperature heat pump with R-1233zd(E): 75 °C waste water → 110–120 °C pressurized water
/// (Static study).
///
/// Reference (standard cycle, T_evap = 60 °C, T_cond = 125 °C, 5 K superheat, 5 K subcooling, η_is = 0.7,
/// internal heat exchanger ε = 0.5; Akasaka & Lemmon 2022 EOS, identical to CoolProp 8.1.0): 3.92 / 17.40 bar,
/// COP_h 3.64 (3.37 without the IHX), discharge 158 °C (131.5 °C without), Carnot COP_h 6.13.
pub fn build() -> Project {
    let mut b = B::new(
        "High-temperature heat pump with R-1233zd(E) - waste heat to 120 C process water",
        "Industrial heat pump lifting 75 °C waste water to pressurized process water above 110 °C with the low-pressure HCFO R-1233zd(E) (critical point 166.7 °C / 35.7 bar, GWP ≈ 1), whose properties come from the Helmholtz equation of state of Akasaka & Lemmon (2022) in the built-in fluid library. A 30 cm³ compressor at 3000 rpm (η_is = 0.7, no shell loss) discharges into a counter-flow condenser (UA = 1 kW/K) that heats 0.1 kg/s of pressurized water (c_p = 4.23 kJ/(kg·K)) entering at 110 °C; the liquid passes the hot side of an internal heat exchanger (ε = 0.5) and a thermostatic valve (5 K superheat) into a counter-flow evaporator (UA = 1 kW/K) cooled by 0.3 kg/s of waste water entering at 75 °C; the suction gas returns through the cold side of the internal heat exchanger, and the high pressure follows from 5 K subcooling. R-1233zd(E) is a dry fluid: its saturated-vapor line leans to higher entropy, so compression stays superheated, and the internal heat exchanger, standard in such machines, adds suction superheat that raises the COP at the cost of a hotter discharge. Hand check, the standard cycle at 60 °C evaporating and 125 °C condensing with the same superheat, subcooling, η_is and ε: 3.92 / 17.40 bar (pressure ratio 4.44), heating COP 3.64 (3.37 without the internal heat exchanger), discharge 158 °C (131.5 °C), volumetric heating capacity 3.0 MJ/m³, i.e. about 4 kW from this compressor; the Carnot COP between the saturation temperatures is 6.13, so the cycle reaches 59 % of it. Run result: the exchangers settle at 69 °C evaporating and 121.6 °C condensing, COP_h 4.55, 4.95 kW, water heated from 110 to 121.7 °C, discharge 148 °C; the lift is smaller than in the hand cycle, hence the higher COP. Read the condenser's heat rejected and secondary outlet temperature (the process water), the compressor's shaft power, COP heating, discharge temperature and the saturation temperatures; the p–h and T–s diagrams in the Curves tab show the overhanging vapor dome.",
    );
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        100.0,
        200.0,
        &[
            ("fluid", ch("R-1233zd(E)")),
            ("disp", n(30.0)),
            ("eta_is", n(0.7)),
            ("f_loss", n(0.0)),
            ("eta_motor", n(1.0)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(5.0)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        400.0,
        50.0,
        &[("ua", n(1000.0)), ("flow", n(0.1)), ("cp", n(4230.0)), ("arrangement", ch("Counter flow")), ("T_in", f(FnSpec::Const { v: 383.15 }))],
    );
    let ihx = b.add("ref_ihx", "InternalHX", 700.0, 200.0, &[("eps", n(0.5))]);
    let valve = b.add("ref_valve", "Valve", 1000.0, 200.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        700.0,
        400.0,
        &[("ua", n(1000.0)), ("flow", n(0.3)), ("cp", n(4190.0)), ("arrangement", ch("Counter flow")), ("T_in", f(FnSpec::Const { v: 348.15 }))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", ihx, "hot_in");
    b.con(ihx, "hot_out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", ihx, "cold_in");
    b.con(ihx, "cold_out", comp, "in");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
