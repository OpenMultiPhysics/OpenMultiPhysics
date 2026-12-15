#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// R-290 (propane) and R-32 in identical water-to-water heat pumps (Static study, two loops).
///
/// Reference (standard cycle, T_evap = 0 °C, T_cond = 40 °C, 5 K superheat, 3 K subcooling, η_is = 0.7, from
/// the Helmholtz equations of state of Lemmon et al. 2009 (R-290) and Tillner-Roth & Yokozeki 1997 (R-32),
/// identical to CoolProp 8.1.0): R-290 4.74 / 13.69 bar, COP_h 4.91, discharge 59.2 °C, volumetric heating
/// capacity 3.61 MJ/m³; R-32 8.13 / 24.78 bar, COP_h 4.80, discharge 92.3 °C, 6.81 MJ/m³.
pub fn build() -> Project {
    let mut b = B::new(
        "R-290 vs R-32 water-to-water heat pump - same compressor and exchangers",
        "Two identical water-to-water heat pumps side by side, one charged with R-290 (propane), one with R-32 (difluoromethane), both with properties from the multiparameter Helmholtz equations of state of the built-in fluid library (Lemmon et al. 2009 for propane, Tillner-Roth & Yokozeki 1997 for R-32; the same coefficients as CoolProp). Each loop: a 20 cm³ compressor at 3000 rpm (η_is = 0.7, clearance volumetric efficiency, no shell loss), a counter-flow plate condenser (UA = 1.5 kW/K) heating 0.15 kg/s of heating water from 30 °C, a thermostatic valve at 5 K superheat, and a counter-flow evaporator (UA = 1.2 kW/K) cooling 0.3 kg/s of ground-loop water from 8 °C; the high pressure follows from 3 K condenser subcooling. Hand check, the standard cycle at 0 °C evaporating and 40 °C condensing with the same superheat, subcooling and η_is: R-290 runs at 4.74 / 13.69 bar (pressure ratio 2.89) with a heating COP of 4.91, a discharge temperature of 59.2 °C and a volumetric heating capacity ρ_suction·(h_2 − h_3) of 3.61 MJ/m³; R-32 runs at 8.13 / 24.78 bar (ratio 3.05), COP_h 4.80, discharge 92.3 °C and 6.81 MJ/m³. So with the same compressor the R-32 loop moves about 1.9 times the heat, its discharge gas is about 33 K hotter (the reason R-32 compressors need liquid or vapor injection at high lifts), and its COP at equal saturation temperatures is 2 % lower. In this model the larger R-32 duty also widens the temperature approaches of the same exchangers (lower evaporating, higher condensing temperature), which lowers its COP further. Measured with this model: R-290 runs at 5.19 / 12.50 bar with 3.58 kW of heating, COP_h 5.97 and a 53.0 °C discharge; R-32 at 8.43 / 24.43 bar with 6.23 kW (1.74 times the heat), COP_h 5.02 and an 89.4 °C discharge (36 K hotter). Compare per compressor: heating capacity, shaft power, COP heating, discharge temperature, suction and discharge pressures, evaporating and condensing temperatures; the Curves tab overlays both cycles in the p–h and T–s diagrams.",
    );
    let loops = [("R290", "R-290 (propane)", 0.0), ("R32", "R-32 (difluoromethane)", 420.0)];
    for (tag, fluid, y) in loops {
        let comp = b.add(
            "ref_compressor",
            &format!("Compressor{tag}"),
            100.0,
            y + 150.0,
            &[
                ("fluid", ch(fluid)),
                ("disp", n(20.0)),
                ("eta_is", n(0.7)),
                ("f_loss", n(0.0)),
                ("eta_motor", n(1.0)),
                ("closure", ch("Condenser subcooling")),
                ("subcool", n(3.0)),
                ("drive", ch("Speed over time")),
                ("rpm", f(FnSpec::Const { v: 3000.0 })),
            ],
        );
        let cond = b.add(
            "ref_condenser",
            &format!("Condenser{tag}"),
            400.0,
            y,
            &[("ua", n(1500.0)), ("flow", n(0.15)), ("cp", n(4180.0)), ("arrangement", ch("Counter flow")), ("T_in", f(FnSpec::Const { v: 303.15 }))],
        );
        let valve = b.add("ref_valve", &format!("Valve{tag}"), 700.0, y + 150.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
        let evap = b.add(
            "ref_evaporator",
            &format!("Evaporator{tag}"),
            400.0,
            y + 300.0,
            &[("ua", n(1200.0)), ("flow", n(0.3)), ("cp", n(4180.0)), ("arrangement", ch("Counter flow")), ("T_in", f(FnSpec::Const { v: 281.15 }))],
        );
        b.con(comp, "out", cond, "in");
        b.con(cond, "out", valve, "in");
        b.con(valve, "out", evap, "in");
        b.con(evap, "out", comp, "in");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
