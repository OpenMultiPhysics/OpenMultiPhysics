#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Transcritical CO2 (R-744) heat pump water heater: optimum gas cooler pressure (Static study, cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Transcritical CO2 heat pump water heater - optimum gas cooler pressure",
        "Air-to-water heat pump with R-744 (CO2) in a transcritical cycle, as in residential hot water heat pumps. A 7 cm³ rotary compressor at 3000 rpm (η_is = 0.7) discharges supercritical CO2 into a counter-flow gas cooler (UA = 1 kW/K, 60 segments) that heats tap water (0.02 kg/s, 15 °C in); there is no condensation above the critical point (31 °C, 73.8 bar), so the high pressure is a free control variable, held by an electronic high-pressure valve. An internal heat exchanger (ε = 0.5) cools the CO2 further against the suction gas. The evaporator takes heat from 7 °C outdoor air (0.5 kg/s across a fin-and-tube coil); a suction accumulator delivers saturated vapor, which fixes the evaporating pressure. Seven cases sweep the gas cooler pressure from 80 to 120 bar (case parameter [p_gc]): at low pressures the CO2 leaves the gas cooler warm along the flat isotherms near the pseudo-critical point and the capacity collapses; at high pressures the compressor work rises faster than the heating capacity, so the heating COP has a maximum, the well-known optimum high pressure of transcritical CO2 cycles: here 2.74 at 80 bar, 2.84 at 100 bar and 2.76 at 120 bar, while the hot water leaves at 69 °C (80 bar) to 93 °C (120 bar) and the heating capacity grows from 4.5 to 6.5 kW. Compare the heating capacity, the electrical power, the COP heating metric and the hot-water temperature (gas cooler secondary outlet) across the cases; the Curves tab overlays the cycles in the p–h and T–s diagrams around the CO2 dome.",
    );
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        150.0,
        360.0,
        &[
            ("fluid", ch("R-744 (carbon dioxide)")),
            ("disp", n(7.0)),
            ("eta_is", n(0.7)),
            ("clearance", n(0.03)),
            ("n_poly", n(1.2)),
            ("eta_v_k", n(0.95)),
            ("f_loss", n(0.1)),
            ("eta_motor", n(0.9)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 3000.0 })),
        ],
    );
    let gc = b.add(
        "ref_condenser",
        "GasCooler",
        450.0,
        240.0,
        &[
            ("ua", n(1000.0)),
            ("ua1", n(1.0)),
            ("nseg", i(60)),
            ("vol", n(0.6)),
            ("flow", n(0.02)),
            ("cp", n(4180.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", f(FnSpec::Const { v: 288.15 })),
        ],
    );
    let ihx = b.add("ref_ihx", "InternalHX", 750.0, 360.0, &[("eps", n(0.5))]);
    let valve = b.add("ref_valve", "HighPressureValve", 1050.0, 360.0, &[("mode", ch("High-pressure control (setpoint)")), ("p_set", Value::Param("p_gc".into()))]);
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        750.0,
        600.0,
        &[("ua", n(450.0)), ("ua1", n(0.4)), ("vol", n(1.2)), ("flow", n(0.5)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 280.15 }))],
    );
    let acc = b.add("ref_accumulator", "Accumulator", 450.0, 600.0, &[]);
    b.con(comp, "out", gc, "in");
    b.con(gc, "out", ihx, "hot_in");
    b.con(ihx, "hot_out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", acc, "in");
    b.con(acc, "out", ihx, "cold_in");
    b.con(ihx, "cold_out", comp, "in");

    let p_gc = [80e5, 85e5, 90e5, 95e5, 100e5, 110e5, 120e5];
    b.p.cases.cases = p_gc.iter().map(|p| Case { name: format!("{:.0} bar", p / 1e5), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "p_gc".into(), unit: "Pa".into(), description: "gas cooler (high) pressure setpoint".into(), values: p_gc.to_vec() }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
