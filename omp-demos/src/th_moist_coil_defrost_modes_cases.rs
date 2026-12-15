#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// The outdoor coil of an air-source heat pump at 1 °C and 90 % relative humidity frosts; the Moist-Air Coil is run with no
/// defrost, a timed defrost every 30 min and a defrost on air flow loss (cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Moist-air coil defrost modes - off, timed interval and on air flow loss (cases)",
        "The outdoor coil of an R-134a air-source heat pump (30 cm³ compressor at 2900 rpm, 100 kg water buffer, outdoor air 1 °C at 90 % relative humidity, 0.6 kg/s of air over 10 m² of fin surface with a 2 mm fin gap) runs for 3 h with the defrost mode of its Moist-Air Coil selected by the cases: 'Off' (the frost only grows), 'Timed (interval)' (a defrost every 1800 s, counted from the end of the previous one) and 'On air flow loss' (a defrost when the air flow has fallen to 75 % of the clean flow). A defrost runs a 3 kW electric heater (70 % of it melts the frost) with the compressor and fan stopped, until the frost has melted (limit 300 s). Analytic checks. (1) Humidity ratio of the entering air: W = 0.622 φ p_sat/(p - φ p_sat) with p_sat(1 °C) = 657 Pa gives 3.65 g/kg, so the coil can remove at most 0.6 kg/s × 3.65 g/kg = 2.19 g/s; at the start about 11 % of it is removed, 0.0713 kg of frost after 300 s (0.86 kg/h), and the latent heat of that frost, 2.4e-4 kg/s × 2.84 MJ/kg of sublimation, is 0.67 kW, which is the 672 W the coil reports as latent heat (sensible 1.49 kW). (2) Moisture balance, exact in every case: moisture removed = frost mass + condensate drained. (3) Energy of a defrost: 0.7 × heater energy = frost mass × (333.55 kJ/kg + c_ice (273.15 K - T_surface)), with the frost surface at 268.2 K, 0.42 kg of frost: 0.42 kg × 343.9 kJ/kg = 144 kJ, so the heater runs for 144 kJ/2.1 kW = 69 s; the model defrosts for 70 s (210 kJ of heater energy, 0.7E/m = 346 kJ/kg, within one 10 s output step of the closed form). Measured with this model. Off: the frost grows without limit to 1.54 kg and 5.1 mm at 3 h (equal to the moisture removed, nothing drains), the fin gap closes, the air flow falls to 6 % of the clean flow and the UA ratio to 0.48; the evaporating temperature falls from 267.4 K to 251.3 K and the heating capacity from 2756 W to 1469 W. Timed: 5 defrosts of 70 s at 1800, 3670, 5540, 7410 and 9280 s (period 1870 s), each starting with 0.42 kg of frost and an air flow ratio of 0.80, 1.05 MJ of heater energy in total, 2.13 kg of condensate drained of the 2.47 kg removed; the air flow stays at or above 0.80 and the heating capacity at 2740 W at the end. On air flow loss: 4 defrosts of 80 to 90 s at 2200, 4450, 6690 and 8940 s (period 2240 s) starting at an air flow ratio of 0.75 with 0.51 kg of frost, 1.02 MJ of heater energy, 2.04 kg drained of 2.47 kg removed. Look at FrostCoil | frost mass, frost thickness, air flow ratio, UA ratio, defrosting, defrost heater energy, moisture removed, condensate drained and Compressor | evaporating temperature, heating capacity, energy input. Frost density and conductivity follow Hayashi et al. (1977) and Lee et al. (1997) as named in the component help.",
    );
    // ---------------------------------------------------------------- refrigerant loop (row 1)
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(30.0)),
            ("eta_is", n(0.7)),
            ("eta_motor", n(0.9)),
            ("drive", ch("Speed over time")),
            ("rpm", f(FnSpec::Const { v: 2900.0 })),
            ("subcool", n(3.0)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[
            ("secondary", ch(omp_core::refrig::SECONDARY[1])),
            ("ua", n(600.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.5)),
        ],
    );
    let txv = b.add(
        "ref_valve",
        "TXV",
        400.0,
        0.0,
        &[
            ("mode", ch("Thermostatic (superheat setpoint)")),
            ("superheat", n(5.0)),
        ],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        600.0,
        0.0,
        &[
            ("ua", n(300.0)),
            ("ua1", n(0.4)),
            ("vol", n(1.0)),
            ("flow", n(0.6)),
            ("cp", n(1006.0)),
        ],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    // ---------------------------------------------------------------- indoor side (row 2, below the condenser)
    let buffer = b.add(
        "th_mass",
        "Buffer",
        200.0,
        220.0,
        &[("c", n(4.0e5)), ("T0", n(305.15))],
    );
    let load = b.add(
        "th_conduction",
        "Load",
        200.0,
        340.0,
        &[("mode", ch("Thermal conductance")), ("g", n(250.0))],
    );
    let room = b.add(
        "th_temperature",
        "Room",
        200.0,
        460.0,
        &[("T", f(FnSpec::Const { v: 293.15 }))],
    );
    b.con(cond, "heat", buffer, "node");
    b.con(buffer, "node", load, "a");
    b.con(load, "b", room, "node");
    // ---------------------------------------------------------------- outdoor air and the moist-air coil (above the evaporator)
    let outdoor = b.add(
        "th_temperature",
        "Outdoor",
        600.0,
        -240.0,
        &[("T", f(FnSpec::Const { v: 274.15 }))],
    );
    let coil = b.add(
        "th_moist_coil",
        "FrostCoil",
        800.0,
        -240.0,
        &[
            ("rh", f(FnSpec::Const { v: 0.9 })),
            ("area", n(10.0)),
            ("gap", n(2.0)),
            ("defrost", Value::Param("defr".into())),
            ("flow_min", n(0.75)),
            ("t_interval", n(1800.0)),
            ("p_heater", n(3000.0)),
            ("eta_heater", n(0.7)),
            ("t_max", n(300.0)),
        ],
    );
    b.con(evap, "heat", outdoor, "node");
    b.con(coil, "air", outdoor, "node");
    b.p.cases.cases = ["Off", "Timed 30 min", "On air flow loss"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    let modes: Vec<String> = ["Off", "Timed (interval)", "On air flow loss"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "defr".into(),
        description: "defrost mode of the moist-air coil".into(),
        options: modes.clone(),
        values: modes,
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 3.0 * 3600.0;
    s.dt = 5.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
