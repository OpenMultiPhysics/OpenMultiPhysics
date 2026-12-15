#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// An R-134a water-to-water heat pump with a constant-volumetric-efficiency compressor and an electronic expansion valve of equal-percentage characteristic; the flow arrangement of both exchangers (counter, parallel) is the case parameter.
pub fn build() -> Project {
    let mut b = B::new(
        "R-134a water-to-water heat pump - parallel against counter flow exchangers, equal-percentage electronic valve",
        "A 20 cm³ R-134a compressor at 3000 rpm (constant volumetric efficiency 0.8, isentropic efficiency 0.7), a plate condenser (UA = 1.5 kW/K, 0.15 kg/s of water from 30 °C, 3 K subcooling), an electronic expansion valve that holds 5 K superheat (equal-percentage characteristic, C_d·A = 3 mm² fully open, rangeability 30) and an evaporator (UA = 1.2 kW/K, 0.3 kg/s of water from 8 °C). Static cycle. The flow arrangement of both exchangers is a case parameter: counter flow and parallel flow. Checks: (1) energy balance Q_cond = Q_evap + P_shaft and COP_heating = COP_cooling + 1 (5.690 = 4.690 + 1 for parallel flow, 6.442 for counter flow); (2) water outlet of the condenser T_in + Q/(m·cp) = 303.15 + 2258.5/(0.15·4180) = 306.75 K for parallel flow; (3) the compressor mass flow m = η_v·V_d·n·ρ_suction = 0.8 × 20 cm³ × 50 rev/s × ρ: 11.85 g/s (parallel) and 12.47 g/s (counter), and the valve passes the same flow; (4) the valve area follows the equal-percentage law C_d·A = C_d·A_max·(R^x - 1)/(R - 1) with the stroke fraction x: x = 0.408 gives 3·(30^0.408 - 1)/29 = 0.311 mm² (parallel) and x = 0.434 gives 0.349 mm² (counter); (5) in a parallel-flow exchanger the outlet temperatures approach each other and cannot cross, so at the same UA more temperature lift is needed: evaporating 274.7 K and condensing 309.8 K (parallel) against 276.2 K and 307.2 K (counter), a 13 % lower heating COP (5.69 against 6.44).",
    );
    let c1 = b.add(
        "ref_compressor",
        "Compressor",
        128.0,
        179.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(20.0)),
            ("eta_is", n(0.7)),
            ("eta_v_mode", ch("Constant")),
            ("eta_v", n(0.8)),
            ("f_loss", n(0.0)),
            ("eta_motor", n(1.0)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(3.0)),
            ("drive", ch("Speed over time")),
            ("rpm", fc(3000.0)),
        ],
    );
    let c2 = b.add("ref_condenser", "Condenser", 320.0, 116.0, &[("ua", n(1500.0)), ("flow", n(0.15)), ("cp", n(4180.0)), ("arrangement", Value::Param("arr".into())), ("T_in", fc(303.15))]);
    let c3 = b.add(
        "ref_valve",
        "Valve",
        502.0,
        179.0,
        &[("mode", ch("Electronic (stepper motor, superheat controller)")), ("charact", ch("Equal percentage")), ("sh_set", fc(5.0)), ("cda_max", n(3.0)), ("rangeability", n(30.0))],
    );
    let c4 = b.add("ref_evaporator", "Evaporator", 320.0, 242.0, &[("ua", n(1200.0)), ("flow", n(0.3)), ("cp", n(4180.0)), ("arrangement", Value::Param("arr".into())), ("T_in", fc(281.15))]);
    b.con(c1, "out", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "in");
    b.con(c4, "out", c1, "in");
    b.p.cases.cases = ["Counter flow", "Parallel flow"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "arr".into(),
        description: "".into(),
        options: vec!["Cross flow (coil)", "Counter flow", "Parallel flow"].into_iter().map(String::from).collect(),
        values: vec!["Counter flow", "Parallel flow"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
