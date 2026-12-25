use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Fast-charging 800 V EV battery pack cold-plate cooling Pareto optimization: peak cell temperature against hydraulic
/// pumping power (Bayesian optimization, GP Matern-5/2, EHVI), a steady-state hydraulic and thermal network.
///
/// - 216 cylindrical cells in six zones of 36 along a two-section liquid cold plate: zones 1..5 give 300 W each and the
///   downstream hot-spot zone `CellHot` 360 W, 1860 W in all, as constant heat sources.
/// - Each zone conducts through a gap pad (per-cell resistance `tim_r`, 36 cells in parallel) into the plate wall;
///   neighboring zones also exchange heat through 0.5 K/W.
/// - Closed 50 % ethylene-glycol loop: reservoir, pump at `pump_rpm`, the two plate sections (each 0.5 `plate_ua` at
///   15 L/min, UA ~ Q^0.8) and an air radiator (`rad_ua`, 0.8 kg/s of 25 °C air).
/// - A better heat exchanger costs pressure drop, so that the conductances are not free: the rated drop of each plate
///   section is 12 (plate_ua / 400)^3 kPa and that of the radiator 10 (rad_ua / 600)^2 kPa. The exponents are
///   illustrative, not those of a particular channel design.
///
/// Checks:
/// - Pump shaft power follows the affinity law N^3: 45 W at 3000 rpm gives 2.9 W at 1200 rpm and 124 W at 4200 rpm for
///   the loop with the nominal conductances.
/// - Coolant (rho 1065 kg/m3, cp 3350 J/(kg K)) rises 1.6 K over the plate at about 20 L/min and 1860 W.
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery cold-plate cooling - peak cell temperature versus pumping power (Pareto)",
        "How much pumping power does it take to keep the hottest cell of a fast-charging battery pack cool? A Bayesian \
optimization trades the peak cell temperature against the pump shaft power; the result is a Pareto front and the \
designs behind it.\n\n\
Model: 216 cells at 800 V in six zones of 36 along a two-section cold plate under 3.5C fast charging (300 W per zone, \
360 W in the downstream hot-spot zone, 1860 W in all, as constant heat sources), gap pads of per-cell resistance \
[tim_r] 0.4 to 2.5 K/W, and a 50 % ethylene-glycol loop with pump ([pump_rpm] 1200 to 4200 rpm), plate conductance \
[plate_ua] 180 to 650 W/K and air radiator [rad_ua] 300 to 900 W/K. A higher conductance costs pressure drop (plate \
as the third power, radiator as the second; illustrative exponents). Constraints: peak cell temperature at most 45 °C \
and spread between the hot-spot zone and the first zone at most 5 K.\n\n\
Results (28 evaluations): at the nominal point (2600 rpm, 400 W/K, 0.8 K/W, 600 W/K) about 20.5 L/min, 30 W of shaft \
power, 41.3 °C and 2.3 K spread. 19 designs are feasible and 8 form the Pareto front, from 44.8 °C at 2.3 W to \
35.7 °C at 69 W. The pad resistance costs nothing here and goes to its lower bound. The electrical side of the cells \
is not modeled.",
    );

    b.note(
        60.0,
        -60.0,
        "Top: six-zone 800 V battery pack thermal network (300 to 360 W per zone) + TIM pads | Bottom: 50% EG pump, cold-plate sections & air radiator",
    );

    let t0 = 298.15; // 25 C ambient & initial

    // ------------------------------------------------------------------ 6-cell-group thermal network (top lane)
    let cell_names = ["Cell1", "Cell2", "Cell3", "Cell4", "Cell5", "CellHot"];
    let heat_names = ["QCell1", "QCell2", "QCell3", "QCell4", "QCell5", "QCellHot"];
    let tim_names = ["TIM1", "TIM2", "TIM3", "TIM4", "TIM5", "TIMHot"];
    let powers = [300.0, 300.0, 300.0, 300.0, 300.0, 360.0];

    let mut cells = Vec::with_capacity(6);
    let mut tims = Vec::with_capacity(6);

    for k in 0..6 {
        let x = 120.0 + 170.0 * (k as f32);
        let q = b.add("th_heat_source", heat_names[k], x, 20.0, &[("P", fc(powers[k]))]);
        let cell = b.add(
            "th_mass",
            cell_names[k],
            x,
            130.0,
            &[("mode", ch("Heat capacity")), ("c", n(36.0 * 0.07 * 1000.0)), ("T0", n(t0))],
        );
        let tim = b.add(
            "th_conduction",
            tim_names[k],
            x,
            245.0,
            &[("mode", ch("Thermal resistance")), ("r", Value::Param("tim_r / 36.0".into()))],
        );
        b.con(q, "node", cell, "node");
        b.con(cell, "node", tim, "a");
        cells.push(cell);
        tims.push(tim);
    }

    // Lateral inter-cell module conduction links
    for k in 0..5 {
        let x = 205.0 + 170.0 * (k as f32);
        let link = b.add(
            "th_conduction",
            &format!("InterCell{}", k + 1),
            x,
            130.0,
            &[("mode", ch("Thermal resistance")), ("r", n(0.5))],
        );
        b.con(cells[k], "node", link, "a");
        b.con(link, "b", cells[k + 1], "node");
    }

    // Cold-plate wall thermal nodes (upstream half: cells 1-3, downstream half: cells 4-6)
    let wall_in = b.add(
        "th_mass",
        "PlateWallIn",
        290.0,
        355.0,
        &[("mode", ch("Heat capacity")), ("c", n(600.0)), ("T0", n(t0))],
    );
    let wall_out = b.add(
        "th_mass",
        "PlateWallOut",
        800.0,
        355.0,
        &[("mode", ch("Heat capacity")), ("c", n(600.0)), ("T0", n(t0))],
    );
    for tim in &tims[0..3] {
        b.con(*tim, "b", wall_in, "node");
    }
    for tim in &tims[3..6] {
        b.con(*tim, "b", wall_out, "node");
    }

    // ------------------------------------------------------------------ 50 % ethylene-glycol liquid loop (bottom lane)
    let res = b.add(
        "hyd_tank",
        "Reservoir",
        40.0,
        490.0,
        &[("fluid", ch("Ethylene glycol 50 %")), ("T0", n(t0)), ("v_tank", n(2.0))],
    );
    let pump = b.add(
        "hyd_pump",
        "CoolantPump",
        220.0,
        490.0,
        &[
            ("speed", fc(2600.0)),
            ("n_rated", n(3000.0)),
            ("h0", n(10.0)),
            ("q_max", n(45.0)),
            ("q_bep", n(22.0)),
            ("eta_peak", n(0.65)),
        ],
    );
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == pump) {
        c.fn_exprs.insert("speed.const.v".into(), "pump_rpm".into());
    }

    let plate_in = b.add(
        "hyd_cold_plate",
        "ColdPlateIn",
        430.0,
        490.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", Value::Param("0.5 * plate_ua".into())),
            ("expn", n(0.8)),
            ("q_rated", n(15.0)),
            ("dp_rated", Value::Param("12.0 * (plate_ua / 400.0) ^ 3".into())),
            ("nseg", i(4)),
        ],
    );
    let plate_out = b.add(
        "hyd_cold_plate",
        "ColdPlateOut",
        680.0,
        490.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", Value::Param("0.5 * plate_ua".into())),
            ("expn", n(0.8)),
            ("q_rated", n(15.0)),
            ("dp_rated", Value::Param("12.0 * (plate_ua / 400.0) ^ 3".into())),
            ("nseg", i(4)),
        ],
    );
    let rad = b.add(
        "hyd_hx",
        "Radiator",
        930.0,
        490.0,
        &[
            ("secondary", ch("Air stream")),
            ("arrangement", ch("Counter flow")),
            ("ua", Value::Param("rad_ua".into())),
            ("share", n(0.25)),
            ("q_rated", n(15.0)),
            ("dp_rated", Value::Param("10.0 * (rad_ua / 600.0) ^ 2".into())),
            ("T_air", fc(t0)),
            ("air_flow", fc(0.8)),
            ("air_rated", n(0.8)),
        ],
    );

    b.con(res, "node", pump, "in");
    b.con(pump, "out", plate_in, "in");
    b.con(plate_in, "out", plate_out, "in");
    b.con(plate_out, "out", rad, "in");
    b.con(rad, "out", res, "node");
    b.con(plate_in, "heat", wall_in, "node");
    b.con(plate_out, "heat", wall_out, "node");

    // ------------------------------------------------------------------ Case Setup parameters & Bayesian Pareto optimization
    b.p.cases.cases = vec![Case::new("Nominal (2600 rpm, 400 W/K plate, 0.8 K/W TIM, 600 W/K rad)")];
    b.p.cases.params = vec![
        CaseParam {
            name: "pump_rpm".into(),
            unit: "rpm".into(),
            description: "centrifugal coolant pump speed".into(),
            values: vec![2600.0],
        },
        CaseParam {
            name: "plate_ua".into(),
            unit: "W/K".into(),
            description: "cold-plate total rated wall-to-coolant conductance at 15 L/min".into(),
            values: vec![400.0],
        },
        CaseParam {
            name: "tim_r".into(),
            unit: "K/W".into(),
            description: "per-cell thermal interface material (TIM) pad resistance".into(),
            values: vec![0.8],
        },
        CaseParam {
            name: "rad_ua".into(),
            unit: "W/K".into(),
            description: "liquid-to-air radiator rated thermal conductance".into(),
            values: vec![600.0],
        },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar {
                param: "pump_rpm".into(),
                kind: VarKind::Continuous { lo: 1200.0, hi: 4200.0, log_scale: false },
                unit: "rpm".into(),
                initial: Some(2600.0),
            },
            DesignVar {
                param: "plate_ua".into(),
                kind: VarKind::Continuous { lo: 180.0, hi: 650.0, log_scale: false },
                unit: "W/K".into(),
                initial: Some(400.0),
            },
            DesignVar {
                param: "tim_r".into(),
                kind: VarKind::Continuous { lo: 0.4, hi: 2.5, log_scale: false },
                unit: "K/W".into(),
                initial: Some(0.8),
            },
            DesignVar {
                param: "rad_ua".into(),
                kind: VarKind::Continuous { lo: 300.0, hi: 900.0, log_scale: false },
                unit: "W/K".into(),
                initial: Some(600.0),
            },
        ],
        objectives: vec![
            Objective {
                name: "Peak cell temperature".into(),
                expr: "max(\"CellHot.temperature (°C)\")".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "°C".into(),
            },
            Objective {
                name: "Coolant pump shaft power".into(),
                expr: "mean(\"CoolantPump.shaft power\")".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "W".into(),
            },
        ],
        constraints: vec![
            Constraint {
                name: "Peak cell temperature <= 45 C".into(),
                expr: "max(\"CellHot.temperature (°C)\")".into(),
                op: CmpOp::Le,
                limit: 45.0,
                tol: 0.0,
            },
            Constraint {
                name: "Cell-to-cell Delta T <= 5 C".into(),
                expr: "max(\"CellHot.temperature (°C)\") - max(\"Cell1.temperature (°C)\")".into(),
                op: CmpOp::Le,
                limit: 5.0,
                tol: 0.0,
            },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 10,
            max_evals: 28,
            seed: 42,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
