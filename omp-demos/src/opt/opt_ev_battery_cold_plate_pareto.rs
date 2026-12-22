use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Fast-charging 800 V EV battery module cold-plate cooling Pareto optimization:
/// peak cell temperature versus hydraulic pumping power (Bayesian Optimization, GP Matern-5/2 EHVI).
///
/// Module architecture (Static steady-state coupled hydraulic + thermal network):
/// - 216 cylindrical cells (800 V class, 6 thermal zones of 36 cells each along a two-pass liquid cold plate)
///   undergoing 3.5C DC fast charging: zones 1..5 dissipate 300 W each (8.33 W/cell) and downstream aged/tab
///   hot-spot zone `CellHot` dissipates 360 W (10.0 W/cell), total pack heat load Q_tot = 1860 W.
/// - Each cell zone conducts through a silicone TIM gap pad (per-cell resistance `tim_r` in [0.4, 2.5] K/W,
///   36 cells in parallel per zone -> R_tim,zone = tim_r / 36) to the upstream or downstream cold-plate wall
///   (`ColdPlateIn`, `ColdPlateOut`, each with rated conductance 0.5 * `plate_ua` at 15 L/min, UA ~ Q^0.8).
///   Adjacent zones also exchange lateral heat through inter-cell module conduction (0.5 K/W).
/// - Closed 50 % ethylene-glycol coolant loop (`Reservoir` -> `CoolantPump` at `pump_rpm` -> `ColdPlateIn`
///   -> `ColdPlateOut` -> air-cooled counter-flow `Radiator` with conductance `rad_ua` rejecting to 25 C air
///   at 0.8 kg/s -> `Reservoir`).
///
/// Analytic checks (50 % ethylene glycol at ~30 C: rho ~ 1065 kg/m^3, cp ~ 3350 J/(kg*K)):
/// - Pump operating point (H0 = 10 m, Q_max = 45 L/min, Q_bep = 22 L/min, eta_peak = 0.65 at 3000 rpm;
///   total loop pressure drop 34 kPa at 15 L/min -> H_sys ~ 3.25 m):
///   - At 3000 rpm: Q ~ 22.7 L/min, H ~ 7.45 m, P_hyd ~ 29.4 W, P_shaft ~ 45.3 W.
///   - By the cubic pump affinity law P_shaft ~ (N / 3000)^3:
///     1200 rpm -> ~2.9 W (9.1 L/min), nominal 2600 rpm -> ~29.5 W (19.7 L/min), 4200 rpm -> ~124 W (31.8 L/min).
/// - Steady-state thermal resistance chain from 25 C ambient air to `CellHot`:
///   T_cell = T_air + Q_rad / (eps * C_min) + Q_half / (0.5 * UA_plate(Q)) + Q_hot * (tim_r / 36)
///   with coolant rise across the plate Delta T_cool = Q_tot / (m_dot * cp) (~1.6 K at 19.7 L/min).
///   At nominal (pump_rpm = 2600 rpm, plate_ua = 400 W/K, tim_r = 0.8 K/W, rad_ua = 600 W/K):
///   T_CellHot ~ 41-43 C (<= 45 C safety limit), cell-to-cell Delta T ~ 2.4 C (<= 5 C), P_shaft ~ 29.5 W.
pub fn build() -> Project {
    let mut b = B::new(
        "EV battery cold-plate cooling - peak cell temperature versus pumping power (Pareto)",
        "Coupled steady-state liquid-cooling and thermal-network optimization of an 800 V EV battery module \
(216 cells grouped into six 36-cell thermal zones along a two-section cold plate) under 3.5C DC fast charging \
(Q_tot = 1860 W: 300 W per nominal zone Cell1–Cell5 and 360 W in the downstream aged/tab hot-spot zone CellHot). \
Each zone conducts through a silicone TIM gap pad (per-cell resistance [tim_r] in [0.4, 2.5] K/W, 36 cells in \
parallel per zone) into a closed 50 % ethylene-glycol loop: Reservoir → CoolantPump ([pump_rpm] in [1200, 4200] rpm, \
H0 = 10 m, Q_max = 45 L/min, η_peak = 0.65 at 3000 rpm) → ColdPlateIn & ColdPlateOut (total bench conductance \
[plate_ua] in [180, 650] W/K at 15 L/min, UA ∝ Q^0.8) → counter-flow air Radiator ([rad_ua] in [300, 900] W/K, \
0.8 kg/s of 25 °C air) → Reservoir.\n\n\
Bayesian multi-objective optimization (GP Matérn-5/2 EHVI, 28 evaluations) traces the Pareto front minimizing both \
peak cell temperature max(CellHot.temperature (°C)) and hydraulic pumping shaft power mean(CoolantPump.shaft power), \
subject to peak cell temperature ≤ 45.0 °C (thermal safety margin well below SEI degradation onset) and module \
cell-to-cell temperature spread ΔT = T(CellHot) − T(Cell1) ≤ 5.0 °C.\n\n\
Analytic check (50 % ethylene glycol ρ ≈ 1065 kg/m³, c_p ≈ 3350 J/(kg·K)): the steady thermal resistance chain gives \
T_cell = T_air + Q_rad/(ε·C_min) + Q_plate/UA_plate(Q) + Q_zone·(R_tim/36) with coolant rise ΔT_cool = Q_tot/(ṁ·c_p) \
(≈ 1.6 K at 19.7 L/min), while pumping shaft power obeys the cubic affinity law P_pump ∝ N³ (≈ 45.3 W at 3000 rpm, \
scaling 42.9× from ≈ 2.9 W at 1200 rpm to ≈ 124 W at 4200 rpm). At the nominal point (2600 rpm, 400 W/K plate, \
0.8 K/W per-cell TIM, 600 W/K radiator): Q ≈ 19.7 L/min, P_shaft ≈ 29.5 W, T_CellHot ≈ 41–43 °C, and ΔT ≈ 2.4 °C. \
Design choice: the cell heat is a constant heat-flow source per zone (a fixed 3.5C fast-charge load case), not a battery model with \
resistive heating, so the Pareto trade-off is purely thermal and hydraulic; the electrical side (cell resistance, state of charge, heating \
as a function of temperature) is not part of this example.",
    );

    b.note(
        60.0,
        -60.0,
        "Top: 6-zone 800 V EV battery thermal network (300–360 W/zone) + TIM pads | Bottom: 50% EG pump, cold-plate sections & air radiator",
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
            ("dp_rated", n(12.0)),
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
            ("dp_rated", n(12.0)),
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
            ("dp_rated", n(10.0)),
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
    b.p.cases.cases = vec![Case { name: "Nominal (2600 rpm, 400 W/K plate, 0.8 K/W TIM, 600 W/K rad)".into(), active: true }];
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
                expr: "max(\"CellHot.temperature (°C)\") - min(\"Cell1.temperature (°C)\")".into(),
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
