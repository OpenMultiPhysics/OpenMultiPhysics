use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind};

/// Electro-thermal NMOS inverter stage with a resistor load: two-objective Pareto optimization of switching delay
/// against power.
/// Analytic check at 100 kHz (T = 10 us), C_load = 50 nF, R_pull = 80 Ohm: tau = R_pull*C_load = 4 us, delay deficit
/// ~ (tau/T)*(1 - exp(-T/(2*tau))) = 0.29; power ~ V_dd^2/(2*R_pull) + C_load*V_dd*dV*f with the swing
/// dV = V_dd*(1 - exp(-T/(2*tau))) = 0.98 W at 10 V.
///
/// The load capacitor discharges through the channel resistance, so the circuit already resolves that loss: the
/// datasheet-type switching energies E_on / E_off are zero. The package heat capacity is compressed (2 uJ/K, time
/// constant 0.4 ms with 200 K/W to air), so that the 0.3 ms run shows the self-heating.
pub fn build() -> Project {
    let mut b = B::new(
        "Electro-thermal MOSFET inverter - switching delay versus power (Pareto)",
        "How fast can a resistor-loaded NMOS inverter switch for a given supply power without overheating? The map shows the stage with its gate drive, load capacitor and thermal path, and NSGA-II traces the Pareto front over supply voltage and pull-up resistance.\n\n\
Model: 100 kHz pulse drive (C_gate = 1 nF), C_load = 50 nF, MOSFET with temperature-dependent on-resistance (0.25 Ω), its heat interface on a small package (200 K/W to 40 °C air). The thermal mass is compressed (2e-6 J/K, time constant 0.4 ms) so that the 0.3 ms run shows the heating. The load capacitor discharges through the channel, so no separate switching energy is added.\n\n\
Design variables: [v_dd] 5–15 V, [r_pull] 30–300 Ω. Objectives: rising-edge delay deficit (0.5·v_dd − mean V_out)/v_dd and average supply power. Constraint: peak junction temperature ≤ 95 °C.\n\n\
Checks at 10 V, 80 Ω: delay deficit ≈ 0.29 and power ≈ 0.98 W by the RC formulas (run: 0.27 and 0.96 W), junction peak 54 °C. Only the fast, high-voltage corner violates the limit (100 °C at 15 V, 30 Ω).",
    );
    let vdd = b.add("el_vsource", "Vdd", 80.0, 100.0, &[("wave", ch("DC")), ("dc", Value::Param("v_dd".into()))]);
    let vin = b.add(
        "el_vsource",
        "Vin",
        80.0,
        280.0,
        &[("wave", ch("Pulse")), ("v1", n(0.0)), ("v2", n(10.0)), ("rise", n(5e-9)), ("fall", n(5e-9)), ("width", n(5e-6)), ("period", n(1e-5))],
    );
    let rg = b.add("el_resistor", "Rgate", 240.0, 280.0, &[("r", n(20.0))]);
    let cg = b.add("el_capacitor", "Cgate", 240.0, 420.0, &[("c", n(1e-9))]);
    let rp = b.add("el_resistor", "Rpull", 240.0, 100.0, &[("r", Value::Param("r_pull".into()))]);
    let q1 = b.add(
        "el_mosfet",
        "Q1",
        420.0,
        220.0,
        &[
            ("preset", ch("Custom")),
            ("vth", n(2.5)),
            ("rds_on", n(0.25)),
            ("tc_r", n(0.006)),
            ("eon", n(0.0)),
            ("eoff", n(0.0)),
            ("err", n(0.0)),
            ("i_ref", n(1.0)),
            ("v_ref", n(10.0)),
            ("thermal", Value::Bool(true)),
            ("rth_jc", n(2.0)),
            ("tau1", n(1e-4)),
            ("tau2", n(5e-3)),
        ],
    );
    let cl = b.add("el_capacitor", "Cload", 600.0, 160.0, &[("c", n(50e-9))]);
    let gnd = b.add("el_ground", "GND", 420.0, 420.0, &[]);
    let pkg = b.add("th_mass", "Package", 420.0, 540.0, &[("mode", ch("Heat capacity")), ("c", n(2e-6)), ("T0", n(313.15))]);
    let conv = b.add("th_convection", "Cooling", 600.0, 540.0, &[("h", n(50.0)), ("area", n(1e-4))]);
    let amb = b.add("th_temperature", "Ambient", 780.0, 540.0, &[("T", f(FnSpec::Const { v: 313.15 }))]);

    b.con(vdd, "p", rp, "p");
    b.con(rp, "n", q1, "d");
    b.con(q1, "d", cl, "p");
    b.con(vin, "p", rg, "p");
    b.con(rg, "n", q1, "g");
    b.con(q1, "g", cg, "p");
    b.con(vdd, "n", gnd, "p");
    b.con(vin, "n", gnd, "p");
    b.con(cg, "n", gnd, "p");
    b.con(q1, "s", gnd, "p");
    b.con(cl, "n", gnd, "p");
    b.con(q1, "heat", pkg, "node");
    b.con(pkg, "node", conv, "surface");
    b.con(conv, "fluid", amb, "node");

    b.p.cases.cases = vec![Case::new("Nominal")];
    b.p.cases.params = vec![
        CaseParam { name: "v_dd".into(), unit: "V".into(), description: "supply voltage".into(), values: vec![10.0] },
        CaseParam { name: "r_pull".into(), unit: "Ω".into(), description: "pull-up resistance".into(), values: vec![80.0] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "v_dd".into(), kind: VarKind::Continuous { lo: 5.0, hi: 15.0, log_scale: false }, unit: "V".into(), initial: Some(10.0) },
            DesignVar { param: "r_pull".into(), kind: VarKind::Continuous { lo: 30.0, hi: 300.0, log_scale: false }, unit: "Ω".into(), initial: Some(80.0) },
        ],
        objectives: vec![
            Objective {
                name: "Delay deficit".into(),
                expr: "(0.5 * v_dd - mean(\"Cload.voltage\")) / v_dd".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: String::new(),
            },
            Objective {
                name: "Average power".into(),
                expr: "mean(\"Vdd.power delivered\")".into(),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "W".into(),
            },
        ],
        constraints: vec![Constraint {
            name: "Junction temp <= 95 C".into(),
            expr: "metric(\"Q1.peak junction temperature\")".into(),
            op: CmpOp::Le,
            limit: 95.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::Nsga2,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 12,
            max_evals: 36,
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.circuit.sw_points = 10.0;
    s.t_end = 3e-4;
    s.dt = 5e-7;
    s.out_dt = 5e-7;
    b.p
}
