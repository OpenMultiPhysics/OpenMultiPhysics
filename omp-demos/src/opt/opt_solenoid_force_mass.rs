use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Electromechanical solenoid actuator optimization: net plunger force vs total mass.
/// Uses a real `el_solenoid` actuator wired to the thermal network (`heat`), 3D plunger (`shaft`
/// coupled via `shaft_body_trans`), and housing (`housing` -> `Frame`), so coil self-heating,
/// copper resistance rise R(T), nonlinear M19 core reluctance, and motional back-EMF are live.
/// Analytic check: at nominal (N = 600 turns, wire_d = 0.45 mm, v_sup = 12 V, stopped at g = 3.5 mm),
/// R_0 = 5.191 Ohm, m_coil = 0.068 kg (total mass 0.568 kg); coil warms from 25 °C toward ~47.8 °C
/// at t = 40 s (R_hot ≈ 5.65 Ohm, I ≈ 2.12 A, P ≈ 25.5 W), giving live magnetic force
/// F_em ≈ mu_0*N^2*A_g*I^2 / (2*g^2) ≈ 16.5 N (vs 19.7 N cold) and net force F_em - m_p*g ≈ 11.6 N.
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid actuator optimization - net plunger force versus mass",
        "Electromechanical DC solenoid actuator coupling a live `el_solenoid` (nonlinear M19 silicon-steel reluctance, variable air gap g(x) = 6.0 mm − x with 3.5 mm closed-stop gap, copper resistance temperature coefficient α = +0.0039 /K, and motional back-EMF), a convective coil thermal mass (h = 45 W/(m²·K) to 25 °C air wired to `Solenoid.heat`), and a 3D Chrono plunger (0.5 kg) coupled through `PlungerShaft` + `PlungerCouple` (`shaft_body_trans`) against a 1200 N/m return spring and 2.5 mm prismatic stop, with `Solenoid.housing` reacted on `Frame`. Coil turns [n_turns] in [200, 1200], copper wire diameter [wire_d] in [0.25, 0.75] mm, and supply voltage [v_sup] in [6, 24] V trade off maximizing hot net actuator force against minimizing total mass subject to coil temperature ≤ 100 °C and average copper loss ≤ 80 W. Analytic check at nominal (600 turns, 0.45 mm, 12 V): R₀ = 5.191 Ω, m_coil = 0.068 kg (total 0.568 kg); coil self-heats to ≈ 47.8 °C at 40 s (R ≈ 5.65 Ω, I ≈ 2.12 A), derating magnetic force from 19.7 N (cold) to ≈ 16.5 N (hot, net F_em − m_p·g ≈ 11.6 N).",
    );
    let r_expr = "1.72e-8 * n_turns * 0.08 / (pi * (wire_d * 0.5e-3)^2)";
    let m_coil_expr = "8960.0 * n_turns * 0.08 * pi * (wire_d * 0.5e-3)^2";

    let vsup = b.add("el_vsource", "Supply", 60.0, 120.0, &[("wave", ch("DC")), ("dc", Value::Param("v_sup".into()))]);
    let sol = b.add(
        "el_solenoid",
        "Solenoid",
        260.0,
        120.0,
        &[
            ("mag_mode", ch("Analytic reluctance")),
            ("material", ch("M19 Silicon Steel")),
            ("n_turns", Value::Param("n_turns".into())),
            ("a_c", n(2.0e-4)),
            ("l_c", n(0.10)),
            ("k_stack", n(0.95)),
            ("a_g", n(2.0e-4)),
            ("g0", n(6.0e-3)),
            ("g_min", n(1.0e-3)),
            ("gap_sign", n(-1.0)),
            ("r_leak", n(0.0)),
            ("l_leak", n(1.0e-3)),
            ("r", Value::Param(r_expr.into())),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let gnd_el = b.add("el_ground", "GND_el", 60.0, 260.0, &[]);

    let cmass = b.add("th_mass", "CoilMass", 260.0, 320.0, &[("mode", ch("Mass × specific heat")), ("m", Value::Param(m_coil_expr.into())), ("cp", n(385.0)), ("T0", n(298.15))]);
    let cconv = b.add("th_convection", "CoilConv", 460.0, 320.0, &[("h", n(45.0)), ("area", Value::Param("0.010 + 8.0e-6 * n_turns".into()))]);
    let amb = b.add("th_temperature", "Ambient", 640.0, 320.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);

    let frame = b.add("ground", "Frame", 60.0, 520.0, &[]);
    let p_shaft = b.add("shaft", "PlungerShaft", 460.0, 120.0, &[("inertia", n(1.0e-4)), ("angle0", n(0.0)), ("speed0", n(0.0))]);
    let p_couple = b.add("shaft_body_trans", "PlungerCouple", 640.0, 200.0, &[("axis", v3(0.0, 0.0, 1.0)), ("pos", v3(0.0, 0.0, 0.0))]);
    let plunger = b.add("body", "Plunger", 460.0, 520.0, &[("mass", Value::Param("m_plunger".into())), ("pos", v3(0.0, 0.0, -0.5))]);
    b.set_geom(plunger, cyl_asset("Plunger", [0.0, 0.0, -0.04], [0.0, 0.0, 0.04], 0.016));
    let guide = b.add(
        "prismatic",
        "Guide",
        260.0,
        600.0,
        &[
            ("axis", v3(0.0, 0.0, 1.0)),
            ("limits", yes()),
            ("lim_min", n(-0.006)),
            ("lim_max", n(0.0025)),
        ],
    );
    let spring = b.add("tsda", "ReturnSpring", 260.0, 480.0, &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -0.5)), ("k", n(1200.0)), ("c", n(35.0)), ("l0", n(0.5))]);

    b.con(vsup, "p", sol, "p");
    b.con(sol, "n", gnd_el, "p");
    b.con(vsup, "n", gnd_el, "p");
    b.con(sol, "heat", cmass, "node");
    b.con(sol, "shaft", p_shaft, "shaft");
    b.con(sol, "housing", frame, "frame");
    b.con(p_couple, "shaft", p_shaft, "shaft");
    b.con(p_couple, "body", plunger, "frame");
    b.con(cmass, "node", cconv, "surface");
    b.con(cconv, "fluid", amb, "node");
    b.con(guide, "A", plunger, "frame");
    b.con(guide, "B", frame, "frame");
    b.con(spring, "A", frame, "frame");
    b.con(spring, "B", plunger, "frame");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "n_turns".into(), unit: "-".into(), description: "coil turns".into(), values: vec![600.0] },
        CaseParam { name: "wire_d".into(), unit: "mm".into(), description: "copper wire diameter".into(), values: vec![0.45] },
        CaseParam { name: "v_sup".into(), unit: "V".into(), description: "supply voltage".into(), values: vec![12.0] },
        CaseParam { name: "m_plunger".into(), unit: "kg".into(), description: "plunger mass (fixed; not a design variable)".into(), values: vec![0.5] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "n_turns".into(), kind: VarKind::Continuous { lo: 200.0, hi: 1200.0, log_scale: false }, unit: "-".into(), initial: Some(600.0) },
            DesignVar { param: "wire_d".into(), kind: VarKind::Continuous { lo: 0.25, hi: 0.75, log_scale: false }, unit: "mm".into(), initial: Some(0.45) },
            DesignVar { param: "v_sup".into(), kind: VarKind::Continuous { lo: 6.0, hi: 24.0, log_scale: false }, unit: "V".into(), initial: Some(12.0) },
        ],
        objectives: vec![
            Objective {
                name: "Net actuator force".into(),
                expr: "final(\"Solenoid.force\") - m_plunger * 9.81".into(),
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: "N".into(),
            },
            Objective {
                name: "Total actuator mass".into(),
                expr: format!("m_plunger + {m_coil_expr}"),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "kg".into(),
            },
        ],
        constraints: vec![
            Constraint { name: "Coil temp <= 100 C".into(), expr: "max(\"CoilMass.temperature (°C)\")".into(), op: CmpOp::Le, limit: 100.0, tol: 0.0 },
            Constraint { name: "Power dissipation <= 80 W".into(), expr: "metric(\"Solenoid.average copper loss\")".into(), op: CmpOp::Le, limit: 80.0, tol: 0.0 },
        ],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 10,
            max_evals: 28,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 40.0;
    s.dt = 5e-3;
    s.out_dt = 0.5;
    b.p
}
