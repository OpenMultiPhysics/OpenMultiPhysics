#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Electromechanical solenoid actuator optimization: net plunger force vs total mass.
/// Analytic check: at nominal (N = 600 turns, wire_d = 0.45 mm, v_sup = 12 V, g_eff = 3.5 mm),
/// R_0 = 5.191 Ohm, m_coil = 0.068 kg (total mass 0.568 kg), L = 25.9 mH, magnetic force
/// F_mag = mu_0*N^2*A_c*(V/R_0)^2 / (2*g_eff^2) = 19.73 N, net spring force F_net = F_mag - m_p*g = 14.83 N.
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid actuator optimization - net plunger force versus mass",
        "Electromechanical DC solenoid actuator coupling an RL coil circuit (with copper resistance temperature coefficient α = +0.0039 /K), convective coil thermal mass (h = 45 W/(m²·K) to 25 °C air), and a 3D Chrono plunger (0.5 kg) guided against a 1200 N/m return spring. Coil turns [n_turns] in [200, 1200], copper wire diameter [wire_d] in [0.25, 0.75] mm, and supply voltage [v_sup] in [6, 24] V trade off maximizing net actuator force against minimizing total mass subject to coil temperature ≤ 100 °C and dissipation ≤ 80 W. Analytic check at nominal (600 turns, 0.45 mm, 12 V): R₀ = 5.191 Ω, L = 25.9 mH, m_coil = 0.068 kg (total 0.568 kg), F_mag = 19.73 N, net force F_mag − m_p·g = 14.83 N, coil settles near 47.8 °C.",
    );
    let r_expr = "1.72e-8 * n_turns * 0.08 / (pi * (wire_d * 0.5e-3)^2)";
    let l_expr = "4 * pi * 1e-7 * n_turns^2 * 2e-4 / 3.5e-3";
    let m_coil_expr = "8960.0 * n_turns * 0.08 * pi * (wire_d * 0.5e-3)^2";
    let f_mag_expr = format!("4 * pi * 1e-7 * n_turns^2 * 2e-4 * (v_sup / ({r_expr}))^2 / (2 * (3.5e-3)^2)");

    let vsup = b.add("el_vsource", "Supply", 60.0, 120.0, &[("wave", ch("DC")), ("dc", Value::Param("v_sup".into()))]);
    let cr = b.add("el_resistor", "CoilR", 240.0, 120.0, &[("r", Value::Param(r_expr.into())), ("alpha_r", n(0.0039))]);
    let cl = b.add("el_inductor", "CoilL", 420.0, 120.0, &[("l", Value::Param(l_expr.into())), ("r", n(0.0))]);
    let gnd_el = b.add("el_ground", "GND_el", 240.0, 240.0, &[]);

    let cmass = b.add("th_mass", "CoilMass", 240.0, 360.0, &[("mode", ch("Mass × specific heat")), ("m", Value::Param(m_coil_expr.into())), ("cp", n(385.0)), ("T0", n(298.15))]);
    let cconv = b.add("th_convection", "CoilConv", 420.0, 360.0, &[("h", n(45.0)), ("area", Value::Param("0.010 + 8.0e-6 * n_turns".into()))]);
    let amb = b.add("th_temperature", "Ambient", 600.0, 360.0, &[("T", f(FnSpec::Const { v: 298.15 }))]);

    let frame = b.add("ground", "Frame", 60.0, 540.0, &[]);
    let plunger = b.add("body", "Plunger", 420.0, 540.0, &[("mass", n(0.5)), ("pos", v3(0.0, 0.0, -0.5))]);
    b.set_geom(plunger, cyl_asset("Plunger", [0.0, 0.0, -0.04], [0.0, 0.0, 0.04], 0.016));
    let guide = b.add("prismatic", "Guide", 240.0, 620.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let spring = b.add("tsda", "ReturnSpring", 240.0, 500.0, &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -0.5)), ("k", n(1200.0)), ("c", n(35.0)), ("l0", n(0.5))]);
    let magf = b.add("force", "MagneticForce", 600.0, 540.0, &[("dir", Value::Param(format!("0; 0; {f_mag_expr}"))), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 1.0 }))]);

    b.con(vsup, "p", cr, "p");
    b.con(cr, "n", cl, "p");
    b.con(cl, "n", gnd_el, "p");
    b.con(vsup, "n", gnd_el, "p");
    b.con(cr, "heat", cmass, "node");
    b.con(cmass, "node", cconv, "surface");
    b.con(cconv, "fluid", amb, "node");
    b.con(guide, "A", plunger, "frame");
    b.con(guide, "B", frame, "frame");
    b.con(spring, "A", frame, "frame");
    b.con(spring, "B", plunger, "frame");
    b.con(magf, "to", plunger, "frame");

    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "n_turns".into(), unit: "-".into(), description: "coil turns".into(), values: vec![600.0] },
        CaseParam { name: "wire_d".into(), unit: "mm".into(), description: "copper wire diameter".into(), values: vec![0.45] },
        CaseParam { name: "v_sup".into(), unit: "V".into(), description: "supply voltage".into(), values: vec![12.0] },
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
                expr: "final(\"ReturnSpring.force\")".into(),
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: "N".into(),
            },
            Objective {
                name: "Total actuator mass".into(),
                expr: format!("0.5 + {m_coil_expr}"),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "kg".into(),
            },
        ],
        constraints: vec![
            Constraint { name: "Coil temp <= 100 C".into(), expr: "max(\"CoilMass.temperature (°C)\")".into(), op: CmpOp::Le, limit: 100.0, tol: 0.0 },
            Constraint { name: "Power dissipation <= 80 W".into(), expr: "metric(\"CoilR.average heat dissipation\")".into(), op: CmpOp::Le, limit: 80.0, tol: 0.0 },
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
