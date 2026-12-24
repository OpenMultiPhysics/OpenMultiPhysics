use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Parametric stiffness and damping optimization of a 10 kg spring-mass oscillator released from the free length.
///
/// Analytic reference: the target natural frequency f_n = 2.5 Hz gives k* = m (2 pi f_n)^2 = 2467.4 N/m. At that k the
/// textbook damping ratio zeta = 1/sqrt(2) (c = 222.14 N s/m) overshoots by exp(-pi) = 4.32 %, leaves the 2 % band again
/// and settles only after 0.38 s. The 2 % settling time is shortest where the overshoot just equals 2 %:
/// zeta = ln 50 / sqrt(pi^2 + ln^2 50) = 0.780, c = 2 zeta sqrt(k m) = 245 N s/m, t_s = 0.23 s.
///
/// The KPI expressions can refer to design variables only, so the fixed 10 kg mass is written into them as a number.
pub fn build() -> Project {
    let mut b = B::new(
        "Spring-mass tuning - natural frequency and settling time",
        "Which spring and damper make a 10 kg mass settle fastest near a natural frequency of 2.5 Hz? The mass hangs from a spring-damper on a vertical guide and is released at the free length under gravity; Bayesian optimization (48 evaluations) varies stiffness and damping.\n\n\
Design variables: [k] 1000–20000 N/m, [c] 5–350 N·s/m. Objective: 2 % settling time [s] plus 0.5·(f_n − 2.5 Hz)². Constraint: step overshoot ≤ 5 %.\n\n\
Checks: k = 2467.4 N/m gives f_n = 2.5 Hz (static drop mg/k = 39.8 mm). The nominal case uses the textbook damping ratio 0.707 (c = 222 N·s/m): 4 % overshoot, which leaves the 2 % band again, settling in 0.37 s. The shortest settling time is at 2 % overshoot, ζ = 0.78 (c = 245 N·s/m): 0.23 s. The optimizer ends in this region (objective about 0.23 against 0.37 for the nominal case).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 280.0, &[]);
    let m = b.add("body", "Mass", 420.0, 140.0, &[("mass", Value::Param("m_mass".into())), ("pos", v3(0.0, 0.0, -0.5))]);
    // slotted weight stack around its hanger rod, centered on the body frame
    let disc = |z0: f64, z1: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(0.095) };
    b.set_geom(
        m,
        cad_union(
            "Mass",
            vec![
                ("HangerRod", GeomOp::Cylinder { a: pv3([0.0, 0.0, -0.1]), b: pv3([0.0, 0.0, 0.1]), radius: pnum(0.018) }),
                ("LowerWeight", disc(-0.075, -0.028)),
                ("MiddleWeight", disc(-0.023, 0.023)),
                ("UpperWeight", disc(0.028, 0.075)),
            ],
        ),
    );
    // test stand: base plate, column and top bracket that carries the upper spring eye
    let stand = b.add("body", "Stand", 80.0, 140.0, &[("fixed", yes()), ("collide", no())]);
    b.set_geom(
        stand,
        cad_union(
            "Stand",
            vec![
                ("Base", GeomOp::Box { center: pv3([-0.08, 0.0, -0.87]), size: pv3([0.45, 0.3, 0.04]), rot_deg: pv3([0.0; 3]) }),
                ("Column", GeomOp::Box { center: pv3([-0.22, 0.0, -0.41]), size: pv3([0.06, 0.06, 0.9]), rot_deg: pv3([0.0; 3]) }),
                ("Bracket", GeomOp::Box { center: pv3([-0.1, 0.0, 0.015]), size: pv3([0.24, 0.05, 0.03]), rot_deg: pv3([0.0; 3]) }),
            ],
        ),
    );
    let sp = b.add(
        "tsda",
        "Suspension",
        250.0,
        140.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -0.5)), ("k", Value::Param("k".into())), ("c", Value::Param("c".into())), ("l0", n(0.5))],
    );
    let pr = b.add(
        "prismatic",
        "Guide",
        250.0,
        280.0,
        &[("axis", v3(0.0, 0.0, 1.0)), ("loc_mode", ch("Relative to A")), ("offset", v3(0.0, 0.0, 0.0))],
    );
    b.con(sp, "A", gnd, "frame");
    b.con(sp, "B", m, "frame");
    b.con(pr, "A", m, "frame");
    b.con(pr, "B", gnd, "frame");

    b.p.cases.cases = vec![Case::new("Nominal")];
    b.p.cases.params = vec![
        CaseParam { name: "k".into(), unit: "N/m".into(), description: "spring stiffness".into(), values: vec![2467.4] },
        CaseParam { name: "c".into(), unit: "N·s/m".into(), description: "viscous damping".into(), values: vec![222.14] },
        CaseParam { name: "m_mass".into(), unit: "kg".into(), description: "suspended mass (fixed; not a design variable)".into(), values: vec![10.0] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "k".into(), kind: VarKind::Continuous { lo: 1000.0, hi: 20000.0, log_scale: false }, unit: "N/m".into(), initial: Some(2500.0) },
            DesignVar { param: "c".into(), kind: VarKind::Continuous { lo: 5.0, hi: 350.0, log_scale: false }, unit: "N·s/m".into(), initial: Some(150.0) },
        ],
        objectives: vec![Objective {
            name: "Settling + frequency error".into(),
            expr: "settling_time(\"Suspension.deflection\", 10.0 * 9.81 / k, 0.02) + 0.5 * pow(sqrt(k / 10.0) / (2 * pi) - 2.5, 2)".into(),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![Constraint {
            name: "Step overshoot <= 5%".into(),
            expr: "overshoot(\"Suspension.deflection\", 10.0 * 9.81 / k)".into(),
            op: CmpOp::Le,
            limit: 0.05,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 48,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.5;
    s.dt = 2e-3;
    s.out_dt = 5e-3;
    b.p
}
