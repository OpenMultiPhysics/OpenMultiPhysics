use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Propeller blade and RPM optimization using Bayesian Optimization with a GP Matern-5/2 surrogate.
/// At nominal 6000 rpm (D = 0.254 m, pitch = 0.114 m, chord = 0.025 m) the blade-element rotor in the `omp-lbm` lattice
/// gives a thrust of about 2.81 N (C_T = T / (rho n^2 D^4) = 0.056), a figure of merit of about 0.66 and an FW-H tonal
/// OASPL of about 58.5 dB. These values are not validated against a propeller test.
pub fn build() -> Project {
    let mut b = B::new(
        "Propeller blade and RPM optimization - GP surrogate screening",
        "Which rotor speed, blade pitch and chord give a small two-blade propeller the most static thrust and the best figure of merit within a noise limit? The picture shows the propeller and motor on a thrust stand in a CFD box; Bayesian optimization with a Gaussian-process surrogate screens the three variables.\n\n\
Model: propeller D = 0.254 m as a blade-element rotor in a 3D `omp-lbm` lattice (GPU), driven by a speed-controlled motor; the motor carriage slides on a rail against a load-cell spring.\n\n\
Design variables: [rpm] 4000–8000 rpm, geometric pitch [pitch] 0.07–0.18 m, root chord [chord] 0.015–0.045 m. Objectives: static thrust and figure of merit. Constraint: FW-H tonal OASPL ≤ 65 dB at 1 m.\n\n\
Nominal point (6000 rpm, 0.114 m, 0.025 m): T ≈ 2.81 N, Q ≈ 0.0324 N·m, FM = T^1.5/(P·√(2ρA)) ≈ 0.66, tonal OASPL ≈ 58.5 dB. These values are not validated against a propeller test (coarse lattice at low blade Reynolds number): read the optimization as a trend of the surrogate, not as propeller performance.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 420.0, &[]);
    // mass properties of the 80 x 60 x 60 mm carriage block, kept explicit so that the drawing does not change them
    let stand = b.add(
        "body",
        "Stand",
        380.0,
        260.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(0.6)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(3.6e-4, 5.0e-4, 5.0e-4)),
            ("pos", v3(0.35, 0.0, 0.0)),
        ],
    );
    // motor on its carriage: the propeller hub sits 50 mm ahead of the body frame
    let along = |x0: f64, x1: f64, r: f64| GeomOp::Cylinder { a: pv3([x0, 0.0, 0.0]), b: pv3([x1, 0.0, 0.0]), radius: pnum(r) };
    let slab = |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    b.set_geom(
        stand,
        cad_union(
            "Stand",
            vec![
                ("Spinner", GeomOp::Cone { a: pv3([-0.047, 0.0, 0.0]), b: pv3([-0.066, 0.0, 0.0]), ra: pnum(0.012), rb: pnum(0.002) }),
                ("MotorShaft", along(-0.048, -0.03, 0.005)),
                ("MotorCan", along(-0.032, 0.008, 0.024)),
                ("Mount", slab([0.012, 0.0, 0.0], [0.012, 0.05, 0.05])),
                ("Neck", slab([0.028, 0.0, -0.016], [0.026, 0.02, 0.04])),
                ("Carriage", slab([0.012, 0.0, -0.039], [0.07, 0.05, 0.018])),
            ],
        ),
    );
    // thrust stand: rail beam with the load-cell anchor, on a column and base plate below the lattice
    let frame = b.add("body", "Thrust frame", 520.0, 260.0, &[("fixed", yes()), ("collide", no())]);
    b.set_geom(
        frame,
        cad_union(
            "Thrust frame",
            vec![
                ("RailBeam", slab([0.385, 0.0, -0.058], [0.19, 0.04, 0.02])),
                ("Anchor", slab([0.458, 0.0, -0.022], [0.016, 0.03, 0.056])),
                ("Column", slab([0.4, 0.0, -0.213], [0.04, 0.04, 0.3])),
                ("Base", slab([0.38, 0.0, -0.371], [0.26, 0.2, 0.018])),
            ],
        ),
    );
    let rail = b.add("prismatic", "Rail", 240.0, 420.0, &[("pos", v3(0.35, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let cell = b.add("tsda", "Load cell", 520.0, 420.0, &[("pa", v3(0.35, 0.0, 0.0)), ("pb", v3(0.45, 0.0, 0.0)), ("k", n(2.0e4)), ("c", n(150.0))]);
    let sh = b.add("shaft", "Prop shaft", 120.0, 100.0, &[("inertia", n(2.0e-4))]);
    let mot = b.add("motor_speed", "Motor", 120.0, 240.0, &[("speed", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.06, y1: 6000.0 * std::f64::consts::PI / 30.0 }))]);
    if let Some(c) = b.p.components.iter_mut().find(|c| c.id == mot) {
        c.fn_exprs.insert("speed.step.y1".into(), "rpm * pi / 30".into());
    }
    let dom = b.add(
        "cfd_domain",
        "Test cell",
        640.0,
        260.0,
        &[("dim", ch("3D (D3Q19)")), ("cells", i(192)), ("u_inf", f(FnSpec::Const { v: 0.0 })), ("u_ref", n(0.0))],
    );
    b.set_geom(dom, box_asset("Test cell", [-0.2, 0.0, 0.0], [1.6, 0.6, 0.6], [0.0; 3]));
    let prop = b.add(
        "cfd_rotor",
        "Prop",
        380.0,
        100.0,
        &[
            ("blades", i(2)),
            ("diameter", n(0.254)),
            ("pitch", Value::Param("pitch".into())),
            ("chord_root", Value::Param("chord".into())),
            ("chord_tip", Value::Param("0.5 * chord".into())),
            ("pos", v3(-0.05, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("rpm_max", n(9000.0)),
            ("mic_dist", n(1.0)),
            ("mic_angle", n(100.0)),
            ("floor", Value::Bool(true)),
            ("floor_z", n(-1.0)),
        ],
    );
    let probe = b.add("cfd_probe", "Slipstream probe", 640.0, 100.0, &[("pos", v3(0.1, 0.0, 0.06))]);

    b.con(rail, "A", stand, "frame");
    b.con(rail, "B", gnd, "frame");
    b.con(cell, "A", stand, "frame");
    b.con(cell, "B", gnd, "frame");
    b.con(mot, "out", sh, "shaft");
    b.con(prop, "shaft", sh, "shaft");
    b.con(prop, "mount", stand, "frame");
    b.con(prop, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    b.p.cases.cases = vec![Case::new("Nominal")];
    b.p.cases.params = vec![
        CaseParam { name: "rpm".into(), unit: "rpm".into(), description: "rotor speed".into(), values: vec![6000.0] },
        CaseParam { name: "pitch".into(), unit: "m".into(), description: "geometric pitch".into(), values: vec![0.114] },
        CaseParam { name: "chord".into(), unit: "m".into(), description: "root chord".into(), values: vec![0.025] },
    ];
    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "rpm".into(), kind: VarKind::Continuous { lo: 4000.0, hi: 8000.0, log_scale: false }, unit: "rpm".into(), initial: Some(6000.0) },
            DesignVar { param: "pitch".into(), kind: VarKind::Continuous { lo: 0.07, hi: 0.18, log_scale: false }, unit: "m".into(), initial: Some(0.114) },
            DesignVar { param: "chord".into(), kind: VarKind::Continuous { lo: 0.015, hi: 0.045, log_scale: false }, unit: "m".into(), initial: Some(0.025) },
        ],
        objectives: vec![
            Objective { name: "Static thrust".into(), expr: "final(\"Prop.thrust\")".into(), goal: OptGoal::Maximize, weight: 1.0, unit: "N".into() },
            Objective { name: "Figure of merit".into(), expr: "final(\"Prop.figure of merit\")".into(), goal: OptGoal::Maximize, weight: 1.0, unit: "-".into() },
        ],
        constraints: vec![Constraint {
            name: "Tonal OASPL <= 65 dB".into(),
            expr: "final(\"Prop.tonal OASPL\")".into(),
            op: CmpOp::Le,
            limit: 65.0,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::BayesianOpt,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 20,
            surrogate: SurrogateConfig { kind: SurrogateKind::GpMatern52, verify_top_k: 5, ..Default::default() },
            ..Default::default()
        },
    });
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.3;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    b.p
}
