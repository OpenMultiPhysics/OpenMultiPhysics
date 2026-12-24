use crate::prelude::*;
use omp_core::opt::schema::{CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, SurrogateConfig, SurrogateKind, VarKind};

/// Electromechanical solenoid actuator optimization: net plunger force against coil and plunger mass.
/// Uses a real `el_solenoid` actuator wired to the thermal network (`heat`), 3D plunger (`shaft`
/// coupled via `shaft_body_trans`), and housing (`housing` -> `Frame`), so coil self-heating,
/// copper resistance rise R(T), nonlinear M19 core reluctance, and motional back-EMF are live.
///
/// Analytic check at nominal (N = 600 turns, wire_d = 0.45 mm, v_sup = 12 V, stopped at g = 3.5 mm):
/// R_0 = 5.191 Ohm, coil copper 0.068 kg; the coil warms from 25 C to 49.9 C at t = 40 s (R = 5.70 Ohm,
/// I = 2.11 A, P = 25.3 W), and the magnetic force falls from 19.3 N (cold) to 16.1 N (hot), close to the
/// ideal-gap estimate mu_0 N^2 A_g I^2 / (2 g^2). Net force F_em - m_p g = 11.2 N.
///
/// Drawing: pot core with a fixed center pole (8 mm radius, the 200 mm^2 pole area), a coil of 80 mm mean turn
/// length (the value of the resistance law) with a 340 mm^2 window (bore radius 8.5 mm to 17 mm, 40 mm high), and
/// the plunger tip 6 mm below the pole. The shell is cut open on the -y side to show the coil. The winding-window
/// constraint uses the same window: N pi d^2 / (4 * 0.6) <= 340 mm^2 at a 60 % fill factor.
///
/// The KPI expressions can refer to design variables only, so the fixed 0.5 kg plunger mass is written into them.
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid actuator optimization - net plunger force versus mass",
        "How much holding force can a small DC solenoid give for its copper and plunger mass without overheating or overfilling its winding window? The picture shows the pot core cut open with its coil, plunger and return spring; Bayesian optimization (28 evaluations) traces the force-mass front.\n\n\
Model: `el_solenoid` with M19 steel reluctance (gap 6 mm, 3.5 mm at the stop), copper resistance rising with temperature (α = 0.0039 /K) and back-EMF; coil heat to 25 °C air by convection (45 W/(m²·K)); a 0.5 kg plunger on a guide against a 1200 N/m return spring.\n\n\
Design variables: coil turns [n_turns] 200–1200, wire diameter [wire_d] 0.25–0.75 mm, supply voltage [v_sup] 6–24 V. Objectives: maximum net force F_em − m_p·g at 40 s and minimum coil plus plunger mass (the core and frame are not counted). Constraints: coil ≤ 100 °C, copper loss ≤ 80 W, winding area ≤ 340 mm² at 60 % fill.\n\n\
Checks at nominal (600 turns, 0.45 mm, 12 V): R₀ = 5.19 Ω, coil 0.068 kg; at 40 s the coil is at 49.9 °C (5.70 Ω, 2.11 A) and the force has dropped from 19.3 N cold to 16.1 N (net 11.2 N). The front reaches about 80 N at 0.64 kg.",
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
    let cyl = |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    let slab = |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    b.set_geom(plunger, cad_union("Plunger", vec![("Body", cyl(-0.04, 0.02, 0.016)), ("PoleTip", cyl(0.02, 0.04, 0.008))]));
    // pot core with center pole, cut open towards -y, on a bracket with the spring base plate
    let core = b.add("body", "Core", 60.0, 640.0, &[("fixed", yes()), ("collide", no())]);
    b.p.comp_mut(core).unwrap().material = Some("steel_s355".into());
    b.set_geom(
        core,
        cad_csg(
            "Core",
            vec![
                ("Shell", BoolOpOrMod::Union, cyl(-0.479, -0.427, 0.024)),
                ("CoilSpace", BoolOpOrMod::Subtract, cyl(-0.481, -0.435, 0.0175)),
                ("BottomWasher", BoolOpOrMod::Union, cyl(-0.479, -0.475, 0.0176)),
                ("WasherBore", BoolOpOrMod::Subtract, cyl(-0.481, -0.474, 0.0165)),
                ("SectionCut", BoolOpOrMod::Subtract, slab([0.0, -0.025, -0.457], [0.05, 0.05, 0.044])),
                ("CenterPole", BoolOpOrMod::Union, cyl(-0.454, -0.433, 0.008)),
                ("Arm", BoolOpOrMod::Union, slab([0.04, 0.0, -0.431], [0.044, 0.03, 0.008])),
                ("Column", BoolOpOrMod::Union, slab([0.058, 0.0, -0.516], [0.012, 0.03, 0.178])),
                ("SpringBase", BoolOpOrMod::Union, slab([0.02, 0.0, -0.605], [0.1, 0.06, 0.01])),
            ],
        ),
    );
    let coil = b.add("body", "Coil", 60.0, 700.0, &[("fixed", yes()), ("collide", no())]);
    b.p.comp_mut(coil).unwrap().material = Some("cu_c11000".into());
    b.set_geom(
        coil,
        cad_csg(
            "Coil",
            vec![
                ("Winding", BoolOpOrMod::Union, cyl(-0.4748, -0.4352, 0.017)),
                ("Bore", BoolOpOrMod::Subtract, cyl(-0.476, -0.434, 0.0085)),
                ("SectionCut", BoolOpOrMod::Subtract, slab([0.025, -0.025, -0.455], [0.05, 0.05, 0.05])),
            ],
        ),
    );
    let guide = b.add(
        "prismatic",
        "Guide",
        260.0,
        600.0,
        &[
            ("axis", v3(0.0, 0.0, 1.0)),
            ("loc_mode", ch("Relative to A")),
            ("offset", v3(0.0, 0.0, 0.0)),
            ("limits", yes()),
            ("lim_min", n(-0.006)),
            ("lim_max", n(0.0025)),
        ],
    );
    // return spring under the plunger: from the base plate to the plunger bottom face
    let spring = b.add(
        "tsda",
        "ReturnSpring",
        260.0,
        480.0,
        &[("pa", v3(0.0, 0.0, -0.6)), ("pb", v3(0.0, 0.0, -0.54)), ("k", n(1200.0)), ("c", n(35.0)), ("l0", n(0.06))],
    );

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

    b.p.cases.cases = vec![Case::new("Nominal")];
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
                expr: "final(\"Solenoid.force\") - 0.5 * 9.81".into(),
                goal: OptGoal::Maximize,
                weight: 1.0,
                unit: "N".into(),
            },
            Objective {
                name: "Coil and plunger mass".into(),
                expr: format!("0.5 + {m_coil_expr}"),
                goal: OptGoal::Minimize,
                weight: 1.0,
                unit: "kg".into(),
            },
        ],
        constraints: vec![
            Constraint { name: "Coil temp <= 100 C".into(), expr: "max(\"CoilMass.temperature (°C)\")".into(), op: CmpOp::Le, limit: 100.0, tol: 0.0 },
            Constraint { name: "Power dissipation <= 80 W".into(), expr: "metric(\"Solenoid.average copper loss\")".into(), op: CmpOp::Le, limit: 80.0, tol: 0.0 },
            Constraint { name: "Winding fits the window".into(), expr: "n_turns * pi / 4 * wire_d^2 / 0.6".into(), op: CmpOp::Le, limit: 340.0, tol: 0.0 },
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
