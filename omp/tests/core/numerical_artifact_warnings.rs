//! Model validation warnings for FEA stiffness locking and purely numerical artifacts across
//! timesteppers, solvers, peridynamics, electrical circuits, and LBM CFD.

use crate::common::*;
use omp::demos::{pnum, pv2};
use omp::model::{CircuitMethod, ContactMethod, LinearSolver};

fn warnings(p: &Project) -> Vec<String> {
    validation_texts(p).into_iter().filter(|m| m.starts_with("warning ")).collect()
}

#[test]
fn quad4_ancf_3443_locking_warning() {
    let mut b = B::new("Shell 3443", "");
    let sh = b.add("fe_shell", "Plate", 0.0, 0.0, &[("element", ch("ANCF shell 3443 (4-node)")), ("nu", n(0.3))]);
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5, 0.1]), size: pv2([1.0, 0.2]), angle_deg: pnum(0.0) })],
            vec![all_iface("all")],
            0.05,
        ),
        ElemShape::Quad4,
        0.05,
        0.05,
        1.3,
    );
    b.p.study.integrator = Integrator::Hht;
    let w = warnings(&b.p);
    assert!(w.iter().any(|m| m.contains("ANCF shell 3443") && m.contains("Poisson locking")), "{w:?}");

    b.p.comp_mut(sh).unwrap().params.insert("element".into(), ch("ANCF shell 3423 (4-node)"));
    let w2 = warnings(&b.p);
    assert!(!w2.iter().any(|m| m.contains("Poisson locking")), "{w2:?}");
}

#[test]
fn quad4_reissner_membrane_and_incompressible_locking_warnings() {
    // Coarse mesh across smaller span (< 4 elements across) -> membrane parasitic shear locking warning
    let mut b = B::new("Coarse Reissner", "");
    let sh = b.add("fe_shell", "Plate", 0.0, 0.0, &[("element", ch("Reissner shell (4-node)")), ("nu", n(0.3))]);
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5, 0.1]), size: pv2([1.0, 0.2]), angle_deg: pnum(0.0) })],
            vec![all_iface("all")],
            0.1,
        ),
        ElemShape::Quad4,
        0.1,
        0.1,
        1.3,
    );
    b.p.study.integrator = Integrator::Hht;
    let w = warnings(&b.p);
    assert!(w.iter().any(|m| m.contains("membrane parasitic shear locking")), "{w:?}");

    // Refine mesh -> coarse locking warning clears
    let aid = b.p.comp(sh).unwrap().geom.as_ref().unwrap().asset_id;
    let ms = b.p.geometry_mut(aid).unwrap().mesh_spec.as_mut().unwrap();
    ms.size = 0.04;
    ms.min_size = 0.04;
    let w2 = warnings(&b.p);
    assert!(!w2.iter().any(|m| m.contains("membrane parasitic shear locking")), "{w2:?}");

    // High Poisson ratio -> near-incompressible membrane locking warning
    b.p.comp_mut(sh).unwrap().params.insert("nu".into(), n(0.48));
    let w3 = warnings(&b.p);
    assert!(w3.iter().any(|m| m.contains("volumetric/membrane locking")), "{w3:?}");
    b.p.comp_mut(sh).unwrap().params.insert("nu".into(), n(0.3));
    let w4 = warnings(&b.p);
    assert!(!w4.iter().any(|m| m.contains("volumetric/membrane locking")), "{w4:?}");
}

#[test]
fn solid_linear_locking_and_thermal_exemption() {
    // Volumetric locking on Tet4 with nu = 0.48
    let mut b = B::new("Solid", "");
    let blk = b.add("fe_solid", "Block", 0.0, 0.0, &[("element", ch("Tetra 4 (corotational)")), ("nu", n(0.48))]);
    b.set_geom_mesh(
        blk,
        solid_box_asset([0.0; 3], [0.2, 0.2, 0.2], vec![all_iface("all")], 0.05),
        ElemShape::Tet4,
        0.05,
        0.05,
        1.3,
    );
    b.p.study.integrator = Integrator::Hht;
    let w = warnings(&b.p);
    assert!(w.iter().any(|m| m.contains("volumetric locking")), "{w:?}");
    b.p.comp_mut(blk).unwrap().params.insert("element".into(), ch("Tetra 10 (corotational)"));
    b.p.geometry_mut(b.p.comp(blk).unwrap().geom.as_ref().unwrap().asset_id)
        .unwrap()
        .mesh_spec
        .as_mut()
        .unwrap()
        .shape = ElemShape::Tet10;
    assert!(!warnings(&b.p).iter().any(|m| m.contains("volumetric locking")));

    // Slender solid bending/shear locking (Tet4 and Hex8), cleared by quadratic element
    let mut b2 = B::new("Slender", "");
    let bar = b2.add("fe_solid", "Bar", 0.0, 0.0, &[("element", ch("Tetra 4 (corotational)")), ("nu", n(0.3))]);
    b2.set_geom_mesh(
        bar,
        solid_box_asset([0.0; 3], [1.0, 0.1, 0.1], vec![all_iface("all")], 0.05),
        ElemShape::Tet4,
        0.05,
        0.05,
        1.3,
    );
    b2.p.study.integrator = Integrator::Hht;
    assert!(warnings(&b2.p).iter().any(|m| m.contains("shear (parasitic bending) locking")));

    b2.p.comp_mut(bar).unwrap().params.insert("element".into(), ch("Hexa 8 (corotational)"));
    b2.p.geometry_mut(b2.p.comp(bar).unwrap().geom.as_ref().unwrap().asset_id)
        .unwrap()
        .mesh_spec
        .as_mut()
        .unwrap()
        .shape = ElemShape::Hex8;
    assert!(warnings(&b2.p).iter().any(|m| m.contains("shear (parasitic bending) locking")));

    b2.p.comp_mut(bar).unwrap().params.insert("element".into(), ch("Hexa 20 (corotational)"));
    b2.p.geometry_mut(b2.p.comp(bar).unwrap().geom.as_ref().unwrap().asset_id)
        .unwrap()
        .mesh_spec
        .as_mut()
        .unwrap()
        .shape = ElemShape::Hex20;
    assert!(!warnings(&b2.p).iter().any(|m| m.contains("shear (parasitic bending) locking")));

    // Thermal multiphysics must not emit elasticity locking warnings
    b2.p.comp_mut(bar).unwrap().params.insert("element".into(), ch("Hexa 8 (corotational)"));
    b2.p.geometry_mut(b2.p.comp(bar).unwrap().geom.as_ref().unwrap().asset_id)
        .unwrap()
        .mesh_spec
        .as_mut()
        .unwrap()
        .shape = ElemShape::Hex8;
    b2.p.comp_mut(bar).unwrap().params.insert("physics".into(), ch("Thermal (multiphysics)"));
    assert!(!warnings(&b2.p).iter().any(|m| m.contains("locking")));
}

#[test]
fn timestepper_and_solver_numerical_artifact_warnings() {
    let mut b = B::new("Timestepper", "");
    let sh = b.add("fe_shell", "Plate", 0.0, 0.0, &[("element", ch("Reissner shell (4-node)"))]);
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5, 0.5]), size: pv2([1.0, 1.0]), angle_deg: pnum(0.0) })],
            vec![all_iface("all")],
            0.1,
        ),
        ElemShape::Quad4,
        0.1,
        0.1,
        1.3,
    );

    // Linearized Euler with deforming FEA
    b.p.study.integrator = Integrator::EulerImplicitLinearized;
    assert!(warnings(&b.p).iter().any(|m| m.contains("Euler implicit, linearized")));

    // DAE-safe Newmark (first-order) with FEA
    b.p.study.integrator = Integrator::Newmark;
    assert!(warnings(&b.p).iter().any(|m| m.contains("Newmark (γ = 0.6, β = 0.32)")));

    // HHT clears both
    b.p.study.integrator = Integrator::Hht;
    let w = warnings(&b.p);
    assert!(!w.iter().any(|m| m.contains("Euler implicit, linearized") || m.contains("Newmark")));

    // Newton max_iters <= 2 and extreme tolerances
    b.p.study.max_iters = 2;
    assert!(warnings(&b.p).iter().any(|m| m.contains("max Newton iterations")));
    b.p.study.max_iters = 20;

    b.p.study.tol = 0.05;
    assert!(warnings(&b.p).iter().any(|m| m.contains("very loose")));
    b.p.study.tol = 1e-10;
    assert!(warnings(&b.p).iter().any(|m| m.contains("rarely reached by FEA")));
    b.p.study.tol = 0.0;
    assert!(!warnings(&b.p).iter().any(|m| m.contains("Newton")));

    // Stiff SMC contact with Euler and high restitution
    let ball = b.add("body", "Ball", 0.0, 0.0, &[("collide", Value::Bool(true)), ("restitution", n(0.8))]);
    b.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
    b.p.study.contact_method = ContactMethod::Smc;
    b.p.study.stiff_contact = true;
    b.p.study.integrator = Integrator::EulerImplicit;
    assert!(warnings(&b.p).iter().any(|m| m.contains("stiff (implicit) SMC contact with a first-order Euler")));
    b.p.study.integrator = Integrator::Hht;
    assert!(!warnings(&b.p).iter().any(|m| m.contains("stiff (implicit) SMC contact with a first-order Euler")));

    // NSC fast sliding lift-off artifact
    b.p.study.stiff_contact = false;
    b.p.study.contact_method = ContactMethod::Nsc;
    b.p.study.solver = Some(LinearSolver::Psor);
    b.p.comp_mut(ball).unwrap().params.insert("vel".into(), v3(3.0, 0.0, 0.0));
    b.p.comp_mut(ball).unwrap().params.insert("friction".into(), n(0.3));
    assert!(warnings(&b.p).iter().any(|m| m.contains("Anitescu–Tasora")));
    b.p.study.contact_method = ContactMethod::Smc;
    assert!(!warnings(&b.p).iter().any(|m| m.contains("Anitescu–Tasora")));

    // Undersampled sine / pulse excitation
    let f_id = b.add(
        "force",
        "Load",
        0.0,
        0.0,
        &[("fn", f(FnSpec::Sine { amp: 10.0, freq: 500.0, phase: 0.0, offset: 0.0 }))],
    );
    b.con(f_id, "to", ball, "frame");
    b.p.study.dt = 1e-3;
    assert!(warnings(&b.p).iter().any(|m| m.contains("sine excitation")));
    b.p.comp_mut(f_id).unwrap().params.insert("fn".into(), f(FnSpec::Pulse { t_on: 0.0, t_off: 1e-3, value: 10.0 }));
    assert!(warnings(&b.p).iter().any(|m| m.contains("pulse excitation")));
    b.p.study.dt = 1e-4;
    assert!(!warnings(&b.p).iter().any(|m| m.contains("sine excitation") || m.contains("pulse excitation")));

    // Oversized rolling / spinning friction lever arm (units: length [m])
    let brick = b.add(
        "body",
        "Brick",
        0.0,
        0.0,
        &[("collide", Value::Bool(true)), ("rolling_friction", n(0.8)), ("spinning_friction", n(0.2))],
    );
    b.set_geom(brick, box_asset("Brick", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let floor = b.add("floor", "Floor", 0.0, 0.0, &[("rolling_friction", n(0.5))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]));
    let wrf = warnings(&b.p);
    assert!(
        wrf.iter()
            .any(|m| m.contains("Brick") && m.contains("rolling friction") && m.contains("characteristic half-extent")),
        "{wrf:?}"
    );
    assert!(
        wrf.iter().any(|m| m.contains("Brick")
            && m.contains("spinning friction")
            && m.contains("characteristic half-extent")),
        "{wrf:?}"
    );
    assert!(
        wrf.iter()
            .any(|m| m.contains("Floor") && m.contains("rolling friction") && m.contains("characteristic half-extent")),
        "{wrf:?}"
    );
    b.p.comp_mut(brick).unwrap().params.insert("rolling_friction".into(), n(0.005));
    b.p.comp_mut(brick).unwrap().params.insert("spinning_friction".into(), n(0.005));
    b.p.comp_mut(floor).unwrap().params.insert("rolling_friction".into(), n(0.005));
    let wrf_ok = warnings(&b.p);
    assert!(!wrf_ok.iter().any(|m| m.contains("characteristic half-extent")), "{wrf_ok:?}");
}

#[test]
fn static_nonlinear_frequency_damping_and_peridynamics_cfl_warnings() {
    // Linear static on cable & hyperelastic
    let mut b = B::new("Static", "");
    let cab = b.add("fe_line", "Cable", 0.0, 0.0, &[("element", ch("ANCF cable"))]);
    b.set_geom(cab, line_asset(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![], 0.1));
    b.p.study.kind = StudyKind::Static;
    b.p.study.static_nonlinear = false;
    assert!(warnings(&b.p).iter().any(|m| m.contains("Nonlinear static")));
    b.p.study.static_nonlinear = true;
    assert!(!warnings(&b.p).iter().any(|m| m.contains("Nonlinear static")));

    // Undamped frequency sweep
    let mut bf = B::new("Freq", "");
    let bd = bf.add("body", "Mass", 0.0, 0.0, &[("mass", n(1.0))]);
    let f_id = bf.add("force", "F", 0.0, 0.0, &[("dir", v3(1.0, 0.0, 0.0))]);
    bf.con(f_id, "to", bd, "frame");
    bf.p.study.kind = StudyKind::Frequency;
    bf.p.study.loss_factor = 0.0;
    assert!(warnings(&bf.p).iter().any(|m| m.contains("zero structural loss factor")));
    bf.p.study.loss_factor = 0.02;
    assert!(!warnings(&bf.p).iter().any(|m| m.contains("zero structural loss factor")));

    // Peridynamics explicit CFL
    let mut bp = B::new("Peri", "");
    let ps = bp.add(
        "peri_solid",
        "Slab",
        0.0,
        0.0,
        &[("material", ch("Bond-based (ChMatterPeriBB)")), ("E", n(45e6)), ("density", n(1000.0)), ("spacing", n(0.2))],
    );
    bp.set_geom(ps, box_asset("Slab", [0.0; 3], [1.0, 1.0, 1.0], [0.0; 3]));
    bp.p.study.kind = StudyKind::Transient;
    bp.p.study.dt = 5e-3;
    assert!(warnings(&bp.p).iter().any(|m| m.contains("P-wave lattice CFL limit")));
    bp.p.study.dt = 1e-4;
    assert!(!warnings(&bp.p).iter().any(|m| m.contains("P-wave lattice CFL limit")));

    // Peridynamics liquid CFL
    bp.p.comp_mut(ps).unwrap().params.insert("material".into(), ch("Liquid (ChMatterPeriLiquid)"));
    bp.p.comp_mut(ps).unwrap().params.insert("pstiff".into(), n(2500.0));
    bp.p.study.dt = 5e-3;
    assert!(warnings(&bp.p).iter().any(|m| m.contains("acoustic CFL stability limit")));
    bp.p.study.dt = 5e-4;
    assert!(!warnings(&bp.p).iter().any(|m| m.contains("acoustic CFL stability limit")));
}

#[test]
fn circuit_and_cfd_numerical_artifact_warnings() {
    // Circuit integration warnings
    let mut bc = B::new("Circuit", "");
    let g = bc.add("el_ground", "G", 0.0, 0.0, &[]);
    let vs = bc.add("el_vsource", "V", 0.0, 0.0, &[("wave", ch("Sine")), ("freq", n(1000.0))]);
    let sw = bc.add("el_pwm", "PWM", 0.0, 0.0, &[("fsw", n(10_000.0))]);
    let l = bc.add("el_inductor", "L", 0.0, 0.0, &[("l", n(1e-3))]);
    let c = bc.add("el_capacitor", "C", 0.0, 0.0, &[("c", n(1e-6))]);
    bc.con(vs, "n", g, "p");
    bc.con(vs, "p", sw, "p");
    bc.con(sw, "n", l, "p");
    bc.con(l, "n", c, "p");
    bc.con(c, "n", g, "p");

    bc.p.study.kind = StudyKind::Transient;
    bc.p.study.circuit.method = CircuitMethod::Trapezoidal;
    bc.p.study.circuit.locate_events = false;
    bc.p.study.circuit.adaptive = false;
    bc.p.study.circuit.step = 5e-5;
    let cw = warnings(&bc.p);
    assert!(cw.iter().any(|m| m.contains("Trapezoidal integration is A-stable but not L-stable")), "{cw:?}");
    assert!(cw.iter().any(|m| m.contains("'Locate switching events' is off")), "{cw:?}");
    assert!(cw.iter().any(|m| m.contains("switching period")), "{cw:?}");

    bc.p.study.circuit.method = CircuitMethod::BackwardEuler;
    assert!(warnings(&bc.p).iter().any(|m| m.contains("Backward Euler is first-order")));

    bc.p.study.circuit.method = CircuitMethod::TrBdf2;
    bc.p.study.circuit.locate_events = true;
    bc.p.study.circuit.step = 0.0;
    let cw2 = warnings(&bc.p);
    assert!(
        !cw2.iter().any(|m| m.contains("Trapezoidal")
            || m.contains("Locate switching")
            || m.contains("Backward Euler")
            || m.contains("switching period")),
        "{cw2:?}"
    );

    // CFD pre-run LBM warnings
    let mut bcfd = B::new("CFD", "");
    let dom = bcfd.add(
        "cfd_domain",
        "Dom",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(200)),
            ("u_lat", n(0.22)),
            ("u_inf", f(FnSpec::Const { v: 10.0 })),
        ],
    );
    bcfd.set_geom(dom, rect_asset("Dom", [0.0, 0.0], [1.0, 0.5], 0.0));
    bcfd.p.study.kind = StudyKind::Transient;
    let wcfd = warnings(&bcfd.p);
    assert!(wcfd.iter().any(|m| m.contains("artificial compressibility")), "{wcfd:?}");
    assert!(wcfd.iter().any(|m| m.contains("close to 0.5")), "{wcfd:?}");

    bcfd.p.comp_mut(dom).unwrap().params.insert("u_lat".into(), n(0.1));
    bcfd.p.comp_mut(dom).unwrap().params.insert("u_ref".into(), n(1e-4));
    let wcfd2 = warnings(&bcfd.p);
    assert!(!wcfd2.iter().any(|m| m.contains("artificial compressibility")), "{wcfd2:?}");
    assert!(wcfd2.iter().any(|m| m.contains("lattice relaxation time τ =")), "{wcfd2:?}");
}

#[test]
fn chemistry_numerical_artifact_warnings() {
    // Stiff kinetics ODE tolerances + ignition threshold + coarse flame refinement
    let mut b = B::new("Chem", "");
    let ig = b.add(
        "chem_ignition",
        "Ign",
        0.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("t_a", n(950.0)),
            ("t_b", n(1500.0)),
            ("n", i(5)),
            ("t_max", n(0.1)),
        ],
    );
    let fl = b.add(
        "chem_flame",
        "Flame",
        0.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("phi_a", n(0.6)),
            ("phi_b", n(1.4)),
            ("n", i(5)),
        ],
    );
    let rx = b.add(
        "chem_reactor",
        "Rx",
        0.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("n_out", i(20)),
        ],
    );
    let _ = (ig, fl);
    b.p.study.chem.rtol = 1e-4;
    b.p.study.chem.atol = 1e-8;
    b.p.study.chem.ign_rise = 20.0;
    b.p.study.chem.flame_ratio = 30.0;
    let cw = warnings(&b.p);
    assert!(cw.iter().any(|m| m.contains("loose ODE tolerances")), "{cw:?}");
    assert!(cw.iter().any(|m| m.contains("ignition temperature-rise threshold")), "{cw:?}");
    assert!(cw.iter().any(|m| m.contains("coarse 1D flame grid-refinement")), "{cw:?}");
    assert!(cw.iter().any(|m| m.contains("only 20 output points")), "{cw:?}");

    b.p.study.chem.rtol = 1e-15;
    b.p.study.chem.atol = 0.0;
    assert!(warnings(&b.p).iter().any(|m| m.contains("IEEE-754 double precision")));

    // Clear with defaults
    b.p.study.chem.rtol = 0.0;
    b.p.study.chem.ign_rise = 400.0;
    b.p.study.chem.flame_ratio = 10.0;
    b.p.comp_mut(rx).unwrap().params.insert("n_out".into(), i(500));
    let cw2 = warnings(&b.p);
    assert!(
        !cw2.iter().any(|m| m.contains("ODE tolerances")
            || m.contains("ignition temperature-rise")
            || m.contains("flame grid-refinement")
            || m.contains("output points")),
        "{cw2:?}"
    );

    // Coupled reactor + thermal mass splitting lag
    let mut bc = B::new("ChemWall", "");
    let r2 = bc.add(
        "chem_reactor",
        "Rx",
        0.0,
        0.0,
        &[
            ("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")),
            ("fuel", Value::Text("H2".into())),
            ("T0", n(1100.0)),
            ("p0", n(101325.0)),
            ("v", n(1e-3)),
            ("wall", ch("Heat transfer (h·A)")),
            ("h_wall", n(200.0)),
            ("a_wall", n(0.05)),
        ],
    );
    let m2 = bc.add("th_mass", "Wall", 0.0, 0.0, &[("c", n(100.0)), ("T0", n(300.0))]);
    bc.con(r2, "heat", m2, "node");
    bc.p.study.kind = StudyKind::Transient;
    bc.p.study.dt = 0.05;
    assert!(warnings(&bc.p).iter().any(|m| m.contains("operator-splitting lag")));
    bc.p.study.dt = 1e-4;
    assert!(!warnings(&bc.p).iter().any(|m| m.contains("operator-splitting lag")));
}

#[test]
fn magnetics_numerical_artifact_warnings() {
    // 0D core: Jiles-Atherton singularity & truncated custom B-H table
    let mut b0 = B::new("Mag0D", "");
    let gnd = b0.add("mag_ground", "G", 0.0, 0.0, &[]);
    let core = b0.add(
        "mag_core",
        "Core",
        0.0,
        0.0,
        &[
            ("material", ch("Custom")),
            ("bh_curve", f(FnSpec::Table { pts: vec![[0.0, 0.0], [200.0, 0.8]] })),
            ("loss_model", ch("Jiles-Atherton")),
            ("Ms", n(1.5e6)),
            ("a", n(200.0)),
            ("alpha_ja", n(5e-4)),
            ("c_ja", n(1.2)),
        ],
    );
    b0.con(core, "a", gnd, "m");
    b0.con(core, "b", gnd, "m");
    let w0 = warnings(&b0.p);
    assert!(w0.iter().any(|m| m.contains("artificial saturation knee")), "{w0:?}");
    assert!(w0.iter().any(|m| m.contains("Jiles–Atherton mean-field ratio")), "{w0:?}");
    assert!(w0.iter().any(|m| m.contains("Jiles–Atherton reversibility c")), "{w0:?}");

    b0.p.comp_mut(core)
        .unwrap()
        .params
        .insert("bh_curve".into(), f(FnSpec::Table { pts: vec![[0.0, 0.0], [200.0, 0.8], [1e5, 2.0], [2e5, 2.13]] }));
    b0.p.comp_mut(core).unwrap().params.insert("alpha_ja".into(), n(1e-4));
    b0.p.comp_mut(core).unwrap().params.insert("c_ja".into(), n(0.2));
    let w0_ok = warnings(&b0.p);
    assert!(!w0_ok.iter().any(|m| m.contains("saturation knee") || m.contains("Jiles–Atherton")), "{w0_ok:?}");

    // 2D axisymmetric skin depth + Tri3 on-axis probe
    let mut ba = B::new("MagAxi", "");
    let dom = ba.add(
        "mag_domain_axi",
        "Dom",
        0.0,
        0.0,
        &[("formulation", ch("Time-harmonic (MQS)")), ("elem", ch("Tri3")), ("size", n(0.005)), ("freq", n(10_000.0))],
    );
    let wnd = ba.add("mag_winding", "Coil", 0.0, 0.0, &[("type", ch("Solid conductor")), ("sigma", n(5.8e7))]);
    let pr = ba.add("mag_field_probe", "Probe", 0.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    ba.con(wnd, "domain", dom, "domain");
    ba.con(pr, "domain", dom, "domain");
    let wa = warnings(&ba.p);
    assert!(wa.iter().any(|m| m.contains("skin depth")), "{wa:?}");
    assert!(wa.iter().any(|m| m.contains("symmetry axis r = 0")), "{wa:?}");

    ba.p.comp_mut(dom).unwrap().params.insert("elem".into(), ch("Tri6"));
    ba.p.comp_mut(dom).unwrap().params.insert("size".into(), n(2e-4));
    let wa_ok = warnings(&ba.p);
    assert!(!wa_ok.iter().any(|m| m.contains("skin depth") || m.contains("symmetry axis")), "{wa_ok:?}");

    // 2D sliding-band coarse circumferential resolution
    let mut b2 = B::new("Mag2D", "");
    let d2 = b2.add("mag_domain_2d", "Dom2D", 0.0, 0.0, &[("size", n(0.01))]);
    let ml =
        b2.add("mag_motion_link", "Motion", 0.0, 0.0, &[("sliding_band", Value::Bool(true)), ("gap_radius", n(0.03))]);
    b2.con(ml, "domain", d2, "domain");
    assert!(warnings(&b2.p).iter().any(|m| m.contains("sliding-band mortar interface")));
    b2.p.comp_mut(d2).unwrap().params.insert("size".into(), n(0.002));
    assert!(!warnings(&b2.p).iter().any(|m| m.contains("sliding-band mortar interface")));

    // 3D Scalar potential omitting eddy currents in Transient MQS, and Regularized-only edge gauge
    let mut b3 = B::new("Mag3D", "");
    let d3 = b3.add(
        "mag_domain_3d",
        "Dom3D",
        0.0,
        0.0,
        &[("solver", ch("Scalar potential (φ_m/φ_r)")), ("formulation", ch("Transient (MQS)"))],
    );
    let w3 = b3.add("mag_winding", "Solid", 0.0, 0.0, &[("type", ch("Solid conductor")), ("sigma", n(5.8e7))]);
    b3.con(w3, "domain", d3, "domain");
    b3.p.study.kind = StudyKind::Transient;
    assert!(warnings(&b3.p).iter().any(|m| m.contains("omits σ·∂A/∂t eddy currents")));

    b3.p.comp_mut(d3).unwrap().params.insert("solver".into(), ch("Edge elements (H(curl) A-V)"));
    b3.p.comp_mut(d3).unwrap().params.insert("formulation".into(), ch("Magnetostatic"));
    b3.p.comp_mut(d3).unwrap().params.insert("gauge".into(), ch("Regularized"));
    b3.p.study.kind = StudyKind::Static;
    assert!(warnings(&b3.p).iter().any(|m| m.contains("Lorentz mass penalty")));
    b3.p.comp_mut(d3).unwrap().params.insert("gauge".into(), ch("Tree-cotree"));
    assert!(!warnings(&b3.p).iter().any(|m| m.contains("Lorentz mass penalty")));
}
