//! Rule matrix of the model check: one row per rule of `omp::validate::validate` with the smallest model that breaks it,
//! the severity the check must report, and a fragment of the message that tells the user what is wrong and how to fix
//! it. The model check is the only guard between a mis-wired model and a run that completes with plausible numbers, so
//! the rows cover the rules that decide whether a model runs at all: generic checks (unknown kind, duplicate name,
//! missing case, undefined case parameter, connections that join different domains), the Run Setup checks (end time,
//! step, output interval, per-physics steps, sweeps, checkpoints, restart, periodic stop, mass lumping), the solver
//! against component rules (iterative solvers with FE parts, contact method against solver, clutches, vehicles),
//! component data (body shapes, heightfields, FE material data, contact settings), vehicle and acoustic wiring,
//! optimization and Monte Carlo setups, and the host-independent preflight warnings. Two more tables follow the rows:
//! the refusals of `check_connection` (the check that runs when a connection is drawn, before it is stored), and the
//! rules whose message exists only on builds with or without a Chrono module (OpenCASCADE, Multicore, the optional
//! direct solvers), which run where the build can raise them and leave a note in the skip log elsewhere. A few rows
//! read meshes from the cache of meshes, which the row fills itself.
//!
//! Ratchet: every message site of `validate.rs` that has no row here is listed in `OPEN_SITES` (no test anywhere) or
//! `COVERED_ELSEWHERE` (asserted by another test file). A new message site that is in neither list, a listed site that
//! now has a row, and a listed site that no longer exists all fail the test, so the lists can only shrink. The claim of
//! `COVERED_ELSEWHERE` is checked too: some other test file under `omp/tests` must contain a string literal of at least
//! 14 characters that occurs in the message of the site and in no other message of `validate.rs`. To add a row for a
//! listed site: write the row and delete the entry. Structural check, no numerical reference.

use crate::common::*;
use crate::common::model_check::listing;
use omp::demos::fc;
use omp::model::{ContactMethod, InterfaceRef, LinearSolver, MulticoreMode, StaticContinuation};
use omp::opt::schema as sch;
use omp::validate::{check_connection, validate};

struct Row {
    id: &'static str,
    /// the check must report an error (true) or a warning (false)
    error: bool,
    /// fragment of the message without values, so that it also identifies the message site in `validate.rs`
    needle: &'static str,
    build: fn() -> Project,
}

fn r(id: &'static str, error: bool, needle: &'static str, build: fn() -> Project) -> Row {
    Row { id, error, needle, build }
}

/// A point-mass body in the default Transient study.
fn base() -> B {
    let mut b = B::new("rule matrix", "");
    b.add("body", "A", 0.0, 0.0, &[("mass_mode", ch("Point mass"))]);
    b
}

/// The base model after `f` changed it.
fn with(f: impl FnOnce(&mut B)) -> Project {
    let mut b = base();
    f(&mut b);
    b.p
}

/// One extra component of `kind` next to the base body.
fn plus(kind: &str, params: &[(&str, Value)]) -> Project {
    with(|b| {
        b.add(kind, "X", 200.0, 0.0, params);
    })
}

/// Attributes of an FE solid part with the Drucker-Prager plasticity of the ANCF brick, with `over` replacing defaults.
fn dp(over: &[(&'static str, Value)]) -> Vec<(&'static str, Value)> {
    let mut v: Vec<(&'static str, Value)> =
        vec![("element", ch("Hexa ANCF 3813_9")), ("plasticity", ch("Drucker-Prager")), ("yield", n(1.0e5))];
    for (k, val) in over {
        v.retain(|(key, _)| key != k);
        v.push((*k, val.clone()));
    }
    v
}

/// A valid optimization setup of one design variable `p` and one objective `J` on the base body.
fn opt_ok() -> sch::OptSetup {
    sch::OptSetup {
        vars: vec![sch::DesignVar {
            param: "p".into(),
            kind: sch::VarKind::Continuous { lo: 1.0, hi: 2.0, log_scale: false },
            unit: String::new(),
            initial: None,
        }],
        objectives: vec![sch::Objective {
            name: "J".into(),
            expr: "final(\"A.position x\")".into(),
            goal: sch::OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![],
        settings: Default::default(),
    }
}

/// The base model with the valid optimization setup after `f` changed it.
fn opt_with(f: impl FnOnce(&mut sch::OptSetup)) -> Project {
    with(|b| {
        let mut o = opt_ok();
        f(&mut o);
        b.p.opt = Some(o);
    })
}

/// A valid Monte Carlo setup of one uniform variable `u` and one output `Y` on the base body.
fn mc_ok() -> sch::McSetup {
    sch::McSetup {
        vars: vec![sch::UncertainVar {
            param: "u".into(),
            unit: String::new(),
            dist: sch::Distribution::Uniform { lo: 1.0, hi: 2.0 },
        }],
        outputs: vec![sch::McOutputSpec {
            name: "Y".into(),
            expr: "final(\"A.position x\")".into(),
            unit: String::new(),
            lsl: None,
            usl: None,
        }],
        ..Default::default()
    }
}

/// The base model with the valid Monte Carlo setup after `f` changed it.
fn mc_with(f: impl FnOnce(&mut sch::McSetup)) -> Project {
    with(|b| {
        let mut m = mc_ok();
        f(&mut m);
        b.p.mc = Some(m);
    })
}

/// A constraint `G` on the base body (`expr` may be empty for the unparsable case).
fn limit_on(expr: &str) -> sch::Constraint {
    sch::Constraint { name: "G".into(), expr: expr.into(), op: sch::CmpOp::Le, limit: 1.0, tol: 0.0 }
}

/// The base model with the distribution of the Monte Carlo variable replaced.
fn mc_dist(dist: sch::Distribution) -> Project {
    mc_with(|m| m.vars[0].dist = dist)
}

/// A file or folder under the temp folder for the checkpoint rows (created when missing).
fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(name)
}

/// A checkpoint file in the temp folder written from `cp`, or with the raw text `raw`, and the base model that
/// restarts from it.
fn restart_from(name: &str, cp: Option<omp::run::SimCheckpoint>, raw: &str) -> Project {
    let path = temp_path(name);
    match cp {
        Some(cp) => omp::run::save_checkpoint(&path, &cp).expect("write the checkpoint"),
        None => std::fs::write(&path, raw).expect("write the file"),
    }
    with(|b| b.p.study.restart_file = path.display().to_string())
}

/// A checkpoint of a model of another name that holds `thermal` temperatures.
fn checkpoint_of_other_model(thermal: Vec<(String, f64)>) -> omp::run::SimCheckpoint {
    omp::run::SimCheckpoint {
        version: omp::run::CHECKPOINT_VERSION,
        project_name: "another model".into(),
        thermal_temps: thermal,
        ..Default::default()
    }
}

/// A shell with the laminate `layup` (and `over` attributes) next to the base body.
fn laminate(layup: &str, over: &[(&str, Value)]) -> Project {
    let mut params: Vec<(&str, Value)> =
        vec![("element", ch("Reissner shell (4-node)")), ("layup", Value::Text(layup.into()))];
    for (k, v) in over {
        params.retain(|(key, _)| key != k);
        params.push((*k, v.clone()));
    }
    plus("fe_shell", &params)
}

/// A slender FE solid (1 m x 0.1 m x 0.1 m, element size 0.05 m, two elements through the thickness) next to the base
/// body, with the attributes `over` replacing the defaults.
fn slender_solid(over: &[(&str, Value)]) -> Project {
    with(|b| {
        let mut params: Vec<(&str, Value)> = vec![("element", ch("Tetra 4 (corotational)")), ("nu", n(0.3))];
        for (k, v) in over {
            params.retain(|(key, _)| key != k);
            params.push((*k, v.clone()));
        }
        let bar = b.add("fe_solid", "X", 200.0, 0.0, &params);
        b.set_geom_mesh(
            bar,
            solid_box_asset([0.0; 3], [1.0, 0.1, 0.1], vec![all_iface("all")], 0.05),
            ElemShape::Tet4,
            0.05,
            0.05,
            1.3,
        );
    })
}

/// The base model with an explicit (leapfrog) Transient study of step `dt` and the component `kind` added.
fn explicit_with(kind: &str, params: &[(&str, Value)], dt: f64) -> Project {
    with(|b| {
        b.p.study.integrator = Integrator::Leapfrog;
        b.p.study.dt = dt;
        b.add(kind, "X", 200.0, 0.0, params);
    })
}

/// The base model with the component `kind` added and the Transient step `dt`.
fn stepped_with(kind: &str, params: &[(&str, Value)], dt: f64) -> Project {
    with(|b| {
        b.p.study.dt = dt;
        b.add(kind, "X", 200.0, 0.0, params);
    })
}

/// The base model that saves its final state to `file`.
fn save_to(file: String) -> Project {
    with(|b| b.p.study.save_checkpoint_file = file)
}

/// A folder in the temp folder with its write permission removed (created when missing).
fn read_only_folder(name: &str) -> std::path::PathBuf {
    let dir = temp_path(name);
    std::fs::create_dir_all(&dir).expect("create the folder");
    let mut perm = std::fs::metadata(&dir).expect("folder metadata").permissions();
    perm.set_readonly(true);
    std::fs::set_permissions(&dir, perm).expect("remove the write permission");
    dir
}

/// A file in the temp folder with its write permission removed (created when missing).
fn read_only_file(name: &str) -> std::path::PathBuf {
    let path = temp_path(name);
    if !path.exists() {
        std::fs::write(&path, "{}").expect("create the file");
    }
    let mut perm = std::fs::metadata(&path).expect("file metadata").permissions();
    perm.set_readonly(true);
    std::fs::set_permissions(&path, perm).expect("remove the write permission");
    path
}

/// The base model with an FE solid whose Geometry Asset `f` changed.
fn solid_asset(f: impl FnOnce(&mut omp::geom::GeometryAsset)) -> Project {
    with(|b| {
        let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
        let aid = b.p.comp(fe).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id).expect("bound asset");
        f(b.p.geometry_mut(aid).expect("asset"));
    })
}

/// An interface definition of a Geometry Asset without any selection.
fn bare_interface(name: &str) -> omp::geom::GeomInterfaceDef {
    omp::geom::GeomInterfaceDef {
        name: name.into(),
        entity_kind: Default::default(),
        selectors: vec![],
        surface_only: true,
        frame_axis: None,
        default_domain: None,
    }
}

/// A WBM analysis of a 3D unbounded acoustic domain (center on the x axis at `cx`, truncation radius `radius`) with a unit
/// box obstacle at the origin.
fn unbounded_domain_with_obstacle(cx: f64, radius: f64) -> Project {
    with(|b| {
        let w = b.add("wbm_acoustics", "X", 200.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
        let d = b.add(
            "ac_domain",
            "D",
            400.0,
            0.0,
            &[("adim", ch("3D")), ("center", v3(cx, 0.0, 0.0)), ("radius", n(radius))],
        );
        let o = b.add("ac_obstacle", "O", 600.0, 0.0, &[]);
        b.set_geom(o, omp::demos::box_asset("Obstacle", [0.0; 3], [1.0, 1.0, 1.0], [0.0; 3]));
        b.con(w, "model", d, "boundaries");
        b.con(o, "domain", d, "boundaries");
    })
}

/// Meshes the Geometry Asset of component `comp` of `p`, so that the model check finds the mesh in the cache of meshes
/// (it reads cached meshes and never meshes itself). A failed meshing leaves the cache empty and the row fails.
fn mesh_in_cache(p: &Project, comp: u32) {
    let asset = p.comp(comp).and_then(|c| c.geom.as_ref()).and_then(|g| p.geometry(g.asset_id)).expect("bound asset");
    let env = omp::geom::eval::case_env(&p.cases, 0);
    let _ = omp::geom::mesh::mesh_asset_with_assets(asset, &env, Some(&p.geometries), None);
}

fn rows() -> Vec<Row> {
    vec![
        // ------------------------------------------------------------------------------------ warnings covered by rows
        r(
            "explicit Euler with FE part or link",
            false,
            "explicit Euler is unconditionally unstable for undamped oscillation",
            || {
                with(|b| {
                    b.p.study.integrator = Integrator::EulerExplicitII;
                    b.add("tsda", "Spring", 200.0, 0.0, &[]);
                })
            },
        ),
        r(
            "body-only joint acting on FEA nodes",
            false,
            "acts on FEA nodes through an automatic rigid connector frame",
            || {
                with(|b| {
                    let bar = b.add("fe_solid", "Bar", 200.0, 0.0, &[("element", ch("Tetra 4 (corotational)"))]);
                    b.set_geom_mesh(
                        bar,
                        solid_box_asset([0.0; 3], [0.4, 0.1, 0.1], vec![all_iface("all")], 0.05),
                        ElemShape::Tet4,
                        0.05,
                        0.05,
                        1.3,
                    );
                    let j = b.add("bushing", "Bush", 400.0, 0.0, &[]);
                    b.con(j, "A", bar, "all");
                })
            },
        ),
        r("ANCF hexahedron geometry warning", false, "ANCF hexahedra assume brick-shaped elements: use a box geometry", || {
            plus("fe_solid", &[("element", ch("Hexa ANCF 3813_9"))])
        }),
        r(
            "ANCF shell geometry warning",
            false,
            "ANCF shells assume rectangular elements: best with a single rectangle geometry",
            || plus("fe_shell", &[("element", ch("ANCF shell 3443 (4-node)"))]),
        ),
        r(
            "wheeled vehicle Shafts brakes with direct solver",
            false,
            "Shafts brakes: with the direct solvers and ADMM that wheeled vehicles use",
            || plus("vehicle_wheeled", &[("brake", ch("Shafts"))]),
        ),
        // ------------------------------------------------------------------------------------ generic checks
        r("unknown kind", true, "unknown component type", || {
            with(|b| {
                b.p.components[0].kind = "no_such_kind".into();
            })
        }),
        r("duplicate name", true, "duplicate component name (result channels are identified by name)", || {
            with(|b| {
                let x = b.add("body", "X", 200.0, 0.0, &[("mass_mode", ch("Point mass"))]);
                b.p.comp_mut(x).unwrap().name = "A".into();
            })
        }),
        r("no active case", true, "no active case in the Case Setup", || {
            with(|b| {
                b.p.cases.cases[0].active = false;
            })
        }),
        r("undefined case parameter", true, "is used but not defined in the Case Setup", || {
            with(|b| {
                b.p.set(1, "mass", Value::Param("m_undefined".into()));
            })
        }),
        r("empty model", true, "the model is empty: add components", || B::new("empty", "").p),
        r("connection to itself", true, "a component is connected to itself: delete it", || {
            with(|b| {
                let c = b.add("th_conduction", "X", 200.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
                b.con(c, "a", c, "b");
            })
        }),
        r("duplicate connection", false, "duplicate of an earlier connection", || {
            with(|b| {
                let m = b.add("th_mass", "M", 200.0, 0.0, &[]);
                let s = b.add("th_temperature", "S", 400.0, 0.0, &[("T", fc(300.0))]);
                b.con(m, "node", s, "node");
                let dup = b.p.connections[0].clone();
                b.p.connections.push(dup);
            })
        }),
        r(
            "domains differ",
            true,
            "only interfaces of the same domain connect (delete it, and use a bridging component such as shaft_body between a shaft and a 3D body)",
            || {
                with(|b| {
                    let m = b.add("th_mass", "M", 200.0, 0.0, &[]);
                    let res = b.add("el_resistor", "R", 400.0, 0.0, &[]);
                    b.con(m, "node", res, "p");
                })
            },
        ),
        r("missing interface", true, "an interface does not exist on its component", || {
            with(|b| {
                let m = b.add("th_mass", "M", 200.0, 0.0, &[]);
                let s = b.add("th_temperature", "S", 400.0, 0.0, &[("T", fc(300.0))]);
                b.con(m, "nope", s, "node");
            })
        }),
        r(
            "unconnected boundary condition",
            true,
            "is not connected: boundary conditions act on the object they are wired to",
            || plus("force", &[]),
        ),
        r(
            "joint with both sides free",
            true,
            "both sides are unconnected (ground to ground): connect at least one side to a part",
            || plus("clearance_joint", &[]),
        ),
        // ------------------------------------------------------------------------------------ Run Setup
        r("end time", true, "end time must be positive", || with(|b| b.p.study.t_end = 0.0)),
        r("time step", true, "(negative, zero and smaller values are not allowed)", || with(|b| b.p.study.dt = 0.0)),
        r("output interval zero", true, "Run Setup: output interval must be at least", || {
            with(|b| b.p.study.out_dt = 0.0)
        }),
        r("output interval below step", false, "output interval is smaller than the time step", || {
            with(|b| {
                b.p.study.dt = 0.01;
                b.p.study.out_dt = 0.005;
            })
        }),
        r("fewer than three frames", false, "produces fewer than 3 frames across the run", || {
            with(|b| {
                b.p.study.t_end = 1.0;
                b.p.study.dt = 0.01;
                b.p.study.out_dt = 0.8;
            })
        }),
        r("negative per-physics step", true, "time step must be >= 0 (0 = use Study time step)", || {
            with(|b| b.p.study.substeps.thermal_dt = -1.0)
        }),
        r("per-physics step beyond the end time", false, "exceeds End time", || {
            with(|b| {
                b.p.study.t_end = 1.0;
                b.p.study.substeps.gas_dt = 10.0;
            })
        }),
        r("zero gravity with gravity-driven component", false, "this model contains gravity-driven components", || {
            with(|b| {
                b.add("granular", "X", 200.0, 0.0, &[]);
                b.p.study.gravity = [0.0; 3];
            })
        }),
        r("DC sweep with one step", true, "DC Sweep: number of steps must be at least 2", || {
            with(|b| {
                b.p.study.kind = StudyKind::DcSweep;
                b.p.study.dc_sweep.steps = 1;
            })
        }),
        r("DC sweep logarithmic from zero", true, "logarithmic sweep requires positive start and stop values", || {
            with(|b| {
                b.p.study.kind = StudyKind::DcSweep;
                b.p.study.dc_sweep.log = true;
                b.p.study.dc_sweep.start = 0.0;
                b.p.study.dc_sweep.stop = 1.0;
            })
        }),
        r("DC sweep of zero span", false, "start and stop values are equal (zero sweep span)", || {
            with(|b| {
                b.p.study.kind = StudyKind::DcSweep;
                b.p.study.dc_sweep.start = 1.0;
                b.p.study.dc_sweep.stop = 1.0;
            })
        }),
        r("modal study without modes", true, "number of modes must be ≥ 1", || {
            with(|b| {
                b.p.study.kind = StudyKind::Modal;
                b.p.study.n_modes = 0;
            })
        }),
        r("arc length final load factor", true, "the final load factor must be a finite, nonzero number", || {
            with(|b| {
                b.p.study.kind = StudyKind::Static;
                b.p.study.static_continuation = StaticContinuation::ArcLength;
                b.p.study.arc_lambda_end = 0.0;
            })
        }),
        r("arc length first increment", true, "the first load-factor increment must be positive", || {
            with(|b| {
                b.p.study.kind = StudyKind::Static;
                b.p.study.static_continuation = StaticContinuation::ArcLength;
                b.p.study.arc_dlambda = 0.0;
            })
        }),
        r("arc length steps", true, "the maximum number of steps must be at least 1", || {
            with(|b| {
                b.p.study.kind = StudyKind::Static;
                b.p.study.static_continuation = StaticContinuation::ArcLength;
                b.p.study.arc_steps = 0;
            })
        }),
        r("arc length with a heat network", false, "circuit and heat network components are not coupled", || {
            with(|b| {
                b.add("th_mass", "X", 200.0, 0.0, &[]);
                b.p.study.kind = StudyKind::Static;
                b.p.study.static_continuation = StaticContinuation::ArcLength;
            })
        }),
        r("checkpoint with a blank name", false, "the file name is blank, no checkpoint is written", || {
            with(|b| b.p.study.save_checkpoint_file = " ".into())
        }),
        r(
            "checkpoint with a foreign extension",
            false,
            "does not end in .omps, the extension of state checkpoints",
            || {
                with(|b| {
                    b.p.study.save_checkpoint_file =
                        std::env::temp_dir().join("omp_rule_matrix_state.txt").display().to_string()
                })
            },
        ),
        r("restart file missing", true, "does not exist (the run would fail to load it)", || {
            with(|b| {
                b.p.study.restart_file = std::env::temp_dir().join("omp_rule_matrix_missing.omps").display().to_string()
            })
        }),
        r(
            "periodic stop outside Transient",
            false,
            "periodic steady-state stop only acts in the Transient study",
            || {
                with(|b| {
                    b.p.study.kind = StudyKind::Modal;
                    b.p.study.auto_stop_periodic = true;
                })
            },
        ),
        r("periodic stop without period", false, "the cycle period is not > 0: the stop stays off", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = 0.0;
            })
        }),
        r("periodic period below the step", true, "the cycle period is shorter than the time step", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = 0.0005;
            })
        }),
        r("periodic period not a whole number of steps", false, "not a whole number of time steps", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = 0.0015;
            })
        }),
        r("periodic tolerance 150 %", false, "accepts any run as periodic", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = 0.5;
                b.p.study.periodic_tol = 1.5;
            })
        }),
        r("periodic minimum cycles", false, "at least 2 cycles are always compared", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = 0.5;
                b.p.study.periodic_min_cycles = 1;
            })
        }),
        r("periodic end time too short", false, "the end time is shorter than periodic_min_cycles cycles", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = 1.0;
                b.p.study.t_end = 1.5;
            })
        }),
        r("lumping stiffness coefficient", false, "is not positive, the default 1000 is used", || {
            with(|b| {
                b.p.study.explicit_lumping = true;
                b.p.study.integrator = Integrator::Leapfrog;
                b.p.study.explicit_ck = 0.0;
            })
        }),
        r("lumping damping coefficient", false, "is negative, 0 is used", || {
            with(|b| {
                b.p.study.explicit_lumping = true;
                b.p.study.integrator = Integrator::Leapfrog;
                b.p.study.explicit_cr = -1.0;
            })
        }),
        // ------------------------------------------------------------------------------------ solver and contact
        r(
            "stiff contact with an iterative solver",
            true,
            "stiff (implicit) SMC contact adds contact stiffness/damping blocks (KRM)",
            || {
                with(|b| {
                    b.p.study.stiff_contact = true;
                    b.p.study.solver = Some(LinearSolver::Apgd);
                })
            },
        ),
        r("complementarity contact with a direct solver", true, "NSC contact is a complementarity problem", || {
            with(|b| {
                b.add("floor", "Floor", 200.0, 0.0, &[]);
                b.add("body", "Ball", 400.0, 0.0, &[("mass_mode", ch("Point mass")), ("collide", Value::Bool(true))]);
                b.p.study.contact_method = ContactMethod::Nsc;
            })
        }),
        r(
            "feeder with smooth contact",
            true,
            "ChFeeder works with NSC contact only: select NSC in the Run Setup",
            || plus("feeder", &[]),
        ),
        r("FE part with an iterative solver", true, "ChSolverBB / APGD / PSOR handle rigid systems only", || {
            with(|b| {
                b.add("fe_shell", "X", 200.0, 0.0, &[]);
                b.p.study.solver = Some(LinearSolver::BarzilaiBorwein);
            })
        }),
        r(
            "vehicle with SparseLU",
            true,
            "Chrono::Vehicle models contain redundant constraints: use the SparseQR solver",
            || {
                with(|b| {
                    b.add("vehicle_wheeled", "X", 200.0, 0.0, &[]);
                    b.p.study.solver = Some(LinearSolver::SparseLU);
                })
            },
        ),
        r("clutch with a direct solver", false, "direct solvers treat clutch / brake friction limits as rigid", || {
            plus("clutch", &[])
        }),
        r(
            "clearance joint with a direct solver",
            true,
            "the clearance joint is a one-sided contact constraint",
            || plus("clearance_joint", &[]),
        ),
        // ------------------------------------------------------------------------------------ component data
        r("negative rolling friction", true, "must be ≥ 0 (a length in m; 0 switches it off)", || {
            plus("floor", &[("rolling_friction", n(-1.0))])
        }),
        r("capsule radius", true, "radius must be positive", || {
            plus("body", &[("mass_mode", ch("Point mass")), ("shape", ch("Capsule")), ("radius", n(0.0))])
        }),
        r("cone height", true, "Cone height must be positive", || {
            plus("body", &[("mass_mode", ch("Point mass")), ("shape", ch("Cone")), ("height", n(0.0))])
        }),
        r(
            "density mass mode without geometry",
            true,
            "requires a bound 3D Geometry Asset (or choose 'Point mass' / 'Given mass and inertia')",
            || {
                with(|b| {
                    b.p.set(1, "mass_mode", ch("From density"));
                })
            },
        ),
        r(
            "unsupported body in a static study",
            true,
            "is unconstrained: a static analysis needs every body to be supported",
            || with(|b| b.p.study.kind = StudyKind::Static),
        ),
        r("heightfield extents", true, "heightfield extents lx and ly must be positive", || {
            plus("heightfield", &[("lx", n(0.0))])
        }),
        r("FE Poisson ratio", true, "Poisson ratio must be in [0, 0.5)", || plus("fe_solid", &[("nu", n(0.7))])),
        r("FE density", true, "'rho' must be positive", || plus("fe_solid", &[("rho", n(0.0))])),
        r("contact on a thermal FE part", true, "contact needs a deforming part", || {
            plus("fe_solid", &[("physics", ch("Thermal (multiphysics)")), ("contact", ch("Node cloud"))])
        }),
        r("segment contact on a shell", true, "segment contact is for beams and cables (FE Line Part)", || {
            plus("fe_shell", &[("contact", ch("Segments (beams, cables)"))])
        }),
        r(
            "housing wired to an FE part",
            true,
            "the housing interface must be wired to a rigid body, not to the FE part",
            || {
                with(|b| {
                    let g = b.add("gearbox", "G", 200.0, 0.0, &[]);
                    let fe = b.add("fe_solid", "Part", 400.0, 0.0, &[]);
                    b.con(g, "housing", fe, "x");
                })
            },
        ),
        r(
            "state-based peridynamic material with a critical stretch",
            false,
            "ignores the critical bond stretch: its bonds never break",
            || {
                plus(
                    "peri_solid",
                    &[
                        ("material", ch("Linear elastic state-based (ChMatterPeriLinearElastic)")),
                        ("max_stretch", n(1.2)),
                    ],
                )
            },
        ),
        r("body mass", true, "mass must be positive", || with(|b| b.p.set(1, "mass", n(0.0)))),
        r("capsule height", true, "Capsule height cannot be negative", || {
            plus("body", &[("mass_mode", ch("Point mass")), ("shape", ch("Capsule")), ("height", n(-1.0))])
        }),
        r("body density", true, "density must be positive", || {
            with(|b| {
                b.p.set(1, "mass_mode", ch("From density"));
                b.p.set(1, "density", n(0.0));
            })
        }),
        r(
            "heightfield CSV grid without a file",
            true,
            "heightfield preset 'CSV Grid' requires a CSV file path",
            || plus("heightfield", &[("preset", ch("CSV Grid"))]),
        ),
        r("heightfield grid samples", true, "heightfield grid samples nx and ny must be at least 2", || {
            plus("heightfield", &[("nx", i(1))])
        }),
        r("heightfield wavelength", true, "wavelength must be positive", || {
            plus("heightfield", &[("preset", ch("Sinusoidal")), ("wavelength", n(0.0))])
        }),
        r("heightfield swept radius", true, "collision swept radius cannot be negative", || {
            plus("heightfield", &[("swept_radius", n(-1.0))])
        }),
        r("movable heightfield mass", true, "movable heightfield mass must be positive", || {
            plus("heightfield", &[("fixed", Value::Bool(false)), ("mass", n(0.0))])
        }),
        r("FE unknown element", true, "unknown element type", || plus("fe_solid", &[("element", ch("Nonsense"))])),
        r(
            "FE multiphysics part with segment contact",
            true,
            "multiphysics parts support surface or node-cloud contact",
            || {
                plus(
                    "fe_solid",
                    &[("physics", ch("Thermal (multiphysics)")), ("contact", ch("Segments (beams, cables)"))],
                )
            },
        ),
        r("FE reduced part with contact", true, "contact is not available on modally reduced parts", || {
            plus("fe_solid", &[("contact", ch("Node cloud")), ("reduce", Value::Bool(true))])
        }),
        r("FE contact thickness", true, "sphere-swept thickness must be ≥ 0", || {
            plus("fe_solid", &[("contact", ch("Node cloud")), ("contact_radius", n(-1.0))])
        }),
        r("plasticity without yield stress", true, "plasticity needs a positive yield stress (cohesion)", || {
            plus("fe_solid", &dp(&[("yield", n(0.0))]))
        }),
        r("Drucker-Prager friction angle", true, "Drucker-Prager friction angle must be in [0°, 90°)", || {
            plus("fe_solid", &dp(&[("friction_angle", n(95.0))]))
        }),
        r(
            "Drucker-Prager compression match",
            true,
            "Drucker-Prager 'Compression' match needs tan(friction angle) < 3",
            || plus("fe_solid", &dp(&[("friction_angle", n(75.0)), ("dp_match", ch("Compression"))])),
        ),
        r("Drucker-Prager dilatancy angle", true, "Drucker-Prager dilatancy angle must be in [0°, 90°)", || {
            plus("fe_solid", &dp(&[("dilatancy", n(95.0))]))
        }),
        r("dilatancy above friction", false, "dilatancy angle larger than the friction angle", || {
            plus("fe_solid", &dp(&[("friction_angle", n(20.0)), ("dilatancy", n(30.0))]))
        }),
        r("cap without friction angle", true, "Drucker-Prager cap needs a friction angle above 0°", || {
            plus("fe_solid", &dp(&[("plasticity", ch("Drucker-Prager cap")), ("friction_angle", n(0.0))]))
        }),
        r("cap ratio", true, "cap ratio β must be ≥ 0", || {
            plus("fe_solid", &dp(&[("plasticity", ch("Drucker-Prager cap")), ("cap_beta", n(-1.0))]))
        }),
        // ------------------------------------------------------------------------------------ vehicles
        r("terrain without a vehicle", true, "is not connected to a vehicle", || plus("vehicle_driver", &[])),
        r("custom vehicle without systems", true, "component on its systems interface", || plus("vehicle_custom", &[])),
        r("two terrains on one vehicle", true, "only one terrain and one driver can be connected", || {
            with(|b| {
                let v = b.add("vehicle_wheeled", "V", 200.0, 0.0, &[]);
                let t1 = b.add("vehicle_terrain", "T1", 400.0, 0.0, &[]);
                let t2 = b.add("vehicle_terrain", "T2", 400.0, 200.0, &[]);
                b.con(t1, "vehicle", v, "systems");
                b.con(t2, "vehicle", v, "systems");
            })
        }),
        r(
            "driver on two vehicles",
            true,
            "is connected to more than one vehicle: use a separate component per vehicle",
            || {
                with(|b| {
                    let v1 = b.add("vehicle_wheeled", "V1", 200.0, 0.0, &[]);
                    let v2 = b.add("vehicle_wheeled", "V2", 200.0, 200.0, &[]);
                    let d = b.add("vehicle_driver", "D", 400.0, 0.0, &[]);
                    b.con(d, "vehicle", v1, "systems");
                    b.con(d, "vehicle", v2, "systems");
                })
            },
        ),
        r(
            "deformable tires with the linearized integrator",
            false,
            "deformable (FEA) tires lose their wheel spin with the linearized Euler integrator",
            || plus("vehicle_wheeled", &[("tire", ch("ANCF shell"))]),
        ),
        r("deformable tires with a long step", false, "deformable (FEA) tires: use dt ≤ 5e-4 s", || {
            plus("vehicle_wheeled", &[("tire", ch("ANCF shell"))])
        }),
        r(
            "tracked vehicle with a direct solver",
            false,
            "tracked vehicles: use the Barzilai-Borwein solver (Run Setup)",
            || plus("vehicle_tracked", &[]),
        ),
        r("tracked vehicle with a long step", false, "tracked vehicle with SMC contact needs dt ≤ 5e-4 s", || {
            plus("vehicle_tracked", &[])
        }),
        r(
            "vehicle with complementarity contact",
            false,
            "Chrono::Vehicle models are tuned for SMC contact in this application",
            || {
                with(|b| {
                    b.add("vehicle_wheeled", "X", 200.0, 0.0, &[]);
                    b.p.study.contact_method = ContactMethod::Nsc;
                    b.p.study.solver = Some(LinearSolver::Psor);
                })
            },
        ),
        // ------------------------------------------------------------------------------------ acoustics
        r("acoustic speed of sound", true, "acoustic speed of sound c must be > 0", || {
            plus("ac_domain", &[("c", n(0.0))])
        }),
        r("acoustic density", true, "acoustic fluid density rho must be > 0", || {
            plus("ac_domain", &[("rho", n(-1.0))])
        }),
        r("acoustic wall without a domain", true, "is not wired to an Acoustic Fluid Domain", || plus("ac_wall", &[])),
        r("acoustic model without a domain", true, "wire the model interface to an Acoustic Fluid Domain", || {
            plus("wbm_acoustics", &[("mode", ch("Acoustic model built on the map"))])
        }),
        // ------------------------------------------------------------------------------------ frequency domain
        r(
            "frequency range invalid",
            true,
            "frequency-domain study: the frequency range must satisfy 0 < f_min ≤ f_max: set a positive start frequency f_min with f_min ≤ f_max in Run Setup",
            || {
                with(|b| {
                    b.p.study.kind = StudyKind::Frequency;
                    b.p.study.f_min = 0.0;
                    b.p.study.f_max = 100.0;
                })
            },
        ),
        r(
            "frequency points zero",
            true,
            "frequency-domain study: number of frequency points must be ≥ 1: set 'Number of frequencies' to at least 1 in Run Setup",
            || {
                with(|b| {
                    b.p.study.kind = StudyKind::Frequency;
                    b.p.study.f_min = 1.0;
                    b.p.study.f_max = 100.0;
                    b.p.study.n_freq = 0;
                })
            },
        ),
        r(
            "frequency limits equal",
            false,
            "all points evaluate the same frequency): set f_max > f_min for a sweep, or set 'Number of frequencies' to 1",
            || {
                with(|b| {
                    b.p.study.kind = StudyKind::Frequency;
                    b.p.study.f_min = 10.0;
                    b.p.study.f_max = 10.0;
                    b.p.study.n_freq = 5;
                })
            },
        ),
        // ------------------------------------------------------------------------------------ optimization and Monte Carlo
        r("optimization without variables", true, "optimization: at least one design variable is required", || {
            with(|b| b.p.opt = Some(omp::opt::schema::OptSetup::default()))
        }),
        r("optimization without objectives", true, "optimization: at least one objective is required", || {
            with(|b| b.p.opt = Some(omp::opt::schema::OptSetup::default()))
        }),
        r(
            "optimization unused design variable",
            false,
            "is not referenced in any component attribute, geometry expression, or KPI expression (varying it will have no effect)",
            || {
                with(|b| {
                    use omp::opt::schema::{DesignVar, Objective, OptGoal, OptSetup, VarKind};
                    b.p.opt = Some(OptSetup {
                        vars: vec![DesignVar {
                            param: "unused_p".into(),
                            kind: VarKind::Continuous { lo: 1.0, hi: 2.0, log_scale: false },
                            unit: String::new(),
                            initial: None,
                        }],
                        objectives: vec![Objective {
                            name: "J".into(),
                            expr: "final(\"A.position x\")".into(),
                            goal: OptGoal::Minimize,
                            weight: 1.0,
                            unit: String::new(),
                        }],
                        constraints: vec![],
                        settings: Default::default(),
                    });
                })
            },
        ),
        r("optimization objective unknown component", true, ": references unknown component", || {
            with(|b| {
                use omp::opt::schema::{DesignVar, Objective, OptGoal, OptSetup, VarKind};
                b.p.opt = Some(OptSetup {
                    vars: vec![DesignVar {
                        param: "p".into(),
                        kind: VarKind::Continuous { lo: 1.0, hi: 2.0, log_scale: false },
                        unit: String::new(),
                        initial: None,
                    }],
                    objectives: vec![Objective {
                        name: "J".into(),
                        expr: "final(\"MissingComp.position x\")".into(),
                        goal: OptGoal::Minimize,
                        weight: 1.0,
                        unit: String::new(),
                    }],
                    constraints: vec![],
                    settings: Default::default(),
                });
            })
        }),
        r("optimization constraint unknown component", true, ": references unknown component", || {
            with(|b| {
                use omp::opt::schema::{CmpOp, Constraint, DesignVar, Objective, OptGoal, OptSetup, VarKind};
                b.p.opt = Some(OptSetup {
                    vars: vec![DesignVar {
                        param: "p".into(),
                        kind: VarKind::Continuous { lo: 1.0, hi: 2.0, log_scale: false },
                        unit: String::new(),
                        initial: None,
                    }],
                    objectives: vec![Objective {
                        name: "J".into(),
                        expr: "final(\"A.position x\")".into(),
                        goal: OptGoal::Minimize,
                        weight: 1.0,
                        unit: String::new(),
                    }],
                    constraints: vec![Constraint {
                        name: "G".into(),
                        expr: "max(\"MissingComp.position x\")".into(),
                        op: CmpOp::Le,
                        limit: 1.0,
                        tol: 0.0,
                    }],
                    settings: Default::default(),
                });
            })
        }),
        r(
            "Monte Carlo without outputs",
            true,
            "Monte Carlo: at least one output KPI or constraint is required",
            || with(|b| b.p.mc = Some(omp::opt::schema::McSetup::default())),
        ),
        r(
            "Monte Carlo unused uncertain variable",
            false,
            "is not referenced in any component attribute, geometry expression, or KPI expression (varying it will have no effect)",
            || {
                with(|b| {
                    use omp::opt::schema::{Distribution, McOutputSpec, McSetup, UncertainVar};
                    b.p.mc = Some(McSetup {
                        vars: vec![UncertainVar {
                            param: "unused_u".into(),
                            unit: String::new(),
                            dist: Distribution::Uniform { lo: 1.0, hi: 2.0 },
                        }],
                        outputs: vec![McOutputSpec {
                            name: "Y".into(),
                            expr: "final(\"A.position x\")".into(),
                            unit: String::new(),
                            lsl: None,
                            usl: None,
                        }],
                        ..Default::default()
                    });
                })
            },
        ),
        r("Monte Carlo output unknown component", true, ": references unknown component", || {
            with(|b| {
                use omp::opt::schema::{Distribution, McOutputSpec, McSetup, UncertainVar};
                b.p.mc = Some(McSetup {
                    vars: vec![UncertainVar {
                        param: "u".into(),
                        unit: String::new(),
                        dist: Distribution::Uniform { lo: 1.0, hi: 2.0 },
                    }],
                    outputs: vec![McOutputSpec {
                        name: "Y".into(),
                        expr: "final(\"MissingComp.position x\")".into(),
                        unit: String::new(),
                        lsl: None,
                        usl: None,
                    }],
                    ..Default::default()
                });
            })
        }),
        r(
            "Monte Carlo tracked channel unknown component",
            false,
            "(update or remove it from tracked_channels)",
            || {
                with(|b| {
                    use omp::opt::schema::{Distribution, McOutputSpec, McSettings, McSetup, UncertainVar};
                    b.p.mc = Some(McSetup {
                        vars: vec![UncertainVar {
                            param: "u".into(),
                            unit: String::new(),
                            dist: Distribution::Uniform { lo: 1.0, hi: 2.0 },
                        }],
                        outputs: vec![McOutputSpec {
                            name: "Y".into(),
                            expr: "final(\"A.position x\")".into(),
                            unit: String::new(),
                            lsl: None,
                            usl: None,
                        }],
                        settings: McSettings {
                            tracked_channels: vec!["MissingComp.position x".into()],
                            ..Default::default()
                        },
                        ..Default::default()
                    });
                })
            },
        ),
        r("Newmark gamma out of range", true, "Run Setup: Newmark gamma must be in [0.5, 1.0]", || {
            with(|b| {
                b.p.study.integrator = Integrator::Newmark;
                b.p.study.newmark_gamma = Some(0.2);
            })
        }),
        r("Newmark beta out of range", true, "Run Setup: Newmark beta must be in [0.0, 1.0]", || {
            with(|b| {
                b.p.study.integrator = Integrator::Newmark;
                b.p.study.newmark_beta = Some(-0.1);
            })
        }),
        r("ANCF cable in linear static study", false, "ANCF cables lack transverse geometric stiffness", || {
            with(|b| {
                let beam = b.add("fe_line", "Beam", 0.0, 0.0, &[("element", Value::Choice("ANCF cable".into()))]);
                let fs = b.add("fixed_support", "Fix", 100.0, 0.0, &[]);
                b.con(beam, "a", fs, "target");
                b.p.study.kind = StudyKind::Static;
                b.p.study.static_nonlinear = false;
            })
        }),
        r("point_probe unconnected", true, "is not connected: wire its 'at' interface", || {
            with(|b| {
                b.add("point_probe", "P", 0.0, 0.0, &[]);
            })
        }),
        r("relative_probe unconnected", true, "both interfaces (A, B) must be wired", || {
            with(|b| {
                b.add("relative_probe", "R", 0.0, 0.0, &[]);
            })
        }),
        r("wbm_acoustics missing file", true, "choose a WBM model file", || {
            with(|b| {
                b.add("wbm_acoustics", "W", 0.0, 0.0, &[("mode", Value::Choice("Model file".into()))]);
            })
        }),
        r("fe_rbe2 unconnected interface", true, "a face of an FE part ('nodes') and a rigid body ('ref')", || {
            with(|b| {
                b.add("fe_rbe2", "Rbe", 0.0, 0.0, &[]);
            })
        }),
        r("bolt_pretension unconnected interface", true, "a cut face of an FE solid part", || {
            with(|b| {
                b.add("bolt_pretension", "Bolt", 0.0, 0.0, &[]);
            })
        }),
        r("gear mesh efficiency out of range", true, "mesh efficiency η", || {
            with(|b| {
                b.add("gear", "G", 0.0, 0.0, &[("eta", n(1.2))]);
            })
        }),
        r("elastic_gear mesh stiffness non-positive", true, "mesh stiffness k (", || {
            with(|b| {
                b.add("elastic_gear", "EG", 0.0, 0.0, &[("stiffness_mode", ch("Manual")), ("k", n(0.0))]);
            })
        }),
        r("gear_3d normal mesh stiffness non-positive", true, "normal mesh stiffness k (", || {
            with(|b| {
                b.add(
                    "gear_3d",
                    "G3",
                    0.0,
                    0.0,
                    &[
                        ("mesh_mode", ch("Compliant (elastic teeth)")),
                        ("stiffness_mode", ch("Manual")),
                        ("k", n(0.0)),
                    ],
                );
            })
        }),
        r("gear normal module non-positive", true, "normal module m_n (", || {
            with(|b| {
                b.add("gear", "G", 0.0, 0.0, &[("module_mm", n(0.0))]);
            })
        }),
        r("gear face width non-positive", true, "face width b (", || {
            with(|b| {
                b.add("gear", "G", 0.0, 0.0, &[("face_width_mm", n(0.0))]);
            })
        }),
        r("planetary tooth counts non-positive", true, "planetary sun and ring tooth counts must be positive", || {
            with(|b| {
                b.add("planetary", "P", 0.0, 0.0, &[("teeth_sun", i(0))]);
            })
        }),
        r("planetary n_planets non-positive", true, "number of planets must be at least 1", || {
            with(|b| {
                b.add("planetary", "P", 0.0, 0.0, &[("n_planets", i(0))]);
            })
        }),
        r("bevel gear tooth counts too small", true, "bevel gear tooth counts teeth_a and teeth_b must be >= 6", || {
            with(|b| {
                b.add("gear_3d", "B", 0.0, 0.0, &[("tooth_form", ch("Bevel")), ("teeth_a", i(4))]);
            })
        }),
        r("gear tooth counts too small", true, "gear tooth counts must be >= 6", || {
            with(|b| {
                b.add("gear", "G", 0.0, 0.0, &[("teeth_in", i(4))]);
            })
        }),
        r("gear_3d center distance mismatch warning", false, "adjust body positions or profile shifts", || {
            with(|b| {
                let a = b.add("body", "A", 0.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
                let bb = b.add("body", "B", 100.0, 0.0, &[("pos", v3(0.5, 0.0, 0.0))]);
                let g = b.add("gear_3d", "G", 50.0, 0.0, &[("module_mm", n(5.0)), ("teeth_a", i(20)), ("teeth_b", i(40))]);
                b.con(g, "A", a, "frame");
                b.con(g, "B", bb, "frame");
            })
        }),
        r("psd study without mechanical model", true, "Random Vibration (PSD): requires a mechanical or structural model", || {
            let mut b = B::new("psd no mech", "");
            b.add("el_resistor", "R", 0.0, 0.0, &[]);
            b.p.study.kind = StudyKind::RandomVibration;
            b.p
        }),
        r("psd frequency bounds invalid", true, "Random Vibration (PSD): frequency bounds must satisfy", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_f_min = 100.0;
                b.p.study.psd_f_max = 10.0;
            })
        }),
        r("psd n_freqs zero", true, "Random Vibration (PSD): baseline grid count psd_n_freqs must be", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_n_freqs = 0;
            })
        }),
        r("psd n_freqs coarse warning", false, "is coarse (resonant peaks are refined automatically", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_f_min = 10.0;
                b.p.study.psd_f_max = 100.0;
                b.p.study.psd_n_freqs = 5;
            })
        }),
        r("psd damping non-finite", true, "Random Vibration (PSD): modal damping ratio psd_damping must be finite", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_damping = f64::NAN;
            })
        }),
        r("psd damping non-positive", true, "Random Vibration (PSD): modal damping ratio psd_damping must be positive", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_damping = 0.0;
                b.p.study.damped_modal = false;
            })
        }),
        r("psd damping overdamped warning", false, "≥ 1 is overdamped (typical structural damping", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_damping = 1.5;
            })
        }),
        r("psd axis zero", true, "Random Vibration (PSD): excitation axis vector psd_axis must be finite and non-zero", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_axis = [0.0, 0.0, 0.0];
            })
        }),
        r("psd empty input curve", true, "Random Vibration (PSD): ", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_points.clear();
            })
        }),
        r("psd bounds outside table warning", false, "extend outside input PSD breakpoints", || {
            with(|b| {
                b.p.study.kind = StudyKind::RandomVibration;
                b.p.study.psd_f_min = 5.0;
                b.p.study.psd_f_max = 500.0;
                b.p.study.psd_points = vec![[20.0, 1.0], [200.0, 1.0]];
            })
        }),
        r("psd imposed motion warning", false, "imposed motions are held at their initial state in Random Vibration (PSD)", || {
            with(|b| {
                b.add("prescribed_motion", "M", 100.0, 0.0, &[]);
                b.p.study.kind = StudyKind::RandomVibration;
            })
        }),
        r("psd contact warning", false, "contact is not included in linear modal Random Vibration (PSD)", || {
            with(|b| {
                b.add("floor", "Fl", 100.0, 0.0, &[]);
                b.p.study.kind = StudyKind::RandomVibration;
            })
        }),
        r("psd peridynamics warning", false, "peridynamic matter is not included in modal Random Vibration (PSD)", || {
            with(|b| {
                b.add("peri_solid", "Ps", 100.0, 0.0, &[]);
                b.p.study.kind = StudyKind::RandomVibration;
            })
        }),
        r("psd vehicle warning", false, "vehicles (tires, terrain contact, drivers) are not linearized in Random Vibration (PSD)", || {
            with(|b| {
                b.add("vehicle_wheeled", "Car", 100.0, 0.0, &[]);
                b.p.study.kind = StudyKind::RandomVibration;
            })
        }),
        r("disconnected physics groups warning", false, "disconnected physics groups", || {
            let mut b = B::new("disconnected", "");
            let tm = b.add("th_mass", "M1", 0.0, 0.0, &[]);
            let ta = b.add("th_ambient", "Amb", 0.0, 100.0, &[]);
            let tc = b.add("th_conduction", "Cond", 100.0, 50.0, &[]);
            b.con(tm, "heat", tc, "a");
            b.con(tc, "b", ta, "heat");
            let r1 = b.add("el_resistor", "R1", 300.0, 0.0, &[]);
            let v1 = b.add("el_vsource", "V1", 400.0, 0.0, &[]);
            let g1 = b.add("el_ground", "G1", 350.0, 100.0, &[]);
            b.con(v1, "p", r1, "p");
            b.con(r1, "n", g1, "p");
            b.con(v1, "n", g1, "p");
            b.p
        }),
        r("composite shell von Mises warning", false, "the 3D shell von Mises contour shows homogeneous section-equivalent stress", || {
            with(|b| {
                b.add(
                    "fe_shell",
                    "Plate",
                    100.0,
                    0.0,
                    &[
                        ("element", Value::Choice("Reissner shell (4-node)".into())),
                        ("layup", Value::Text("Carbon/Epoxy 0.2 mm 0\nCarbon/Epoxy 0.2 mm 90".into())),
                    ],
                );
            })
        }),
        r("electrode mech without electro_force warning", false, "electrode 'mech' interface is wired, but 'electro_force' is disabled", || {
            with(|b| {
                let es = b.add(
                    "fe_solid",
                    "Dielec",
                    100.0,
                    0.0,
                    &[
                        ("physics", Value::Choice("Scalar field: electrostatics".into())),
                        ("electro_force", Value::Bool(false)),
                    ],
                );
                b.set_fe(
                    es,
                    FePart {
                        dim: PartDim::Solid,
                        features: vec![u(Shape::Box { center: [0.0; 3], size: [0.1; 3], rot: [0.0; 3] })],
                        plane: Plane::default(),
                        areas: vec![plane_area("top", [0.0, 0.0, 0.05], [0.0, 0.0, 1.0])],
                    },
                );
                let vbc = b.add("voltage_bc", "Elec", 200.0, 0.0, &[]);
                b.con(vbc, "surface", es, "top");
                b.con(vbc, "mech", 1, "frame");
            })
        }),
        r("unresolved_persistent_face_name", true, "no longer exists after CAD rebuild", || {
            with(|b| {
                use omp::geom::{
                    GeomDim, GeomEntityKind, GeomInterfaceDef, GeomSelector, GeometryAsset,
                };
                let asset = GeometryAsset {
                    id: 1,
                    name: "Part".into(),
                    dim: GeomDim::D3,
                    persistent_face_names: vec!["F1:existing".into()],
                    interfaces: vec![GeomInterfaceDef {
                        name: "top_load".into(),
                        entity_kind: GeomEntityKind::Face,
                        selectors: vec![GeomSelector::FaceName {
                            name: "F99:missing_face".into(),
                            body: None,
                            hint_point: Some([0.0, 0.0, 0.05]),
                        }],
                        surface_only: true,
                        frame_axis: None,
                        default_domain: None,
                    }],
                    ..GeometryAsset::default()
                };
                b.p.geometries.push(asset);
            })
        }),
        // ------------------------------------------------------------------------- optimization setup
        r("optimization design variable without a name", true, "optimization design variable #", || {
            opt_with(|o| o.vars[0].param = String::new())
        }),
        r("optimization continuous bounds with lo >= hi", true, "continuous bounds must satisfy lo < hi", || {
            opt_with(|o| o.vars[0].kind = sch::VarKind::Continuous { lo: 2.0, hi: 1.0, log_scale: false })
        }),
        r("optimization initial value not finite", true, ": initial value must be finite", || {
            opt_with(|o| o.vars[0].initial = Some(f64::NAN))
        }),
        r("optimization continuous initial value outside the bounds", false, "is outside [", || {
            opt_with(|o| o.vars[0].initial = Some(5.0))
        }),
        r("optimization integer initial value outside the bounds", false, "is outside [", || {
            opt_with(|o| {
                o.vars[0].kind = sch::VarKind::Integer { lo: 1, hi: 5 };
                o.vars[0].initial = Some(9.0);
            })
        }),
        r("optimization integer bounds with lo >= hi", true, "integer bounds must satisfy lo < hi", || {
            opt_with(|o| o.vars[0].kind = sch::VarKind::Integer { lo: 3, hi: 3 })
        }),
        r("optimization empty discrete value list", true, "discrete value list must not be empty", || {
            opt_with(|o| o.vars[0].kind = sch::VarKind::Discrete(vec![]))
        }),
        r("optimization discrete value not finite", true, "discrete values must all be finite", || {
            opt_with(|o| o.vars[0].kind = sch::VarKind::Discrete(vec![1.0, f64::NAN]))
        }),
        r("optimization objective that does not parse", true, "optimization objective ", || {
            opt_with(|o| o.objectives[0].expr = String::new())
        }),
        r("optimization objective with a negative weight", true, "weight must be finite and >= 0", || {
            opt_with(|o| o.objectives[0].weight = -1.0)
        }),
        r("optimization objective with a target that is not finite", true, "target value must be finite", || {
            opt_with(|o| o.objectives[0].goal = sch::OptGoal::Target(f64::NAN))
        }),
        r("optimization constraint that does not parse", true, "optimization constraint ", || {
            opt_with(|o| o.constraints.push(limit_on("")))
        }),
        r("optimization constraint limit not finite", true, ": limit must be finite", || {
            opt_with(|o| {
                let mut c = limit_on("final(\"A.position x\")");
                c.limit = f64::NAN;
                o.constraints.push(c);
            })
        }),
        r("optimization constraint with a negative tolerance", true, ": tolerance must be finite and >= 0", || {
            opt_with(|o| {
                let mut c = limit_on("final(\"A.position x\")");
                c.tol = -1.0;
                o.constraints.push(c);
            })
        }),
        r(
            "optimization equality constraint without a tolerance",
            true,
            "equality constraint (Eq) requires tolerance > 0",
            || {
                opt_with(|o| {
                    let mut c = limit_on("final(\"A.position x\")");
                    c.op = sch::CmpOp::Eq;
                    o.constraints.push(c);
                })
            },
        ),
        r("optimization simplex method with too few evaluations", true, "requires max_evals >=", || {
            opt_with(|o| {
                o.settings.method = sch::OptMethod::NelderMead;
                o.settings.max_evals = 1;
            })
        }),
        r("optimization without a wall-clock budget", true, "optimization: max_wall_s must be finite and > 0", || {
            opt_with(|o| o.settings.max_wall_s = 0.0)
        }),
        r(
            "optimization with the ONNX surrogate",
            true,
            "optimization: SurrogateKind::ExternalOnnx is not supported",
            || opt_with(|o| o.settings.surrogate.kind = sch::SurrogateKind::ExternalOnnx),
        ),
        r(
            "optimization RDO weight without Monte Carlo variables",
            false,
            "requires Monte Carlo uncertain variables (p.mc)",
            || opt_with(|o| o.settings.rdo_sigma_weight = 1.0),
        ),
        r(
            "optimization RDO weight with an empty Monte Carlo variable list",
            false,
            "has no Monte Carlo uncertain variables",
            || {
                with(|b| {
                    let mut o = opt_ok();
                    o.settings.rdo_sigma_weight = 1.0;
                    b.p.opt = Some(o);
                    let mut m = mc_ok();
                    m.vars.clear();
                    b.p.mc = Some(m);
                })
            },
        ),
        r(
            "optimization RDO uncertain variable named like a design variable",
            false,
            "shares a name with a design variable",
            || {
                with(|b| {
                    let mut o = opt_ok();
                    o.settings.rdo_sigma_weight = 1.0;
                    b.p.opt = Some(o);
                    let mut m = mc_ok();
                    m.vars[0].param = "p".into();
                    b.p.mc = Some(m);
                })
            },
        ),
        r(
            "optimization unit converted because the case parameter has none",
            false,
            "will be converted to SI because Case Setup parameter '",
            || {
                with(|b| {
                    let mut o = opt_ok();
                    o.vars[0].unit = "mm".into();
                    b.p.opt = Some(o);
                    b.p.cases.params.push(omp::model::CaseParam {
                        name: "p".into(),
                        unit: String::new(),
                        description: String::new(),
                        values: vec![1.0],
                    });
                })
            },
        ),
        // ------------------------------------------------------------------------- Monte Carlo setup
        r("Monte Carlo without uncertain variables", true, "at least one uncertain variable is required", || {
            mc_with(|m| m.vars.clear())
        }),
        r("Monte Carlo uncertain variable without a name", true, "Monte Carlo uncertain variable #", || {
            mc_with(|m| m.vars[0].param = String::new())
        }),
        r("Monte Carlo duplicate uncertain variable", true, "Monte Carlo: duplicate uncertain variable '", || {
            mc_with(|m| {
                let v = m.vars[0].clone();
                m.vars.push(v);
            })
        }),
        r(
            "Monte Carlo normal distribution without a spread",
            true,
            ": Normal requires finite mean and std > 0",
            || mc_dist(sch::Distribution::Normal { mean: 1.0, std: 0.0 }),
        ),
        r(
            "Monte Carlo truncated normal with lo >= hi",
            true,
            ": TruncatedNormal requires finite mean, std > 0, and lo < hi",
            || mc_dist(sch::Distribution::TruncatedNormal { mean: 1.0, std: 0.1, lo: 2.0, hi: 1.0 }),
        ),
        r(
            "Monte Carlo log-normal without a spread",
            true,
            ": LogNormal requires finite mu_ln and sigma_ln > 0",
            || mc_dist(sch::Distribution::LogNormal { mu_ln: 0.0, sigma_ln: 0.0 }),
        ),
        r("Monte Carlo uniform with lo >= hi", true, ": Uniform requires lo < hi", || {
            mc_dist(sch::Distribution::Uniform { lo: 2.0, hi: 1.0 })
        }),
        r(
            "Monte Carlo triangular with the mode outside",
            true,
            ": Triangular requires lo < hi and lo <= mode <= hi",
            || mc_dist(sch::Distribution::Triangular { lo: 1.0, mode: 3.0, hi: 2.0 }),
        ),
        r("Monte Carlo Weibull without a scale", true, ": Weibull requires shape > 0 and scale > 0", || {
            mc_dist(sch::Distribution::Weibull { shape: 2.0, scale: 0.0 })
        }),
        r("Monte Carlo beta without a shape", true, ": Beta requires alpha > 0, beta > 0, and lo < hi", || {
            mc_dist(sch::Distribution::Beta { alpha: 0.0, beta: 1.0, lo: 0.0, hi: 1.0 })
        }),
        r(
            "Monte Carlo empirical distribution without values",
            true,
            ": Empirical distribution values must not be empty",
            || mc_dist(sch::Distribution::Empirical { values: vec![], weights: vec![] }),
        ),
        r("Monte Carlo empirical value not finite", true, ": Empirical values must all be finite", || {
            mc_dist(sch::Distribution::Empirical { values: vec![1.0, f64::NAN], weights: vec![] })
        }),
        r(
            "Monte Carlo empirical weights of the wrong length",
            true,
            ": Empirical weights length must match values length",
            || mc_dist(sch::Distribution::Empirical { values: vec![1.0, 2.0], weights: vec![1.0] }),
        ),
        r(
            "Monte Carlo empirical weights that sum to zero",
            true,
            ": Empirical weights must be finite, non-negative, and sum > 0",
            || mc_dist(sch::Distribution::Empirical { values: vec![1.0, 2.0], weights: vec![0.0, 0.0] }),
        ),
        r("Monte Carlo variable correlated with itself", true, "cannot be correlated with itself", || {
            mc_with(|m| m.correlations.pairs.push(("u".into(), "u".into(), 0.5)))
        }),
        r("Monte Carlo correlation coefficient above one", true, "Monte Carlo correlation (", || {
            mc_with(|m| {
                let mut v = m.vars[0].clone();
                v.param = "w".into();
                m.vars.push(v);
                m.correlations.pairs.push(("u".into(), "w".into(), 1.5));
            })
        }),
        r("Monte Carlo output that does not parse", true, "Monte Carlo output ", || {
            mc_with(|m| m.outputs[0].expr = String::new())
        }),
        r(
            "Monte Carlo output with a specification limit that is not finite",
            true,
            ": specification limits must be finite",
            || mc_with(|m| m.outputs[0].usl = Some(f64::INFINITY)),
        ),
        r("Monte Carlo output with lsl >= usl", true, ") must be less than usl (", || {
            mc_with(|m| {
                m.outputs[0].lsl = Some(2.0);
                m.outputs[0].usl = Some(1.0);
            })
        }),
        r("Monte Carlo constraint that does not parse", true, "Monte Carlo constraint ", || {
            mc_with(|m| m.constraints.push(limit_on("")))
        }),
        r("Monte Carlo constraint limit not finite", true, ": limit must be finite", || {
            mc_with(|m| {
                let mut c = limit_on("final(\"A.position x\")");
                c.limit = f64::NAN;
                m.constraints.push(c);
            })
        }),
        r("Monte Carlo constraint with a negative tolerance", true, ": tolerance must be finite and >= 0", || {
            mc_with(|m| {
                let mut c = limit_on("final(\"A.position x\")");
                c.tol = -1.0;
                m.constraints.push(c);
            })
        }),
        r(
            "Monte Carlo equality constraint without a tolerance",
            true,
            "equality constraint (Eq) requires tolerance > 0",
            || {
                mc_with(|m| {
                    let mut c = limit_on("final(\"A.position x\")");
                    c.op = sch::CmpOp::Eq;
                    m.constraints.push(c);
                })
            },
        ),
        r("Monte Carlo without a wall-clock budget", true, "Monte Carlo: max_wall_s must be finite and > 0", || {
            mc_with(|m| m.settings.max_wall_s = 0.0)
        }),
        r(
            "Monte Carlo with the ONNX surrogate",
            true,
            "Monte Carlo: SurrogateKind::ExternalOnnx is not supported",
            || mc_with(|m| m.settings.surrogate_kind = sch::SurrogateKind::ExternalOnnx),
        ),
        // ------------------------------------------------------------------------- static and explicit integration
        r("static support that leaves one translation free", false, "leave the translation along", || {
            with(|b| {
                b.p.study.kind = StudyKind::Static;
                let s = b.add("fixed_support", "S", -200.0, 0.0, &[("cz", Value::Bool(false))]);
                b.con(s, "to", 1, "frame");
            })
        }),
        r(
            "explicit step above the limit of an FE beam",
            false,
            "is above the estimated explicit stability limit",
            || explicit_with("fe_line", &[], 1.0e-3),
        ),
        r(
            "explicit step limited by the stiffness-proportional damping",
            false,
            "limits the explicit step of this FE part to",
            || explicit_with("fe_line", &[], 1.0e-5),
        ),
        r(
            "explicit step with damping on a part without a step estimate",
            false,
            "lowers the explicit stable step to",
            || explicit_with("fe_line", &[("E", n(0.0))], 1.0e-3),
        ),
        r(
            "explicit coarse step on a thermal FE solid",
            false,
            "is very coarse for FE parts and will likely diverge",
            || explicit_with("fe_solid", &[("physics", ch("Thermal (multiphysics)"))], 0.01),
        ),
        r(
            "explicit coarse step on an FE beam without a step estimate",
            false,
            "is very coarse for FE parts and will likely diverge",
            || explicit_with("fe_line", &[("E", n(0.0)), ("beta", n(0.0))], 0.01),
        ),
        r("explicit step estimate of a Timoshenko beam", false, "beam bending+shear: 2/ω_max", || {
            explicit_with("fe_line", &[("element", ch("Tapered Timoshenko beam"))], 1.0e-3)
        }),
        r(
            "lumping penalty above the explicit limit of the lightest mass",
            false,
            "is above the explicit stability limit 4·m/dt²",
            || {
                with(|b| {
                    b.p.study.integrator = Integrator::Leapfrog;
                    b.p.study.explicit_lumping = true;
                    b.p.study.explicit_ck = 1.0e7;
                    b.p.set(1, "mass", n(1.0));
                    b.fix(1, "frame", -200.0, 0.0);
                })
            },
        ),
        r("lumping penalties on a part without a mass estimate", false, "act as penalties of stiffness ck =", || {
            with(|b| {
                b.p.study.integrator = Integrator::Leapfrog;
                b.p.study.explicit_lumping = true;
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[("physics", ch("Thermal (multiphysics)"))]);
                let s = b.add("fixed_support", "S", -200.0, 0.0, &[("cx", Value::Bool(false))]);
                b.con(s, "to", fe, "face x0");
            })
        }),
        r(
            "lumping with coefficients that are not finite",
            true,
            "the coefficients ck and cr must be finite numbers",
            || {
                with(|b| {
                    b.p.study.explicit_lumping = true;
                    b.p.study.integrator = Integrator::Leapfrog;
                    b.p.study.explicit_ck = f64::NAN;
                })
            },
        ),
        r("lumping with Chrono::Multicore", false, "is not available with Chrono::Multicore", || {
            with(|b| {
                b.p.study.explicit_lumping = true;
                b.p.study.integrator = Integrator::Leapfrog;
                b.p.study.multicore = MulticoreMode::On;
            })
        }),
        // ------------------------------------------------------------------------- locking of the FE elements
        r("ANCF shell 3443 with a Poisson ratio", false, "bending stiffness is overestimated by up to", || {
            plus("fe_shell", &[("element", ch("ANCF shell 3443 (4-node)"))])
        }),
        r("linear solid near incompressibility", false, "use full integration without EAS or B-bar", || {
            plus("fe_solid", &[("nu", n(0.49))])
        }),
        r(
            "linear solid near incompressibility, advice for the elastic element",
            false,
            "(9-parameter EAS on box geometry)",
            || plus("fe_solid", &[("nu", n(0.49))]),
        ),
        r(
            "linear multiphysics solid near incompressibility",
            false,
            "uses mean-dilatation integration against volumetric locking",
            || plus("fe_solid", &[("nu", n(0.49)), ("physics", ch("Thermo-elastic (multiphysics)"))]),
        ),
        r(
            "slender linear solid with two elements through the thickness",
            false,
            "with EAS for boxes), or refine the mesh",
            || slender_solid(&[]),
        ),
        r("slender linear multiphysics solid", false, "refine the mesh (≥ 5–6 elements through thickness)", || {
            slender_solid(&[("physics", ch("Thermo-elastic (multiphysics)"))])
        }),
        // ------------------------------------------------------------------------- solver, contact and excitation steps
        r("loose Newton tolerance", false, "is very loose and terminates iterations early", || {
            with(|b| {
                b.p.study.integrator = Integrator::Hht;
                b.p.study.tol = 0.05;
            })
        }),
        r("fast sliding with NSC contact", false, "convexified friction-cone relaxation", || {
            with(|b| {
                b.p.study.contact_method = ContactMethod::Nsc;
                b.p.set(1, "collide", Value::Bool(true));
                b.p.set(1, "vel", v3(2.0, 0.0, 0.0));
            })
        }),
        r(
            "sine excitation with two steps per cycle",
            false,
            "causing artificial amplitude attenuation, phase lag or aliasing",
            || {
                with(|b| {
                    let fo = b.add(
                        "force",
                        "F",
                        200.0,
                        0.0,
                        &[("fn", f(FnSpec::Sine { amp: 1.0, freq: 500.0, phase: 0.0, offset: 0.0 }))],
                    );
                    b.con(fo, "to", 1, "frame");
                })
            },
        ),
        r(
            "pulse narrower than two steps",
            false,
            "steps across the pulse, so the impulse may be distorted or missed",
            || {
                with(|b| {
                    let fo = b.add(
                        "force",
                        "F",
                        200.0,
                        0.0,
                        &[("fn", f(FnSpec::Pulse { t_on: 0.1, t_off: 0.1015, value: 1.0 }))],
                    );
                    b.con(fo, "to", 1, "frame");
                })
            },
        ),
        r("coarse step for granular particles", false, "is large for DEM / granular particle collisions", || {
            stepped_with("granular", &[], 0.01)
        }),
        r(
            "coarse step for contact between parts",
            false,
            "which can cause interpenetration, tunneling or unphysical bounce",
            || {
                with(|b| {
                    b.p.study.dt = 0.01;
                    b.p.set(1, "collide", Value::Bool(true));
                    b.add("floor", "G", 200.0, 0.0, &[]);
                })
            },
        ),
        r("rotational motor turning more than one radian per step", false, "per mechanics step at |ω| =", || {
            stepped_with("motor_rot", &[("mode", ch("Speed")), ("fn", fc(2000.0))], 1.0e-3)
        }),
        r("fewer than five steps in the run", false, "fewer than 5 time steps cover the transient", || {
            with(|b| b.p.study.t_end = 0.004)
        }),
        r(
            "CFD step longer than twice the output interval",
            false,
            "so fluid fields will appear stepped between CFD exchanges",
            || with(|b| b.p.study.substeps.cfd_dt = 0.1),
        ),
        r("coarse step for a tracked vehicle", false, "is large for a tracked vehicle", || {
            stepped_with("vehicle_tracked", &[], 3.0e-3)
        }),
        r("coarse step for a wheeled vehicle", false, "is large for a wheeled vehicle tire model", || {
            stepped_with("vehicle_wheeled", &[], 6.0e-3)
        }),
        // ------------------------------------------------------------------------- circuit and control steps
        r("fixed circuit step of five steps per clock period", false, "set circuit step to 0 (automatic)", || {
            with(|b| {
                b.p.study.circuit.step = 2.0e-5;
                b.add("el_clock", "X", 200.0, 0.0, &[("freq", n(1.0e4))]);
            })
        }),
        r(
            "fixed circuit step of five steps per clock period, aliasing note",
            false,
            ", risking aliasing, duty-cycle distortion",
            || {
                with(|b| {
                    b.p.study.circuit.step = 2.0e-5;
                    b.add("el_clock", "X", 200.0, 0.0, &[("freq", n(1.0e4))]);
                })
            },
        ),
        r(
            "fixed circuit step below the Nyquist limit of the clock",
            false,
            "(below Nyquist — severe aliasing)",
            || {
                with(|b| {
                    b.p.study.circuit.step = 1.0e-4;
                    b.add("el_clock", "X", 200.0, 0.0, &[("freq", n(1.0e4))]);
                })
            },
        ),
        r("two steps per switching period", false, "'Steps per switching period'", || {
            with(|b| {
                b.p.study.circuit.sw_points = 2.0;
                b.add("el_clock", "X", 200.0, 0.0, &[("freq", n(1.0e4))]);
            })
        }),
        r(
            "fixed circuit step against the controller sampling period",
            false,
            "under-resolves controller sampling period",
            || {
                with(|b| {
                    b.p.study.circuit.step = 1.0e-4;
                    b.add("el_foc", "X", 200.0, 0.0, &[("ts", n(1.0e-4))]);
                })
            },
        ),
        r("gas step spanning more than 36 degrees of crank angle", false, "(> 36°/step), under-resolving", || {
            plus("gas_cylinder", &[("rpm", n(12000.0))])
        }),
        r(
            "hydraulic wave pipe with a coarse step",
            false,
            "is coarse for method-of-characteristics water-hammer wave propagation",
            || {
                with(|b| {
                    b.p.study.substeps.hyd_dt = 0.1;
                    b.add("hyd_pipe", "X", 200.0, 0.0, &[("mode", ch("Wave (method of characteristics)"))]);
                })
            },
        ),
        r("strong FSI coupling with a CFD exchange step", false, "so 'CFD exchange' is ignored", || {
            with(|b| {
                b.p.study.substeps.cfd_dt = 0.01;
                b.add("cfd_domain", "X", 200.0, 0.0, &[("fsi_iter", i(2))]);
            })
        }),
        r(
            "resolved rotor on a shaft with a coarse CFD step",
            false,
            "rpm): shaft torque/speed exchange is coarse",
            || {
                with(|b| {
                    b.p.study.substeps.cfd_dt = 0.01;
                    let rotor =
                        b.add("cfd_rotor", "X", 200.0, 0.0, &[("model", ch("Resolved blades (re-voxelized mesh)"))]);
                    let sb = b.add("shaft_body", "S", 400.0, 0.0, &[]);
                    b.con(rotor, "shaft", sb, "shaft");
                })
            },
        ),
        r(
            "resolved rotor with a prescribed speed and a coarse CFD step",
            false,
            "rpm): lower 'Time step' or set 'Per-physics time steps → CFD exchange'",
            || {
                with(|b| {
                    b.p.study.substeps.cfd_dt = 0.01;
                    b.add("cfd_rotor", "X", 200.0, 0.0, &[("model", ch("Resolved blades (re-voxelized mesh)"))]);
                })
            },
        ),
        r(
            "control filter sampled slower than half its time constant",
            false,
            "under-resolving the filter dynamics",
            || plus("ctl_filter", &[("filter_type", ch("1st-order LP")), ("tau", n(1.0e-3))]),
        ),
        r("control delay shorter than the sample step", false, "exceeds the transport delay", || {
            plus("ctl_delay", &[("tau", n(5.0e-4))])
        }),
        r("PLL with fewer than five samples per cycle", false, "for the SRF-PLL (aliasing)", || {
            plus("ctl_pll", &[("f_nom", n(300.0))])
        }),
        r("magnetics step with fewer than seven steps per cycle", false, "(< 7 steps/cycle)", || {
            with(|b| {
                b.add("mag_domain_2d", "D", 200.0, 0.0, &[]);
                b.add(
                    "mag_mmf",
                    "X",
                    400.0,
                    0.0,
                    &[("i_src", f(FnSpec::Sine { amp: 1.0, freq: 1000.0, phase: 0.0, offset: 0.0 }))],
                );
            })
        }),
        // ------------------------------------------------------------------------- Run Setup, solver and sweeps
        r(
            "output interval below the finest substep",
            false,
            "output interval is smaller than the finest active substep",
            || {
                with(|b| {
                    b.p.study.dt = 0.01;
                    b.p.study.out_dt = 0.005;
                    b.p.study.substeps.thermal_dt = 0.008;
                })
            },
        ),
        r("iterative solver with an FE part", false, "converges poorly on stiff FEA meshes", || {
            with(|b| {
                b.p.study.solver = Some(LinearSolver::BarzilaiBorwein);
                b.add("fe_shell", "X", 200.0, 0.0, &[]);
            })
        }),
        r("DC sweep with a start that is not finite", true, "DC Sweep: start and stop values must be finite", || {
            with(|b| {
                b.p.study.kind = StudyKind::DcSweep;
                b.p.study.dc_sweep.start = f64::NAN;
            })
        }),
        r("checkpoint named like a folder", true, "is not a file name (a folder, or no name after the folder)", || {
            save_to("omp_rule_matrix_folder/".into())
        }),
        r("checkpoint inside a file", true, "is a file, so", || {
            save_to(format!("{}/Cargo.toml/state.omps", env!("CARGO_MANIFEST_DIR")))
        }),
        r("checkpoint in a read-only folder", false, "is read-only, the checkpoint cannot be written", || {
            save_to(read_only_folder("omp_rule_matrix_read_only_folder").join("state.omps").display().to_string())
        }),
        r("checkpoint over a read-only file", false, "is read-only, the checkpoint cannot overwrite it", || {
            save_to(read_only_file("omp_rule_matrix_read_only_file.omps").display().to_string())
        }),
        r("periodic stop with a period that is not finite", true, "the cycle period must be a finite number", || {
            with(|b| {
                b.p.study.auto_stop_periodic = true;
                b.p.study.periodic_period = f64::NAN;
            })
        }),
        r(
            "tracked vehicle with a Newmark integrator",
            false,
            "need(s) the linearized Euler integrator: it is used instead of",
            || {
                with(|b| {
                    b.p.study.integrator = Integrator::Newmark;
                    b.add("vehicle_tracked", "X", 200.0, 0.0, &[]);
                })
            },
        ),
        r(
            "electrostatics part without an electrode",
            true,
            "an electrostatics part needs at least one Electrode",
            || {
                plus(
                    "fe_solid",
                    &[
                        ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
                        ("element", ch("Tetra 4_P (scalar field)")),
                    ],
                )
            },
        ),
        r("electrostatics part in a modal study", false, "study does not solve the electrostatic field", || {
            with(|b| {
                b.p.study.kind = StudyKind::Modal;
                b.add(
                    "fe_solid",
                    "X",
                    200.0,
                    0.0,
                    &[
                        ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
                        ("element", ch("Tetra 4_P (scalar field)")),
                    ],
                );
            })
        }),
        r("frequency sweep with three points", false, "which may miss narrow resonance peaks", || {
            with(|b| {
                b.p.study.kind = StudyKind::Frequency;
                b.p.study.f_min = 1.0;
                b.p.study.f_max = 100.0;
                b.p.study.n_freq = 3;
            })
        }),
        // ------------------------------------------------------------------------- laminates
        r("laminate thickness against the shell thickness", false, "Thickness is ignored: the laminate is", || {
            laminate("Carbon/Epoxy 0.2 mm 0", &[])
        }),
        r("laminate of an orthotropic shell", false, "the Material model attributes are ignored", || {
            laminate("Carbon/Epoxy 0.2 mm 0", &[("material", ch("Orthotropic"))])
        }),
        r(
            "ply plasticity in an ANCF shell",
            false,
            "ply plasticity (yield=) acts only in Reissner and BST shells",
            || laminate("Carbon/Epoxy 0.2 mm 0 yield=1e8", &[("element", ch("ANCF shell 3423 (4-node)"))]),
        ),
        // ------------------------------------------------------------------------- restart from a checkpoint
        r("restart from a file that is not a checkpoint", true, "Run Setup → Restart from: ", || {
            restart_from("omp_rule_matrix_garbage.omps", None, "this is not a checkpoint")
        }),
        r("restart from the checkpoint of another model", false, "the checkpoint was written by model '", || {
            restart_from(
                "omp_rule_matrix_other_model.omps",
                Some(checkpoint_of_other_model(vec![("A".into(), 300.0)])),
                "",
            )
        }),
        r("restart with a state of a component that does not exist", false, "no component named", || {
            restart_from(
                "omp_rule_matrix_ghost.omps",
                Some(checkpoint_of_other_model(vec![("Ghost".into(), 300.0)])),
                "",
            )
        }),
        r(
            "restart from a checkpoint without states",
            false,
            "the checkpoint holds no thermal, circuit, gas or shaft states",
            || {
                let cp = omp::run::SimCheckpoint { version: omp::run::CHECKPOINT_VERSION, ..Default::default() };
                restart_from("omp_rule_matrix_empty.omps", Some(cp), "")
            },
        ),
        r(
            "restart of a model with rigid bodies",
            false,
            "checkpoint does not store rigid-body or finite-element mechanical states",
            || {
                let cp = omp::run::SimCheckpoint { version: omp::run::CHECKPOINT_VERSION, ..Default::default() };
                restart_from("omp_rule_matrix_bodies.omps", Some(cp), "")
            },
        ),
        // ------------------------------------------------------------------------- attributes, joints, supports
        r("section direction along the beam", false, "is parallel to the beam (within", || {
            plus("fe_line", &[("ydir", v3(1.0, 0.0, 0.0))])
        }),
        r(
            "section direction along the beam, advice for another axis",
            false,
            "from the beam everywhere (the section width Y lies",
            || plus("fe_line", &[("ydir", v3(1.0, 0.0, 0.0))]),
        ),
        r("attribute named by a case parameter without a name", true, "': empty case parameter name", || {
            with(|b| b.p.set(1, "mass_mode", Value::Param(" ".into())))
        }),
        r("choice case parameter with a value that is not an option", true, "is not a valid option", || {
            with(|b| {
                b.p.set(1, "mass_mode", Value::Param("mm".into()));
                b.p.cases.choice_params.push(omp::model::ChoiceCaseParam {
                    name: "mm".into(),
                    description: String::new(),
                    options: vec!["Point mass".into()],
                    values: vec!["Bogus".into()],
                });
            })
        }),
        r(
            "numeric case parameter on a dropdown attribute",
            true,
            "is a numeric case parameter, but this attribute requires a dropdown",
            || {
                with(|b| {
                    b.p.set(1, "mass_mode", Value::Param("mm".into()));
                    b.p.cases.params.push(omp::model::CaseParam {
                        name: "mm".into(),
                        unit: String::new(),
                        description: String::new(),
                        values: vec![1.0],
                    });
                })
            },
        ),
        r("attribute the library does not know", false, "unknown attribute '", || {
            with(|b| b.p.set(1, "bogus_attr", n(1.0)))
        }),
        r("misspelled attribute", false, "(did you mean '", || with(|b| b.p.set(1, "mas", n(1.0)))),
        r("joint with both sides on the same part", true, "both sides are connected to the same part", || {
            with(|b| {
                let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                b.con(j, "A", 1, "frame");
                b.con(j, "B", 1, "frame");
            })
        }),
        r("rigid connector with an unconnected side", true, "must be connected (to", || plus("fe_rbe2", &[])),
        r(
            "joint on a scalar-field part",
            true,
            "is connected to a scalar-field part, which has no displacements",
            || {
                with(|b| {
                    let fe = b.add(
                        "fe_solid",
                        "X",
                        200.0,
                        0.0,
                        &[
                            ("physics", ch("Scalar field: heat conduction (Tetra 4_P)")),
                            ("element", ch("Tetra 4_P (scalar field)")),
                        ],
                    );
                    let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                    b.con(j, "A", 1, "frame");
                    b.con(j, "B", fe, "face x0");
                })
            },
        ),
        r("joint on a thermal part", true, "is connected to a thermal-only part", || {
            with(|b| {
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[("physics", ch("Thermal (multiphysics)"))]);
                let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                b.con(j, "A", 1, "frame");
                b.con(j, "B", fe, "face x0");
            })
        }),
        r("joint between two fixed parts", false, "two fixed parts ('", || {
            with(|b| {
                b.p.set(1, "fixed", Value::Bool(true));
                let c =
                    b.add("body", "B", 200.0, 0.0, &[("mass_mode", ch("Point mass")), ("fixed", Value::Bool(true))]);
                let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                b.con(j, "A", 1, "frame");
                b.con(j, "B", c, "frame");
            })
        }),
        r("joint between a fixed part and the ground", false, "') and the ground", || {
            with(|b| {
                b.p.set(1, "fixed", Value::Bool(true));
                let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                b.con(j, "A", 1, "frame");
            })
        }),
        r(
            "joint that holds nothing, with the way out",
            false,
            "It has no effect and carries no load; remove it, or unfix one of the parts.",
            || {
                with(|b| {
                    b.p.set(1, "fixed", Value::Bool(true));
                    let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                    b.con(j, "A", 1, "frame");
                })
            },
        ),
        r("shaft coupling with an unconnected body interface", false, "' is unconnected: it acts on ground", || {
            plus("shaft_body", &[])
        }),
        // ------------------------------------------------------------------------- boundary conditions
        r("support wired only to a joint", true, "is connected only to other connectors, not to a part", || {
            with(|b| {
                let s = b.add("fixed_support", "S", -200.0, 0.0, &[]);
                let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                b.con(s, "to", j, "A");
            })
        }),
        r(
            "pressure on a body",
            true,
            "needs a surface: a shell part, the plate surface or a connection area of a solid",
            || {
                with(|b| {
                    let pr = b.add("pressure", "P", 200.0, 0.0, &[]);
                    b.con(pr, "surface", 1, "frame");
                })
            },
        ),
        r(
            "temperature on a body",
            true,
            "needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction)",
            || {
                with(|b| {
                    let t = b.add("temperature_bc", "T", 200.0, 0.0, &[]);
                    b.con(t, "surface", 1, "frame");
                })
            },
        ),
        r(
            "convection on a scalar heat part",
            true,
            "convection and radiation need a multiphysics thermal part (not Tetra 4_P)",
            || {
                with(|b| {
                    let fe = b.add(
                        "fe_solid",
                        "X",
                        200.0,
                        0.0,
                        &[
                            ("physics", ch("Scalar field: heat conduction (Tetra 4_P)")),
                            ("element", ch("Tetra 4_P (scalar field)")),
                        ],
                    );
                    let cv = b.add("convection_bc", "C", 400.0, 0.0, &[]);
                    b.con(cv, "surface", fe, "face x0");
                })
            },
        ),
        r("electrode on an elastic part", true, "needs an electrostatics part (Scalar field: electrostatics)", || {
            with(|b| {
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                let v = b.add("voltage_bc", "V", 400.0, 0.0, &[]);
                b.con(v, "surface", fe, "face x0");
            })
        }),
        r(
            "support on a thermal part",
            true,
            "is connected to a part without displacements (thermal or scalar field)",
            || {
                with(|b| {
                    let fe = b.add("fe_solid", "X", 200.0, 0.0, &[("physics", ch("Thermal (multiphysics)"))]);
                    b.fix(fe, "face x0", -200.0, 0.0);
                })
            },
        ),
        r("support on the ground", true, "is connected to ground only", || {
            with(|b| {
                let g = b.add("ground", "G", 200.0, 0.0, &[]);
                b.fix(g, "frame", -200.0, 0.0);
            })
        }),
        r("support on a fixed body", false, "it has no effect and carries no load (no constraint is created)", || {
            with(|b| {
                b.p.set(1, "fixed", Value::Bool(true));
                b.fix(1, "frame", -200.0, 0.0);
            })
        }),
        r(
            "moment on the nodes of an FE solid",
            false,
            "moments on FEA nodes act through an automatic rigid connector frame",
            || {
                with(|b| {
                    let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                    let fo = b.add("force", "F", 400.0, 0.0, &[("type", ch("Moment"))]);
                    b.con(fo, "to", fe, "face x0");
                })
            },
        ),
        r(
            "force at the world origin on a body elsewhere",
            false,
            "the application point is the world origin (absolute), away from",
            || {
                with(|b| {
                    b.p.set(1, "pos", v3(1.0, 0.0, 0.0));
                    let fo = b.add("force", "F", 200.0, 0.0, &[]);
                    b.con(fo, "to", 1, "frame");
                })
            },
        ),
        // ------------------------------------------------------------------------- WBM radiation, vehicles, acoustics
        r(
            "radiation without a body",
            true,
            "radiation needs the 'body' interface connected to a rigid body or to a connection area of an FE Solid Part",
            || plus("wbm_acoustics", &[("mode", ch("Radiation of the connected body (rigid or FE solid)"))]),
        ),
        r(
            "radiation in a static study",
            true,
            "radiation needs a transient study (the vibration is Fourier transformed) or a frequency-domain study",
            || {
                with(|b| {
                    b.p.study.kind = StudyKind::Static;
                    b.add(
                        "wbm_acoustics",
                        "X",
                        200.0,
                        0.0,
                        &[("mode", ch("Radiation of the connected body (rigid or FE solid)"))],
                    );
                })
            },
        ),
        r("radiation with the model interface wired", false, "'model' is ignored", || {
            with(|b| {
                let w = b.add(
                    "wbm_acoustics",
                    "X",
                    200.0,
                    0.0,
                    &[("mode", ch("Radiation of the connected body (rigid or FE solid)"))],
                );
                let d = b.add("ac_domain", "D", 400.0, 0.0, &[]);
                b.con(w, "model", d, "boundaries");
            })
        }),
        r("acoustic model with the body interface wired", false, "'body' is ignored", || {
            with(|b| {
                let w = b.add("wbm_acoustics", "X", 200.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
                b.con(w, "body", 1, "frame");
            })
        }),
        r(
            "Marder tracked vehicle with the braked differential driveline",
            false,
            "the Marder model has only the simple driveline",
            || plus("vehicle_tracked", &[("model", ch("Marder"))]),
        ),
        r(
            "simple CVT on a wheeled model that has none",
            true,
            "the Automatic (simple CVT) transmission exists for the HMMWV models only",
            || plus("vehicle_wheeled", &[("model", ch("Sedan")), ("transmission", ch("Automatic (simple CVT)"))]),
        ),
        r(
            "steering mechanism on an axle whose suspension cannot steer",
            false,
            "the suspension template of this axle is not steerable",
            || plus("veh_axle", &[("suspension", ch("citybus/suspension/CityBus_LeafspringAxle.json")), ("steering", i(0))]),
        ),
        r("wheeled vehicle without a terrain", false, "no terrain connected: flat rigid ground will be used", || {
            plus("vehicle_wheeled", &[])
        }),
        r("wheeled vehicle without a driver", false, "no driver connected: all driver inputs are zero", || {
            plus("vehicle_wheeled", &[])
        }),
        r("custom vehicle with two chassis", true, "has more than one ", || {
            with(|b| {
                let v = b.add("vehicle_custom", "V", 200.0, 0.0, &[]);
                let c1 = b.add("veh_chassis", "C1", 400.0, 0.0, &[]);
                let c2 = b.add("veh_chassis", "C2", 400.0, 100.0, &[]);
                b.con(c1, "vehicle", v, "systems");
                b.con(c2, "vehicle", v, "systems");
            })
        }),
        r(
            "subsystem template on a wheeled vehicle",
            true,
            "subsystem templates can only be wired to an Assembled Wheeled Vehicle",
            || {
                with(|b| {
                    let v = b.add("vehicle_wheeled", "V", 200.0, 0.0, &[]);
                    let c = b.add("veh_chassis", "C", 400.0, 0.0, &[]);
                    b.con(c, "vehicle", v, "systems");
                })
            },
        ),
        r("subsystem template without a vehicle", true, "is not connected to an assembled vehicle", || {
            plus("veh_chassis", &[])
        }),
        r(
            "acoustic wall on two boundaries",
            true,
            "wire each Acoustic Wall to a single boundary/face interface",
            || {
                with(|b| {
                    let d1 = b.add("ac_domain", "D1", 200.0, 0.0, &[]);
                    let d2 = b.add("ac_domain", "D2", 200.0, 100.0, &[]);
                    let w = b.add("ac_wall", "W", 400.0, 0.0, &[]);
                    b.con(w, "domain", d1, "boundaries");
                    b.con(w, "domain", d2, "boundaries");
                })
            },
        ),
        r(
            "acoustic model with two fluid domains",
            true,
            "more than one Acoustic Fluid Domain is wired to this WBM model",
            || {
                with(|b| {
                    let w = b.add("wbm_acoustics", "X", 200.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
                    let d1 = b.add("ac_domain", "D1", 400.0, 0.0, &[]);
                    let d2 = b.add("ac_domain", "D2", 400.0, 100.0, &[]);
                    b.con(w, "model", d1, "boundaries");
                    b.con(w, "model", d2, "boundaries");
                })
            },
        ),
        r("acoustic model with two baffles", true, "more than one Acoustic Baffle is wired to this WBM model", || {
            with(|b| {
                let w = b.add("wbm_acoustics", "X", 200.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
                let d = b.add("ac_domain", "D", 400.0, 0.0, &[]);
                let f1 = b.add("ac_baffle", "F1", 600.0, 0.0, &[]);
                let f2 = b.add("ac_baffle", "F2", 600.0, 100.0, &[]);
                b.con(w, "model", d, "boundaries");
                b.con(f1, "domain", d, "boundaries");
                b.con(f2, "domain", d, "boundaries");
            })
        }),
        r("acoustic model with two plane waves", true, "more than one Plane Wave is wired to this WBM model", || {
            with(|b| {
                let w = b.add("wbm_acoustics", "X", 200.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
                let d = b.add("ac_domain", "D", 400.0, 0.0, &[]);
                let a1 = b.add("ac_plane_wave", "P1", 600.0, 0.0, &[]);
                let a2 = b.add("ac_plane_wave", "P2", 600.0, 100.0, &[]);
                b.con(w, "model", d, "boundaries");
                b.con(a1, "domain", d, "boundaries");
                b.con(a2, "domain", d, "boundaries");
            })
        }),
        r(
            "rotor acoustic interface on something else than the boundaries",
            true,
            "wired to something other than the 'boundaries' interface",
            || {
                with(|b| {
                    let ro = b.add("cfd_rotor", "X", 200.0, 0.0, &[]);
                    let f = b.add("ac_baffle", "F", 400.0, 0.0, &[]);
                    b.con(ro, "acoustic", f, "domain");
                })
            },
        ),
        r("rotor acoustic interface on two domains", true, "is wired to more than one Acoustic Fluid Domain", || {
            with(|b| {
                let ro = b.add("cfd_rotor", "X", 200.0, 0.0, &[]);
                let d1 = b.add("ac_domain", "D1", 400.0, 0.0, &[("adim", ch("3D"))]);
                let d2 = b.add("ac_domain", "D2", 400.0, 100.0, &[("adim", ch("3D"))]);
                b.con(ro, "acoustic", d1, "boundaries");
                b.con(ro, "acoustic", d2, "boundaries");
            })
        }),
        r(
            "rotor on a two-dimensional acoustic domain",
            true,
            "radiates in three dimensions: set the dimension of the Acoustic Fluid Domain",
            || {
                with(|b| {
                    let ro = b.add("cfd_rotor", "X", 200.0, 0.0, &[]);
                    let d = b.add("ac_domain", "D", 400.0, 0.0, &[("adim", ch("2D"))]);
                    b.con(ro, "acoustic", d, "boundaries");
                })
            },
        ),
        r("rotor tones without a WBM analysis", false, "the rotor tones are not solved", || {
            with(|b| {
                let ro = b.add("cfd_rotor", "X", 200.0, 0.0, &[]);
                let d = b.add("ac_domain", "D", 400.0, 0.0, &[("adim", ch("3D"))]);
                b.con(ro, "acoustic", d, "boundaries");
            })
        }),
        r("rotor floor without a baffle", false, "its floor is part of the direct noise model only", || {
            with(|b| {
                let ro = b.add("cfd_rotor", "X", 200.0, 0.0, &[("floor", Value::Bool(true))]);
                let d = b.add("ac_domain", "D", 400.0, 0.0, &[("adim", ch("3D"))]);
                b.con(ro, "acoustic", d, "boundaries");
            })
        }),
        // ------------------------------------------------------------------------- several parts on one interface
        r("two rigid bodies on one joint interface", false, "multiple rigid bodies (", || {
            with(|b| {
                let c = b.add("body", "B", 200.0, 0.0, &[("mass_mode", ch("Point mass"))]);
                let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                b.con(j, "A", 1, "frame");
                b.con(j, "A", c, "frame");
            })
        }),
        r("two FE parts on one probe interface", false, "multiple FE parts (", || {
            with(|b| {
                let f1 = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                let f2 = b.add("fe_solid", "Y", 200.0, 100.0, &[]);
                let pp = b.add("point_probe", "P", 400.0, 0.0, &[]);
                b.con(pp, "at", f1, "face x0");
                b.con(pp, "at", f2, "face x0");
            })
        }),
        r("two shafts on one gearbox interface", false, "the connected shafts are rigidly tied together 1:1", || {
            with(|b| {
                let g = b.add("gearbox", "G", 200.0, 0.0, &[]);
                let s1 = b.add("shaft", "S1", 400.0, 0.0, &[]);
                let s2 = b.add("shaft", "S2", 400.0, 100.0, &[]);
                b.con(g, "in", s1, "shaft");
                b.con(g, "in", s2, "shaft");
            })
        }),
        // ------------------------------------------------------------------------- bodies and FE parts
        r(
            "geometry bound to a point mass",
            false,
            "a Geometry Asset is bound to this body, but 'Mass properties' is 'Point mass'",
            || {
                with(|b| {
                    b.set_geom(1, omp::demos::box_asset("Box", [0.0; 3], [1.0, 1.0, 1.0], [0.0; 3]));
                })
            },
        ),
        r(
            "contact on a body without a geometry",
            false,
            "contact is enabled on a body without a bound Geometry Asset",
            || with(|b| b.p.set(1, "collide", Value::Bool(true))),
        ),
        r(
            "collision margin larger than the rounding of a cylinder allows",
            false,
            "is larger than 5 % of the smallest half dimension of this",
            || {
                with(|b| {
                    b.set_geom(1, omp::demos::cyl_asset("Cyl", [0.0; 3], [0.0, 0.0, 1.0], 0.01));
                    b.p.set(1, "collide", Value::Bool(true));
                    b.p.study.collision_margin = 0.01;
                })
            },
        ),
        r(
            "surface contact of a Timoshenko beam",
            false,
            "surface contact of beams supports Euler, ANCF and cable elements",
            || plus("fe_line", &[("element", ch("Tapered Timoshenko beam")), ("contact", ch("Surface mesh (faces)"))]),
        ),
        r(
            "scalar element with an elastic physics",
            true,
            "Tetra 4_P is a scalar element: choose a scalar-field physics",
            || plus("fe_solid", &[("element", ch("Tetra 4_P (scalar field)"))]),
        ),
        r("cap hardening table that does not parse", true, "Drucker-Prager cap hardening table:", || {
            plus(
                "fe_solid",
                &dp(&[("plasticity", ch("Drucker-Prager cap")), ("cap_hardening", Value::Text("0:1e6".into()))]),
            )
        }),
        r(
            "FE part without a geometry",
            true,
            "the part has no bound Geometry Asset: bind or create one in Properties → Geometry",
            || {
                with(|b| {
                    let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                    b.p.comp_mut(fe).expect("part").geom = None;
                })
            },
        ),
        r("geometry interface name used twice", true, "duplicate geometry interface name '", || {
            solid_asset(|a| {
                let first = a.interfaces[0].clone();
                a.interfaces.push(first);
            })
        }),
        r("geometry interface named like a built-in interface", true, "clashes with a built-in", || {
            solid_asset(|a| a.interfaces.push(bare_interface("heat")))
        }),
        r("geometry interface without a selection", false, "has no selection: add a selector in Geometry", || {
            solid_asset(|a| a.interfaces.push(bare_interface("empty")))
        }),
        r(
            "modal reduction without geometry interfaces",
            true,
            "modal reduction needs geometry interfaces (boundary nodes)",
            || {
                with(|b| {
                    let fe = b.add("fe_solid", "X", 200.0, 0.0, &[("reduce", Value::Bool(true))]);
                    let aid = b.p.comp(fe).and_then(|c| c.geom.as_ref()).map(|g| g.asset_id).expect("bound asset");
                    b.p.geometry_mut(aid).expect("asset").interfaces.clear();
                })
            },
        ),
        r(
            "modal reduction of a field part",
            true,
            "modal reduction is not supported for scalar or multiphysics field parts",
            || plus("fe_solid", &[("reduce", Value::Bool(true)), ("physics", ch("Thermal (multiphysics)"))]),
        ),
        r(
            "modal reduction of an element that cannot be reduced",
            true,
            "modal reduction supports Euler/IGA/Timoshenko beams, Reissner 4-node shells",
            || plus("fe_solid", &[("reduce", Value::Bool(true)), ("element", ch("Hexa ANCF 3813"))]),
        ),
        r(
            "Herting reduction with fewer than six modes",
            true,
            "Herting modal reduction requires at least 6 modes",
            || plus("fe_solid", &[("reduce", Value::Bool(true)), ("reduction", ch("Herting")), ("n_modes", i(3))]),
        ),
        r("FE part that nothing holds in a static study", false, "part is not connected to anything", || {
            with(|b| {
                b.p.study.kind = StudyKind::Static;
                b.add("fe_solid", "X", 200.0, 0.0, &[]);
            })
        }),
        // ------------------------------------------------------------------------- gas components
        r("gas volume without a volume", true, "volume must be positive", || plus("gas_volume", &[("v", n(0.0))])),
        r(
            "gas volume below the temperature floor",
            true,
            "K is below the 100 K validity floor of the ideal-gas / NASA-7 equation of state",
            || plus("gas_volume", &[("T0", n(50.0))]),
        ),
        r(
            "gas volume below the temperature floor in a case",
            true,
            "K is below the 100 K validity floor of the ideal-gas / NASA-7 equation of state",
            || {
                with(|b| {
                    b.add("gas_volume", "X", 200.0, 0.0, &[("T0", Value::Param("T0p".into()))]);
                    b.p.cases.params.push(omp::model::CaseParam {
                        name: "T0p".into(),
                        unit: String::new(),
                        description: String::new(),
                        values: vec![50.0],
                    });
                })
            },
        ),
        r("Helmholtz resonator without a cavity volume", true, "cavity volume must be positive", || {
            plus("gas_helmholtz", &[("v", n(0.0))])
        }),
        r("Helmholtz resonator without a neck", true, "neck length and diameter must be positive", || {
            plus("gas_helmholtz", &[("neck_l", n(0.0))])
        }),
        r("quarter-wave resonator without a length", true, "length and diameter must be positive", || {
            plus("gas_quarter_wave", &[("length", n(0.0))])
        }),
        r("orifice without a diameter", true, "diameter must be positive", || plus("gas_orifice", &[("d", n(0.0))])),
        r("nozzle without a throat", true, "throat and exit areas must be positive", || {
            plus("gas_nozzle", &[("a_t", n(0.0))])
        }),
        // ------------------------------------------------------------------------- geometry assets of FE parts
        r("geometry of another dimension", true, "which does not match", || {
            solid_asset(|a| a.dim = omp::geom::GeomDim::D2)
        }),
        r("geometry without an enabled feature", true, "has no enabled features", || {
            solid_asset(|a| a.features.iter_mut().for_each(|f| f.enabled = false))
        }),
        r(
            "geometry feature saved by a newer version",
            true,
            "has an unrecognized operation (saved by a newer version or unsupported op)",
            || solid_asset(|a| a.features[0].shape = omp::geom::GeomOp::Unknown),
        ),
        r("two-dimensional feature in a solid geometry", true, "is not allowed in a", || {
            solid_asset(|a| {
                a.features.push(geom_union(GeomOp::Rect {
                    center: omp::demos::pv2([0.0, 0.0]),
                    size: omp::demos::pv2([1.0, 1.0]),
                    angle_deg: omp::demos::pnum(0.0),
                }))
            })
        }),
        r("geometry without a mesh specification", true, "has no MeshSpec (required by", || {
            solid_asset(|a| a.mesh_spec = None)
        }),
        r("geometry with meshing disabled", true, "has meshing disabled", || {
            solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").enabled = false)
        }),
        r("geometry with a mesh size of zero", true, "mesh size must be positive", || {
            solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").size = 0.0)
        }),
        r("geometry with a minimum mesh size of zero", true, "minimum mesh size must be positive", || {
            solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").min_size = 0.0)
        }),
        r("geometry with a growth rate below one", true, "mesh growth rate must be ≥ 1", || {
            solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").growth = 0.5)
        }),
        r(
            "geometry with a minimum size above the element size",
            false,
            "minimum mesh size is larger than the element size",
            || solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").min_size = 10.0),
        ),
        r("geometry meshed with a shape of another dimension", true, "mesh element shape", || {
            solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").shape = ElemShape::Quad4)
        }),
        r("geometry meshed with another shape than the element", false, ") does not match component element '", || {
            solid_asset(|a| a.mesh_spec.as_mut().expect("mesh spec").shape = ElemShape::Hex8)
        }),
        r("region that the geometry does not have", true, "does not exist on Geometry Asset", || {
            with(|b| {
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                b.p.comp_mut(fe).and_then(|c| c.geom.as_mut()).expect("bound asset").region = Some("nope".into());
            })
        }),
        r("open profile that the geometry does not have", true, "not found on Geometry Asset", || {
            with(|b| {
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                b.p.comp_mut(fe).and_then(|c| c.geom.as_mut()).expect("bound asset").profile = Some("nope".into());
            })
        }),
        // ------------------------------------------------------------------------- missing assets, contact and peridynamics steps
        r("part bound to a geometry that does not exist", true, "references missing Geometry Asset #", || {
            with(|b| {
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                b.p.comp_mut(fe).and_then(|c| c.geom.as_mut()).expect("bound asset").asset_id = 9999;
            })
        }),
        r(
            "joint between a part at rest and a moving body",
            false,
            "connects a part at rest to one that starts at",
            || {
                with(|b| {
                    let c =
                        b.add("body", "B", 200.0, 0.0, &[("mass_mode", ch("Point mass")), ("vel", v3(2.0, 0.0, 0.0))]);
                    let j = b.add("revolute", "J", 100.0, 0.0, &[]);
                    b.con(j, "A", 1, "frame");
                    b.con(j, "B", c, "frame");
                })
            },
        ),
        r(
            "SMC contact of an FE part with a step that does not resolve it",
            false,
            "SMC contact of this FE part is not resolved by the time step",
            || {
                with(|b| {
                    b.p.study.dt = 0.01;
                    b.add("fe_solid", "X", 200.0, 0.0, &[("contact", ch("Node cloud"))]);
                })
            },
        ),
        r(
            "SMC contact of a body under a Newton integrator with a coarse step",
            false,
            "SMC contact without contact Jacobian under",
            || {
                with(|b| {
                    b.p.study.integrator = Integrator::Hht;
                    b.p.study.dt = 0.02;
                    b.p.set(1, "collide", Value::Bool(true));
                })
            },
        ),
        r("peridynamic solid with a step above the lattice limit", false, "explicit peridynamic solid step dt", || {
            stepped_with("peri_solid", &[], 0.01)
        }),
        r(
            "peridynamic springs with a step above the lattice limit",
            false,
            "explicit peridynamic springs step dt",
            || stepped_with("peri_solid", &[("material", ch("Springs (ChMatterPeriSprings)"))], 0.5),
        ),
        // ------------------------------------------------------------------------- field storage switched off
        r(
            "WBM analysis without stored fields",
            false,
            "the Results → Fields 3D viewer will have no WBM field data",
            || plus("wbm_acoustics", &[("store_fields", Value::Bool(false))]),
        ),
        r(
            "2D flow solver without stored fields",
            false,
            "2D Navier–Stokes spatial field snapshots are not stored",
            || plus("fvm_flow_2d", &[("store_fields", Value::Bool(false))]),
        ),
        r("CFD domain without 2D slice frames", false, "CFD 2D slice field storage is disabled", || {
            plus("cfd_domain", &[("frame_px", i(0))])
        }),
        r("3D CFD domain without volume subsampling", false, "3D CFD volume field subsampling is disabled", || {
            plus("cfd_domain", &[("dim", ch("3D (D3Q19)")), ("vol_cells", i(0))])
        }),
        r(
            "CFD domain without turbulence statistics",
            false,
            "one or more CFD turbulent/vorticity field variables",
            || plus("cfd_domain", &[("record_stats", Value::Bool(false))]),
        ),
        r("weld process without frames", false, "2D weld thermal/HAZ field snapshots are disabled", || {
            plus("weld_process", &[("record_frames", Value::Bool(false))])
        }),
        r(
            "MHD duct without the 2D profile",
            false,
            "2D cross-section MHD velocity/induced-field solver is disabled",
            || plus("mhd_blanket_duct", &[("solve_2d_profile", Value::Bool(false))]),
        ),
        r(
            "fuel cell without the channel profile",
            false,
            "along-the-channel 1D spatial fuel-cell profile is disabled",
            || plus("echem_fuel_cell", &[("run_1d_channel", Value::Bool(false))]),
        ),
        r(
            "sensor without raw data",
            false,
            "raw sensor frame/point-cloud/range-Doppler field storage is disabled",
            || plus("sens_camera", &[("store_raw", Value::Bool(false))]),
        ),
        // ------------------------------------------------------------------------- unbounded WBM domain geometry
        r(
            "unbounded domain with its center outside the obstacle",
            false,
            "3D 'Unbounded (radiation / scattering)' sector partitioning will fail at runtime",
            || unbounded_domain_with_obstacle(5.0, 0.0),
        ),
        r(
            "unbounded domain with a truncation radius inside the obstacle reach",
            false,
            "does not enclose obstacle",
            || unbounded_domain_with_obstacle(0.0, 0.1),
        ),
        // ------------------------------------------------------------------------- quality of cached meshes
        r(
            "linear solid mesh with stretched elements",
            false,
            "linear solid mesh has severely stretched elements",
            || {
                with(|b| {
                    let fe = b.add("fe_solid", "X", 200.0, 0.0, &[("element", ch("Hexa 8 (corotational)"))]);
                    b.set_geom_mesh(
                        fe,
                        solid_box_asset([0.0; 3], [2.0, 0.05, 0.05], vec![all_iface("all")], 1.0),
                        ElemShape::Hex8,
                        1.0,
                        1.0,
                        1.3,
                    );
                    mesh_in_cache(&b.p, fe);
                })
            },
        ),
        r("linear Quad4 mesh with stretched elements", false, "linear Quad4 mesh has distorted elements", || {
            with(|b| {
                let sh = b.add("fe_shell", "X", 200.0, 0.0, &[("element", ch("Reissner shell (4-node)"))]);
                b.set_geom_mesh(
                    sh,
                    shell_asset(
                        vec![geom_union(GeomOp::Rect {
                            center: omp::demos::pv2([0.5, 0.025]),
                            size: omp::demos::pv2([1.0, 0.05]),
                            angle_deg: omp::demos::pnum(0.0),
                        })],
                        vec![all_iface("all")],
                        0.5,
                    ),
                    ElemShape::Quad4,
                    0.5,
                    0.5,
                    1.3,
                );
                mesh_in_cache(&b.p, sh);
            })
        }),
        r("node override of an interface that the mesh cannot place", false, "' / '", || {
            with(|b| {
                let fe = b.add("fe_solid", "X", 200.0, 0.0, &[]);
                let mut asset = solid_box_asset([0.0; 3], [0.2, 0.1, 0.1], vec![all_iface("all")], 0.05);
                asset.node_overrides.push(omp::geom::NodeOverride {
                    interface_name: "all".into(),
                    add_positions: vec![[100.0, 100.0, 100.0]],
                    ..Default::default()
                });
                b.set_geom_mesh(fe, asset, ElemShape::Tet4, 0.05, 0.05, 1.3);
                mesh_in_cache(&b.p, fe);
            })
        }),
        r(
            "ctl_vision_measure wired to camera with store_raw disabled",
            false,
            "with 'store_raw' disabled: vision metrology",
            || {
                with(|b| {
                    let cam = b.add("sens_camera", "Cam", 200.0, 0.0, &[("store_raw", Value::Bool(false))]);
                    let vm = b.add("ctl_vision_measure", "Vision", 400.0, 0.0, &[]);
                    b.con(vm, "length_mm", cam, "body");
                })
            },
        ),
        r(
            "companion standalone with donor wire next to active component",
            false,
            "standalone analysis has one-way parameter-donor wire(s)",
            || {
                with(|b| {
                    let bar = b.add("fe_solid", "Bar", 200.0, 0.0, &[("element", ch("Tetra 4 (corotational)"))]);
                    let elastic = b.add("solid_elastic_2d", "Elastic2D", 400.0, 0.0, &[]);
                    b.con(elastic, "part", bar, "face x0");
                })
            },
        ),
        r(
            "Nyquist adaptive circuit max step",
            false,
            "Nyquist criterion: adaptive circuit max step ",
            || {
                with(|b| {
                    b.p.study.circuit.adaptive = true;
                    b.p.study.circuit.max_step = 0.01;
                    b.add("el_vsource", "V", 0.0, 0.0, &[("wave", Value::Choice("Sine".into())), ("amp", Value::Num(10.0)), ("freq", Value::Num(1000.0))]);
                })
            },
        ),
        r(
            "Nyquist fixed circuit step",
            false,
            "Nyquist criterion: fixed circuit step ",
            || {
                with(|b| {
                    b.p.study.circuit.adaptive = false;
                    b.p.study.circuit.step = 0.01;
                    b.add("el_vhz", "D", 0.0, 0.0, &[("f_rated", Value::Num(1000.0))]);
                })
            },
        ),
        r(
            "Nyquist transient step aliasing",
            false,
            "violates the Nyquist limit",
            || {
                with(|b| {
                    b.p.study.dt = 0.02;
                    b.p.study.out_dt = 0.001;
                    b.add("force", "F", 0.0, 0.0, &[("magnitude", Value::Func(omp::model::FnSpec::Sine { amp: 10.0, freq: 50.0, phase: 0.0, offset: 0.0 }))]);
                })
            },
        ),
        r(
            "Nyquist transient step resolution",
            false,
            "Nyquist resolution: transient ",
            || {
                with(|b| {
                    b.p.study.dt = 0.005;
                    b.p.study.out_dt = 0.001;
                    b.add("force", "F", 0.0, 0.0, &[("magnitude", Value::Func(omp::model::FnSpec::Sine { amp: 10.0, freq: 50.0, phase: 0.0, offset: 0.0 }))]);
                })
            },
        ),
        r(
            "Nyquist output interval aliasing",
            false,
            "so recorded waveform envelopes will alias",
            || {
                with(|b| {
                    b.p.study.dt = 0.001;
                    b.p.study.out_dt = 0.02;
                    b.add("force", "F", 0.0, 0.0, &[("magnitude", Value::Func(omp::model::FnSpec::Sine { amp: 10.0, freq: 50.0, phase: 0.0, offset: 0.0 }))]);
                })
            },
        ),
        r(
            "guided linear motor overlapping joint",
            false,
            "its guide constraints overlap and may contradict the joint",
            || {
                with(|b| {
                    let a = b.add("body", "A", 0.0, 0.0, &[]);
                    let bb = b.add("body", "B", 100.0, 0.0, &[]);
                    let j = b.add("prismatic", "J", 50.0, -40.0, &[]);
                    let s = b.add("motor_lin", "S", 50.0, 40.0, &[("guide", Value::Choice("Prismatic".into()))]);
                    b.p.connect_auto((a, "frame"), (j, "A"));
                    b.p.connect_auto((bb, "frame"), (j, "B"));
                    b.p.connect_auto((a, "frame"), (s, "slider"));
                    b.p.connect_auto((bb, "frame"), (s, "guide"));
                })
            },
        ),
    ]
}
/// A refusal of `omp::validate::check_connection`, the check that runs when a connection is drawn (before it is stored).
struct ConnRow {
    id: &'static str,
    /// fragment of the refusal, so that it also identifies the message site in `validate.rs`
    needle: &'static str,
    /// the model and the two interfaces to join
    build: fn() -> (Project, InterfaceRef, InterfaceRef),
}

fn cr(id: &'static str, needle: &'static str, build: fn() -> (Project, InterfaceRef, InterfaceRef)) -> ConnRow {
    ConnRow { id, needle, build }
}

/// The model `p` with the two interfaces `(component, interface)` that are to be joined.
fn ends(p: Project, a: (u32, &str), b: (u32, &str)) -> (Project, InterfaceRef, InterfaceRef) {
    let end = |(comp, interface): (u32, &str)| InterfaceRef { comp, interface: interface.into() };
    (p, end(a), end(b))
}

/// A thermal FE solid, an elastic one, a scalar heat conduction one and a revolute joint next to the base body.
fn conn_model() -> (B, u32, u32, u32, u32) {
    let mut b = base();
    let thermal = b.add("fe_solid", "Th", 200.0, 0.0, &[("physics", ch("Thermal (multiphysics)"))]);
    let elastic = b.add("fe_solid", "El", 200.0, 100.0, &[]);
    let scalar = b.add(
        "fe_solid",
        "Sc",
        200.0,
        200.0,
        &[("physics", ch("Scalar field: heat conduction (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)"))],
    );
    let joint = b.add("revolute", "J", 100.0, 0.0, &[]);
    (b, thermal, elastic, scalar, joint)
}

fn conn_rows() -> Vec<ConnRow> {
    vec![
        cr("interfaces that are already connected", "these interfaces are already connected", || {
            let (mut b, _, _, _, j) = conn_model();
            b.con(j, "A", 1, "frame");
            ends(b.p, (j, "A"), (1, "frame"))
        }),
        cr("a joint to itself", "a component cannot be connected to itself", || {
            let (b, _, _, _, j) = conn_model();
            ends(b.p, (j, "A"), (j, "B"))
        }),
        cr("a heat interface to a mechanical one", "a heat interface connects to other heat interfaces", || {
            let mut b = base();
            let g = b.add("gearbox", "G", 100.0, 0.0, &[]);
            ends(b.p, (g, "heat"), (1, "frame"))
        }),
        cr("an electrical pin to a mechanical interface", " interface to ", || {
            let mut b = base();
            let r = b.add("el_resistor", "R", 100.0, 0.0, &[]);
            ends(b.p, (r, "p"), (1, "frame"))
        }),
        cr(
            "a thermal part welded to a body",
            "thermal-only and scalar-field parts cannot be welded to other parts",
            || {
                let (b, th, _, _, _) = conn_model();
                ends(b.p, (th, "face x0"), (1, "frame"))
            },
        ),
        cr("two signal outputs", "cannot connect two signal outputs together", || {
            let mut b = base();
            let f1 = b.add("ctl_filter", "F1", 100.0, 0.0, &[]);
            let f2 = b.add("ctl_filter", "F2", 100.0, 100.0, &[]);
            ends(b.p, (f1, "out"), (f2, "out"))
        }),
        cr("two signal inputs", "cannot connect two signal inputs together", || {
            let mut b = base();
            let f1 = b.add("ctl_filter", "F1", 100.0, 0.0, &[]);
            let f2 = b.add("ctl_filter", "F2", 100.0, 100.0, &[]);
            ends(b.p, (f1, "in"), (f2, "in"))
        }),
        cr("a second source on a signal input", "accepts only one source", || {
            let mut b = base();
            let f1 = b.add("ctl_filter", "F1", 100.0, 0.0, &[]);
            let f2 = b.add("ctl_filter", "F2", 100.0, 100.0, &[]);
            let f3 = b.add("ctl_filter", "F3", 100.0, 200.0, &[]);
            b.con(f2, "out", f1, "in");
            ends(b.p, (f3, "out"), (f1, "in"))
        }),
        cr("both sides of a joint on the same part", "both sides are connected to the same part", || {
            let (mut b, _, _, _, j) = conn_model();
            b.con(j, "A", 1, "frame");
            ends(b.p, (j, "B"), (1, "frame"))
        }),
        cr("a joint on a scalar-field part", "is connected to a scalar-field part, which has no displacements", || {
            let (b, _, _, sc, j) = conn_model();
            ends(b.p, (j, "B"), (sc, "face x0"))
        }),
        cr("a joint on a thermal part", "is connected to a thermal-only part", || {
            let (b, th, _, _, j) = conn_model();
            ends(b.p, (j, "B"), (th, "face x0"))
        }),
        cr(
            "pressure on a body",
            "needs a surface: a shell part, the plate surface or a connection area of a solid",
            || {
                let mut b = base();
                let pr = b.add("pressure", "P", 100.0, 0.0, &[]);
                ends(b.p, (pr, "surface"), (1, "frame"))
            },
        ),
        cr(
            "temperature on a body",
            "needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction)",
            || {
                let mut b = base();
                let t = b.add("temperature_bc", "T", 100.0, 0.0, &[]);
                ends(b.p, (t, "surface"), (1, "frame"))
            },
        ),
        cr(
            "convection on a scalar heat part",
            "convection and radiation need a multiphysics thermal part (not Tetra 4_P)",
            || {
                let (mut b, _, _, sc, _) = conn_model();
                let cv = b.add("convection_bc", "C", 100.0, 0.0, &[]);
                ends(b.p, (cv, "surface"), (sc, "face x0"))
            },
        ),
        cr(
            "the mechanical interface of an electrode on a thermal part",
            "interface 'mech' requires a mechanical body, node, or structural FE part",
            || {
                let (mut b, th, _, _, _) = conn_model();
                let v = b.add("voltage_bc", "V", 100.0, 0.0, &[]);
                ends(b.p, (v, "mech"), (th, "face x0"))
            },
        ),
        cr("an electrode on an elastic part", "needs an electrostatics part (Scalar field: electrostatics)", || {
            let (mut b, _, el, _, _) = conn_model();
            let v = b.add("voltage_bc", "V", 100.0, 0.0, &[]);
            ends(b.p, (v, "surface"), (el, "face x0"))
        }),
        cr(
            "a support on a thermal part",
            "is connected to a part without displacements (thermal or scalar field)",
            || {
                let (mut b, th, _, _, _) = conn_model();
                let s = b.add("fixed_support", "S", 100.0, 0.0, &[]);
                ends(b.p, (s, "to"), (th, "face x0"))
            },
        ),
        cr("a support on the ground", "is connected to ground only", || {
            let mut b = base();
            let g = b.add("ground", "G", 100.0, 0.0, &[]);
            let s = b.add("fixed_support", "S", 100.0, 100.0, &[]);
            ends(b.p, (s, "to"), (g, "frame"))
        }),
        cr("a terrain on a second vehicle", "is connected to more than one vehicle", || {
            let mut b = base();
            let v1 = b.add("vehicle_wheeled", "V1", 100.0, 0.0, &[]);
            let v2 = b.add("vehicle_wheeled", "V2", 100.0, 100.0, &[]);
            let t = b.add("vehicle_terrain", "T", 300.0, 0.0, &[]);
            b.con(t, "vehicle", v1, "systems");
            ends(b.p, (t, "vehicle"), (v2, "systems"))
        }),
        cr("a second terrain on a vehicle", "only one terrain and one driver can be connected", || {
            let mut b = base();
            let v = b.add("vehicle_wheeled", "V", 100.0, 0.0, &[]);
            let t1 = b.add("vehicle_terrain", "T1", 300.0, 0.0, &[]);
            let t2 = b.add("vehicle_terrain", "T2", 300.0, 100.0, &[]);
            b.con(t1, "vehicle", v, "systems");
            ends(b.p, (t2, "vehicle"), (v, "systems"))
        }),
        cr(
            "a subsystem template on a wheeled vehicle",
            "subsystem templates can only be wired to an Assembled Wheeled Vehicle",
            || {
                let mut b = base();
                let v = b.add("vehicle_wheeled", "V", 100.0, 0.0, &[]);
                let c = b.add("veh_chassis", "C", 300.0, 0.0, &[]);
                ends(b.p, (c, "vehicle"), (v, "systems"))
            },
        ),
        cr("a second chassis on a custom vehicle", "has more than one ", || {
            let mut b = base();
            let v = b.add("vehicle_custom", "V", 100.0, 0.0, &[]);
            let c1 = b.add("veh_chassis", "C1", 300.0, 0.0, &[]);
            let c2 = b.add("veh_chassis", "C2", 300.0, 100.0, &[]);
            b.con(c1, "vehicle", v, "systems");
            ends(b.p, (c2, "vehicle"), (v, "systems"))
        }),
        cr(
            "a second fluid domain on a WBM model",
            "more than one Acoustic Fluid Domain is wired to this WBM model",
            || {
                let mut b = base();
                let w = b.add("wbm_acoustics", "X", 100.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
                let d1 = b.add("ac_domain", "D1", 300.0, 0.0, &[]);
                let d2 = b.add("ac_domain", "D2", 300.0, 100.0, &[]);
                b.con(w, "model", d1, "boundaries");
                ends(b.p, (w, "model"), (d2, "boundaries"))
            },
        ),
        cr("a second baffle on a WBM model", "more than one Acoustic Baffle is wired to this WBM model", || {
            let mut b = base();
            let w = b.add("wbm_acoustics", "X", 100.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
            let d = b.add("ac_domain", "D", 300.0, 0.0, &[]);
            let f1 = b.add("ac_baffle", "F1", 500.0, 0.0, &[]);
            let f2 = b.add("ac_baffle", "F2", 500.0, 100.0, &[]);
            b.con(w, "model", d, "boundaries");
            b.con(f1, "domain", d, "boundaries");
            ends(b.p, (f2, "domain"), (d, "boundaries"))
        }),
        cr("a second plane wave on a WBM model", "more than one Plane Wave is wired to this WBM model", || {
            let mut b = base();
            let w = b.add("wbm_acoustics", "X", 100.0, 0.0, &[("mode", ch("Acoustic model built on the map"))]);
            let d = b.add("ac_domain", "D", 300.0, 0.0, &[]);
            let a1 = b.add("ac_plane_wave", "P1", 500.0, 0.0, &[]);
            let a2 = b.add("ac_plane_wave", "P2", 500.0, 100.0, &[]);
            b.con(w, "model", d, "boundaries");
            b.con(a1, "domain", d, "boundaries");
            ends(b.p, (a2, "domain"), (d, "boundaries"))
        }),
    ]
}

/// A rule of the model check whose message exists only on builds with (or without) a Chrono module: `applies` says
/// whether this build can raise it, and the row is skipped (with a note in the skip log) where it cannot.
struct CapRow {
    id: &'static str,
    needle: &'static str,
    error: bool,
    applies: fn() -> bool,
    build: fn() -> Project,
}

fn kr(id: &'static str, needle: &'static str, error: bool, applies: fn() -> bool, build: fn() -> Project) -> CapRow {
    CapRow { id, needle, error, applies, build }
}

fn cap_rows() -> Vec<CapRow> {
    vec![
        kr(
            "CAD import without OpenCASCADE",
            "STEP / IGES / BREP import needs OpenCASCADE",
            true,
            || !omp::chrono::cad_available(),
            || {
                solid_asset(|a| {
                    a.features.push(geom_union(GeomOp::SurfaceImport {
                        src: omp::geom::ImportSource::from_path("part.step"),
                    }))
                })
            },
        ),
        kr(
            "solver that is not compiled in",
            "is not compiled into this build (Chrono without that module): ChSolverSparseLU is used instead",
            false,
            || !LinearSolver::Mumps.available(),
            || with(|b| b.p.study.solver = Some(LinearSolver::Mumps)),
        ),
        kr(
            "Multicore on a build without it",
            "Chrono::Multicore is not compiled into this build: the standard Chrono system is used",
            false,
            || !omp::chrono::multicore_available(),
            || with(|b| b.p.study.multicore = MulticoreMode::On),
        ),
        kr(
            "Multicore on a model it cannot take",
            "Run Setup → Multicore is On, but ",
            true,
            omp::chrono::multicore_available,
            || {
                with(|b| {
                    b.p.study.multicore = MulticoreMode::On;
                    b.add("fe_solid", "X", 200.0, 0.0, &[]);
                })
            },
        ),
        kr(
            "advice to use the multithreaded direct solver",
            "Run Setup → Solver: ",
            false,
            || LinearSolver::PardisoMkl.available(),
            || {
                with(|b| {
                    b.add("fe_solid", "X", 200.0, 0.0, &[]);
                })
            },
        ),
    ]
}

#[test]
fn every_row_reports_its_rule() {
    let mut failures = vec![];
    for row in rows() {
        let p = (row.build)();
        let issues = validate(&p);
        if !issues.iter().any(|i| i.error == row.error && i.msg.contains(row.needle)) {
            failures.push(format!(
                "{}: expected {} containing '{}', got {:#?}",
                row.id,
                if row.error { "an error" } else { "a warning" },
                row.needle,
                listing(&p)
            ));
        }
    }
    assert!(failures.is_empty(), "{} of the rows fail:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn build_dependent_rows_report_their_rule_where_the_build_applies() {
    let mut failures = vec![];
    for row in cap_rows() {
        if !(row.applies)() {
            skip_note(&format!("{}: the rule does not apply to this build of Chrono", row.id));
            continue;
        }
        let p = (row.build)();
        let issues = validate(&p);
        if !issues.iter().any(|i| i.error == row.error && i.msg.contains(row.needle)) {
            failures.push(format!(
                "{}: expected {} containing '{}', got {:#?}",
                row.id,
                if row.error { "an error" } else { "a warning" },
                row.needle,
                listing(&p)
            ));
        }
    }
    assert!(failures.is_empty(), "{} of the build-dependent rows fail:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_connection_row_refuses_the_connection() {
    let mut failures = vec![];
    for row in conn_rows() {
        let (p, a, b) = (row.build)();
        match check_connection(&p, &a, &b) {
            Err(m) if m.contains(row.needle) => {}
            other => failures.push(format!("{}: expected a refusal containing '{}', got {other:?}", row.id, row.needle)),
        }
    }
    assert!(failures.is_empty(), "{} of the connection rows fail:\n{}", failures.len(), failures.join("\n"));
}

/// `(id, fragment)` of the rows of every table (model check, connection check and build-dependent rules).
fn needles() -> Vec<(&'static str, &'static str)> {
    rows()
        .iter()
        .map(|row| (row.id, row.needle))
        .chain(conn_rows().iter().map(|row| (row.id, row.needle)))
        .chain(cap_rows().iter().map(|row| (row.id, row.needle)))
        .collect()
}

#[test]
fn every_row_names_a_message_of_validate_rs() {
    // a row whose fragment is in no message of validate.rs belongs to another file: it must not be here
    let sites = message_sites(VALIDATE_RS);
    let stray: Vec<&str> = needles()
        .iter()
        .filter(|(_, needle)| !sites.iter().any(|(_, lit)| lit.contains(needle)))
        .map(|(id, _)| *id)
        .collect();
    assert!(stray.is_empty(), "rows whose fragment is not a message of validate.rs: {stray:?}");
}

// ---------------------------------------------------------------------------------------------- host-independent preflight

#[test]
fn preflight_warns_before_a_very_large_lattice_and_a_very_long_run() {
    use omp::preflight::{PreflightSeverity, assess_run};
    // a lattice of 2000^3 cells exceeds any device and the 25 million cell caution limit
    let mut b = B::new("huge lattice", "");
    b.add("cfd_domain", "Air", 0.0, 0.0, &[("dim", ch("3D (D3Q19)")), ("cells", i(2000))]);
    b.p.study.kind = StudyKind::Transient;
    let a = assess_run(&b.p, &[0], 1);
    let lattice: Vec<_> = a.warnings.iter().filter(|w| w.title.contains("CFD LBM lattice")).collect();
    assert!(
        !lattice.is_empty(),
        "no lattice warning for 2000^3 cells: {:#?}",
        a.warnings.iter().map(|w| &w.title).collect::<Vec<_>>()
    );
    assert!(
        lattice
            .iter()
            .all(|w| w.severity != PreflightSeverity::Ok && w.mitigation.contains("Cells along the longest side")),
        "lattice warning lacks severity or the attribute to change"
    );
    assert_ne!(a.severity, PreflightSeverity::Ok, "assessment of a huge lattice must not be Ok");

    // a trivial model repeated a hundred thousand times (an optimization with that many evaluations) takes hours
    let p = base().p;
    let a = assess_run(&p, &[0], 100_000);
    assert!(
        a.warnings.iter().any(|w| w.title == "Long simulation wall time expected"
            && w.severity == PreflightSeverity::HighRisk
            && w.mitigation.contains("Reduce end time")),
        "no long-run warning for 100000 evaluations: {:#?}",
        a.warnings.iter().map(|w| (&w.title, w.severity)).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------------------------- ratchet over validate.rs

const VALIDATE_RS: &str = include_str!("../../../omp-core/src/validate.rs");

/// Source lines that can carry a message.
const MARKERS: [&str; 7] = ["err(", "warn(", "issue(", "msg:", "Issue {", ".into()", "format!("];

/// First string literal of a line, as written between its quotes (escapes kept); None when it does not close.
fn first_literal(line: &str) -> Option<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut i = chars.iter().position(|&c| c == '"')? + 1;
    let mut s = String::new();
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                s.push('\\');
                if let Some(&next) = chars.get(i + 1) {
                    s.push(next);
                }
                i += 2;
            }
            '"' => return Some(s),
            c => {
                s.push(c);
                i += 1;
            }
        }
    }
    None
}

/// The longest run of a literal without `{...}` placeholders (the first of equal length), at most 60 characters (head and tail of a longer one).
fn fragment(lit: &str) -> Option<String> {
    let chars: Vec<char> = lit.chars().collect();
    let mut parts: Vec<String> = vec![];
    let mut cur = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{'
            && let Some(close) = chars[i..].iter().position(|&c| c == '}')
        {
            parts.push(std::mem::take(&mut cur));
            i += close + 1;
            continue;
        }
        cur.push(chars[i]);
        i += 1;
    }
    parts.push(cur);
    let mut best: Option<String> = None;
    for part in parts {
        let t = part.trim().to_string();
        if t.chars().count() >= 8 && best.as_ref().is_none_or(|b| t.chars().count() > b.chars().count()) {
            best = Some(t);
        }
    }
    best.map(|b| {
        let c: Vec<char> = b.chars().collect();
        if c.len() <= 60 {
            b
        } else {
            // long messages: head and tail, since messages of one family share their first words
            format!("{}…{}", c[..30].iter().collect::<String>(), c[c.len() - 29..].iter().collect::<String>())
        }
    })
}

/// (fragment, literal) of every message site of a source file.
fn message_sites(src: &str) -> Vec<(String, String)> {
    let mut out = vec![];
    // the unit tests at the end of the file are not message sites
    let src = src.split("#[cfg(test)]").next().unwrap_or(src);
    // Track multi-line `matches!(...)` and string-array literals `[ ... ]` created by rustfmt so
    // non-message choice/kind constants wrapped onto quote-leading lines are not treated as messages.
    let mut matches_depth: i32 = 0;
    let mut list_depth: i32 = 0;
    for line in src.lines() {
        let trim = line.trim();
        let has_marker = MARKERS.iter().any(|m| line.contains(m));
        let in_non_msg = matches_depth > 0 || list_depth > 0;
        let starts_matches = trim.contains("matches!(") && !trim.ends_with(')');
        let starts_list = (trim.ends_with("= [") || trim.ends_with("= &[")) && !has_marker;
        if has_marker || (!in_non_msg && !starts_matches && !starts_list && trim.starts_with('"') && !trim.ends_with("=> {")) {
            if let Some(lit) = first_literal(line) {
                if lit.chars().count() >= 18
                    && let Some(f) = fragment(&lit)
                {
                    out.push((f, lit));
                }
            }
        }
        if matches_depth > 0 || starts_matches {
            for ch in trim.chars() {
                match ch {
                    '(' => matches_depth += 1,
                    ')' => matches_depth = (matches_depth - 1).max(0),
                    _ => {}
                }
            }
        }
        if list_depth > 0 || starts_list {
            for ch in trim.chars() {
                match ch {
                    '[' => list_depth += 1,
                    ']' => list_depth = (list_depth - 1).max(0),
                    _ => {}
                }
            }
        }
    }
    out
}

#[test]
fn message_sites_without_a_row_only_shrink() {
    let rows = needles();
    let sites = message_sites(VALIDATE_RS);
    let mut problems: Vec<String> = vec![];
    for (frag, lit) in &sites {
        let row = rows.iter().find(|(_, needle)| lit.contains(needle));
        let open = OPEN_SITES.contains(&frag.as_str());
        let elsewhere = COVERED_ELSEWHERE.contains(&frag.as_str());
        match row {
            Some((id, _)) if open || elsewhere => {
                problems.push(format!("'{frag}' has the row '{id}': delete it from the lists"))
            }
            None if !open && !elsewhere => {
                problems.push(format!("new message site without a row: '{frag}' (add a row, or list it in OPEN_SITES)"))
            }
            _ => {}
        }
    }
    for listed in OPEN_SITES.iter().chain(COVERED_ELSEWHERE.iter()) {
        if !sites.iter().any(|(frag, _)| frag == listed) {
            problems.push(format!("listed site no longer exists: '{listed}'"));
        }
    }
    assert!(
        OPEN_SITES.len() <= OPEN_LIMIT,
        "OPEN_SITES grew to {} (limit {OPEN_LIMIT}): add rows instead of entries",
        OPEN_SITES.len()
    );
    assert!(problems.is_empty(), "{} problem(s):\n{}", problems.len(), problems.join("\n"));
}

/// Text shorter than this (characters) does not identify a message of `validate.rs`.
const MIN_ASSERTED_TEXT: usize = 14;

fn rs_files_under(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let mut entries: Vec<std::path::PathBuf> =
        std::fs::read_dir(dir).expect("read test folder").flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rs_files_under(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// String literals of Rust source as written between the quotes (escapes kept), without comments and without
/// character literals.
fn string_literals(src: &str) -> Vec<String> {
    let c: Vec<char> = src.chars().collect();
    let n = c.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        if c[i] == '/' && c.get(i + 1) == Some(&'/') {
            while i < n && c[i] != '\n' {
                i += 1;
            }
        } else if c[i] == '/' && c.get(i + 1) == Some(&'*') {
            i += 2;
            while i < n && !(c[i] == '*' && c.get(i + 1) == Some(&'/')) {
                i += 1;
            }
            i += 2;
        } else if c[i] == '\'' {
            if c.get(i + 1) == Some(&'\\') {
                // escaped character literal
                i += 3;
                while i < n && c[i] != '\'' {
                    i += 1;
                }
                i += 1;
            } else if c.get(i + 2) == Some(&'\'') {
                i += 3;
            } else {
                // lifetime
                i += 1;
            }
        } else if c[i] == 'r'
            && (i == 0 || !(c[i - 1].is_alphanumeric() || c[i - 1] == '_'))
            && c[i + 1..].iter().find(|&&x| x != '#') == Some(&'"')
        {
            // raw string: r"..." or r#"..."#
            let hashes = c[i + 1..].iter().take_while(|&&x| x == '#').count();
            let start = i + 1 + hashes + 1;
            let mut end = start;
            while end < n
                && !(c[end] == '"' && c[end + 1..].iter().take(hashes).filter(|&&x| x == '#').count() == hashes)
            {
                end += 1;
            }
            out.push(c[start..end.min(n)].iter().collect());
            i = end + 1 + hashes;
        } else if c[i] == '"' {
            i += 1;
            let mut s = String::new();
            while i < n {
                if c[i] == '\\' {
                    s.push('\\');
                    if let Some(&next) = c.get(i + 1) {
                        s.push(next);
                    }
                    i += 2;
                } else if c[i] == '"' {
                    break;
                } else {
                    s.push(c[i]);
                    i += 1;
                }
            }
            out.push(s);
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

/// The claim of `COVERED_ELSEWHERE` is checked, not trusted: another test file must contain a string literal (a
/// line-continued literal counts per line) of at least `MIN_ASSERTED_TEXT` characters that occurs in the message of the
/// listed site and in no other message of `validate.rs`. A phrase that sibling messages share (for example the
/// "explicit stability limit" of several step warnings) cannot tell which message a test asserts, so it does not count.
#[test]
fn sites_listed_as_covered_elsewhere_are_asserted_elsewhere() {
    let unescape = |s: &str| s.replace("\\'", "'").replace("\\\"", "\"");
    let sites = message_sites(VALIDATE_RS);

    let mut files = vec![];
    rs_files_under(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests"), &mut files);
    let mut asserted_text: Vec<String> = vec![];
    for path in &files {
        if path.file_name().is_some_and(|n| n == "model_check_rule_matrix.rs" || n == "all_demos_are_valid.rs") {
            continue;
        }
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for lit in string_literals(&src) {
            for piece in lit.split("\\\n") {
                let text = unescape(piece);
                let text = text.trim();
                if text.chars().count() >= MIN_ASSERTED_TEXT {
                    asserted_text.push(text.to_string());
                }
            }
        }
    }
    assert!(files.len() > 100 && !asserted_text.is_empty(), "test sources not found ({} files)", files.len());

    let mut unasserted: Vec<&str> = vec![];
    for listed in COVERED_ELSEWHERE {
        let own: Vec<String> = sites.iter().filter(|(f, _)| f == listed).map(|(_, l)| unescape(l)).collect();
        let others: Vec<String> = sites.iter().filter(|(f, _)| f != listed).map(|(_, l)| unescape(l)).collect();
        let asserted = asserted_text
            .iter()
            .any(|t| own.iter().any(|m| m.contains(t.as_str())) && !others.iter().any(|m| m.contains(t.as_str())));
        if !asserted {
            unasserted.push(listed);
        }
    }
    assert!(
        unasserted.is_empty(),
        "{} site(s) listed as covered by another test file, but no other test file asserts text specific to them \
         (move them to OPEN_SITES, or add a row):\n{}",
        unasserted.len(),
        unasserted.join("\n")
    );
}

/// Number of entries of `OPEN_SITES`; lower it when entries are removed.
const OPEN_LIMIT: usize = 1;

/// Message sites of `validate.rs` that no test asserts (first 40 characters of the longest fixed part of the message).
const OPEN_SITES: &[&str] = &[
    // the prefix `connection <end> — <end>: ` of every connection message: it has no text of its own that a row could
    // name (the fragment `connection ` is part of many messages), the messages after it are asserted by the rows
    "connection",
];

/// Message sites of `validate.rs` asserted by another test file.
const COVERED_ELSEWHERE: &[&str] = &[
    "and shear/thickness locking on… for bending-dominated shells",
    "), membrane strains suffer vol…ic 'ANCF shell 3833 (8-node)'",
    "m), in-plane bending suffers m…ic 'ANCF shell 3833 (8-node)'",
    "' elements suffer shear (paras…oarse thickness resolution (~",
    "Run Setup: 'Euler implicit, li…mits require linearized Euler",
    "Run Setup: Newmark (γ = 0.6, β… Rayleigh stiffness damping β",
    ", which stops nonlinear/implic…at least 10 (typically 10–30)",
    "Newton iterations; use 0 (defa… Euler implicit) or 1e-6–1e-4",
    "Run Setup: stiff (implicit) SM…en explicit stability permits",
    "s for ≥ 10 samples/period to r…gy') for power and efficiency",
    "linear Static study ignores no…ar/geometric stiffness here (",
    "Run Setup: frequency-domain st…Setup or add Rayleigh damping",
    "s (or 'Per-physics time steps … a smaller pressure stiffness",
    "in a Static study the bolt pre…tion needs a Transient study)",
    "the Marder (about 33 t) hardly…tic (simple map) transmission",
    "mass mode 'Given mass (scaled …res a bound 3D Geometry Asset",
    "needs 'Tetra 4 (corotational)'…xa 8 (corotational)' elements",
    "Run Setup → diagonal mass lump…it Euler): it is ignored with",
    "'Constrained components (CM)' …gits 1-6 (e.g. 123 or 123456)",
    "Run Setup → periodic steady-st…he tolerance must be positive",
    "frequency-domain study without…Torque): the response is zero",
    "m): Chrono rolling/spinning fr…rm can blow up contact energy",
    "m), so the fastest temperature…Setup (L-stable), or a step ≲",
    ") is incompatible with Case Setup parameter unit '",
    "optimization: duplicate design variable '",
    ": log_scale requires lo > 0 (got",
    "optimization: max_evals must be greater than 0",
    "' is not a declared uncertain variable",
    "Monte Carlo: n_samples must be greater than 0",
    "imposed motions are held at th…r switch to a Transient study",
    "contact is not part of the lin…h linearized springs / joints",
    "peridynamic matter is not line… for linear harmonic response",
    "vehicles (tires, terrain conta… to simulate vehicle dynamics",
];

#[test]
fn issue_text_never_duplicates_component_name_prefix() {
    let mut b = B::new("dedup prefix", "");
    b.add("mpm_domain", "Sand", 0.0, 0.0, &[("dx", n(0.0))]);
    let texts: Vec<String> = validate(&b.p).iter().map(|i| i.text(&b.p)).collect();
    assert!(
        texts.iter().any(|t| t.starts_with("Sand: ") && t.contains("grid cell spacing dx")),
        "expected MPM error for Sand, got {texts:#?}"
    );
    assert!(
        texts.iter().all(|t| !t.starts_with("Sand: Sand:")),
        "component name must never be prefixed twice: {texts:#?}"
    );
}

#[test]
fn domain_mismatch_uses_correct_indefinite_article() {
    use omp::model::{Connection, InterfaceRef};
    use omp::validate::check_connection;

    let mut b = B::new("articles", "");
    let r1 = b.add("el_resistor", "R1", 0.0, 0.0, &[]);
    let body = b.add("body", "B1", 200.0, 0.0, &[("mass_mode", ch("Point mass"))]);
    let ac = b.add("ac_domain", "Ac1", 400.0, 0.0, &[]);

    let err_el = check_connection(
        &b.p,
        &InterfaceRef { comp: r1, interface: "p".into() },
        &InterfaceRef { comp: body, interface: "frame".into() },
    )
    .unwrap_err();
    assert!(err_el.contains("an electrical pin interface"), "expected 'an electrical pin interface', got '{err_el}'");
    assert!(err_el.contains("a 3D mechanical interface"), "expected 'a 3D mechanical interface', got '{err_el}'");

    let err_ac = check_connection(
        &b.p,
        &InterfaceRef { comp: ac, interface: "boundaries".into() },
        &InterfaceRef { comp: r1, interface: "p".into() },
    )
    .unwrap_err();
    assert!(err_ac.contains("an acoustic model (WBM) interface"), "expected 'an acoustic model', got '{err_ac}'");
    assert!(err_ac.contains("an electrical pin interface"), "expected 'an electrical pin', got '{err_ac}'");

    b.p.connections.push(Connection {
        a: InterfaceRef { comp: r1, interface: "p".into() },
        b: InterfaceRef { comp: body, interface: "frame".into() },
        pts: vec![],
        ends: None,
        auto_sides: false,
        free_segs: vec![],
    });
    let texts = validation_texts(&b.p);
    assert!(
        texts.iter().any(|t| t.contains("joins an electrical pin interface to a 3D mechanical interface")),
        "expected grammatical article in validate(), got {texts:#?}"
    );
}

#[test]
fn euler_beam_explicit_step_limit_is_conservative() {
    // Cantilever Euler beam (6 m, 20 elements h = 0.3 m, 0.05 x 0.30 m section, E = 100 MPa, rho = 1000 kg/m^3,
    // beta = 1e-5 s): axial h/c = 0.949 ms, but bending-rotational mode limits stability to ~0.27 ms (unstable at
    // 0.4 ms, stable at 0.2 ms). Model check must warn at 0.4 ms and recommend <= 0.25 ms, and stay quiet at 0.2 ms.
    let mut p = demo_id("cantilever_modal");
    p.study.kind = StudyKind::Transient;
    p.study.integrator = Integrator::Leapfrog;
    p.study.t_end = 0.5;

    // 0.4 ms: unstable in practice -> must warn and recommend <= 0.25 ms
    p.study.dt = 4.0e-4;
    p.study.out_dt = 4.0e-4;
    let warns_400us: Vec<String> = validate(&p)
        .into_iter()
        .filter(|i| !i.error && i.msg.contains("explicit stability limit"))
        .map(|i| i.msg)
        .collect();
    assert_eq!(warns_400us.len(), 1, "expected explicit stability warning at dt = 0.4 ms, got {warns_400us:#?}");
    let rec_str = warns_400us[0]
        .split("Use dt ≲ ")
        .nth(1)
        .and_then(|s| s.split(" s").next())
        .unwrap_or_else(|| panic!("missing recommended step in: {}", warns_400us[0]));
    let rec_dt: f64 = rec_str.parse().unwrap_or_else(|e| panic!("unparseable step '{rec_str}': {e}"));
    assert!(
        rec_dt > 0.0 && rec_dt <= 2.5e-4,
        "recommended explicit step {rec_dt:.4e} s must be conservative (<= 0.25 ms); full warning: {}",
        warns_400us[0]
    );

    // 0.2 ms: stable in practice -> must not warn on explicit stability limit
    p.study.dt = 2.0e-4;
    p.study.out_dt = 2.0e-4;
    let warns_200us: Vec<String> = validate(&p)
        .into_iter()
        .filter(|i| {
            !i.error && (i.msg.contains("explicit stability limit") || i.msg.contains("stiffness-proportional damping"))
        })
        .map(|i| i.msg)
        .collect();
    assert!(warns_200us.is_empty(), "dt = 0.2 ms is stable and should not warn: {warns_200us:#?}");
}
