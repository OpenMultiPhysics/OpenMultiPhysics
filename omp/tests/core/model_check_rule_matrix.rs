//! Rule matrix of the model check: one row per rule of `omp::validate::validate` with the smallest model that breaks it,
//! the severity the check must report, and a fragment of the message that tells the user what is wrong and how to fix
//! it. The model check is the only guard between a mis-wired model and a run that completes with plausible numbers, so
//! the rows cover the rules that decide whether a model runs at all: generic checks (unknown kind, duplicate name,
//! missing case, undefined case parameter, connections that join different domains), the Run Setup checks (end time,
//! step, output interval, per-physics steps, sweeps, checkpoints, restart, periodic stop, mass lumping), the solver
//! against component rules (iterative solvers with FE parts, contact method against solver, clutches, vehicles),
//! component data (body shapes, heightfields, FE material data, contact settings), vehicle and acoustic wiring,
//! optimization and Monte Carlo setups, and the host-independent preflight warnings.
//!
//! Ratchet: every message site of `validate.rs` that has no row here is listed in `OPEN_SITES` (no test anywhere) or
//! `COVERED_ELSEWHERE` (asserted by another test file). A new message site that is in neither list, a listed site that
//! now has a row, and a listed site that no longer exists all fail the test, so the lists can only shrink. To add a
//! row for a listed site: write the row and delete the entry. Structural check, no numerical reference.

use crate::common::*;
use omp::demos::fc;
use omp::model::{ContactMethod, LinearSolver, StaticContinuation};
use omp::validate::validate;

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

fn rows() -> Vec<Row> {
    vec![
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
    ]
}

fn listing(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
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
fn every_row_names_a_message_of_validate_rs() {
    // a row whose fragment is in no message of validate.rs belongs to another file: it must not be here
    let sites = message_sites(VALIDATE_RS);
    let stray: Vec<&str> =
        rows().iter().filter(|row| !sites.iter().any(|(_, lit)| lit.contains(row.needle))).map(|row| row.id).collect();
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
        if has_marker || (!in_non_msg && !starts_matches && !starts_list && trim.starts_with('"')) {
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
    let rows = rows();
    let sites = message_sites(VALIDATE_RS);
    let mut problems: Vec<String> = vec![];
    for (frag, lit) in &sites {
        let row = rows.iter().find(|row| lit.contains(row.needle));
        let open = OPEN_SITES.contains(&frag.as_str());
        let elsewhere = COVERED_ELSEWHERE.contains(&frag.as_str());
        match row {
            Some(row) if open || elsewhere => {
                problems.push(format!("'{frag}' has the row '{}': delete it from the lists", row.id))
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

/// Number of entries of `OPEN_SITES` when the rows above were written; lower it when entries are removed.
const OPEN_LIMIT: usize = 193;

/// Message sites of `validate.rs` that no test asserts (first 40 characters of the longest fixed part of the message).
const OPEN_SITES: &[&str] = &[
    "the Fixed Supports of this par…) leave the translation along",
    "s is very coarse for FE parts … → Mechanics / Contact / DEM'",
    "N/m (rotational rows ck/4 N·m/…are exact and need no penalty",
    ", bending stiffness is overestimated by up to",
    "' elements use full integratio…g near incompressibility (ν =",
    "refine the mesh (≥ 5–6 elements through thickness)",
    "), amplifying shear locking an…ents ('Tetra 10' / 'Hexa 20')",
    "is very loose and terminates i… Euler implicit) or 1e-4–1e-6",
    "m/s and ballistic hopping on c…oulomb's law without lift-off",
    "s, causing artificial amplitud…ase lag or aliasing; use dt ≤",
    "s (< 2 steps across the pulse,…istorted or missed); use dt ≤",
    "s) is large for DEM / granular…ing down CFD or other physics",
    "contact-enabled parts), which … → Mechanics / Contact / DEM'",
    "s (> 57°/step); use a smaller … → Mechanics / Contact / DEM'",
    "Run Setup: fewer than 5 time s…r the transient (t_end / dt =",
    "s), so fluid fields will appea…stepped between CFD exchanges",
    "s) is large for a tracked vehi… → Mechanics / Contact / DEM'",
    "s) is large for a wheeled vehi… → Mechanics / Contact / DEM'",
    "(below Nyquist — severe aliasing)",
    ", risking aliasing, duty-cycle…on and switching-ripple error",
    "; set circuit step to 0 (automatic), ≤",
    ") is below 5 with adaptive ste…nable 'Adaptive circuit step'",
    "s; enable 'Adaptive circuit st… step' in Run Setup → Circuit",
    "and combustion; lower 'Time st…cs time steps → Gas dynamics'",
    "s) is coarse for method-of-cha…sics time steps → Hydraulics'",
    "Run Setup → Per-physics time s… so 'CFD exchange' is ignored",
    "rpm): shaft torque/speed excha…cs time steps → CFD exchange'",
    "rpm): lower 'Time step' or set…cs time steps → CFD exchange'",
    "s), under-resolving the filter… time steps → Control blocks'",
    "s; lower 'Time step' or set 'P… time steps → Control blocks'",
    "Hz AC cycle for the SRF-PLL (a… time steps → Control blocks'",
    "Hz electrical cycle (< 7 steps…ysics time steps → Magnetics'",
    "° from the beam everywhere (th…keep the section orientation)",
    "°) at some point along it: the…to the beam tangent anywhere,",
    "': empty case parameter name",
    "' is not a valid option",
    "] is a numeric case parameter,…oice) parameter in Case Setup",
    "connection",
    "(did you mean '",
    "unknown attribute '",
    "both sides are connected to the same part",
    "' must be connected (to",
    "' is connected to a scalar-fie…t, which has no displacements",
    "' is connected to a thermal-only part",
    "two fixed parts ('",
    "') and the ground",
    ". It has no effect and carries…t, or unfix one of the parts.",
    "' is unconnected: it acts on ground",
    "is connected only to other connectors, not to a part",
    "needs a surface: a shell part,… a connection area of a solid",
    "needs an electrostatics part (Scalar field: electrostatics)",
    "is connected to a part without…nts (thermal or scalar field)",
    "is connected to ground only",
    "': it has no effect and carrie…remove it, or unfix the part.",
    "moments on FEA nodes act throu…tomatic rigid connector frame",
    ": the force also applies a mom…sition) or Body-fixed vectors",
    "radiation needs the 'body' int…tion area of an FE Solid Part",
    "radiation needs a transient st…) or a frequency-domain study",
    "the Marder model has only the …ng unimplemented): it is used",
    "no terrain connected: flat rigid ground will be used",
    "no driver connected: all driver inputs are zero",
    "has more than one",
    "subsystem templates can only b… an Assembled Wheeled Vehicle",
    "is not connected to an assembled vehicle",
    "wire each Acoustic Wall to a single boundary/face interface",
    "more than one Acoustic Fluid D… per Acoustics (WBM) analysis",
    "more than one Acoustic Baffle …plane is supported per domain",
    "more than one Plane Wave is wi… wave is supported per domain",
    "its 'acoustic' interface is wi…e of an Acoustic Fluid Domain",
    "is wired to more than one Acoustic Fluid Domain",
    "radiates in three dimensions: …d Domain it is wired to to 3D",
    "its floor is part of the direc…e floor height to the domain)",
    "': wiring them to the same mec…and wire only the target body",
    "': attach only one target FE p…re a single connection frame)",
    "': the connected shafts are rigidly tied together 1:1",
    "a Geometry Asset is bound to t…perties' or unbind the asset)",
    "contact is enabled on a body w… mass has no collision shape)",
    "m): its edges are rounded by t… half dimension of each body)",
    "surface contact of beams suppo…ts' or 'Node cloud' otherwise",
    "Tetra 4_P is a scalar element: choose a scalar-field physics",
    "Drucker-Prager cap hardening table:",
    "the part has no bound Geometry…MCP: bind_component_geometry)",
    "': rename or remove the duplic…P: define_geometry_interface)",
    "interface of the same name: re…P: define_geometry_interface)",
    "' has no selection: add a sele…P: define_geometry_interface)",
    "modal reduction needs geometry…P: define_geometry_interface)",
    "modal reduction is not support…r or multiphysics field parts",
    "' is not supported (Chrono::Mo…CF nodes have another layout)",
    "Herting modal reduction requir…clude the 6 rigid-body modes)",
    "part is not connected to anything",
    "volume must be positive",
    "K is below the 100 K validity …as / NASA-7 equation of state",
    "cavity volume must be positive",
    "neck length and diameter must be positive",
    "length and diameter must be positive",
    "diameter must be positive",
    "throat and exit areas must be positive",
    ": rebind in Properties → Geome…MCP: bind_component_geometry)",
    "): rebind in Properties → Geom…MCP: bind_component_geometry)",
    "' has no enabled features: add…n (MCP: add_geometry_feature)",
    "') has an unrecognized operati…n (MCP: add_geometry_feature)",
    "asset: remove or move it in Ge…n (MCP: add_geometry_feature)",
    "STEP / IGES / BREP import need…rt the CAD model to STL / OBJ",
    "): configure meshing in Geomet… Meshing (MCP: mesh_geometry)",
    "' has meshing disabled: enable… Meshing (MCP: mesh_geometry)",
    "' mesh size must be positive: … Meshing (MCP: mesh_geometry)",
    "' minimum mesh size must be po… Meshing (MCP: mesh_geometry)",
    "' mesh growth rate must be ≥ 1… Meshing (MCP: mesh_geometry)",
    "' minimum mesh size is larger … Meshing (MCP: mesh_geometry)",
    "element shape in Geometry → Me… Meshing (MCP: mesh_geometry)",
    ". Update the mesh shape in Geo…onent's element in Properties",
    "': select a valid region in Pr…n (MCP: add_geometry_feature)",
    "': select a valid open Sketch/…n (MCP: add_geometry_feature)",
    "Run Setup: output interval is …n the finest active substep (",
    ") converges poorly on stiff FE…MKL) for models with FE parts",
    "DC Sweep: start and stop values must be finite",
    "' is not a file name (a folder, or no name after the folder)",
    "Run Setup → Save checkpoint: '",
    "' is read-only, the checkpoint cannot be written",
    "' is read-only, the checkpoint cannot overwrite it",
    "is not compiled into this buil…olverSparseLU is used instead",
    "Chrono::Multicore is not compi…tandard Chrono system is used",
    "Run Setup → Multicore is On, but",
    "Run Setup → diagonal mass lump…and cr must be finite numbers",
    "Run Setup → diagonal mass lump…run uses the full mass matrix",
    "Thickness is ignored: the laminate is",
    "the Material model attributes … the plies carry the material",
    "ply plasticity (yield=) acts only in Reissner and BST shells",
    "Run Setup → Solver:",
    "Run Setup → Restart from:",
    "Run Setup → Restart from: the …kpoint was written by model '",
    "Run Setup → Restart from: no component named",
    "Run Setup → Restart from: the … states: nothing is restarted",
    "Run Setup → periodic steady-st…eriod must be a finite number",
    "need(s) the linearized Euler i…grator: it is used instead of",
    "an electrostatics part needs a…ial is otherwise undetermined",
    "study does not solve the elect…e a Static or Transient study",
    "Hz, which may miss narrow reso…rease 'Number of frequencies'",
    "Geometry Asset '",
    "m/s: give both the same initia…d or jumps in the first steps",
    "kg), so the iterations stall o…ator, or a step below h_max =",
    "a heat interface connects to o…ion area) of an FE Solid Part",
    "thermal-only and scalar-field …nnot be welded to other parts",
    "cannot connect two signal outputs together",
    "cannot connect two signal inputs together",
    "' accepts only one source (use… to combine multiple signals)",
    ": both sides are connected to the same part",
    ": needs a surface: a shell par… a connection area of a solid",
    ": needs an electrostatics part…Scalar field: electrostatics)",
    ": is connected to a part witho…nts (thermal or scalar field)",
    ": is connected to ground only",
    "' will be converted to SI because Case Setup parameter '",
    "optimization design variable #",
    ": continuous bounds must satisfy lo < hi (got [",
    ": initial value must be finite",
    "optimization design variable",
    ": integer bounds must satisfy lo < hi (got [",
    ": discrete value list must not be empty",
    ": discrete values must all be finite",
    "optimization objective",
    ": weight must be finite and >= 0 (got",
    ": target value must be finite",
    "optimization constraint",
    ": tolerance must be finite and >= 0",
    ": equality constraint (Eq) requires tolerance > 0 (got",
    "requires max_evals >=",
    "optimization: max_wall_s must be finite and > 0 (got",
    "optimization: SurrogateKind::E…atern52, Pce, Rbf, or MlpPinn",
    "optimization: rdo_sigma_weight…will be inactive without p.mc",
    "optimization: rdo_sigma_weight… empty); RDO will be inactive",
    "' shares a name with a design … + (sample - mean) is applied",
    "Monte Carlo: at least one uncertain variable is required",
    "Monte Carlo uncertain variable #",
    "Monte Carlo: duplicate uncertain variable '",
    ": Normal requires finite mean and std > 0",
    ": TruncatedNormal requires finite mean, std > 0, and lo < hi",
    ": LogNormal requires finite mu_ln and sigma_ln > 0",
    ": Uniform requires lo < hi",
    ": Triangular requires lo < hi and lo <= mode <= hi",
    ": Weibull requires shape > 0 and scale > 0",
    ": Beta requires alpha > 0, beta > 0, and lo < hi",
    ": Empirical distribution values must not be empty",
    ": Empirical values must all be finite",
    ": Empirical weights length must match values length",
    ": Empirical weights must be fi…te, non-negative, and sum > 0",
    "Monte Carlo correlation: variable '",
    "Monte Carlo correlation (",
    "Monte Carlo output",
    ": specification limits must be finite",
    ") must be less than usl (",
    "Monte Carlo constraint",
    "Monte Carlo: max_wall_s must be finite and > 0 (got",
    "Monte Carlo: SurrogateKind::Ex…, GpMatern52, Rbf, or MlpPinn",
];

/// Message sites of `validate.rs` asserted by another test file.
const COVERED_ELSEWHERE: &[&str] = &[
    "Run Setup → integrator: explic…E parts, springs and joints (",
    "s (or 'Per-physics time steps …s approximate: keep a margin)",
    "s (Rayleigh β / ANCF damping) …cit step of this FE part to ≈",
    "s (Rayleigh β / ANCF damping) …: set β = 0 for explicit runs",
    ") will probably diverge. Rotat…t holds. Lower ck or the step",
    "and shear/thickness locking on… for bending-dominated shells",
    "), membrane strains suffer vol…ic 'ANCF shell 3833 (8-node)'",
    "m), in-plane bending suffers m…ic 'ANCF shell 3833 (8-node)'",
    "°): without EAS, skewed or str…ic 'ANCF shell 3833 (8-node)'",
    "switch to 'Hexa 8 (corotationa…n against volumetric locking)",
    "switch to quadratic 'Tetra 10 …arameter EAS on box geometry)",
    "switch to quadratic 'Tetra 10 …6 elements through thickness)",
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
    "s (or 'Per-physics time steps …cit (ChMatterPeriBBimplicit)'",
    "s (or 'Per-physics time steps …g, or softer bond stiffness k",
    "in a Static study the bolt pre…tion needs a Transient study)",
    "' acts on FEA nodes through an…tomatic rigid connector frame",
    "needs a thermal part (multiphy…ic or scalar heat conduction)",
    "convection and radiation need … thermal part (not Tetra 4_P)",
    "the 'model' interface is wired… built on the map' to use it)",
    "the Marder (about 33 t) hardly…tic (simple map) transmission",
    "the 'body' interface is wired,…igid or FE solid)' to use it)",
    "no Acoustics (WBM) analysis in…he rotor tones are not solved",
    "mass mode 'Given mass (scaled …res a bound 3D Geometry Asset",
    "needs 'Tetra 4 (corotational)'…xa 8 (corotational)' elements",
    "ANCF hexahedra assume brick-sh… elements: use a box geometry",
    "ANCF shells assume rectangular…h a single rectangle geometry",
    "Run Setup → diagonal mass lump…it Euler): it is ignored with",
    "'Constrained components (CM)' …gits 1-6 (e.g. 123 or 123456)",
    "Run Setup → periodic steady-st…he tolerance must be positive",
    "frequency-domain study without…Torque): the response is zero",
    "Shafts brakes: with the direct…ple brake for partial braking",
    "m): Chrono rolling/spinning fr…rm can blow up contact energy",
    "s), a softer contact Young's m…h a direct solver (Run Setup)",
    "m), so the fastest temperature…Setup (L-stable), or a step ≲",
    "these interfaces are already connected",
    "a component cannot be connected to itself",
    ": needs a thermal part (multip…ic or scalar heat conduction)",
    ": convection and radiation nee… thermal part (not Tetra 4_P)",
    ") is incompatible with Case Setup parameter unit '",
    "optimization: duplicate design variable '",
    ": log_scale requires lo > 0 (got",
    "optimization: max_evals must be greater than 0",
    "Run Setup → Restart from: chec…e-element mechanical states (",
    "cannot connect",
    "' is not a declared uncertain variable",
    "Monte Carlo: n_samples must be greater than 0",
    "beam bending+shear: 2/ω_max",
    "imposed motions are held at th…r switch to a Transient study",
    "contact is not part of the lin…h linearized springs / joints",
    "peridynamic matter is not line… for linear harmonic response",
    "vehicles (tires, terrain conta… to simulate vehicle dynamics",
    ": interface 'mech' requires a …, node, or structural FE part",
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
