//! Pure-Rust parametric optimization, forward-mode automatic differentiation, surrogate modeling,
//! Physics-Informed Neural Networks (PINNs), and Monte Carlo uncertainty quantification (UQ).
//!
//! This module operates directly on OpenMultiPhysics [`Project`](crate::model::Project) setups via
//! [`Project::opt`](crate::model::Project::opt) ([`OptSetup`]) and
//! [`Project::mc`](crate::model::Project::mc) ([`McSetup`]), as well as standalone pure-function and
//! physics-informed PDE/ODE entry points. Methods and sources: Gaussian-process regression (Rasmussen & Williams 2006), CMA-ES (Hansen 2016, arXiv:1604.00772),
//! NSGA-II (Deb et al. 2002, IEEE TEVC 6:182), Sobol / Saltelli sensitivity indices (Saltelli et al. 2010, Comput.
//! Phys. Commun. 181:259), polynomial chaos (Sudret 2008, Reliab. Eng. Syst. Saf. 93:964), forward-mode automatic
//! differentiation with dual numbers, and PINNs (Raissi, Perdikaris & Karniadakis 2019, J. Comput. Phys. 378:686).
//!
//! # Architecture & Submodules
//!
//! | Submodule | Responsibility |
//! |---|---|
//! | [`schema`] | Serde data types for variables (`DesignVar`, `UncertainVar`), objectives, constraints, settings, and archives (`OptimizationResult`, `MonteCarloResult`). |
//! | [`kpi`] | `MeasurementExpr` parser, validator, unit checker, and `CaseResult` reduction evaluator (`metric`, `final`, `max`, `mean`, `settling_time`, `overshoot`, `spectrum_at`, etc.). |
//! | [`samplers`] | Unit-hypercube coordinate `DomainCodec` (continuous, log-scaled, integer, discrete) and DOE / QMC samplers (`MaximinLhs`, `Sobol`, `Halton`, `Ccd`). |
//! | [`gp`] | Anisotropic ARD Matérn-5/2 Gaussian Process regressor with universal/ordinary GLS mean, multi-start L-BFGS-B MLE, and closed-form Dubrule LOO diagnostics. |
//! | [`bo`] | Bayesian Optimization acquisitions (`log_ei`, `cei_log`, 2D/QMC `EHVI`) and async/batch selection via Kriging Believer + fixed-radius Gaussian local penalization. |
//! | [`cmaes`] | Active `(μ/μ_w, λ)`-CMA-ES with CSA step-size control, box penalty, Deb constrained ranking, and IPOP population restarts. |
//! | [`nsga2`] | Multi-objective NSGA-II with Deb constrained domination, SBX crossover, polynomial mutation, and 2D/3D + QMC hypervolume calculation. |
//! | [`local`] | Derivative-free bounded local search: Powell BOBYQA quadratic trust-region (`2d + 1` points) and boxed Nelder–Mead simplex. |
//! | [`lbfgsb`] | Box-constrained L-BFGS-B (`minimize_box`) and Augmented Lagrangian constrained solver (`slsqp_penalty`). |
//! | [`pce`] | Orthonormal Hermite/Legendre/Jacobi Polynomial Chaos Expansion (PCE) with hyperbolic truncation, hat-matrix LOO Q², and exact Sudret Sobol indices. |
//! | [`copula`] | Eight marginal `Distribution` families and Nataf / `GaussianCopula` correlated transform with eigenvalue-clipping PSD repair. |
//! | [`mc`] | Centered Saltelli/Jansen Sobol indices, Pearson/Spearman/PRCC sensitivities, Clopper–Pearson P_f CI, C_p / C_pk, streaming `PercentileBandAccumulator`, and RDO scoring. |
//! | [`reliability`] | Structural reliability: Nataf-transformed FORM (improved HL-RF), SORM (Breitung, Hohenbichler–Rackwitz, Tvedt), ISPUD line sampling, design-point importance sampling, directional and subset simulation, crude MC reference (`run_reliability_with_setup`). |
//! | [`mop`] | Surrogate tournament (Most & Will 2008, 2011): cross-validated tournament of polynomial / MLS / Kriging / GP / PCE / RBF surrogates scored by the cross-validated R² (CV R²), with CV R² input filtering (`Mop`, `run_mop_with_setup`). |
//! | [`random_field`] | Karhunen–Loève expansion (Nyström) of Gaussian random fields on FE meshes (exponential / squared-exponential / Matérn), translated non-Gaussian marginals, per-case field sampling and field statistics / sensitivity post-processing. |
//! | [`ad`] | Stack-allocated real `Dual64<N>` and complex `DualC64<N>` forward-mode AD and the `GradProvider` trait. |
//! | [`pinn`] | Pure-Rust `MlpPinn` (`Tanh`/`Silu`), exact forward 2-jet input derivatives, reverse-over-2-jet parameter gradients, hybrid AdamW + L-BFGS-B training, `PdeResidual`, and `ConservationSpec`. |
//! | [`onnx_npu`] | Pure-Rust ONNX protobuf exporter (IR v8, opset 17), runtime-loaded ONNX Runtime NPU execution providers (CoreML/ANE, OpenVINO NPU, DirectML, QNN), and `faer` batched fallback. |
//! | [`surrogate`] | Unified `SurrogateModel` enum (`Gp`, `Pce`, `Rbf`, `Pinn`, `CoKriging`), Rippa LOO `RbfSurrogate`, Kennedy & O'Hagan `CoKriging`, and QMC `screen_surrogate`. |
//! | [`engine`] | High-level orchestration (`run_doe`, `run_optimization`, `run_monte_carlo`, `optimize_fn_grad`, `optimize_fn_multifidelity`, progress channels). |
//!
//! # Solver & Surrogate Selection Quick Reference
//!
//! * **`OptMethod::Auto`:** dispatches in order: multi-objective uses `BayesianOpt` if `max_evals <= 96 && d <= 8 && all_continuous()`, else `Nsga2`; single-objective with `GradMode::On` and `all_continuous()` uses `LbfgsB`; single-objective with `max_evals <= 150 && d <= 15 && all_continuous()` uses `BayesianOpt`; unconstrained `all_continuous()` with `d <= 6` and `150 < max_evals <= 250` uses `Bobyqa`; otherwise falls back to `CmaEs`.
//! * **`OptMethod::MultiFidelity`:** runs initial DOE, fits `SurrogateConfig::kind` (`GpMatern52`, `Pce`, `Rbf`, or `MlpPinn`), screens candidate pools via `screen_surrogate`, verifies top candidates on the physics solver, and continues Bayesian Optimization if budget remains.
//! * **`McSettings::use_surrogate`:** accelerates Monte Carlo UQ (`run_monte_carlo`) with `Pce` (default, analytical Sobol), `GpMatern52`, `Rbf`, or `MlpPinn`, falling back to centered Saltelli blocks for non-PCE surrogates.
//!
//! # Examples
//!
//! ## 1. Running parametric optimization and Monte Carlo UQ on a `Project`
//!
//! ```no_run
//! use std::sync::atomic::AtomicBool;
//! use omp::model::Project;
//! use omp::opt::{run_monte_carlo, run_optimization};
//!
//! let project: Project = todo!("load or build Project with .opt / .mc populated");
//! let cancel = AtomicBool::new(false);
//!
//! if project.opt.is_some() {
//!     let opt_res = run_optimization(&project, &cancel, None).unwrap();
//!     println!("Best candidate index: {:?}, Pareto size: {}", opt_res.best_index, opt_res.pareto_indices.len());
//! }
//! if project.mc.is_some() {
//!     let mc_res = run_monte_carlo(&project, &cancel, None).unwrap();
//!     println!("Pf = {:.4}%, beta = {:.2}", 100.0 * mc_res.pf, mc_res.reliability_beta);
//! }
//! ```
//!
//! ## 2. Training a physics-informed `MlpPinn` on mixed Dirichlet + Neumann BCs
//!
//! ```no_run
//! use omp::opt::pinn::{Activation, ConservationSpec, MlpPinn, PdeResidual, PinnConfig};
//!
//! // Solve T''(x) + 2 = 0 on [0, 1] with T(0) = 0 and insulated T'(1) = 0 (exact: 2x - x^2).
//! let collocation: Vec<Vec<f64>> = (0..=20).map(|i| vec![i as f64 / 20.0]).collect();
//! let pde = PdeResidual::SteadyHeat1D { q_over_k: 2.0 };
//! let neumann = ConservationSpec::NeumannBc {
//!     points: vec![vec![1.0]],
//!     normals: vec![vec![1.0]],
//!     targets: vec![0.0],
//! };
//! let cfg = PinnConfig {
//!     hidden: vec![24, 24],
//!     activation: Activation::Tanh,
//!     lambda_bc: 25.0,
//!     lambda_cons: 15.0,
//!     ..Default::default()
//! };
//! let pinn = MlpPinn::fit(1, &[], &[], &collocation, &[vec![0.0]], &[0.0], Some(&pde), Some(&neumann), &cfg).unwrap();
//! assert!((pinn.predict(&[1.0]) - 1.0).abs() < 0.02);
//! ```
//!
//! ## 3. Exact-gradient optimization with `Dual64` forward-mode AD
//!
//! ```no_run
//! use omp::opt::ad::Dual64;
//! use omp::opt::{optimize_fn_grad, DesignVar, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind};
//!
//! let setup = OptSetup {
//!     vars: vec![
//!         DesignVar { param: "x".into(), kind: VarKind::Continuous { lo: -2.0, hi: 2.0, log_scale: false }, initial: Some(-1.0), ..Default::default() },
//!         DesignVar { param: "y".into(), kind: VarKind::Continuous { lo: -2.0, hi: 2.0, log_scale: false }, initial: Some(1.5), ..Default::default() },
//!     ],
//!     objectives: vec![Objective { name: "rosen".into(), expr: String::new(), goal: OptGoal::Minimize, ..Default::default() }],
//!     settings: OptSettings { method: OptMethod::LbfgsB, max_evals: 120, ..Default::default() },
//!     ..Default::default()
//! };
//! let res = optimize_fn_grad(&setup, |p| {
//!     let [x, y] = Dual64::<2>::vars([p[0], p[1]]);
//!     let a = Dual64::constant(1.0) - x;
//!     let b = y - x * x;
//!     let f = a * a + Dual64::constant(100.0) * b * b;
//!     Ok((vec![f.val], vec![], vec![f.grad.to_vec()], vec![]))
//! }).unwrap();
//! assert!(res.best_index.is_some());
//! ```

pub mod ad;
pub mod adjoint_dispatch;
pub mod bo;
pub mod calibrate;
pub mod cmaes;
pub mod copula;
pub mod engine;
pub mod gp;
pub mod inverse;
pub mod kpi;
pub mod lbfgsb;
pub mod local;
pub mod mc;
pub mod mop;
pub mod nsga2;
pub mod onnx_npu;
pub mod pce;
pub mod pinn;
pub mod random_field;
pub mod reliability;
pub mod samplers;
pub mod schema;
pub mod surrogate;

pub use engine::{
    McMsg, OptMsg, optimize_fn, optimize_fn_grad, optimize_fn_multifidelity, optimize_grad_provider,
    partial_opt_result, project_for_case, run_doe, run_doe_cases, run_monte_carlo, run_monte_carlo_cases,
    run_optimization, run_optimization_cases, screen_from_result, train_surrogates_from_result,
};
pub use onnx_npu::{
    CompiledPinnInference, InferenceBackend, JsonMlpLayerSpec, JsonMlpSpec, NpuRuntimeInfo, OnnxModelSession,
    PolicyActivation, WeightMatrix, encode_json_mlp_onnx, probe_npu_runtime,
};
pub use inverse::{
    BcKind, BoundarySide, EstimatedUnknown, IdentifiabilityReport, InteractiveBcSpec, InteractiveFieldEval,
    InteractivePdePlayground, InverseKnownBc, InverseMethod, InverseMsg, InversePdeSpec, InverseResult,
    InverseSensor, InverseSettings, InverseSetup, InverseUnknown, RegularizationConfig, SensorFit, SensorTarget,
    UnknownRole, UnknownTarget, apply_playground_to_project, build_interactive_playground,
    eval_interactive_playground, sensors_from_daq, solve_inverse, train_pino_from_playground,
    validate_inverse_setup,
};
pub use schema::*;

/// Runs `f` on a shared bounded rayon thread pool (up to 4 threads, or half the host cores)
/// to parallelize surrogate fits, restarts, acquisition optimization, and PINN collocation loops
/// without oversubscribing simulation workers. The cap is not a licensing limit: the optimizer's own
/// parallel work runs next to the threads of the inner solvers (Chrono, linear algebra, the CFD helper) that
/// evaluate the candidates, and a pool as wide as the host would oversubscribe the cores and slow both down;
/// `RAYON_NUM_THREADS` lowers it further. `OMP_OPT_THREADS=N` (any N >= 1, at most the host's hardware
/// threads) sets the pool size explicitly and can raise it above the default, for hosts where the evaluations
/// are not the bottleneck; with it set, `RAYON_NUM_THREADS` is ignored.
pub(crate) fn opt_par_install<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    use std::sync::OnceLock;
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let host = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let env_n =
            |name: &str| std::env::var(name).ok().and_then(|s| s.trim().parse::<usize>().ok()).filter(|&n| n > 0);
        let threads = match env_n("OMP_OPT_THREADS") {
            Some(n) => n.min(host),
            None => (host / 2).clamp(1, 4).min(env_n("RAYON_NUM_THREADS").unwrap_or(usize::MAX)),
        };
        if threads <= 1 {
            None
        } else {
            rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("omp-opt-{i}")).build().ok()
        }
    });
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}
