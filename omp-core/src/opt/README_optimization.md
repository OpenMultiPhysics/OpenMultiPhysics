[← OpenMultiPhysics](../../../README.md) · [omp Manual](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

# Optimization, Surrogates, UQ, Reliability, ROM & Data Assimilation

OpenMultiPhysics provides pure-Rust engines for parametric optimization and DOE (`omp-core/src/opt/`), forward-mode automatic differentiation and Tier-A discrete adjoints, surrogate modeling and Physics-Informed Neural Networks (PINNs) with optional ONNX/NPU inference, Monte Carlo UQ, structural reliability (FORM/SORM/Subset) and Karhunen–Loève random fields, guided test-data calibration (`calibrate.rs`), model-order reduction (`omp-core/src/rom/`), and sequential data assimilation for live digital twins (`omp-core/src/assimilate/`, `omp-stream`).

---

## Parametric Optimization & DOE (`OptSetup`)

* **Design variables (`DesignVar`)**: bound to `CaseParam` names (used in component attributes or `GeometryAsset` features as `[param]`), with domain `VarKind::Continuous { lo, hi, log_scale }`, `VarKind::Integer { lo, hi }`, or `VarKind::Discrete(Vec<f64>)`, plus optional `unit` (automatically converted to the `CaseParam` unit during evaluation, or to SI if the `CaseParam` has an empty unit) and `initial` value.
* **Objectives (`Objective`) & constraints (`Constraint`)**: scalar expressions written in `MeasurementExpr` (`expr`). Objectives take `OptGoal::Minimize`, `OptGoal::Maximize`, or `OptGoal::Target(f64)` ($(y - \text{target})^2$), `weight` (default `1.0`), and `unit`. Constraints take `CmpOp::Le` ($y \le \text{limit} + \text{tol}$), `CmpOp::Ge` ($y \ge \text{limit} - \text{tol}$), or `CmpOp::Eq` ($|y - \text{limit}| \le \text{tol}$), where positive margin values measure violation.
* **DOE samplers (`DoeSampler`)**:
  * `MaximinLhs` — maximin Latin Hypercube Sampling (default).
  * `Sobol` — scrambled Sobol quasi-Monte Carlo sequence (`SobolSeq`).
  * `Halton` — scrambled prime-base Halton sequence with Braaten–Weller permutations.
  * `Ccd` — rotatable Box–Wilson Central Composite Design (full $2^d$ factorial for $d \le 4$, Resolution IV/V fractional factorial for $d \ge 5$, scaled by $1 / n_c^{1/4}$ onto $[0, 1]^d$, plus $2d$ axial star points and center point).
* **Solver (`OptMethod`) & Surrogate (`SurrogateKind`) Selection**:
  * `Auto` dispatches in order: `BayesianOpt` (multi-objective with `max_evals <= 96`, $d \le 8$, all continuous; or single-objective with `max_evals <= 150`, $d \le 15$, all continuous), `Nsga2` (other multi-objective runs), `LbfgsB` (`use_gradients == GradMode::On` and all continuous), `Bobyqa` ($d \le 6$, all continuous, unconstrained, `max_evals <= 250`), or `CmaEs` (fallback).

| Selection | Kind | Best For & Key Characteristics |
|---|---|---|
| `OptMethod::BayesianOpt` | Solver | Expensive physics runs ($d \le 15$, $\le 150$ evals); Matérn-5/2 ARD GP with $\log(\mathrm{EI})$ (Ament et al. 2023), UCB, `cei_log`, 2D/QMC `EHVI`, and async `Kriging Believer` batching. |
| `OptMethod::MultiFidelity` | Solver | DOE → surrogate screening (`verify_top_k`) → BO refinement (`run_optimization`); `optimize_fn_multifidelity` uses Kennedy & O'Hagan (2000) `CoKriging` with cost-weighted infill. |
| `OptMethod::CmaEs` | Solver | Multimodal, noisy, or $d > 10$ single-objective runs; active $(\mu/\mu_w, \lambda)$-CMA-ES (Hansen 2016) with box penalty, Deb constrained ranking, and IPOP restarts. |
| `OptMethod::Nsga2` | Solver | 2+ competing objectives when budget $> 96$ or $d > 8$; Deb constrained domination, SBX, polynomial mutation, 2D/3D/QMC hypervolume (Deb et al. 2002). |
| `OptMethod::Bobyqa` | Solver | Smooth, low-dim ($d \le 6$), unconstrained local refinement via $2d+1$ quadratic trust-region interpolation. |
| `OptMethod::NelderMead` | Solver | Small-dim, noisy/non-smooth local search via bounded simplex with degenerate-simplex restart. |
| `OptMethod::LbfgsB` | Solver | Smooth continuous problems with exact/AD/adjoint gradients (`optimize_fn_grad` / `slsqp_penalty` Augmented Lagrangian) or finite differences. |
| `SurrogateKind::GpMatern52` | Surrogate | Default smooth global surrogate (`GaussianProcess`, Rasmussen & Williams 2006) with calibrated $\sigma(x)$ (`pred_std`) and closed-form Dubrule LOO $Q^2$ / NRMSE. |
| `SurrogateKind::Pce` | Surrogate | Orthonormal Hermite/Legendre/Jacobi expansions with hyperbolic truncation, hat-matrix LOO $Q^2$, and exact Sudret (2008) Sobol indices. |
| `SurrogateKind::Rbf` | Surrogate | `ThinPlateSpline`, `Gaussian`, or `WendlandC2` with linear polynomial tail and exact Rippa (1999) LOO $Q^2$ / NRMSE. |
| `SurrogateKind::MlpPinn` | Surrogate | `Tanh`/`Silu` MLP with exact forward 2-jet spatial derivatives, reverse-over-2-jet parameter gradients, AdamW + L-BFGS-B polish, and optional `PdeResidual` / `ConservationSpec` (Raissi, Perdikaris & Karniadakis 2019). |
| `SurrogateKind::ExternalOnnx` | Surrogate | Reserved variant; currently falls back to `GpMatern52` in `SurrogateModel::fit_unit`. |

* **Robust Design Optimization (RDO)**: when `OptSettings::rdo_sigma_weight > 0` and `Project::mc` has uncertain variables, each candidate is evaluated over `rdo_samples` Sobol perturbations drawn through the Gaussian Copula and scored by $\mu + w\,\sigma$ (`rdo_score`).
* **Defaults (`OptSettings`)**: `doe_samples = 16`, `max_evals = 80`, `batch_size = 0` (auto worker count), `seed = 42`, `max_wall_s = 600.0`, `use_gradients = GradMode::Auto`, `rdo_sigma_weight = 0.0`, `rdo_samples = 16`.
* **Thread pool**: parallel candidate evaluations run in their own pool of $(\text{host threads} / 2)$ clamped to `1..4` so inner solvers retain cores; `RAYON_NUM_THREADS` lowers it further. `OMP_OPT_THREADS=N` sets the pool size explicitly ($1 \le N \le \text{hardware threads}$) and ignores `RAYON_NUM_THREADS`.

---

## `MeasurementExpr` KPI & Constraint Language (`omp-core/src/opt/kpi.rs`)

Objectives, constraints, and Monte Carlo KPIs are evaluated on each `CaseResult` using `MeasurementExpr`, extending `crate::expr` with double-quoted channel/metric names, `[unit]` annotations, `pi`, bare parameter names, scalar math/conditional functions (`sqrt`, `abs`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `atan2`, `exp`, `ln`, `log10`, `floor`, `ceil`, `round`, `sign`, `min`/`max` multi-arg, `pow`, `hypot`, `eq`, `ne`, `lt`, `gt`, `le`, `ge`, `if`), and result-reduction functions:

| Function | Signature / Meaning |
|---|---|
| `metric` | `metric("comp", "name")`, `metric("comp.name")`, or `metric("comp / name")` — scalar run metric from `CaseResult::metrics` |
| `max`, `min` | `max(ch)`, `min(ch)` — extremum of time-series channel `ch` (1 string arg; 2+ numeric args compute scalar max/min) |
| `final`, `initial` | `final(ch)`, `initial(ch)` — last / first finite sample of channel `ch` |
| `mean`, `rms` | `mean(ch)`, `rms(ch)` — arithmetic mean / root-mean-square over finite samples |
| `integral` | `integral(ch)` — trapezoidal time integral $\int y(t)\,dt$ over `res.time` |
| `at_time` | `at_time(ch, t)` — linear interpolation of channel `ch` at time `t` (supports `[unit]`) |
| `peak_freq`, `peak_amp` | `peak_freq(ch)`, `peak_amp(ch)` — peak frequency [Hz] and amplitude from `res.spectra` or radix-2 FFT + golden-section DFT refinement |
| `settling_time` | `settling_time(ch, target, band_frac)` — last time [s] where $|y - \text{target}| > \text{band\_frac}\cdot\max(|\text{target}|, 10^{-9})$ |
| `overshoot` | `overshoot(ch, target)` — fractional step overshoot beyond `target` relative to $|\text{target} - y_0|$ |
| `mode_freq`, `mode_damping` | `mode_freq(idx)`, `mode_damping(idx)` — 1-based index into `res.modes` (frequency [Hz], damping ratio $\zeta$) |
| `spectrum_max`, `spectrum_min` | `spectrum_max(ch)`, `spectrum_min(ch)` — max / min value across `res.spectra` |
| `spectrum_at` | `spectrum_at(ch, freq)` — linear interpolation of spectrum `ch` at frequency `freq` |

Concrete examples used in built-in models:

* Transient settling & overshoot: `settling_time("Suspension.deflection", 98.1 / k, 0.02)`, `overshoot("Suspension.deflection", 98.1 / k)`
* Electro-thermal & mechanical peaks/means: `final("ReturnSpring.force")`, `max("CoilMass.temperature (°C)")`, `(0.5 * v_dd - mean("Cload.voltage")) / v_dd`
* Frequency / AC & acoustic TL sweeps: `spectrum_at("Source.transmission loss", 300.0)`, `pow(spectrum_at("Vout.voltage magnitude", 1000.0) + 3.01, 2)`
* Scalar run metrics & unit expressions: `metric("Cylinder1.IMEP (net, last cycle)")`, `metric("Compressor.COP heating")`, `100 [mm] + 0.5 [m]`

---

## Forward-Mode AD & Tier-A Discrete Adjoints

* **Forward-mode AD (`omp-core/src/opt/ad.rs`)**: stack-allocated real `Dual64<N>` and complex `DualC64<N>` dual numbers with exact elementary, transcendental, and `atan2`/`hypot`/`pow_dual` derivatives, plus the `GradProvider` trait consumed by `optimize_fn_grad` and `optimize_grad_provider`.
* **Automatic Tier-A discrete adjoints (`omp-core/src/opt/adjoint_dispatch.rs`)**: `run_optimization` automatically dispatches eligible single-domain models to exact discrete adjoints (single LU / complex-LU factorization reuse, chained through unit-cube coordinates `u ∈ [0, 1]^d`, `CaseParam` unit conversions, and `MeasurementExpr` derivatives):
  * **Thermal networks (`omp-core/src/thermal/net.rs`)**: steady-state (`steady_adjoint` / `steady_param_grads`, $J_T^T\lambda = \partial J/\partial T$) and discrete-in-time backward-Euler transient (`transient_param_grads`) over conductances, radiation factors, coolant flows, constant heat sources, and fixed temperatures.
  * **Electrical circuits (`omp-core/src/circuit/engine/`)**: converged nonlinear DC operating points (`dc_adjoint` / `dc_param_grads`, including `Diode` and `Pv`) and small-signal frequency-domain AC sweeps (`ac_solve_with_adjoint`, $Y^T\lambda = (\partial J/\partial v)^T$ with Wirtinger parameter sensitivities for voltages, currents, powers, dB/phase, and impedance probes).
  * **Gas acoustic networks (`omp-core/src/gas/acoustic.rs`)**: `solve_freq_adjoint` solving $Yp = q$ and $Y^T\lambda = (\partial J/\partial p)^T$ to return `AcousticGrads` (`duct_len`, `duct_area`, `volume`, `neck_r`, `neck_l`, `neck_area`, `source_q`), including explicit $\partial\mathrm{TL}/\partial q_{\text{source}}$.
  * **Wave Based Method acoustics (`wbm/src/solver.rs`)**: `solve_with_adjoint` / `AdjointSolver` ($A^T\lambda = g$ with equilibrated LU factors, `spl_grad_w` Wirtinger $\partial\mathrm{SPL}/\partial w$, `face_bc_sensitivity`, `source_sensitivity`, and zero-solve single-face boundary sensitivities).
  * **2D FVM flow shape (`omp-core/src/pde/fvm/shape_adjoint.rs`)**: steady laminar `fvm_flow_2d` with RBF bump shape parameterization chaining discrete shape derivatives with attribute expressions.
  * Complex frequency-domain adjoints under $e^{+j\omega t}$ follow the Wirtinger identity $\delta J = \partial J/\partial p|_x\,\delta p + 2\,\mathrm{Re}(\lambda^T(\partial z/\partial p - (\partial A/\partial p)\,x))\,\delta p$.

---

## Pure-Rust Surrogates, Surrogate Tournament (`Mop`) & ONNX NPU Export

* **Surrogate families (`gp.rs`, `pce.rs`, `surrogate.rs`, `pinn.rs`)**: `GaussianProcess` (`GpMatern52`), `Pce`, `RbfSurrogate`, `CoKriging` (Kennedy & O'Hagan 2000), and `MlpPinn`, unified by `SurrogateModel` and QMC `screen_surrogate` (`SurrogateDiagnostics` warns when LOO $Q^2 < 0.95$).
* **Surrogate tournament (`omp-core/src/opt/mop.rs`, Most & Will 2008, 2011)**: `Mop` / `run_mop_with_setup` runs a $k$-fold cross-validated tournament across nine `MopModelKind` classes (`Linear`, `Quadratic`, `Cubic`, `Mls`, `Pce`, `RbfTps`, `RbfGaussian`, `Kriging`, `Gp`) on shared folds, scoring each by $\text{CV } R^2 = 1 - \text{SSE}_{\text{cv}}/\text{SST}$. Optional forward input selection drops uninformative inputs below `min_gain`, and per-input $\text{CV } R^2$ importance measures $\text{CV } R^2(S) - \text{CV } R^2(S \setminus \{i\})$.
* **ONNX protobuf export & runtime NPU inference (`omp-core/src/opt/onnx_npu.rs`)**:
  * Zero external protobuf crates and zero compile-time binary downloads: `encode_mlp_pinn_onnx` emits an IR v8, opset 17 float32 ONNX `ModelProto` folding `y_mean`/`y_std` into the final `Gemm`.
  * Dynamically loads ONNX Runtime at runtime via `libloading` (`OMP_ONNXRUNTIME_LIB` or standard platform search paths), supporting `InferenceBackend::{Auto, Npu, CoreMl, OpenVinoNpu, DirectMl, Qnn, OnnxCpu, RustCpu}` (Apple CoreML/ANE, Intel OpenVINO NPU, Windows DirectML, Qualcomm QNN HTP, CPU), and seamlessly falling back to pure-Rust `faer::Mat<f64>` batched GEMM when ONNX Runtime is absent.
* **Guided calibration bench (`omp-core/src/opt/calibrate.rs`)**: fits project `CaseParam` values (or `TableAsset` LUTs) to measured `daq` waveforms (NI TDMS, ASAM MDF4, HDF5, CSV) using weighted normalized RMSE with optional cross-correlation lag alignment $\tau$, supporting `NelderMead`, `LbfgsB`, `BayesOpt`, `Adjoint`, `LevenbergMarquardt`, and `Auto`, plus local Jacobian covariance and two-sided 95 % confidence intervals.

---

## Monte Carlo UQ, Structural Reliability & Random Fields

### Monte Carlo UQ (`McSetup`, `copula.rs`, `mc.rs`)

* **Marginal distributions (`Distribution`, 8 families)**: `Normal { mean, std }`, `TruncatedNormal { mean, std, lo, hi }`, `LogNormal { mu_ln, sigma_ln }`, `Uniform { lo, hi }`, `Triangular { lo, mode, hi }`, `Weibull { shape, scale }`, `Beta { alpha, beta, lo, hi }`, and `Empirical { values, weights }`.
* **Correlation & sampling**: `CorrelationSpec` specifies sparse pairwise correlations `(var_a, var_b, rho)` transformed through `GaussianCopula` (Nataf mapping with `faer` Cholesky decomposition and eigenvalue-clipping PSD repair). `McSampler` supports `Plain`, `Lhs`, and `Sobol` (default `Sobol`, `n_samples = 256`, `seed = 42`, `max_wall_s = 600.0`).
* **Surrogate acceleration & sensitivity analysis**: `use_surrogate = true` trains surrogates on `surrogate_train_samples` (default `64`) physics runs and evaluates `n_samples` on `Pce` (default, analytical Sudret 2008 Sobol indices), `GpMatern52`, `Rbf`, or `MlpPinn`. When `compute_sobol = true` (default), non-PCE surrogates and direct runs use centered Saltelli (2010) / Jansen (1999) $(d + 2) n_b$ blocks (`(yb[k] - mean) * (yab[k] - ya[k])`) to avoid DC-offset variance blowup. Every `KpiStats` also reports `pearson_r`, `spearman_rho`, and `prcc`.
* **Reliability, capability & waveform bands**: failure probability $P_f$ (`pf`) with exact Clopper–Pearson 95 % CI (`pf_ci95`), Hasofer–Lind index $\beta = -\Phi^{-1}(P_f)$ (`reliability_beta`), per-KPI quantiles (`p1`–`p99`), skewness, excess kurtosis, histograms, $C_p / C_{pk}$ when `lsl`/`usl` are given, and streaming `PercentileBandAccumulator` (`p5`, `p25`, `p50`, `p75`, `p95`) over `McSettings::tracked_channels`.

### Structural reliability (`omp-core/src/opt/reliability.rs`)

For limit state $G(x) \le 0$ (failure) mapped via the Nataf standard-normal transformation (`StdNormalMap`, tail accuracy $|\!u\!| \lesssim 7.5$ in IEEE 754 `f64`), `run_reliability_with_setup` supports:

* **FORM**: Hasofer–Lind–Rackwitz–Fiessler iteration with Zhang & Der Kiureghian (1995) merit-function line search, design point $u^*$, importance factors $\alpha_i^2$, $\beta = \mathrm{sign}(G_u(0))|u^*|$, and $P_f \approx \Phi(-\beta)$.
* **SORM**: principal limit-state curvatures $\kappa_i$ from the tangent-plane Hessian at $u^*$ evaluated with Breitung (1984), Hohenbichler–Rackwitz (1988), and Tvedt (1990) three-term corrections.
* **Variance-reduced & rare-event sampling**: ISPUD line sampling along $\alpha$ (Harbitz 1986), design-point importance sampling, directional sampling, adaptive Subset Simulation (Au & Beck modified Metropolis–Hastings with CoV estimate), and crude MC reference.

### Karhunen–Loève random fields (`omp-core/src/opt/random_field.rs`)

* Discretizes stationary Gaussian random fields on FE mesh elements, regions, or grids (`FieldDomain`) with anisotropic correlation lengths $(l_x, l_y, l_z)$ and four `CovKernel` families: `Exponential` ($e^{-r}$), `SquaredExponential` ($e^{-r^2/2}$), `Matern32`, and `Matern52`.
* Solves the weighted Nyström eigenproblem $W^{1/2} C W^{1/2}$ via `faer` dense eigendecomposition to truncate $G(x_i) = \sum_k \sqrt{\lambda_k}\,\xi_k \phi_k(x_i)$ ($\xi_k \sim \mathcal{N}(0,1)$) at a target variance fraction, with Nyström interpolation onto finer meshes and Ghanem–Spanos 1D exponential analytical reference (`exponential_kl_eigenvalues_1d`).
* Supports non-Gaussian translation fields $H(x) = F^{-1}(\Phi(G(x)))$ with optional Nataf correlation calibration (`calibrate_correlation = true`), per-case `CaseParam` overrides (`RandomField::overrides`), ensemble `field_statistics` (mean, std, quantiles), and `response_sensitivity` (mode and pointwise correlations).

---

## Model-Order Reduction (`omp-core/src/rom/`)

`omp-core/src/rom/` builds, embeds, couples, and exports reduced-order models from saved `.ompr` runs:

* **Snapshot collection & compression (`snapshots.rs`, `pod.rs`, `dmd.rs`, `opinf.rs`, `field_rom.rs`)**:
  * *POD (`Pod`)*: thin-SVD basis with energy truncation and diagonal mass/area inner product, fast GEMV reconstruction.
  * *Exact DMD (`Dmd`)*: Tu et al. (2014) exact Dynamic Mode Decomposition with Jovanović et al. (2014) optimal mode amplitudes and continuous-time eigenvalues.
  * *Operator Inference (`opinf`)*: Peherstorfer & Willcox (2016) Tikhonov-regularized learning of linear or quadratic `ReducedSystem` dynamics ($\dot{\hat{x}}$ or $\hat{x}_{k+1} = c + A\hat{x} + H(\hat{x}\otimes\hat{x}) + Bu$, outputs $y = y_0 + C\hat{x} + Du$).
  * *Parametric Field ROM (`FieldRom`)*: POD coefficients regressed against case parameters via `gp`, `pce`, `rbf`, or `mlp` surrogates, returning reconstructed field mean and standard deviation.
* **In-model ROM components (`block.rs`, `interface.rs`, `couple.rs`)**:
  * `ctl_rom`: signal-graph block (up to 6 inputs / 6 outputs) running a dynamic `ReducedSystem` (zero-order hold) or static `FieldRom` probes (with optional uncertainty outputs), loaded from a `.omprom` file (`OMP_ROM_DIR` search) or embedded JSON.
  * `rom_thermal`: physical-interface thermal ROM (`heat1` … `heat6`) in admittance causality — inputs are node temperatures [K or °C], outputs are heat flows into the ROM [W]. Linearized step admittance $Q = q_0 + G T$ (including cross terms) enters the lumped thermal network implicitly, with startup passivity and stability checks (`Warn` / `Error` / `Off`).
  * `rom_shaft`: physical-interface rotating load/drive ROM (`shaft`, `housing`) — input is relative shaft speed [rad/s or rpm], output 1 is torque [N·m], split into an implicit Chrono damper plus explicit torque so the ROM torque matches end-of-step speed.
* **Persistence, export & CLI (`io.rs`, `export_c.rs`, `export_onnx.rs`, `cli.rs`)**:
  * `.omprom` files store gzip-compressed JSON (`RomFile::System` or `RomFile::Field`).
  * `export_c` emits standalone C99 headers (`const` operator arrays, step/output functions, POD decoder); `export_onnx` emits ONNX step or POD decoder graphs.
  * Headless CLI:
    ```bash
    omp-cli rom train <saved.ompr> --field <pde:COMP|nodes|temperature:PART|stress:PART|channels:A;B> \
      [--out rom.omprom] [--kind gp|pce|rbf|mlp] [--energy 0.99999] [--max-rank R] \
      [--dynamic opinf|dmd] [--inputs "A; B"]
    omp-cli rom info <rom.omprom>
    omp-cli rom export <rom.omprom> --format c99|onnx [--out path] [--prefix name] [--dt S]
    ```

---

## Sequential Data Assimilation & Live Digital Twins (`omp-core/src/assimilate/`, `omp-stream`)

* **Filters (`omp-core/src/assimilate/`)**: every filter implements `Filter` (`predict(dt)`, `update(y, R)`) over a `StateModel` (`FnModel` from closures or discrete `LinearModel`, with angular-measurement wrapping and diagonal or full $n_y \times n_y$ measurement covariance $R$):
  * `Kalman` (`kf.rs`): linear Kalman filter with numerically stable Joseph-form covariance update.
  * `EnKf` (`enkf.rs`): stochastic perturbed-observation EnKF (Burgers, van Leeuwen & Evensen 1998) or deterministic square-root ETKF (Bishop, Etherton & Majumdar 2001; symmetric form of Hunt, Kostelich & Szunyogh 2007), with multiplicative inflation and Gaspari–Cohn localization (covariance localization for stochastic EnKF; $R$-localization / LETKF for ETKF).
  * `Ukf` (`ukf.rs`): Unscented Kalman Filter with scaled van der Merwe sigma points (Wan & van der Merwe 2000; Julier 2002) and additive process/measurement noise.
* **Real-time streaming & digital twins (`omp-stream`)**: `omp-stream` runs a Transient model in real time (`--rate`, `--speed`, `--endpoint ws-listen://127.0.0.1:8765`, `--format json|bin|cdr`) publishing outputs on `<prefix>/y` and accepting live control inputs on `<prefix>/u` and commands on `<prefix>/ctl`. Passing `--assimilate cfg.json` (`assimilate/config.rs`, specifying `filter: kf|enkf|etkf|ukf`, a `linear` or `.omprom` `rom` model, `measured`/`inputs` channels, `r`, `q`, `x0`, `p0`) assimilates live sensor frames arriving on `<prefix>/meas` (and optional variances on `<prefix>/r`) and appends state and ROM-output estimates to every frame as `est | <name>` channels.

---

## GUI Workflow, CLI & Built-In Examples

1. **Variable promotion**: click `[ ]` (left-click for `Make Case Parameter`; right-click or `▾` menu for `Promote to Optimization Variable (DesignVar)` or `Promote to Uncertain Variable (UncertainVar)`) on numeric or vector attributes in the property panel.
2. **Setup**: open **Cases** → **Optimization** or **Monte Carlo** sub-tabs to edit variables, marginal distributions, correlations, `MeasurementExpr` objectives/constraints/KPIs, solver or sampler settings, and click **Run DOE**, **Run Optimization**, or **Run Monte Carlo**.
3. **Design-Space Explorer (`RTab::DesignSpace`)**: inspect results in **Results → Design Space** across seven sub-tabs (`DsTab`): **Convergence**, **Pareto Front**, **Parallel Coords** (with axis brushing), **Pair Matrix**, **Sensitivity** (Sobol $S_i$ / $S_{Ti}$, Pearson $r$, Spearman $\rho$, PRCC), **Response Surface** (1D/2D GP mean & uncertainty slices), and **Monte Carlo** (histograms, empirical CDFs with LSL/USL markers, $C_p/C_{pk}$, $P_f$, $\beta$, and tracked `P5`/`P25`/`P50`/`P75`/`P95` waveform bands).
4. **Candidate Action Bar**: select any candidate to inspect parameters, objectives, and feasibility, then click **Apply design to model** (undoable), **Add as Case**, or **Inspect full 3D/CFD results** (re-runs in `EvalMode::Full`).
5. **Archive persistence & CLI**: `.ompr` files (`save_file_full` / `load_file_full`) store `OptimizationResult` and `MonteCarloResult` alongside the project and case results:
   ```bash
   cargo run --release -p omp --bin omp-cli -- doe model.json --out doe.ompr --json
   cargo run --release -p omp --bin omp-cli -- opt opt_spring_mass_tuning --out opt.ompr
   cargo run --release -p omp --bin omp-cli -- mc  mc_tolerance_stackup_circuit_thermal --out mc.ompr
   cargo run --release -p omp --bin omp-cli -- show opt.ompr
   ```
6. **Built-in optimization, UQ, reliability, PINN & ROM examples (`omp-demos/src/`)**:

| Example ID | Domain | Solver / Method | Objective(s) & Constraints |
|---|---|---|---|
| `opt_spring_mass_tuning` | 3D Mechanics | `BayesianOpt` (`GpMatern52`) | Minimize settling time & $f_n = 2.5$ Hz error; overshoot $\le 5\%$. |
| `opt_solenoid_force_mass` | 0D+3D Electro-thermal | `BayesianOpt` (`GpMatern52`) | Maximize net force & minimize mass; $T_{\text{coil}} \le 100\,^\circ\text{C}$, $P \le 80$ W. |
| `opt_cmos_inverter_delay_power` | 0D Electro-thermal | `Nsga2` | Pareto delay deficit vs average power; $T_j \le 95\,^\circ\text{C}$. |
| `opt_gas_spark_timing` | 0D+1D SI Engine | `BayesianOpt` (`GpMatern52`) | Maximize IMEP; knock integral $\le 0.9$, $p_{\max} \le 80$ bar. |
| `opt_nozzle_contour_shape` | 1D Propulsion | `BayesianOpt` (`GpMatern52`) | Maximize sea-level $I_{\text{sp}}$; $p_c \le 10$ MPa, $p_e \ge 0.4\,p_b$. |
| `opt_co2_heat_pump_cop` | 0D Refrigeration | `BayesianOpt` (`GpMatern52`) | Maximize $\text{CO}_2$ heating COP; water outlet $\ge 65\,^\circ\text{C}$. |
| `opt_cfd_propeller_surrogate` | 0D+3D CFD Rotor | `BayesianOpt` (`GpMatern52`) | Maximize thrust & FM; FW-H tonal OASPL $\le 65$ dB. |
| `opt_ev_battery_cold_plate_pareto` | 0D Thermal | Pareto optimization | Peak cell temperature vs pumping power. |
| `opt_sic_edrive_inverter_motor_pareto` | 0D Electric Drive | Pareto optimization | 800 V SiC drive efficiency vs junction temperature. |
| `opt_lidar_stop_athermal_adjoint` | 3D Thermo-elastic STOP | Adjoint / optimization | LiDAR optical barrel STOP defocus and mass optimization. |
| `opt_fowt_spar_mooring_rdo` | 0D+3D Offshore Wind | RDO | Floating wind spar & mooring robust optimization under wave uncertainty. |
| `mc_tolerance_stackup_circuit_thermal` | 0D Electro-thermal UQ | `Sobol` MC + `Pce` (256 samples) | Correlated tolerances, $P_f(T > 105\,^\circ\text{C})$, $C_{pk}$, Sobol indices. |
| `rel_cantilever_form_sorm` | 1D FEA Reliability | FORM / SORM / ISPUD | Cantilever structural reliability index $\beta$ and $P_f$. |
| `rf_cantilever_random_modulus` | 1D FEA Random Field | Karhunen–Loève expansion | Cantilever with spatially varying random Young's modulus field. |
| `pinn_heatsink_thermal_opt` | 0D Electro-thermal | `MultiFidelity` + `MlpPinn` | Pareto heat-sink area vs resistor temperature; $T_r \le 85\,^\circ\text{C}$. |
| `pinn_muffler_acoustic_opt` | 1D Exhaust Acoustics | `MultiFidelity` + `MlpPinn` | Maximize 300 Hz transmission loss; chamber volume $\le 4.5$ L. |
| `pinn_rlc_filter_opt` | 0D AC Circuit | `MultiFidelity` + `MlpPinn` | 1 kHz Butterworth response; 10 kHz $\le -35$ dB, peaking $\le 0.5$ dB. |
| `pinn_suspension_mc_uq` | 3D Quarter-Car UQ | `Sobol` MC + `MlpPinn` (512 samples) | Correlated ride UQ, $P(a_z > 12\ \text{m/s}^2)$, Sobol indices, P5–P95 bands. |
| `rom_heat_spreader_cases` | 2D Thermal ROM | P2 FEM training set | 16-case parametric training set for a `FieldRom`. |
| `rom_thermal_wall` | 0D Thermal ROM | `rom_thermal` (OpInf) | 3-state OpInf ROM on heat interfaces vs 8-slice RC wall. |
| `rom_shaft_flywheel_loss` | 0D Power-train ROM | `rom_shaft` | Flywheel coasting down against a shaft ROM load. |
| `ctl_rom_wall_virtual_sensor` | 0D Virtual Sensor | `ctl_rom` | ROM block estimating wall heat flows from two thermometers. |
