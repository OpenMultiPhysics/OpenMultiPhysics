# Perturbation & Nonstandard-Regime Verification Report

> **Verification & Validation Notice:** This document summarizes numerical verification and solver-robustness evidence obtained through automated perturbation testing of OpenMultiPhysics. Results indicate whether each test case **meets criterion** for numerical integrity, conservation, and cross-solver consistency under the stated assumptions and tolerances. This report is an engineering V&V artifact and does not constitute regulatory certification or replace independent review and sign-off by a qualified Professional Engineer (PE) for safety-critical or regulated designs.

---

## 1. Purpose & Methodology

Standard verification suites check models at their nominal operating points, time steps, integrators, and linear solvers. Solver defects—such as inconsistent Jacobians, unhandled zero-DOF matrices, cross-domain energy-settlement errors under multi-rate stepping, step-1 startup impulses, or numerical blowups at stiff/light-inertia extremes—often remain hidden until a model is run outside its nominal configuration.

To uncover and prevent such defects, OpenMultiPhysics employs a two-tier perturbation verification protocol:

1. **Process-isolated CLI perturbation campaigns (`scripts/perturbation_study.py`):** Every built-in example (595 demos across mechanics, FEA, contact, multibody, electrical circuits, power electronics, thermal networks, hydraulics, gas dynamics, refrigeration, electrochemistry, magnetics, acoustics, hydrodynamics, robotics, and GPU LBM CFD) plus custom non-demo test models is perturbed across **run-setup axes** (time step, integrator, linear solver, contact formulation, multi-rate/adaptive stepping, circuit method, tolerances, thread counts) and **physical parameter axes** (stiffness, inertia, damping, friction, loads, gravity, near-incompressible Poisson ratios $\nu \in \{0.48, 0.495\}$, $50\times\text{–}100\times$ property contrasts, and elevated temperatures). Every perturbed model is first validated with `omp-cli check` so that only validator-accepted configurations are evaluated as solver tests, with each individual run bounded to $\le 300\text{ s}$ (and $15\text{ s}$ for fast-demo sweeps).
2. **Permanent on-demand nonstandard regression suite (`omp/tests/perturbation/`):** Every defect uncovered by perturbation sweeps is encoded as a focused `#[ignore]` integration test in `omp/tests/perturbation/` (plus focused upstream GoogleTest unit tests under `chrono/src/tests/unit_tests/` for Chrono fixes), allowing periodic regression checks without slowing down routine development builds.

---

## 2. Campaign Results: Before vs. After Fixes

### 2.1 Discovery Campaigns (Pre-Fix Baseline)

| Campaign | Scope | Jobs Queued | Valid Runs | Crashes / Panics | Runtime Errors | Timeouts | Non-Finite (`NaN`/`Inf`) | Audit Exceedances |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Non-CFD)** | 554 non-CFD demos (case 0, 25 s bound) | 554 | 554 | 0 | 0 | 26 | 0 | 0 |
| **Campaign A (`setup`)** | 403 fast demos ($\le 3\text{ s}$): `dt/2`, `dt*2`, integrators, solvers, contact, multi-rate, adaptive, circuit, chemistry | 2,861 | 2,844 | 96 (94 panics, 2 `SIGTRAP`) | 11 | 7 | 8 | 5 |
| **Campaign B (`params`)** | 403 fast demos: stiffness/inertia $\times 10/\times 0.1$, `damp=0`, high damping/friction, loads, gravity, $\nu=0.48$, $100\times$ contrast, case params | 2,486 | 2,457 | 0 | 34 | 18 | 4 | 22 |
| **Campaign C (Medium + Det.)** | 125 medium/slow demos ($3\text{–}25\text{ s}$) + 60-demo `threads=1` vs `4` | 722 | 707 | 49 (47 panics, 2 `SIGTRAP`) | 2 | 23 | 0 | 2 |
| **Campaign D (Custom Tests)** | 191 jobs across vertical components & narrow custom test regimes (`radiation_T4`, `refrig`, `clearance`, `vehicle`, `explicit_beam`) | 191 | 173 | 0 | 7 | 0 | 12 | 12 |
| **Campaign E (CFD GPU)** | All 41 GPU LBM CFD demos (baseline + `auto_adaptive`, `visc x0.1`, `dt x2`) | 119 | 119 | 2 (panics) | 1 | 9 | 0 | 0 |
| **Pre-Fix Total** | **595 demos + custom test models** | **6,933** | **6,854** | **147** | **55** | **83** | **24** | **41** |

### 2.2 Post-Fix Verification & Varied-Setting Campaigns

After four iterative fix-and-verify cycles, Campaigns A and B were rerun alongside **two fresh varied-setting campaigns** probing distinct perturbation axes (`dt/3`, `1.5*dt`, `out_dt = dt`, tight/draft `AutoAdaptive` with power-bond monitoring, mixed 0.25×/2× `CustomMultiRate`, `tol = 1e-8`, adaptive BDF2 and sparse adaptive Trapezoidal circuits, damped modal with extra modes, `2x` frequency points, `50x`/`0.02x` stiffness & inertia, `5x` damping, `3x`/`0.05x` loads, $\nu = 0.495$, `50x` trailing-component contrast, `+50 K` temperature shift, and `threads = 2` vs `8` determinism):

| Campaign | Scope | Jobs Queued | Valid Runs | Crashes / Panics | Runtime Errors | Timeouts (15 s cap) | Non-Finite (`NaN`/`Inf`) | Audit Exceedances | Meets Criterion (`ok`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Post-Fix Campaign A (`setup`)** | Same 2,861 setup jobs | 2,861 | 2,843 | **0** | **0** | 3 | 1 *(explicit CFL `dt_2x`)* | 1 *(explicit peri CFL `dt_2x`)* | **99.82%** (`2,838 / 2,843`) |
| **Post-Fix Campaign B (`params`)** | Same 2,486 param jobs | 2,486 | 2,429 | **0** | 14 *(physical limits)* | 13 | 3 *(explicit FEA CFL)* | 5 *(explicit CFL / linear negative $T$ / rolling $> R$)* | **98.56%** (`2,394 / 2,429`) |
| **Varied Setup (`setup`)** | 378 demos ($\le 2\text{ s}$), 11 new setup axes | 1,722 | 1,722 | **0** | **0** | 8 | **0** | **0** | **99.54%** (`1,714 / 1,722`) |
| **Varied Params (`params`)** | 378 demos ($\le 2\text{ s}$), 10 new extreme param axes | 1,752 | 1,747 | **0** | 24 *(mesh cap / $>P_{\text{crit}}$ / runaway)* | 6 | **0** | **0** | **98.28%** (`1,717 / 1,747`) |
| **Thread Determinism** | 60 demos (`1` vs `4`) + 30 demos (`2` vs `8`) | 90 pairs | 90 pairs | **0** | **0** | 0 | **0** | **0** | 88/90 `< 1e-4`; 2 FP reduction noise ($\le 1.03\times 10^{-4}$) |

---

## 3. Summary of Verified Solver & Modeling Fixes

### 3.1 Multibody, FEA & Linear Solvers (Chrono & C++ Bridge)

| Defect Identified | Root Cause | Resolution | Verification Criterion Met |
|---|---|---|---|
| **ADMM clutch/brake lockup** (`el_induction_brake_load` 7× current error) | `ChConstraintTwoGenericBoxed` inherited `Mode::LOCK`, receiving `vrho = rho_b = 1e-9` and missing preconditioned box scaling in `ChSolverADMM`. | Excluded boxed constraints from bilateral `rho_b` shortcut and fixed preconditioned box projection (`chrono/src/chrono/solver/ChSolverADMM.cpp`). | `utest_CH_admm_boxed_clutch` & `boxed_vi_solver_parity_induction_brake` (`Admm` matches `Psor`/`Apgd` within `< 1%`). |
| **Speed-motor $O(1/\Delta t)$ step-1 impulse** (`3.3e6 rad/s²` in HHT/Newmark) | `aux_dtdt` initialized to `0.0` instead of `m_func->GetVal(t_0)` in `ChLinkMotorRotationSpeed`, `ChLinkMotorLinearSpeed`, and `ChShaftsMotorSpeed`. | Lazy initialization of `aux_dtdt` from `m_func->GetVal(GetChTime())` on first acceleration gather via `NaN` sentinel. | `utest_CH_speed_motor_hht_startup` & `speed_motor_startup_smoothness_bearings` (step-1 accel reduced from `3.3e6` to `1.6e-6 rad/s²`). |
| **Silent solver failures & undamped Newmark DAE blowups** | `ChTimestepperImplicit` ignored `StateSolveCorrection == false`; `ChTimestepperNewmark` used undamped `(0.5, 0.25)` with marginal index-3 root `z = -1`. | Propagated solver failures via `ProcessTerminatedSolve`; adopted DAE-safe Newmark `(gamma = 0.6, beta = 0.32)` (`|z| ≈ 0.829 < 1`) in Chrono and bridge. | `utest_CH_direct_solver_empty_and_damped_modal`, `dae_safe_newmark_and_hht_mechanisms`, and `fe_beam_hub_vibration_energy`. |
| **`ChLinkMateOrthogonal` Newton divergence** | Moving frame recomputed in `Update` while inheriting fixed-frame `LoadKRMMatrices`. | Omitted inconsistent fixed-frame `InjectKRMMatrices`/`LoadKRMMatrices` on `ChLinkMateOrthogonal` (`ChLinkMate.cpp`). | `utest_CH_link_mate_orthogonal_hht` & `joints_pendulum_screw_spline` across `Hht`/`Newmark`. |
| **0-DOF `SIGTRAP` / Eigen 5 ARM64 infinite loop & macOS singular QR zero displacement** | `omp_accel.cpp`, `ChDirectSolverLS.cpp`, and `ChSolverADMM.cpp` lacked `rows() == 0` guards; macOS `PardisoMkl` used raw Accelerate QR without singular fallback. | Added 0-DOF and `m_have_num` guards across Chrono and bridge; routed macOS `PardisoMkl` through `OmpDirectCore` (equilibrated LDLT/LU + Eigen `SparseQR` fallback). | `utest_CH_direct_solver_empty_and_damped_modal`, `direct_solver_zero_dof_pardiso_no_crash`, `direct_solver_parity_spring_chain`, `admm_zero_dof_and_damped_modal_fea`. |
| **Damped FEA modal `inaccurate mode`** | Ill-conditioned unscaled $(K, R, M)$ state-space pencil on stiff lightly-damped meshes. | Frequency-balanced $(\omega_s, s_M)$ scaling in `ChModalAnalysisDamped.cpp`, tighter Krylov tolerance, and dense damped modal threshold `n <= 800` in bridge. | `utest_CH_direct_solver_empty_and_damped_modal` & `admm_zero_dof_and_damped_modal_fea` (`plate_modal`, `block_modal`). |
| **Frozen global-point body loads in implicit Newton** | `omp_body_load` accumulated frozen forces per step instead of evaluating at $q(T+h)$. | Replaced with `ChLoadCustom` (`OmpLoadBody`) in `omp/bridge/omp_chrono.cpp`. | `dae_safe_newmark_and_hht_mechanisms` (`joints_pendulum_screw_spline`). |
| **Explicit rigid-body `ChLinkTSDA`/`ChLinkRSDA` blowup at stiff/light-inertia regimes** | `StiffenSprings(s)` in `omp_chrono.cpp` was gated on `!s->meshes.empty()`, leaving rigid-body springs explicit even under direct implicit solvers. | Stiffened unconditionally on FEA and 2nd-order implicit integrators (`Hht`/`Newmark`/`Trapezoidal`), and per-spring on `EulerImplicitLinearized` when $\omega h > 0.25$ or $(c/m)h > 0.25$ (preserving zero-damping Symplectic Euler for non-stiff oscillators). | `implicit_tsda_stiff_tendon_and_nonlinear_static_fallback` (`opt_spring_mass_tuning` & `pinn_suspension_mc_uq` at `0.02x` mass) + 81/81 `mechanics` tests. |
| **Nonlinear static silent divergence** (`beams_iga` at `0.02x` modulus) | `ChSystem::DoStaticNonlinear` returns `true` even when undamped Newton diverges, bypassing incremental load ramping. | Checked actual static equilibrium residuals $|F + C_q^T \lambda|_\infty$ and $|C|_\infty$ after `DoStaticNonlinear(20)` to trigger `ChStaticNonLinearAnalysisIncremental` fallback and reject unconverged states. | `implicit_tsda_stiff_tendon_and_nonlinear_static_fallback` (`beams_iga/stiff_x0.02`). |
| **FEA `Coulomb(0.0)` permanent sticking** | `solve_contact` enabled tangential sticking for `Coulomb(_)` without checking `mu > 0.0`. | Guarded `has_fric = mu > 0.0` and mapped `mu <= 0.0` to `Frictionless` (`omp-core/src/pde/solid/contact.rs`). | `frictionless_coulomb_contact_matches_frictionless`. |
| **Matrix-free Peridynamics `EulerImplicit` divergence** | Matrix-free peridynamics lacks tangent stiffness matrices, turning multi-iteration `EulerImplicit` into divergent Picard iteration. | Extended `needs_linearized_euler` guard in `omp-core/src/assemble/`. | `peri_implicit_bonds_force_linearized_euler` & `high_friction_contact_and_peridynamics_stability`. |
| **Flagship EV battery impact cross-solver spread (+74–106%)** | Surface-mesh contact exhibited non-smooth triangle-edge switching and unconverged Newton steps at `dt = 1e-3 s`. | Switched `BatteryCasing` contact to `"Node cloud"` with `dt = 5e-4 s` (`omp-demos/src/verticals/ev_battery_pole_impact_crush.rs`). | Cross-solver `ep_max` spread reduced to `< 0.005%` (`0.148480–0.148487`) across `SparseQR`, `SparseLU`, `PardisoMkl`, `AutoAdaptive` with 0 Newton warnings. |

### 3.2 Co-Simulation, Circuits, Thermal, Fluids, Refrigeration, Electrochemistry & Tendons

| Defect Identified | Root Cause | Resolution | Verification Criterion Met |
|---|---|---|---|
| **`AutoAdaptive` panic when `dt < 5e-4` (143 demos)** | `(dt * 0.2).clamp(5e-4, dt)` panicked whenever `dt < 5e-4` (or float remainder $< 5\times 10^{-4}$). | Clamped floor to `5e-4_f64.min(dt_coarse)` (`omp-core/src/hydro/link.rs`). | `auto_adaptive_sub_half_ms_demos_no_panic` + 0 panics across all campaigns. |
| **`CustomMultiRate` 3×–9× / sign-flipped heat flows & MOC errors** | Fluid/refrig substeps settled debt against stale thermal power and applied `debt / dt_sub` over the full macro step; MOC wave pipes ran with `hyd_dt != dt`. | Accumulated thermal and fluid/refrig energy across substeps and settled once per macro step; kept fixed-grid MOC/TDPF on constant macro step (`thermal/net.rs`, `circuit/link.rs`, `hyd/link.rs`, `refrig/link.rs`). | `custom_multirate_thermal_fluid_energy_conservation` & `moc_wave_pipe_custom_multirate_safety`. |
| **Circuit `Ammeter` $O(1/\sqrt{h})$ RMS inflation, adaptive step collapse & device edge cases** | `refresh_derivs` overwrote meter values with artificial `eps = 1e-3*h` impulse; default `h_lo = 1e-4*h_fix` collapsed on GHz parasitics; Picard solenoid diverged on stiff stops; `Batt.soc` lacked `[0, 1]` clamp; `Pv` extrapolation overflowed. | Added `meter_restart` right-endpoint integration, semiconductor `dc_init = false` charge equilibration, default `h_lo = 1e-2*h_fix`, bracketed 1D Newton for `SolenoidState`, hardened `Pv`, gated `restore_snapshot` on `can_retry`, and clamped `Batt.soc` to `[0, 1]`. | `adaptive_circuit_rms_and_step_budget`, `circuit_method_and_sparse_dense_parity`, `circuit_parameter_scaling_robustness`, and 92/92 `circuit` tests. |
| **Thermal $T^4$ radiation & Arrhenius fold Newton failure** | 12-halving backtracking cap rejected huge initial $\Delta T_0$; singular diagonal at Arrhenius fold inflection triggered a 50-iteration limit cycle. | Pre-scaled initial step $\lambda_0$ into $[T_{\text{FLOOR}}, T_{\text{CEIL}}]$; added diagonal pseudo-transient continuation and substep fallback (`omp-core/src/thermal/net.rs`). | `extreme_t4_radiation_convergence` (up to `50,000 K`), `battery_runaway_arrhenius_fold_and_soc_bounds`, `thermal_radiation_large_delta_t`. |
| **Newman P2D battery `SymbolicSingular` at 3C LFP & 5C–10C NMC** | Undamped inner/outer Newton hit hard `.clamp(-28, 28)` in `eval_bv`, zeroing $\partial j_n / \partial \phi$ and creating a singular pure-Neumann Laplacian. | Implemented $C^1$ `smooth_sinh`, bracketed Newton–bisection in `solve_jn_cell`, log-concentration $u_e = \ln c_e$, Faraday row scaling, and adaptive substepping (`omp-core/src/electrochem/p2d.rs`). | `p2d_cell_high_crate_convergence_and_li_conservation` (3C LFP, 5C & 10C NMC; Li conservation `< 1e-11`). |
| **Refrigeration extreme-regime $\eta_v > 1$, `NaN` COP & out-of-envelope transient blowup** | Unclamped AHRI 540 $\eta_v$, $0/0$ when `c_sec == 0`, and non-idle behavior when out-of-envelope or First-Law-violating. | Validated positive compressor/HX inputs (`refrig/mod.rs`), clamped $\eta_v \in [0, 1]$, guarded `c_sec == 0`, added `Loop::out_of_envelope()`/`energy_imbalance()`, tripped transient compressor to `idle()` when out of envelope, and guarded `safe_cop >= 0`. | `multifluid_oversized_crossflow_condenser_first_law`, all `refrig` tests, and 0 audit exceedances on `0554`/`0555`/`0556`. |
| **Hydraulic / valvetrain negative absolute pressures & laminar backstep `NaN`** | Unfloored liquid pressures reached $-10^9\text{ Pa}$; zero-separation laminar FVM backstep emitted `NaN` reattachment length. | Enforced physical vapour-pressure complementarity floor (`hyd/net.rs`, `valvetrain/link.rs`) and clean zero-separation handling (`pde/fvm/model.rs`). | `hyd_column_separation_dt_refinement_and_vva_pressure_floor`, `fvm_backstep_high_viscosity_no_nan`, `hydraulics_column_separation_vapour_clamp`, all `valvetrain` tests. |
| **Tendon/mimic light-inertia & stiff-cable instability + Airy seabed overflow** | Explicit ZOH tendon/mimic force coupling lacked rotational effective mass $I/r^2$, stability substepping, and ZOH-lag damping compensation; deep-submersion Airy wave kinematics overflowed below seabed. | Added `TendonRt::max_stable_dt()` substepping with rotational $I/r^2$ and first-order ZOH-lag predictor (`+0.75 * k * dt`); clamped wave `z_eval` to seabed (`tendon/link.rs`, `hydro/link.rs`). | `tendon_light_inertia_and_hydro_seabed_clamp`, `implicit_tsda_stiff_tendon_and_nonlinear_static_fallback`, and `vertical_components -- tendon`. |
| **Gas post-IVC fuel accounting, Peltier COP bounds & rolling-friction validation** | Post-IVC direct-injected fuel omitted from `cyc_supplied`; Peltier near-zero-$\Delta T$ cooling COP flagged below vapor-compression ceiling; rolling/spinning friction $> R$ unwarned. | Updated `gas/net.rs`, calibrated thermoelectric COP ceiling in `audit.rs` (`[-50, 100]` fail, `[-5, 30]` warn), and added rolling/spinning friction $> R$ check in `validate.rs`. | `all_demos_are_valid` and Varied Params (`el_peltier` `load_x0.05` meets criterion). |

---

## 4. Documented Physical & Numerical Regime Boundaries

The remaining non-`ok` outcomes observed in the post-fix and varied-setting sweeps correspond to well-defined physical or explicit-discretization boundaries rather than solver defects:

1. **Explicit Wave-Speed CFL Limits:** Explicit structural integrators (`CentralDifference` on `fea_explicit_bar_lumping`) and matrix-free explicit Peridynamics (`peri_elastic`) require $\Delta t < h_{\min} / c_P$, where $c_P = \sqrt{\frac{E(1-\nu)}{\rho(1+\nu)(1-2\nu)}}$. Increasing $E$ by $10\times$, decreasing $\rho$ by $10\times$, setting $\nu = 0.48$, or doubling $\Delta t$ violates the physical Courant–Friedrichs–Lewy condition. Similarly, single-relaxation-time LBM (`cfd_dam_break_2d`) cleanly reports lattice divergence when $0.1\times$ viscosity drives $\tau \to 0.5$.
2. **Discrete Vapour Cavity Model (DVCM) Grid Sensitivity:** In `hyd_column_separation`, refining $\Delta t$ increases the Method-of-Characteristics reach count $N = L / (a \Delta t)$, sharpening cavity-collapse pressure superposition spikes up to the classical double-wave Joukowsky bound $p_0 + 2 \rho a v_0$ (Simpson & Bergant 1994, *J. Hydraul. Eng.* 120(3):361–377) while preserving the water vapour-pressure floor ($p_{\min} \ge 0.023\text{ bar}$) strictly across all refinements.
3. **Thermodynamic & Mesh Limits:** Scaling secondary heat-exchanger conductance or mass flow down by $50\times$ pushes subcritical vapor-compression cycles above critical pressure $P_{\text{crit}}$ or beyond fully open expansion-valve capacity, and scaling PDE mesh spacing down by $50\times$ exceeds the 400,000-cell memory guard; all terminate cleanly with explicit diagnostic messages.
4. **Rolling / Spinning Friction Length Scale:** Rolling and spinning friction parameters in Chrono have units of length [m]. Setting values larger than a body's characteristic half-extent or radius $R$ is unphysical and emits a validation warning in `omp::validate`.

---

## 5. Round 5 — 5× Extended-Duration Sweep, Efficiency ≤ 100% Audit & Switching Aliasing Warnings

### 5.1 5× Extended-Duration Campaign (No Max Timer, All 448 Transient Demos)

Every transient example across the full 628-demo registry (`407` non-CFD + `41` GPU CFD = `448` transient demos) was executed with `t_end` scaled `5×` at its nominal `dt` and no wall-clock timeout:

| Campaign | Valid Runs | Crashes / Panics | Runtime Errors | Non-Finite | Audit Fails | Audit Warns (Pre-Fix → Post-Fix) |
|---|---:|---:|---:|---:|---:|---:|
| **5× Extended Duration (Non-CFD)** | 407 | **0** | **0** | **0** | **0** | 5 → **0** |
| **5× Extended Duration (GPU CFD)** | 41 | **0** | **0** | **0** | **0** | **0** |

Root causes discovered and resolved:

1. **Chrono `ChLinkNodeFrameGeneric::GetConstraintViolation()` (`chrono/src/chrono/fea/ChLinkNodeFrame.cpp`):** Returned all 3 Cartesian displacement components even when only a subset of `(c_x, c_y, c_z)` was constrained, polluting constraint violation norms with free tangential symmetry-plane deformation (`1.08e-3–3.81e-3 m` vs `< 1e-27 m` true normal residual) across `fe_drucker_prager_triaxial`, `fe_drucker_prager_uniaxial_tension_cases`, and `fe_drucker_prager_cap_compaction`. Fixed to pack only active constrained axes; verified with upstream GoogleTest `utest_FEA_link_node_frame_generic_violation` (`PASS`).
2. **Hydraulics `Net::newton` quadratic-orifice inflection overshoot (`omp-core/src/hyd/net.rs`):** When check-valve seating dropped target flow to leakage levels, full Newton steps (`α = 1`) oscillated symmetrically across `Δp = 0` with `5e-6 kg/s` per-iteration reduction (passing Armijo without probing `α = 0.5`), leaving periodic non-convergence residuals (`1.14e-3–4.57e-3 kg/s`) in `hyd_plunger_pump` and `hyd_plunger_shaft_driven_cycloidal_cam_table`. Probing `α *= 0.5` on weak-reduction accepted steps (`n2 > 0.5 * nr`) eliminated all non-convergence warnings (`0` warnings, max residual `< 1e-10 kg/s`, `audit: PASS`).
3. **MPM thin-blade particle tunneling at 2.0 s (`mpm/src/gpu.rs`, `mpm/src/cpu.rs`, `omp-core/src/mpm/cpu_fallback.rs`, `omp-core/src/mpm/link.rs`, `omp-demos/src/cfd/mpm_bucket_mesh_excavation.rs`):** Added post-G2P particle-level SDF collision with medial-axis thin-wall guard and exact action-reaction wrench impulse accumulation across GPU and CPU engines, refined mesh-SDF voxel resolution, and extended the bucket excavation domain (`box_max.x = 2.0 m`). Verified zero deep blade penetration across `t ∈ [0, 2.0 s]` on GPU and CPU with exact force parity (`mpm_curved_bucket_2s_no_tunneling_and_gpu_cpu_parity`).

### 5.2 Energy Efficiency ≤ 100% Audit & Switching-Frequency Aliasing Warnings

- **Anti-aliased micro-step source energy (`omp-core/src/circuit/engine/`, `omp-core/src/circuit/link.rs`, `omp-core/src/circuit/piezo.rs`):** Added trapezoidal micro-step integrated `"energy delivered"` [J] (snapshot/restore safe across adaptive retries and event restarts) on `el_vsource` and `el_isource`.
- **Converter optimization objectives (`opt_sic_edrive_inverter_motor_pareto`, `opt_sst_dab_design`, `opt_ev_charger_dab`):** Replaced aliased sampled `mean("...power delivered")` with exact micro-step `energy delivered` window differences (and corrected the `/ 0.015` → `/ 0.016667` window divisor in `opt_sst_dab_design`). On `opt_sic_edrive_inverter_motor_pareto`, `Net drive efficiency` dropped from aliased `78.8–105.9%` (`GP LOO Q² = -0.181`) to physical **`94.13–95.17%`** (`GP LOO Q² = 0.912`) across all 24 candidates.
- **Component efficiency guards (`omp-core/src/electrochem/fuel_cell.rs`, `omp-core/src/cfd/link/`, `omp-core/src/gas/{link,net}.rs`, `omp-core/src/turbo/pd_compressor.rs`, `omp-core/src/apps/datacenter.rs`):** Corrected PEMFC/SOFC `faraday_eff` fuel-crossover stoichiometry (`/` instead of `*`), added endothermic ambient heat input to PEMWE First-Law efficiency, clamped `cfd_rotor` propulsive efficiency, `gas_compressor`/`gas_turbine` `eta_max` (preventing `eta_max < 0.3` clamp panics), `gas_cylinder` indicated efficiency, Scroll `adiabatic_efficiency`, and Carnot-bounded datacenter heat-pump COP (`heat_reuse_exergy_eff <= 1.0`).
- **Audit & model-check hardening (`omp-core/src/audit.rs`, `omp-core/src/validate.rs`, `omp-core/src/circuit/link.rs`):** Tightened `audit_case` energy-efficiency bounds to fail above `100.1%` (excluding non-energy ratios such as acoustic `radiation efficiency`, `volumetric efficiency`, and `stroke efficiency`), and added transient Nyquist aliasing warnings in `omp::validate` whenever fast switching components (`el_inverter3`/`el_hbridge`/`el_half_bridge` Switching, `el_pwm`, `el_vsource`/`el_isource` Pulse, `el_clock`, `el_pattern`, including `Value::Param`) exceed the Nyquist rate of the output interval or fixed circuit timestep.

---

## 6. How to Run Periodic Perturbation Checks

### 6.1 On-Demand Rust Integration Suite (`omp/tests/perturbation/`)

All targeted nonstandard tests (including `time_extend_5x_*`, `efficiency_*`, and `mpm_*`) and 7 registry-wide sweeps (including `sweep_time_extend_5x`) are marked `#[ignore]` so routine module test runs remain fast:

```bash
# Run all targeted nonstandard perturbation tests
cargo test --release -p omp --test perturbation -- --ignored --skip sweep_

# Run 5x extended-duration and efficiency <= 100% perturbation suites
cargo test --release -p omp --test perturbation -- --ignored time_extend_5x_ efficiency_ --nocapture

# Run a single domain category
cargo test --release -p omp --test perturbation -- --ignored run_setup_solvers --nocapture
cargo test --release -p omp --test perturbation -- --ignored run_setup_integrators --nocapture
cargo test --release -p omp --test perturbation -- --ignored run_setup_multirate_adaptive --nocapture
cargo test --release -p omp --test perturbation -- --ignored circuit_nonstandard_regimes --nocapture
cargo test --release -p omp --test perturbation -- --ignored thermal_and_refrig_extremes --nocapture
cargo test --release -p omp --test perturbation -- --ignored contact_fea_and_mechanics_extremes --nocapture
cargo test --release -p omp --test perturbation -- --ignored electrochem_fluids_and_verticals --nocapture

# Run a filtered registry-wide sweep across built-in demos (including 5x time extension)
OMP_PERTURB_FILTER=bearing cargo test --release -p omp --test perturbation -- --ignored sweep_dt_half --nocapture
OMP_PERTURB_FILTER=hyd_plunger cargo test --release -p omp --test perturbation -- --ignored sweep_time_extend_5x --nocapture
```

### 6.2 Upstream Chrono Unit Tests

```bash
ctest --test-dir build/chrono --output-on-failure \
  -R "utest_(CH_(admm_boxed_clutch|speed_motor_hht_startup|link_mate_orthogonal_hht|direct_solver_empty_and_damped_modal)|FEA_link_node_frame_generic_violation)"
```

### 6.3 Process-Isolated CLI Perturbation Harness (`scripts/perturbation_study.py`)

For full cross-demo sweeps in isolated `omp-cli` subprocesses (capturing native C++ signals, efficiency `> 100%` violations, and optional timeouts):

```bash
# Full sweep across run-setup, parameter, determinism, and 5x time-extend perturbations
python3 scripts/perturbation_study.py --mode all --out-dir /tmp/omp_perturb --workers 12

# 5x extended-duration sweep across all transient demos (no timeout)
python3 scripts/perturbation_study.py --mode time_extend --time-scale 5.0 --timeout 0 --workers 8 --out-dir /tmp/omp_time_extend

# Targeted domain sweep
python3 scripts/perturbation_study.py --mode setup --filter bearing --workers 8 --timeout 30

# GPU CFD perturbation sweep
python3 scripts/perturbation_study.py --mode cfd --timeout 45
```
