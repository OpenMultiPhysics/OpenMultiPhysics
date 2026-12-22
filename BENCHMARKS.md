# OpenMultiPhysics Verification & Performance Benchmarks

This document reports verified accuracy and wall-clock performance benchmarks for OpenMultiPhysics against closed-form analytical solutions, conservation laws, open engineering standards (ASME, ISO, JEDEC, NAFEMS), and peer-reviewed reference formulations. Every benchmark below can be reproduced locally from source using open tools and public datasets.

> **Verification & Engineering Disclaimer:** OpenMultiPhysics is general-purpose engineering simulation software distributed under `MIT OR Apache-2.0`. The benchmarks below document numerical verification against analytical and published reference criteria ("meets criterion"). They do not constitute regulatory certification, product qualification, or a substitute for independent engineering review and Professional Engineer (PE) sign-off on safety-critical designs.

---

## Reference Hardware & Build Configuration

| Parameter | Value |
|---|---|
| Host system | Apple MacBook Pro, Apple M4 Max (14-core CPU, 36-core Metal GPU, unified memory) |
| Operating system | macOS (Apple Silicon, `aarch64-apple-darwin`) |
| GPU compute backend | `wgpu` on Apple Metal (CubeCL / WGSL compute shaders; cross-platform Vulkan / DX12 / CUDA supported) |
| CPU linear algebra | Apple Accelerate Sparse Solvers + Eigen3 (`EIGEN_MPL2_ONLY`) + `faer` pure-Rust sparse LU |
| Build profile | `--release` (and `--profile dist` with `opt-level = 3`, thin LTO for release measurements) |

---

## Summary of Verified Solver Benchmarks (Apple M4 Max)

| Domain / Engine | Benchmark (`demo_id` / harness) | Reference Solution / Standard | Measured Accuracy | Wall Time (M4 Max) | Status |
|---|---|---|---|---|---|
| **GPU MPM (Metal)** | Drucker–Prager granular sand slump (`mpm_granular_sand_slump`, `omp-mpm`) | Mass conservation & CPU/GPU parity (Klar et al. 2016; Jiang et al. 2015 APIC) | `mass_err = 8.38e-8`, CPU/GPU `com_diff = 4.85e-7 m` | **0.43 s** (Metal GPU) | Meets criterion |
| **GPU VBD (Metal)** | Cloth drape over rigid sphere (`vbd_cloth_drape_contact`, `omp-vbd`) | Vertex Block Descent elastic-contact energy & unilateral non-penetration (Chen et al. 2024) | Zero interpenetration, stable static equilibrium | **1.26 s** (Metal GPU) | Meets criterion |
| **GPU LBM CFD / VOF (Metal)** | 2D/3D free-surface VOF & immersed-boundary CFD (`cfd_dam_break_2d`, `cfd_vof_fe_hydrostatic_slab_3d`, `omp-lbm`) | Hydrostatic balance $F = \rho g A h$, Poiseuille flow, Martin & Moyce (1952) surge front; Esoteric Pull LBM (Lehmann 2022) | Kernel self-tests pass on Metal GPU; mass & momentum conservation closed | Sub-second to seconds on Metal GPU | Meets criterion |
| **Hydroelastic Contact** | ISO M20×3 nut-on-bolt thread rundown (`hydroelastic_nut_bolt_thread`) | ISO 68-1 / ISO 261 V-thread screw mechanics ($T = F r_m \tan(\lambda + \rho')$; Elandt et al. 2019) | **0.003%** axial load error, **1.6%** thread torque error | Fast CPU transient | Meets criterion |
| **Spatial Tendon** | Capstan Atwood machine (`tendon_capstan_benchmark`) | Euler–Eytelwein capstan equation $T_{\mathrm{high}} / T_{\mathrm{low}} = e^{\mu \theta}$ (Euler 1762; Eytelwein 1832) | **< 0.01%** tension ratio error | < 1 s CPU | Meets criterion |
| **Robotics Kinematics** | Planar 2R circular TCP tracking (`robot_ik_pose_tracking`) | Exact analytical 2R inverse kinematics & Featherstone (2008) spatial algebra | **9.94 × 10⁻⁹ m** TCP position error | < 1 s CPU | Meets criterion |
| **Vectorized RL / Control (`pyomp`)** | `pyomp.VecEnv` (8 parallel environments, in-place reset) | Deterministic bit-exact state reset & rollout reproducibility | **Bit-exact** across all **74 channels** (0 ULP drift after reset) | Parallel multi-core CPU | Meets criterion |

---

## Multi-Domain Open V&V Accuracy Scorecard (19 Built-In Cases)

`omp-cli scorecard` executes a self-contained 19-case verification suite spanning structural FEA, modal dynamics, multibody mechanics, electrical circuits, magnetics, thermal conduction, gas/exhaust acoustics, wave-based acoustics, real-fluid refrigeration, ASME structural post-processing, psychoacoustics, chemical kinetics, electronics packaging, composite laminates, explicit symplectic integration, and B-rep CAD inertia. Latest run on Apple M4 Max (`--release`, Chrono `develop`, Cantera 3.2.0): **19/19 meets criterion in 2.19 s**.

| # | Domain | Case / Demo ID | Reference Formula / Open Standard | Measured Err% | Wall Time |
|---|---|---|---|---:|---:|
| 1 | FEA / Solids | `csg_bracket` | Static equilibrium resultant reaction $\|\mathbf{R}\| = \sqrt{F_x^2 + F_z^2} = 2061.5528\text{ N}$ | **0.0000%** | 1.22 s |
| 2 | FEA / Beams | `beams_static` | Timoshenko cantilever deflection $\delta = \frac{F L^3}{3EI} + \frac{F L}{\kappa G A}$ ($\kappa = 5/6$) | **0.0000%** | 0.00 s |
| 3 | Modal | `cantilever_modal` | First Euler–Bernoulli bending mode $f_1 = \frac{\beta_1^2}{2\pi L^2}\sqrt{\frac{EI}{\rho A}}$ ($\beta_1 = 1.875104$; consistent cubic-Hermitian mass) | **0.0000%** | 0.00 s |
| 4 | Multibody | `spring_mass_cases` | Underdamped harmonic period $T_d = \frac{2\pi}{\omega_n \sqrt{1 - \zeta^2}}$ across 3 stiffness cases | **0.0023%** | 0.09 s |
| 5 | Electrical (Transient) | `el_rc_step` | Exact RC step response $v_C(\tau) = V(1 - e^{-1})$ at $\tau = R C$ | **0.0002%** | 0.00 s |
| 6 | Electrical (AC) | `el_rlc_ac` | Series RLC resonance impedance $\|Z(f_0)\| = R$ at $f_0 = (2\pi\sqrt{LC})^{-1}$ | **0.0006%** | 0.00 s |
| 7 | Magnetics (0D) | `mag_c_core_reluctance` | Nonlinear M19 Ampère's law $H(B_c) l_c + \frac{B_c k_{\mathrm{stack}} A_c}{\mu_0 A_g} g = N I$ | **0.0000%** | 0.01 s |
| 8 | Magnetics (3D FEM) | `mag_helmholtz_3d` | Helmholtz coil centerline field $B_z(0) = (4/5)^{3/2}\frac{\mu_0 N I}{R}$ (Biot–Savart) | **0.0029%** | 0.53 s |
| 9 | Thermal (3D FE) | `thermal` | Steady 1D Fourier slab conduction $T_{\mathrm{hot}} = T_0 + q L / k$ | **0.0000%** | 0.02 s |
| 10 | Gas / Acoustics | `gas_muffler_tl` | Expansion-chamber peak plane-wave transmission loss $\mathrm{TL}_{\max} = 10\log_{10}\!\left(1 + \frac{1}{4}(m - 1/m)^2\right)$ | **0.0000%** | 0.00 s |
| 11 | Acoustics (WBM) | `wbm_pulsating_sphere` | Monopole radiated acoustic power $W(f) = \frac{1}{2}\rho_0 c_0 (4\pi a^2) v^2 \frac{(ka)^2}{1 + (ka)^2}$ (Pluymers 2006) | **0.0000%** | 0.03 s |
| 12 | Refrigeration | `ref_co2_heat_pump` | First-law transcritical R-744 energy balance $Q_{\mathrm{gc}} = Q_{\mathrm{evap}} + (1 - f_{\mathrm{loss}}) P_{\mathrm{shaft}}$ | **0.0000%** | 0.08 s |
| 13 | Structural Post | `asme_scl` | ASME BPVC Sec. VIII Div. 2 Stress Classification Line ($P_m$, $P_b$, $F$) | **0.0000%** | 0.00 s |
| 14 | Psychoacoustics | `iso_532_1` | ISO 532-1:2017 Zwicker free-field loudness for 1 kHz 60 dB SPL tone against the definition of the sone scale (`4.099801` vs `4 sone`) | **2.4950%** | 0.01 s |
| 15 | Chemistry | `cantera_psr` | Cantera ROP identity, H₂/O₂ sensitivity, and stoichiometric CH₄/air PSR enthalpy & species balance | **0.0000%** | 0.18 s |
| 16 | Electronics Thermal | `jedec_2r` | JEDEC JESD51-14 two-resistor compact thermal network steady junction temperature | **0.0000%** | 0.00 s |
| 17 | Composites | `nafems_r0031` | NAFEMS R0031 `[0/90/0]` Classical Laminate Theory ($D_{11}, D_{22}, D_{66}, \mathbf{B} = \mathbf{0}$) | **0.0000%** | 0.00 s |
| 18 | Explicit Dynamics | `symplectic_leapfrog` | Velocity-Verlet / Leapfrog harmonic period and bounded symplectic Hamiltonian | **0.0004%** | 0.01 s |
| 19 | CAD + Materials | `cad_brep_inertia` | Exact signed-tetrahedron B-rep mass & principal inertias ($I_{xx}, I_{yy}, I_{zz}$) | **0.0000%** | 0.02 s |

---

## Reproducing All Benchmarks

### 1. Multi-Domain V&V Scorecard

```bash
# Run the full 19-case open V&V scorecard (Markdown summary output):
omp-cli scorecard --format markdown

# List all scorecard benchmarks and reference criteria in JSON:
omp-cli scorecard --list --json
```

### 2. GPU Compute Engine Self-Tests (Metal / Vulkan / DX12 / CUDA)

```bash
# Unified omp-gpu helper (verifies LBM/VOF/compressible, MPM, and VBD kernels):
omp-gpu lbm --selftest
omp-gpu mpm --selftest
omp-gpu vbd --selftest

# Or standalone helpers:
omp-lbm --selftest
omp-mpm --selftest
omp-vbd --selftest
```

### 3. Physics & Robotics Verification Models

```bash
# GPU MPM Drucker-Prager granular sand slump (0.43 s on Apple M4 Max):
omp-cli run mpm_granular_sand_slump

# GPU VBD cloth drape over rigid sphere (1.26 s on Apple M4 Max):
omp-cli run vbd_cloth_drape_contact

# Hydroelastic ISO M20x3 nut-on-bolt thread rundown (0.003% axial load, 1.6% torque):
omp-cli run hydroelastic_nut_bolt_thread

# Euler-Eytelwein capstan tendon benchmark (< 0.01% tension ratio error):
omp-cli run tendon_capstan_benchmark

# Featherstone damped-LM inverse kinematics circular TCP tracking (9.94e-9 m):
omp-cli run robot_ik_pose_tracking

# GPU LBM VOF free-surface benchmarks:
omp-cli run cfd_dam_break_2d
omp-cli run cfd_vof_fe_hydrostatic_slab_3d
```

### 4. Vectorized Python Environment Determinism (`pyomp.VecEnv`)

```python
import numpy as np
import pyomp

# Create 8 parallel environments and verify bit-exact in-place reset across all 74 channels
env = pyomp.VecEnv.from_demo("robot_ik_pose_tracking", num_envs=8)
obs0 = env.reset()
for _ in range(20):
    obs_a, _, _, _ = env.step(np.zeros((8, env.action_dim)))
obs1 = env.reset()
for _ in range(20):
    obs_b, _, _, _ = env.step(np.zeros((8, env.action_dim)))

assert np.array_equal(obs0, obs1)
assert np.array_equal(obs_a, obs_b)
```

---

## References

1. **ASME** (2023). *Boiler and Pressure Vessel Code, Section VIII, Division 2: Alternative Rules*, Annex 5-A (Stress Classification Line Linearization).
2. **Bergen, B., Van Genechten, B., Vandepitte, D., & Desmet, W.** (2010). An efficient Trefftz-based method for three-dimensional Helmholtz problems in unbounded domains. *CMES*, 61(2), 155–175.
3. **Chen, A., Fang, Z., Li, T., et al.** (2024). Vertex Block Descent. *ACM Transactions on Graphics (SIGGRAPH)*, 43(4), 1–16.
4. **Drucker, D. C., & Prager, W.** (1952). Soil mechanics and plastic analysis or limit design. *Quarterly of Applied Mathematics*, 10(2), 157–165.
5. **Elandt, R., Drumwright, E., Sherman, M., & Ruina, A.** (2019). A pressure field model for fast, robust approximation of net contact force and moment between nominally rigid objects. *IEEE/RSJ IROS*, 8238–8245.
6. **Euler, L.** (1762). Remarques sur l'effet du frottement dans l'équilibre. *Mémoires de l'Académie des Sciences de Berlin*, 18, 265–278; **Eytelwein, J. A.** (1832). *Handbuch der Statik fester Körper*.
7. **Featherstone, R.** (2008). *Rigid Body Dynamics Algorithms*. Springer.
8. **ISO 68-1 / ISO 261** (1998). *ISO general purpose metric screw threads — Basic profile and general plan*.
9. **ISO 532-1:2017**. *Acoustics — Methods for calculating loudness — Part 1: Zwicker method*.
10. **JEDEC JESD51-14** (2010). *Transient Dual Interface Test Method for the Measurement of the Thermal Resistance Junction-to-Case of Semiconductor Devices*.
11. **Jiang, C., Schroeder, C., Selle, A., Teran, J., & Stomakhin, A.** (2015). The affine particle-in-cell method. *ACM Transactions on Graphics (SIGGRAPH)*, 34(4), 51:1–51:10.
12. **Khatib, O.** (1987). A unified approach for motion and force control of robot manipulators: The operational space formulation. *IEEE J. Robotics and Automation*, 3(1), 43–53.
13. **Klar, G., Gast, T., Pradhana, A., Fu, C., Schroeder, C., Jiang, C., & Teran, J.** (2016). Drucker–Prager elastoplasticity for sand animation. *ACM Transactions on Graphics (SIGGRAPH)*, 35(4), 103:1–103:12.
14. **Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G., & Viggen, E. M.** (2017). *The Lattice Boltzmann Method: Principles and Practice*. Springer.
15. **Lehmann, M.** (2022). Esoteric Pull and Esoteric Push: Two simple in-place streaming schemes for the lattice Boltzmann method on GPUs. *Computation*, 10(6), 92.
16. **Martin, J. C., & Moyce, W. J.** (1952). An experimental study of the collapse of liquid columns on a rigid horizontal plane. *Phil. Trans. R. Soc. Lond. A*, 244(882), 312–324.
17. **NAFEMS** (1994). *R0031: Composites Benchmarks*. National Agency for Finite Element Methods and Standards.
18. **Pluymers, B.** (2006). *Wave Based Modelling Methods for Steady-State Vibro-Acoustics*. PhD thesis, KU Leuven.
19. **Bouzidi, M., Firdaouss, M., & Lallemand, P.** (2001). Momentum transfer of a Boltzmann-lattice fluid with boundaries. *Physics of Fluids*, 13(11), 3452–3459.
20. **Kader, B. A.** (1981). Temperature and concentration profiles in fully turbulent boundary layers. *Int. J. Heat Mass Transfer*, 24(9), 1541–1544.
21. **Latt, J., & Chopard, B.** (2006). Lattice Boltzmann method with regularized pre-collision distribution functions. *Mathematics and Computers in Simulation*, 72(2–6), 165–168.
22. **Schenck, H. A.** (1968). Improved integral formulation for acoustic radiation problems. *J. Acoust. Soc. Am.*, 44(1), 41–58.
23. **Simo, J. C.** (1992). Algorithms for static and dynamic multiplicative plasticity that preserve the classical return mapping schemes of the infinitesimal theory. *CMAME*, 99(1), 61–112.
24. **Wilkie, A., Nawaz, S., Droske, M., Weidlich, A., & Hanika, J.** (2014). Hero wavelength spectral sampling. *Computer Graphics Forum*, 33(4), 123–131.
