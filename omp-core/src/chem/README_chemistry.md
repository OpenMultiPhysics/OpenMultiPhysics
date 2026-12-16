# Chemistry (Cantera) & Cryogenic Propellant Tanks

[OpenMultiPhysics](../../../README.md) · [Engine & Modeling Reference](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

Components of kind `chem_*` (library folder *Chemistry (Cantera)*, physics filter *Chemistry*, `omp-core/src/chem/`) provide stand-alone thermochemistry, transport, flame, ignition, and reactor studies built on Cantera (`scripts/build_cantera.sh`). Each component carries its own mixture (YAML mechanism: `gri30.yaml`, `h2o2.yaml`, `air.yaml`, `nDodecane_Reitz.yaml`, or custom YAML file; fuel–air at an equivalence ratio $\phi$, air, complete-combustion products, or explicit mole/mass fractions; temperature $T_0$ and pressure $p_0$) and runs on its own: a model composed solely of `chem_*` components needs no Chrono system and ignores the Run Setup study type.

Only *Reactor Time History* (`chem_reactor`) represents a physical volume and provides a `heat` interface to the lumped thermal network; all other `chem_*` components are parameter sweeps and property calculators with no interfaces. Parameter sweeps populate the **Curves** results tab (grouped per quantity, optional log axes, overlaid cases, CSV export, MCP summaries); reactors populate time-history plots and the **Chemistry** tab. Without a Cantera-enabled build, only complete-combustion equilibrium and frozen mixture properties (using built-in NASA-7 thermodynamics) are available.

> **Electrochemistry, batteries, fuel cells, aftertreatment & DAC:** For P2D/SPMe Li-ion cells (`echem_p2d_cell`), PEMFC/SOFC/PEMWE stacks (`echem_fuel_cell`), DOC/SCR/DPF exhaust aftertreatment (`echem_catalyst_brick`), and Direct Air Capture packed beds (`echem_dac_sorbent`) in `omp-core/src/electrochem/`, see [`../circuit/README_electrical.md`](../circuit/README_electrical.md).

---

## 1. Chemistry components (`chem_*`)

| Component | Kind | Interfaces | Outputs & Capabilities |
|---|---|---|---|
| Equilibrium Sweep | `chem_equilibrium` | none | Cantera equilibrium vs. $\phi$, $T$, or $p$ in `HP` (adiabatic flame temperature), `TP` (dissociation at fixed $T, p$), or `UV` (constant-volume explosion $T, p$). Curves of $T$ and selected species mole fractions. Fallback without Cantera: complete combustion without dissociation. |
| Mixture Properties | `chem_properties` | none | Density $\rho$, $c_p$, $c_v$, enthalpy $h$, entropy $s$, molar mass, $\gamma$, and speed of sound vs. temperature, either `Frozen composition` or `Chemical equilibrium` (equilibrium $c_p$ by finite difference of $h$). |
| Transport Properties | `chem_transport` | none | Dynamic viscosity $\mu$, thermal conductivity $\lambda$, kinematic viscosity $\nu$, thermal diffusivity $\alpha$, Prandtl number $\text{Pr}$, and mixture-averaged diffusion coefficients $D_k$ and Lewis numbers $\text{Le}_k$ of chosen species vs. temperature (Cantera kinetic theory). |
| Ignition Delay | `chem_ignition` | none | Constant-volume or constant-pressure adiabatic auto-ignition delay (time of steepest $dT/dt$, up to `t_max`) vs. initial temperature $T$ or $1000/T$ (Arrhenius plot), reporting apparent activation energy as a metric. |
| Laminar Flame Speed | `chem_flame` | none | Three 1D Cantera adaptive-grid flame configurations (`flame_mode`): **Freely propagating premixed** ($S_L$ and optional equilibrium $T_{\text{ad}}$ vs. $\phi$, $T_0$, or $p_0$, mixture-averaged transport); **Burner-stabilized premixed** ($T(z)$, $Y_k(z)$, HRR$(z)$ at prescribed burner mass flux `mdot_flux` and domain `length`); and **Counterflow diffusion** (axisymmetric opposed-jet flame over gap `width` with `mdot_fuel`, `mdot_ox`, `T_ox`, flux-scale strain-rate extinction sweep `scale_a..scale_b`, and Bilger mixture-fraction flamelet profiles $T(Z)$, $Y_k(Z)$). |
| Reactor Time History | `chem_reactor` | `heat` (Heat) | Zero-dimensional reactor in four modes (`reactor`): **Constant volume (adiabatic)**, **Constant pressure (adiabatic)**, **Perfectly stirred reactor (steady PSR)** (residence time `tau_res` $= \rho V/\dot{m}$, heat loss `q_loss`), or **Shock tube (reflected-shock constant volume)**. Records $T$, $p$, $\rho$, heat release rate, and chosen species mole (`X_<species>`) and mass (`Y_<species>`) fractions; reports ignition time, final $T$, and final $p$ as metrics. |

---

## 2. Reactor wall heat transfer, ROP, sensitivity, and pathways

### Wall heat transfer and thermal-network coupling (`chem_reactor`)

Closed reactors (`Constant volume` and `Constant pressure`) support wall heat exchange $Q = h A (T_{\text{wall}} - T)$ via attributes `wall`, `h_wall`, `a_wall`, `T_wall`, and initial volume `v` (which fixes the gas mass and heat capacity).

* **Unwired:** Choosing `Heat transfer (h·A)` holds the wall at the fixed `T_wall`.
* **Wired (`heat` interface $\to$ `th_*` thermal node):** The model runs as a **Transient** study using the Run Setup step and end time (`t_end` and `n_out` are ignored). The wired node's temperature sets $T_{\text{wall}}$ (even if `Adiabatic` is selected), and heat leaving the gas enters the node. Any residual energy from the linearized step exchange is carried forward to the next step, closing the energy balance exactly (`wall heat flow` [W], positive into gas; `wall temperature` [K]). At most one `chem_reactor` per model.

### Rates of progress (ROP), CVODES sensitivity, and reaction pathways

* **Rates of progress (`compute_rop = true`):** Evaluates forward, reverse, and net reaction rates of progress (Cantera `omp_ct_rop`) at peak heat release (closed/shock-tube reactors) or steady state (PSR) and ranks the top controlling elementary reactions.
* **Kinetic sensitivity (`compute_sensitivity = true`):** Computes normalized CVODES first-order sensitivities $S_i = (1/y)(\partial y / \partial \ln A_i)$ for temperature and an optional target species (`sens_species`, e.g., `OH`, `H2O`, `CH4`) at ignition or end time (available on closed and shock-tube reactors).
* **Reaction-path diagrams (Pathways sub-tab):** Built from Cantera's `ReactionPathDiagram` per element (`C`, `H`, `O`, `N`, …) at ignition, peak heat release, and end of run (`PathGraph`: net atomic flux in $\text{kmol atoms}/(\text{m}^3\cdot\text{s})$ between species). Edge width and color encode flux, node size encodes throughput, node color encodes mole fraction, and the flux threshold is adjustable interactively. The Chemistry *Histories* tab also displays mass fractions (`Y <species>`) alongside mole fractions (`X <species>`) for gas-network reactors (`gas_volume`, `gas_cylinder` with kinetics).
* **Programmatic study runners (`omp-core/src/chem/study.rs`):** Expose direct Rust APIs for steady PSR networks (`run_psr_network_study`), single PSR (`run_psr_study`), burner-stabilized flames (`run_burner_flame_study`), counterflow diffusion flames (`run_counterflow_study`), shock tubes (`run_shock_tube_study`), ROP (`run_rop_study`), and CVODES sensitivities (`run_sensitivity_study`).

---

## 3. Two-zone cryogenic propellant tank module (`omp-core/src/chem/cryo_tank.rs`)

`omp-core/src/chem/cryo_tank.rs` provides a pure-Rust two-zone stratified cryogenic tank thermodynamics, boil-off, self-pressurization, and lateral-slosh library for four built-in cryogens (`CryogenKind`: `Lh2` at NBP 20.28 K, `Lox` at 90.19 K, `Ln2` at 77.36 K, `Lch4` at 111.67 K; properties from open NBS/NIST reference data, McCarty, Hord & Roder 1981).

* **Thermodynamics & boil-off:** Stratified liquid and ullage-vapor energy/mass balances with wall heat ingress, boil-off venting, and self-pressurization (Van Dresar, Hasan & Lin 1992, NASA TM-105411).
* **Lateral slosh:** Abramson (1966, NASA SP-106) equivalent mechanical pendulum/spring-mass slosh parameters for cylindrical and spherical tanks.

---

## 4. Examples

* **Equilibrium:** `chem_flame_temperature` ($\text{CH}_4$–air HP/UV), `chem_air_dissociation` (air up to 6000 K), `chem_composition_forms_methane_air_equilibrium`.
* **Thermodynamic & transport properties:** `chem_thermo_properties` (frozen vs. equilibrium air), `chem_air_mechanism_properties_equilibrium_transport`, `chem_composition_forms_h2_air_properties_transport`, `chem_transport_air`.
* **Ignition & flames:** `chem_ignition_arrhenius` ($\text{H}_2$ and $\text{CH}_4$ Arrhenius plot), `chem_ignition_cp_flame_speed_sweeps`, `chem_composition_forms_h2_ignition_flame`, `chem_diesel_surrogate_ignition_and_equilibrium` (n-dodecane NTC ignition delay), `chem_flame_speed` ($\text{CH}_4$–air and $\text{H}_2$–air vs. $\phi$).
* **Reactors & diagnostics:** `chem_reactor_h2` (constant-pressure $\text{H}_2$–air auto-ignition), `chem_reactor_equilibrium_uv_shock_tube`, `chem_reactor_cooled_shell` ($\text{H}_2$–air reactor coupled through `heat` to a 100 J/K Thermal Mass: ignition at $\approx 90\ \mu\text{s}$ to $\approx 2700\text{ K}$, cooling with time constant $m c_p/(h A) \approx 0.03\text{ s}$ and exact energy balance), `chem_reactor_composition_forms_cases`, `chem_g6_psr_and_flames` (steady PSR, ROP/sensitivity diagnostics, and 1D flames).
