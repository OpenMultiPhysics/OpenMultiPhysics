# Liquid Hydraulics & Coolant Loops (`hyd_*`)

[OpenMultiPhysics](../../../README.md) · [Engine & Modeling Reference](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

Components of kind `hyd_*` (library category *Hydraulics*, `omp-core/src/hyd/`) model liquid cooling loops, automotive/EV thermal management circuits, hydraulic actuation networks, water-hammer pipelines, and high-pressure diesel/fuel injection systems. Liquid interfaces (blue) connect into a graph of **nodes** (groups of wired liquid interfaces) and **branches** (pipes, valves, pumps, orifices, cold plates, heat exchangers, poppets, plungers). Every independent hydraulic line needs at least one pressure reference (*Tank / Accumulator* or *Ambient / Source* in pressure mode), which also selects the working liquid. Hydraulic networks run in the **Transient** and **Static** studies and co-simulate with the lumped thermal network, Chrono shafts/bodies, electrical piezo stacks, and gas-network engine cylinders.

---

## 1. Working liquids (`omp-core/src/hyd/fluid.rs`)

Eight temperature- and pressure-dependent liquids are built in behind the `LiquidModel` trait (SI units, valid roughly $0\text{--}120\ ^\circ\text{C}$):

* **Water:** Kell (1975) density, IAPWS-based $c_p$ polynomial, Vogel viscosity, Antoine vapor pressure.
* **Glycol coolants & dielectric oil:** `Ethylene glycol 30 %`, `Ethylene glycol 50 %`, `Propylene glycol 30 %`, `Propylene glycol 50 %`, and `Dielectric oil` (PMS1 silicone immersion/e-motor coolant), using Melinder (2010) polynomial correlations (`omp-core/src/fluids/incomp.rs`) with Raoult's-law vapor pressure.
* **Hydraulic & fuel oils:** `Hydraulic oil ISO VG 46` and `Diesel fuel (ISO 4113 test oil)` ($826\text{ kg/m}^3$ at $20\ ^\circ\text{C}$, $2.55\text{ mm}^2/\text{s}$ at $40\ ^\circ\text{C}$, $B_0 \approx 1.5\text{ GPa}$).

Slight liquid compressibility uses the Tait tangent bulk modulus $B(p, T) = B_0(T) + k(p - p_{\text{atm}})$ and $\rho(T, p) = \rho(T)[1 + k(p - p_{\text{atm}})/B_0]^{1/k}$.

---

## 2. All 18 hydraulic components (`hyd_*`)

| # | Component | Kind | Interfaces | Summary |
|---|---|---|---|---|
| 1 | Pipe / Hose | `hyd_pipe` | `in`, `out`, `heat` (or `heat_1`…`heat_N`) | Darcy–Weisbach friction (`Colebrook`, `Churchill`, `Haaland`, or sandboxed user-code `omp_friction`), minor losses $\Sigma K$, Ito (1960) smooth-bend or equivalent-$(L/D)_{\text{eq}}$ bend losses, elevation rise `dz` ($\rho g\,\Delta z$), $N = 1\ldots 12$ thermal subvolumes with wall convection (laminar: 3.66 for a uniform wall temperature or 48/11 for a uniform wall heat flux (`wall_bc`), with the mean Graetz thermal-entry enhancement of the pipe length when `entry_length` is on; Gnielinski turbulent; or user-code `omp_htc`), and optional **Wave (method of characteristics)** compressible mode. |
| 2 | Junction | `hyd_junction` | `node` | Explicit mixing node (mixing volume `vol`, mass conservation $\sum Q = 0$), optional discrete vapor cavity (column separation) or local **Rayleigh–Plesset** cavitation nuclei cloud (`rp`, `r_nuc`, `n_nuc`, `sigma`). |
| 3 | Pump | `hyd_pump` | `in`, `out`, `shaft`, `housing` | Centrifugal or PD pump with quadratic (`h0`, `q_max`) or tabulated head curve scaled by affinity laws ($H \propto n^2$, $Q \propto n$), parabolic hydraulic efficiency (`eta_peak`, `q_bep`), motor efficiency, optional reverse-flow check (`no_reverse`), shaft-loss heating of liquid (`heat_frac`), speed function/control-block or Chrono `shaft` drive, and casing `housing` reaction torque. |
| 4 | 2-way Valve | `hyd_valve_2way` | `in`, `out` | Flow-control valve $\Delta p = 1.296\times 10^9 \rho (Q/K_v)^2$ with $K_v = K_{vs}\cdot\text{char}(x)$ (`Linear`, `Equal percentage` $R=50$, `Quick opening` $\sqrt{x}$), leakage fraction, first-order stem lag `tau`, and time/control-block `position`. |
| 5 | 3-way Valve | `hyd_valve_3way` | `common`, `a`, `b` | Mixing or diverting valve on one stem $x \in [0, 1]$: `common–a` opens with $(1 - x)$, `common–b` with $x$. |
| 6 | 4-way Spool Valve | `hyd_valve_4way` | `p`, `t`, `a`, `b` | Four-edge spool valve ($x \in [-1, 1]$: positive opens `P→A` and `B→T`, negative opens `P→B` and `A→T`) with optional second-order proportional-valve spool dynamics (`fn_hz`, `zeta`). |
| 7 | Thermostat | `hyd_thermostat` | `common`, `rad`, `byp` | Wax-element 3-way thermostat sensing `common` liquid temperature with wax lag `tau_wax`, opening range `T_open .. T_open + dT_full`, and play-operator closing hysteresis `hyst`. |
| 8 | Cold Plate | `hyd_cold_plate` | `in`, `out`, `heat` | Liquid-cooled plate with laminar/turbulent bench pressure drop (`q_rated`, `dp_rated`, quadratic share `lam`), $N$ fluid cells in series (`nseg`), and wall conductance from either parallel-channel Nusselt correlation (`dh`, `area`, `n_ch`: 3.66 laminar / Gnielinski turbulent) or bench correlation $UA(\dot{m}/\dot{m}_{\text{rated}})^n$. Couples implicitly to a thermal node via `heat`. |
| 9 | Heat Exchanger | `hyd_hx` | `in`, `out`, `in2`, `out2` | Two-fluid $\varepsilon$-NTU exchanger (`Cross flow` both fluids unmixed, exact Nusselt/Mason series; `Counter flow`; `Parallel flow`) between side 1 (`in→out`) and either a second liquid line (`in2→out2`) or a fan-driven air stream (`T_air`, `air_flow`, controllable). Conductance scales by resistance share: $1/UA = s/[UA_0(\dot{m}_1/\dot{m}_{1,0})^n] + (1-s)/[UA_0(\dot{m}_2/\dot{m}_{2,0})^n]$. |
| 10 | Tank / Accumulator | `hyd_tank` | `node` | Pressure reference and thermal mixing volume naming the line's `fluid`: **Vented** (fixed absolute pressure `p`) or **Gas cushion** (accumulator / closed expansion tank with polytropic gas $p V^n = \text{const}$). |
| 11 | Ambient / Source | `hyd_ambient` | `node` | Pressure reservoir $p(t), T(t)$ or ideal volume-flow source $Q(t), T(t)$, naming the line's `fluid`. |
| 12 | Orifice | `hyd_orifice` | `in`, `out` | Fixed sharp-edged restriction $\Delta p = \rho Q |Q| / (2 (C_d A)^2)$ (`d`, `cd`). |
| 13 | Check Valve | `hyd_check_valve` | `in`, `out` | Spring-loaded non-return poppet with 2nd-order dynamics $m\ddot{x} = A\Delta p - k(x_0 + x) - c\dot{x}$ (`p_crack`, `p_full`, `d_seat`, `x_max`, `m`, `zeta`, `a_leak`), resolving closing slam and chatter. |
| 14 | Relief Valve | `hyd_relief_valve` | `in`, `out` | Direct-acting pressure relief poppet (`in` pressure line $\to$ `out` tank) with cracking/full-lift pressures and curtain area $C_d \pi d x$. |
| 15 | Hydraulic Cylinder | `hyd_cylinder` | `a`, `b`, `rod`, `housing` | Double-acting cylinder with compressible cap/rod chambers ($C = V/B_{\text{eff}}$), dead volumes, end stops, and either internal piston dynamics (`m_piston`, `c_visc`, `f_coul`, `f_ext`, `k_load`) or direct two-way Chrono body coupling (`rod`, `housing`, `axis`). |
| 16 | Plunger Pump Element | `hyd_plunger` | `in`, `out`, `shaft`, `housing` | Cam-driven fuel-metering / jerk injection pump chamber ($V = V_{\text{dead}} + A_p(h_{\max} - h(\theta))$) with harmonic or tabulated cam lift, fill/spill port-and-helix metering (`h_close`, controllable rack `h_spill(t)`), delivery bore, eccentric-annulus barrel leakage $Q = \pi d c^3 \Delta p (1 + 1.5\varepsilon^2)/(12\mu L)$ (Merritt 1967), and Chrono camshaft torque loading $F\,dh/d\theta$. |
| 17 | Injector Nozzle | `hyd_injector` | `in`, `cyl`, `act` | High-pressure injector nozzle combining needle seat curtain ($C_d \pi d_s x \sin\alpha$) and $n$ spray holes in series ($1/A_{\text{eff}}^2 = 1/A_{\text{seat}}^2 + 1/A_{\text{holes}}^2$). Driven by `Needle lift over time` or a coupled **Piezo Stack Actuator** (`act`), spraying into fixed `p_back` or a coupled **Engine Cylinder** (`cyl`). |
| 18 | Hydraulic Settings | `hyd_setup` | none | Optional global solver settings: step cap `max_step`, discrete vapor cavities (`cavitation`), entrained/dissolved air (`air`, `gamma`, `air_model`: Free air, Henry equilibrium, or Bubbly Rayleigh–Plesset mixture with `bunsen`, `p_sat`, `n_nuc`, `r_nuc`, `sigma`, `tau_rel`, `tau_abs`), and `gravity` for pipe rises. |

---

## 3. Quasi-steady network solver & upwind thermal transport (`net.rs`, `friction.rs`)

* **Hydraulic balance:** At every node, liquid mass conservation holds ($\sum \dot{m}_b = 0$, or storage $C\,dp/dt$ for accumulators, cylinders, plungers, and cavities). Every branch provides a monotone $\Delta p(Q)$ relation; node pressures are solved at each hydraulic step via damped Newton iteration with line search.
* **Friction & film-coefficient correlations (`friction.rs`):** Laminar flow ($\text{Re} < 2300$) uses $f = 64/\text{Re}$; turbulent flow uses `Colebrook` (implicit Colebrook–White), `Haaland`, or `Churchill` (all-Re), with linear blending over $\text{Re} = 2300\text{--}4000$. Both pipe Darcy friction and film coefficient $h$ can be replaced at runtime by sandboxed WebAssembly (`.wasm`/`.wat`) or opted-in native user-code modules (`omp_friction`, `omp_htc`, including `builtin:physics`).
* **Upwind thermal transport:** Liquid temperatures advance through nodes and pipe/cold-plate subvolumes in series via implicit backward-Euler upwind transport. Pipe friction, valve throttling losses, and pump shaft inefficiencies heat the liquid. Wall heat interfaces (`heat` or per-subvolume `heat_1`…`heat_N` on pipes, and `heat` on cold plates) pass conductance and fluid cell temperatures into the thermal network's implicit solve, preserving stability and exact energy conservation.

---

## 4. Method of characteristics (`wave.rs`): water hammer, hoses, unsteady friction & cavitation

Setting `mode = "Wave (method of characteristics)"` on one or more `hyd_pipe` components solves the 1D compressible water-hammer equations for piezometric pressure $P = p + \rho g z$ and volume flow $Q$:

$$\frac{\partial P}{\partial t} + \frac{\rho a^2}{A}\frac{\partial Q}{\partial x} = 0, \qquad \frac{\partial Q}{\partial t} + \frac{A}{\rho}\frac{\partial P}{\partial x} + \frac{f |Q| Q}{2 D A} + \Delta_u = 0$$

* **MOC grid & wave speed:** On grid spacing $\Delta x = a \Delta t$ (exact Courant number 1, with $C^\pm$ compatibility equations and characteristic impedance $Z = \rho a / A$), the shortest reach time $L/(a N)$ across all wave pipes sets the multi-rate hydraulic substep; each pipe rounds its reach count to an integer with a slight $a$ adjustment. At pipe ends, the arriving characteristic provides a linear $Q(P)$ relation closed directly inside the network Newton solve.
* **Elastic walls & flexible hoses:**
  * *Elastic pipe* (`wall = "Elastic wall"`): Korteweg wave speed $a = \sqrt{(B_{\text{eff}}/\rho)/(1 + c_1 B_{\text{eff}} D / (E e))}$ with $c_1 = 1 - \nu^2$ (anchored) or $1 - \nu/2$ (upstream-anchored).
  * *Flexible hose* (`wall = "Hose (volumetric expansion)"`): $a = [\rho(1/B_{\text{eff}} + \Delta V/(V\Delta p))]^{-1/2}$ from datasheet volumetric expansion `vol_exp` [$\text{cm}^3/(\text{m}\cdot\text{bar})$].
  * *Viscoelastic Kelvin–Voigt wall creep (`visco = true`):* Two-term creep compliance $J(t) = J_0[1 + \sum_{k=1}^2 r_k(1 - e^{-t/\tau_k})]$ adds $2\rho a^2 \partial\varepsilon_r/\partial t$ to continuity (Covas et al. 2004, 2005), accurately damping and dispersing waves in polymer pipes and rubber hoses.
* **Frequency-dependent unsteady friction (`unsteady`):** Convolves $\partial Q/\partial t$ with the laminar **Zielke (1968)** or turbulent **Vardy–Brown (2003)** weighting function $W(\tau)$ ($\tau = \nu t / R^2$), fitted via non-negative least squares to 20 log-spaced exponentials (recursive $O(1)$ per node and term, within 1–3% of exact laminar decay) or Trikha's (1975) 3-term approximation.
* **Column separation (DVCM):** With `hyd_setup` `cavitation = true`, any node or wave-pipe interior reach dropping to $p_{\text{vap}}$ is clamped at $p_{\text{vap}}$ while upstream and downstream flows separate to grow a discrete vapor cavity $V_c$; upon $V_c \le 0$ the re-joining liquid columns generate the physical Joukowsky collapse spike.
* **Entrained air, Henry dissolution & Rayleigh–Plesset cavitation (`bubble.rs`, `wave.rs`):**
  * *Free air (Wylie & Streeter):* $1/B_{\text{eff}} = (1 - \alpha)/B_l + \alpha/(\gamma p)$.
  * *Henry equilibrium:* Free air dissolves above critical pressure $p_c = p_0 \theta_{\text{tot}}/\alpha_B$ (Bunsen coefficient `bunsen`), restoring pure-liquid bulk modulus at high rail pressure.
  * *Bubbly mixture & junction nuclei (`bubble.rs`):* Solves the Rayleigh–Plesset ODE $R\ddot{R} + \frac{3}{2}\dot{R}^2 = (p_v + p_{g0}(R_0/R)^{3\kappa} - 2\sigma/R - 4\mu\dot{R}/R - p_\infty)/\rho$ with an adaptive Cash–Karp RK45 integrator (recovering Rayleigh collapse time $t_c = 0.91468\,R_0\sqrt{\rho/\Delta p}$) coupled to first-order Henry gas release (`tau_rel`) and absorption (`tau_abs`) time constants.

---

## 5. Cross-domain couplings & examples

* **Chrono shafts & mechanics:** `hyd_pump` and `hyd_plunger` couple directly to Chrono shafts (`shaft`) and housings (`housing`); `hyd_cylinder` couples two-way to Chrono `rod` and `housing` rigid bodies.
* **Thermal network:** `hyd_pipe` (single `heat` or per-subvolume `heat_1`…`heat_N`) and `hyd_cold_plate` (`heat`) exchange wall heat implicitly with lumped thermal nodes and FE thermal surfaces.
* **Electrical piezo stacks & gas-network cylinders:** `hyd_injector` couples its `act` port to an electrical *Piezo Stack Actuator* (including lever `ratio`, `lash`, contact stiffness `k_c`, preload `f_pre`, and rail pressure area `a_hyd`) and its `cyl` port to a `gas_cylinder` (`inj` port, evaporative charge cooling `h_fg`, coupling sub-steps `n_couple` for short pilot injections).

**Examples:** `hyd_ev_battery_cooling`, `hyd_cooling_loop_hx_arrangements`, `hyd_pipe_friction_correlations_orifice`, `hyd_pipe_user_code_friction_factor_vs_correlations`, `hyd_pipe_usercode_htc`, `hyd_pipe_subvolume_wall_zones`, `hyd_valve_characteristics_3way_4way_thermostat`, `hyd_water_hammer`, `hyd_column_separation`, `hyd_unsteady_friction`, `hyd_water_hammer_turbulent_unsteady_friction`, `hyd_hose_viscoelastic`, `hyd_bubbly_cavitation`, `hyd_aerated_oil_henry_equilibrium_wave_speed`, `hyd_cylinder_relief`, `hyd_pump_shaft_motor_torque_affinity_cases`, `hyd_plunger_pump`, `hyd_plunger_shaft_driven_cycloidal_cam_table`, `hyd_piezo_injector`, `hyd_injector_cylinder`, `opt_ev_battery_cold_plate_pareto`, `smr_passive_decay_heat_loop`, `ctl_pump_flow_cooling`.
