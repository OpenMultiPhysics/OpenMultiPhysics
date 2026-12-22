# Refrigeration, Heat Pumps & Real-Fluid Equations of State

[OpenMultiPhysics](../../../README.md) · [Engine & Modeling Reference](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

Components of kind `ref_*` (library folder *Refrigeration & heat pumps*, physics filters *Fluids & combustion* and *Thermal*, `omp-core/src/refrig/`) model vapor-compression refrigeration cycles, sub- and transcritical heat pumps, cryogenic cascades, and thermal-storage loops with real-fluid equations of state and phase change. Refrigerant interfaces (teal) carry the working fluid; cycles run in both the **Transient** (dynamic or quasi-steady) and **Static** (steady-state) studies and couple seamlessly to the lumped thermal network (`th_*`, including moist-air coils and PCM thermal batteries) and Chrono shafts/housings.

---

## 1. Pure-Rust multiparameter Helmholtz EOS & blends (`omp-core/src/fluids/`)

OpenMultiPhysics ships a pure-Rust real-fluid thermodynamic and transport library (`omp-core/src/fluids/`) implementing multiparameter Helmholtz-energy equations of state $\alpha(\tau, \delta) = \alpha^0(\tau, \delta) + \alpha^r(\tau, \delta)$ (Span 2000, Table 3.1) with coefficients taken from CoolProp's MIT-licensed fluid files (implemented cleanly from the open publications; see `THIRD_PARTY_NOTICES.md`). Saturation states solve equal pressure and Gibbs energy via Akasaka's (2008) Newton method with Clausius–Clapeyron $p$-iteration, supporting $p\text{--}T$, $p\text{--}h$, $p\text{--}s$, $p\text{--}q$, $T\text{--}q$, and $T\text{--}\rho$ flashes, plus viscosity, thermal conductivity, and surface tension (`transport.rs`).

### Pure and pseudo-pure fluids (13 built-in Helmholtz EOS)

| Fluid ID | Name | Equation of state reference | Reference state | Notes |
|---|---|---|---|---|
| `R290` | Propane | Lemmon et al. (2009) | IIR | Low-GWP natural refrigerant (A3), residential heat pumps |
| `R600a` | Isobutane | Bücker & Wagner (2006) | IIR | Domestic refrigeration (A3) |
| `R32` | Difluoromethane | Tillner-Roth & Yokozeki (1997) | IIR | Split AC / heat pumps (A2L) |
| `R1234yf` | HFO-1234yf | Lemmon & Akasaka (2022) | IIR | Automotive A/C, blend base (A2L) |
| `R1234ze(E)` | HFO-1234ze(E) | Thol & Lemmon (2016) | IIR | Chillers, heat pumps (A2L) |
| `R717` | Ammonia | Gao et al. (2023) | IIR | Industrial refrigeration (B2L) |
| `R744` | Carbon dioxide ($\text{CO}_2$) | Span & Wagner (1996) | IIR | Sub- and transcritical ($T_c \approx 31\ ^\circ\text{C}$, $p_c \approx 73.8\text{ bar}$) |
| `R134a` | HFC-134a | Tillner-Roth & Baehr (1994) | IIR | General refrigeration and A/C |
| `R410A` | R-410A (pseudo-pure) | Lemmon (2003) | IIR | Pseudo-pure EOS (glide $< 0.2\text{ K}$) |
| `R718` | Water | IAPWS-95 (Wagner & Pruß 2002) | Triple liquid ($u=0, s=0$) | Steam / vacuum heat pumps |
| `R1233zd(E)` | HCFO-1233zd(E) | Akasaka & Lemmon (2022) | IIR | High-temperature heat pumps (up to $\sim 150\ ^\circ\text{C}$ condensing) |
| `R1336mzz(Z)` | HFO-1336mzz(Z) | McLinden & Akasaka (2020) | IIR | High-temperature heat pumps & ORC |
| `R227ea` | HFC-227ea | Lemmon & Span (2016) | IIR | Pure fluid & blend component of R-515B |

*(IIR reference state: $h = 200\text{ kJ/kg}$, $s = 1\text{ kJ/(kg}\cdot\text{K)}$ for saturated liquid at $0\ ^\circ\text{C}$; `PureFluid` also supports `Ashrae`, `Nbp`, `TripleLiquid`, and `Eos`.)*

### Zeotropic & azeotropic refrigerant blends (4 GERG-2008 multi-fluid mixtures)

`omp-core/src/fluids/mixture.rs` implements the multi-fluid Helmholtz mixture model of Kunz & Wagner (2012, *J. Chem. Eng. Data* 57:3032, GERG-2008) with binary interaction parameters from Bell & Lemmon (2016, *J. Chem. Eng. Data* 61:3752), solving equal-fugacity + Rachford–Rice phase equilibrium (Michelsen & Mollerup 2007, ch. 10) with full **temperature glide**:

| Blend ID | Nominal mass composition | Glide behavior |
|---|---|---|
| `R454B` | R-32 / R-1234yf (`68.9 / 31.1 %`) | Zeotropic, glide $\approx 1.5\text{ K}$ |
| `R454C` | R-32 / R-1234yf (`21.5 / 78.5 %`) | Zeotropic, glide $\approx 5\text{--}8\text{ K}$ |
| `R513A` | R-1234yf / R-134a | Near-azeotropic |
| `R515B` | R-1234ze(E) / R-227ea | Azeotropic |

For blends in `refrig`, the reported saturation (evaporating / condensing) temperature follows the EN 12900 **dew-point** convention, subcooling is measured below the **bubble point**, and two-phase temperatures vary continuously with quality at constant pressure.

### Cantera pure fluids & incompressible secondary fluids

* **Cantera `liquidvapor.yaml` fluids** (available in builds with Cantera): `R-134a (HFC-134a)`, `R-744 (carbon dioxide)`, `R-718 (water)`, `R-50 (methane)`, and cryogens `R-728 (nitrogen)`, `R-732 (oxygen)`, and `R-702 (hydrogen)` for low-temperature cascades.
* **Fast tabulation (`omp-core/src/refrig/fluid.rs`):** Both Cantera and Helmholtz/blend fluids are tabulated once per fluid and process on uniform $\ln p$ rows with compressed-liquid, two-phase, and superheated-vapor segments (split at $h_c$ above $p_c$), keeping transient loops fast and consistent across inverse flashes.
* **Incompressible secondary coolants (`omp-core/src/fluids/incomp.rs`):** Polynomial correlations (Melinder 2010) for ethylene/propylene glycol–water solutions and PMS1 dielectric silicone oil, shared with liquid hydraulic loops (`omp-core/src/hyd/fluid.rs`).

---

## 2. Vapor-compression loop topology & components (`ref_*`)

A refrigerant **loop** is a closed unbranched ring of refrigerant interfaces starting at a *Refrigerant Compressor*'s discharge `out`, passing through high-side elements (*Condenser / Gas Cooler*, *Liquid Receiver*, hot side of an *Internal Heat Exchanger*), **exactly one** *Expansion Valve*, and low-side elements (*Evaporator*, *Suction Accumulator*, cold side of an *Internal Heat Exchanger*) back to the compressor's `in`. The compressor owns the loop and sets its working fluid and transient model.

| Component | Kind | Interfaces | Model summary |
|---|---|---|---|
| Refrigerant Compressor | `ref_compressor` | `in`, `out`, `shaft`, `sensor`, `housing` | Positive-displacement compressor: displacement + volumetric/isentropic efficiency ($\dot{m} = \eta_v \rho_{\text{suc}} V_d n$, $P_{\text{shaft}} = \dot{m}(h_{2s} - h_1)/\eta_{\text{is}}$; constant or clearance re-expansion $\eta_v = k[1 - c((p_d/p_s)^{1/n} - 1)]$) **or** **AHRI 540** 10-coefficient polynomial map. Optional shell heat loss `f_loss` and motor efficiency `eta_motor`. Drives: `Speed over time` (PID-controllable via `rpm`), `Thermostat on / off` (`sensor` heat node, `T_cut_in`/`T_cut_out`), or Chrono `shaft` (applies load torque; `housing` applies reaction torque along `housing_axis`). |
| Condenser / Gas Cooler | `ref_condenser` | `in`, `out`, `heat` | Segmented exchanger (`nseg`, default 20) marched with $\varepsilon$-NTU per segment (`Cross flow`, `Counter flow`, `Parallel flow`) resolving desuperheating, two-phase condensation (or supercritical $\text{CO}_2$ gas cooling), and subcooling. Secondary side is an air/liquid stream or a wall at the `heat` node temperature (or `T_in(t)` if open). Supports lumped or `Tube and fin geometry` (`hxgeom.rs`: circuits, length, bore, bends, roughness, headers, Müller-Steinhagen & Heck two-phase $\Delta p$). |
| Evaporator | `ref_evaporator` | `in`, `out`, `heat` | Segmented exchanger marched with $\varepsilon$-NTU per segment resolving boiling and superheating against an air/liquid stream, a wall (cold plate, cascade exchanger, PCM wall), or a wired *Moist-Air Coil* (`th_moist_coil`) for condensation, frosting, and defrost. Supports lumped or `Tube and fin geometry`. |
| Expansion Valve | `ref_valve` | `in`, `out` | Isenthalpic expansion in four modes: **Thermostatic** (TXV, superheat setpoint), **Electronic (EEV)** (`eev.rs`: PI superheat controller driving a stepper motor with `steps`, `step_rate`, `Linear` or `Equal percentage` characteristic with `rangeability` $R$, time-varying `sh_set(t)`, or direct control-block `opening`), **Fixed orifice / capillary tube** ($\dot{m} = C_d A \sqrt{2\rho_{\text{in}}\Delta p}$), or **High-pressure control** (transcritical $\text{CO}_2$, requires suction accumulator). |
| Liquid Receiver | `ref_receiver` | `in`, `out` | High-side vessel enforcing saturated-liquid outlet (fixing condensing pressure) and holding reserve charge (`vol`, `fill`). |
| Suction Accumulator | `ref_accumulator` | `in`, `out` | Low-side liquid separator enforcing saturated-vapor outlet (fixing evaporating pressure; used with orifice tubes or transcritical high-pressure valves). |
| Internal Heat Exchanger | `ref_ihx` | `hot_in`, `hot_out`, `cold_in`, `cold_out` | Suction-line liquid-to-vapor exchanger of given effectiveness $\varepsilon$, subcooling liquid ahead of the valve and superheating suction vapor. |

### Closures, transient models, gravity, and outputs

* **Steady-cycle closures:** Low pressure is fixed by the expansion valve or a suction accumulator; high pressure by a liquid receiver, high-pressure valve, or the compressor's `closure` (`Condenser subcooling` or `Refrigerant charge` using the Zivi void-fraction correlation in exchanger volumes).
* **Transient vs. Static:** Default **Dynamic** mode (`dynamic.rs`) stores refrigerant mass and energy in every exchanger cell and vessel with rated or tube-and-fin pressure drops, resolving off-cycle pressure equalization (through valve `bleed` or compressor `leak`) and refrigerant migration to cold parts; components at differing **Elevation** (`elevation`) include gravitational static head (switchable via `ref_compressor` `gravity`). **Quasi-steady cycle** solves the steady Newton cycle (`cycle.rs`) at each Run Setup step. The **Static** study iterates the steady cycle and thermal network to a common equilibrium.
* **Results:** Pressures, saturation temperatures, superheat, subcooling, vapor quality, heat flows, mass flow, shaft/electrical power, torque, and COP per element; run metrics (mean COP, energies, duty cycle); and **$p\text{--}h$ and $T\text{--}s$ diagrams** with the saturation dome in the **Curves** tab.

### Power cycles: Rankine and organic Rankine (`ref_pump`, `ref_turbine`, `rankine.rs`)

A **Feed Pump** (`ref_pump`) can own the loop instead of a compressor: pump → [recuperator cold side] → evaporator (boiler / superheater against a hot stream, exhaust gas, thermal oil or a thermal node) → **Turbine / Expander** (`ref_turbine`) → [recuperator hot side] → condenser → [receiver] → pump. There is no expansion valve; the same segmented condensers, evaporators, recuperators (`ref_ihx`) and receivers are used unchanged.

* **Pressure closure.** The pump flow is imposed (displacement $\dot m = \eta_v\rho V_d n$, or a centrifugal head curve $\Delta p = \Delta p_0[(n/n_r)^2 - (Q/Q_{max})^2]$, shaft power $\dot m (h_{2s}-h_1)/\eta_{is}$). The turbine swallows it at the high pressure given by Stodola's cone law (Dixon & Hall, *Fluid Mechanics and Thermodynamics of Turbomachinery*, ch. 8)
  $$\frac{\dot m\sqrt{T_{in}}}{p_{in}} = K\sqrt{1-(p_{out}/p_{in})^2}$$
  (or the density form $\dot m/\sqrt{p_{in}\rho_{in}} = K\sqrt{\cdot}$ for organic vapors near the dome), with $K$ fixed by one design point. The low pressure follows from a receiver (saturated liquid), the condenser subcooling, or the charge of the exchangers.
* **Expansion.** Adiabatic: $h_{out} = h_{in} - \eta_{is}(h_{in}-h_{out,s})$, $P = \dot m (h_{in}-h_{out})$, with a constant $\eta_{is}$ or the parabola $\eta = \eta_d[1 - c(\nu/\nu_d - 1)^2]$ over the velocity ratio $\nu/\nu_d = (n/n_d)\sqrt{\Delta h_{s,d}/\Delta h_s}$, which gives a finite stall torque and a runaway speed. A wet-expansion warning is logged below a set outlet quality.
* **Shaft.** The turbine drives a Chrono shaft with the torque $P/\omega$ (reaction on the body wired to `housing`) or runs at a given speed; the generator is a separate `el_` machine on the shaft.
* **Results.** The pump reports the cycle's net power, heat input, heat rejected, thermal efficiency, back-work ratio, and the Carnot and Curzon-Ahlborn efficiencies of the source and sink inlet temperatures; the turbine its flow, pressures, temperatures, outlet quality, efficiency, power and torque; the p-h and T-s diagrams are in the Curves tab. The cycle is quasi-steady (no refrigerant storage).
* **Examples.** `ref_orc_waste_heat_r1233zd` (organic Rankine cycle with a generator), `ref_steam_rankine_cycle` (steam Rankine cycle against the hand-calculated efficiency).

---

## 3. AHRI 540 compressor maps (`omp-core/src/refrig/ahri.rs`)

Setting `perf = "AHRI 540 map (10-coefficient polynomials)"` on `ref_compressor` replaces the volumetric/isentropic displacement model with the AHRI Standard 540 bicubic polynomials in saturated suction (dew-point) temperature $T_s$ and saturated discharge (dew-point) temperature $T_d$:

$$X(T_s, T_d) = C_1 + C_2 T_s + C_3 T_d + C_4 T_s^2 + C_5 T_s T_d + C_6 T_d^2 + C_7 T_s^3 + C_8 T_d T_s^2 + C_9 T_s T_d^2 + C_{10} T_d^3$$

* **Unit sets (`ahri_units`):** SI (`°C`, `kg/s`, `W`) or AHRI imperial (`°F`, `lb/h`, `W`), entered as ten numbers in `ahri_m` (mass flow) and `ahri_p` (power).
* **Off-design scaling:** Scales linearly with speed ratio $n / n_{\text{map}}$ (`ahri_rpm`) and capacity multiplier `ahri_scale`. Optional Dabiri–Rice suction-density correction (`ahri_corr`, default on) scales both flow and power by $1 + 0.75\,(\rho_{\text{suc}}/\rho_{\text{map}} - 1)$ relative to the rated return-gas superheat `ahri_sh` (default `11.1 K` = 20 °F). Discharge enthalpy follows from the gas energy balance $h_d = h_s + (1 - f_{\text{loss}})P/\dot{m}$.
* **Example:** `ref_ahri_eev_superheat`.

---

## 4. Moist-air coil frosting, defrost & psychrometrics (`omp-core/src/refrig/frost.rs`)

Wiring a **Moist-Air Coil** (`th_moist_coil`) to a `ref_evaporator` adds coupled sensible/latent heat transfer, condensate drainage, frost accumulation, airflow blockage, and defrost cycles using moist-air psychrometrics (`omp-core/src/thermal/psychro.rs`, ASHRAE Handbook of Fundamentals ch. 1 / Hyland–Wexler saturation pressure over water and ice; ideal-gas mixture without enhancement factor, agreeing to $10^{-4}$ in saturation pressure and within $0.45\%$ in $W_s$).

* **Wet-coil enthalpy potential ($\text{Le} = 1$):** Each coil segment exchanges $Q = k\,[(T_a - T_r) + (h_{\text{lat}}/c_p)\max(0, W - W_s(T_s))]$, solving the surface temperature $T_s$ by bisection across the combined refrigerant/wall/frost resistance $R_r + R_f$. Latent heat uses condensation ($2.501\text{ MJ/kg}$) above $0\ ^\circ\text{C}$ and desublimation ($2.834\text{ MJ/kg}$) below $0\ ^\circ\text{C}$.
* **Frost growth & blockage:** When $T_s < 0\ ^\circ\text{C}$, frost mass per air-side area grows as $dM/dt = \dot{m}_{\text{frost}}/A_{\text{air}}$ with Hayashi et al. (1977) density $\rho_f = 650\exp(0.277\,T_{fs}[^\circ\text{C}])$ (clamped to `[rho_min, rho_max]`), thickness $\delta = M/\rho_f$, and Lee et al. (1997) conductivity $k_f = 0.132 + 3.13\times 10^{-4}\rho_f + 1.6\times 10^{-7}\rho_f^2$. Fin-gap blockage $\theta = \max(\theta_{\min}, 1 - 2\delta/s)$ reduces air mass flow along a quadratic fan curve $r_Q = (a\theta^{-m} + 1 - a)^{-1/2}$ while degrading coil conductance $UA = (1/UA_0 + \delta/(k_f A_{\text{air}}))^{-1}$.
* **Defrost modes:** `Off`, `Timed` (periodic interval `t_interval`), or `Demand` (triggered when airflow ratio falls below `flow_min`). An electric heater of power `p_heater` and efficiency `eta_heater` melts frost (`stop_comp` optionally pauses the compressor; fan stops) until frost clears or `t_max` elapses.
* **Examples:** `ref_ashp_frost_defrost`, `th_moist_coil_defrost_modes_cases`.

---

## 5. EN 14825 SCOP sweeps, 4-way reverse-cycle defrost & charge screening

* **EN 14825 seasonal COP (`omp-core/src/refrig/scop.rs`):** Evaluates seasonal active-mode $\text{SCOP}_{\text{on}}$ and total $\text{SCOP}$ across outdoor temperature bins $(T_j, h_j)$ with balance point $T_{\text{bal}} = 16\ ^\circ\text{C}$, linear heating load $P_h(T_j)$, part-load cyclic degradation $1 - C_d(1 - CR)$, optional bin frosting/defrost factor $f_{\text{def}}(T_j)$, operating limit $T_{\text{ol}}$, bivalent point $T_{\text{biv}}$, backup electric heater, and standby/crankcase energies ($E_{\text{off}}, E_{\text{sb}}, E_{\text{to}}, E_{\text{ck}}$). Built-in climate zones: `Average` ($T_{\text{design,h}} = -10\ ^\circ\text{C}$, 4910 h, Commission Regulation (EU) No 813/2013 Annex III Table 5), parametric `Warmer` ($+2\ ^\circ\text{C}$, 3590 h) and `Colder` ($-22\ ^\circ\text{C}$, 6446 h), plus `Custom` bins.
* **4-way reversing-valve & reverse-cycle defrost (`scop.rs`):** Models `ReversingValveMode` (`Heating`, `Cooling`, `ReverseCycleDefrost`) and evaluates cycle-averaged effective COP and defrost penalty factor $f_{\text{def}}$ accounting for frost melt enthalpy, coil metal thermal swing, indoor hydronic heat extraction, and 4-way valve switching loss (`evaluate_reverse_cycle_defrost`).
* **Flammable refrigerant leak & charge screening (`omp-core/src/refrig/safety.rs`):** Provides 0D well-mixed ventilated room dispersion with floor/ceiling stratification multiplier $k_{\text{strat}}$ and open-literature A2L/A3/B2L properties (R-290, R-600a, R-32, R-454B, R-1234yf, R-1234ze(E), R-717) for early engineering design screening (dilution limit and buoyant-plume release-height limit; reports whether a design meets a criterion and carries the V&V / Professional Engineer disclaimer — not a regulatory compliance verdict).

---

## 6. PCM thermal-storage coupling (`th_pcm`, `th_pcm_slab`)

Condensers and evaporators couple directly to phase-change material (PCM) thermal batteries through their `heat` interface (`Wall at the heat interface temperature` or via a secondary coolant loop):

* **Enthalpy formulation:** $h(T, \varphi) = c_s(T - T_{\text{sol}}) + (c_l - c_s)\varphi(T - T_{\text{sol}}) + L\varphi$ with half-cosine liquid fraction $\varphi$ across $T_m \pm \Delta T/2$, supercooling hysteresis $\Delta T_{\text{sc}}$, conductivity $k = (1 - \varphi)k_s + \varphi k_l$, and Newton solution inside the thermal network for exact energy conservation at any step size.
* **Components:** *PCM Mass* (`th_pcm`, single lumped node) and *PCM Slab* (`th_pcm_slab`, 4–400 1D cells resolving a Stefan melting front between faces `a` and `b`), with built-in phase-change materials such as `paraffin_rt42`. Example: `th_pcm_thermal_battery`.

---

## 7. Examples

* **Appliances & HVAC:** `ref_fridge_r134a` (household refrigerator with capillary tube and thermostat cycling), `ref_cold_room` ($-20\ ^\circ\text{C}$ R-134a cold room: pull-down in $\approx 70\text{ min}$, duty $\approx 56\%$, mean COP $\approx 1.47$ over 8 h with door openings), `ref_heat_pump_pid` (room A/C: inverter PID 900–4500 rpm with minimum-speed cycling vs. on/off thermostat — 26 starts/day, mean COP 5.1, 4.7 kWh vs. 8.2 kWh / COP 2.9), `ref_ecompressor_ac` (DC-motor shaft-driven R-134a automotive A/C), `scroll_compressor_pv_leakage_map` (variable-speed scroll with PMSM FOC drive, R-134a EEV loop, and bearing $L_{10}$).
* **Low-GWP, transcritical, high-temperature & cascades:** `ref_co2_heat_pump` (transcritical $\text{CO}_2$ heat pump water heater, optimum gas-cooler pressure), `opt_co2_heat_pump_cop`, `mc_heat_pump_cop_uq`, `ref_cascade_freezer` ($\text{CO}_2$ / R-134a cascade pull-down), `ref_r290_vs_r32_heat_pump`, `ref_r454b_heat_pump_glide` (R-454B glide vs. R-32), `ref_r1233zd_high_temp_heat_pump` ($120\ ^\circ\text{C}$ process water), `ref_r134a_parallel_flow_eev_equal_percentage`, `ref_ahri_eev_superheat`, `ref_ashp_frost_defrost`.
