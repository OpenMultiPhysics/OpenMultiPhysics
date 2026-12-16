[← OpenMultiPhysics](../README.md) · [omp Manual](README.md) · [Bibliography](../BIBLIOGRAPHY.md)

# Heat Transfer, Radiation, Electronics Cooling, Battery Safety, AM & Bioheat

OpenMultiPhysics combines a pure-Rust implicit lumped thermal network (`th_*`, `omp-core/src/thermal/net.rs`) coupled to circuits, Chrono thermal/thermo-elastic FE parts, and ROMs with specialized solvers for surface-to-surface radiosity (`omp-core/src/thermal/radiation.rs`), JEDEC/DELPHI electronics packaging and AI data-center cooling (`omp-core/src/thermal/delphi_dc.rs`, `omp-core/src/apps/datacenter.rs`), EV battery thermal runaway propagation (`omp-core/src/apps/battery_safety.rs`), additive manufacturing (`omp-core/src/am/`), and biomedical heat transfer (`omp-core/src/biomed/`).

---

## Lumped thermal network (`th_*`)

Components of kind `th_*` (library folder *Heat transfer*, `omp-core/src/thermal/net.rs`) model heat dissipation without finite elements and couple electrical circuits to thermal FE parts:

* **Core network components**: Thermal Mass ($C$, or $m c_p$), Fixed Temperature $T(t)$, Heat Flow Source $P(t)$, Conduction ($R$, $G$, or $k A / L$ between interfaces `a` and `b`), Convection ($h A$ to the node on `fluid`, or to $T_f(t)$ when open), and Radiation ($\varepsilon F \sigma A (T^4 - T_{\text{env}}^4)$ to the node on `env`, or to $T_{\text{env}}(t)$). Heat interfaces (orange) wired together form a node; temperatures are in kelvin.
* **Coolant loops & shaft-driven pumps**:
  * *Coolant Flow* (`th_coolant`): directed stream `in` → `out` carrying $\dot{m} c_p T$ of the upstream node into the downstream node (upwind); flow rate in L/min times a pump-speed function, fluid $\rho$ and $c_p$, optional pump losses added to the fluid; sections of a series loop name the pump in *Same flow as* and follow its flow. Wire Thermal Masses (well-mixed coolant volumes) and Coolant Flows into a ring to model a liquid cooling loop.
  * *Coolant Pump / Fan (shaft)* (`th_pump`, interfaces `in`, `out`, `shaft`): affinity laws, flow $\propto$ speed (`q` at `n_rated`), shaft power $\propto$ speed³ (`p_rated`), loading its Chrono shaft with $P/\omega$ and heating the fluid with fraction `heat_frac`; Coolant Flows can follow it (*Same flow as*).
* **Heat pipe & exothermic reactions**:
  * *Heat Pipe / Vapor Chamber* (`th_heat_pipe`, interfaces `evap`, `cond`): $Q = G\,\Delta T$ with high conductance $G$ inside its operating range ($T_{\min} \dots T_{\max}$), capped at the capillary limit `q_max` (the evaporator then heats up), falling back to wall conductance `g_off` when frozen or dried out.
  * *Exothermic Reaction* (`th_reaction`): heat released at its node temperature with conversion $X$, $dX/dt = A\exp(-E_a/(RT))(1 - X)^n$, and heat flow $Q_{\text{total}}\,dX/dt$ (channels: conversion, reaction rate, heat released). On a cooled Thermal Mass it captures Semenov ignition / extinction and thermal runaway (catalyst pellets, reactive particles, battery cell decomposition); multiple reactions may share a node.
* **Electrical loads**: resistors, inductors, diodes, MOSFETs, IGBTs, motors, batteries, PV modules, thermoelectric modules, and voice coils expose a `heat` interface (a *Thermostat* senses the node on its `heat` interface; a *Peltier module* exposes `cold` and `hot`). Wired, their losses flow into the node and their temperature (for power devices the case temperature, with junction adding the junction → case Foster stages) feeds back from it.
* **FE coupling**: a heat interface wired to a painted surface (connection area) of a multiphysics thermal / thermo-elastic FE Solid Part turns that surface into a node (area-weighted mean temperature). Conduction and convection to it become `ChLoaderHeatConvection` face loads ($h = G/A$, fluid temperature = the other end), radiation becomes `ChLoaderHeatRadiation`, sources and circuit losses become `ChLoaderHeatFlux` of $P/A$, and a Fixed Temperature fixes the surface nodes. Two FE parts couple through a Conduction between their painted surfaces.
* **Time stepping**: staggered, one exchange per Run Setup step (FE loads use network temperatures at the start of the step; the network then takes a backward-Euler step with the new FE surface temperatures and circuit losses, solving radiation by damped Newton iterations). The Static study solves the steady state of a network without FE coupling.

### Built-in lumped thermal examples

* `th_resistor_heatsink` — power resistor on a lumped heat sink ($\approx 49\,^\circ\text{C}$ sink, 86 W convection + 19 W radiation), and a resistor heating an FE aluminium plate through a thermal pad with top-face convection and radiation.
* Liquid-cooled EV charging cable — 500 A electro-thermal loop with copper conductors, contact resistance ($\alpha = +0.0039\text{ /K}$), and mineral-oil ring comparing healthy contacts, worn contacts (pins $\approx 94\,^\circ\text{C}$), and a degraded pump (oil $\approx 86\,^\circ\text{C}$).
* `el_battery_runaway_propagation` — four 18650 cells on a cold plate with decomposition chemistry (20 kJ, $E_a = 150$ kJ/mol): touching cells ($R_{cc} = 1$ K/W) propagate to all four, while a spacer ($R_{cc} = 40$ K/W) holds neighbors at 25–49 °C (Semenov criterion).
* Room heating with a bimetal thermostat (20–21 °C, $UA = 80$ W/K, 89 switching operations, mean power 1.64 kW); `el_ev_battery_thermal` (12s4p NMC pack over a 30 min drive cycle, PID pump holds 35 °C, SOC 90 % → 27 %); thermoelectric fridge (5 °C at 7.6 V, COP 0.67) and exhaust generator (3.1 W at 3.9 %); `ctl_pump_flow_cooling` (2 kW cold plate on a water-glycol ring with shaft-driven pump and PID anti-windup: 65 °C set-point at 3.40 L/min / 205 rad/s, load-step peak 67.7 °C vs 89 °C without anti-windup); `ev_multiloop_thermal_wltp`.

---

## Phase-change materials and moist air

* **PCM (`th_pcm`, `th_pcm_slab`)**: latent-heat storage by the enthalpy method:
  $$h(T, \phi) = c_s (T - T_{\text{sol}}) + (c_l - c_s)\,\phi\,(T - T_{\text{sol}}) + L\,\phi,$$
  zero at solidus $T_{\text{sol}} = T_m - \Delta T / 2$, with liquid fraction $\phi$ rising as a half cosine over $T_m \pm \Delta T / 2$ (apparent heat capacity up to $L\pi / (2\Delta T)$). Supercooling $\Delta T_{\text{sc}}$ delays freezing below the melting range, and $\phi$ keeps hysteresis history. The energy balance $m (h_{\text{new}} - h_{\text{old}})/\Delta t = \sum Q$ is solved inside the thermal network's Newton loop so latent heat is conserved at any step length, with conductivity $k = (1 - \phi)k_s + \phi k_l$. A *PCM Mass* is one lumped node; a *PCM Slab* discretizes $n$ cells (`4–400`) between faces `a` and `b` to resolve a 1D Stefan melting front (neglecting melting volume change). Properties come from attributes or a phase-change Material (e.g., `paraffin_rt42`). Channels: temperature, liquid fraction, stored energy, latent energy stored (slab adds mean/side temperatures and heat flows `a`, `b`). Examples: `th_pcm_thermal_battery`, `industrial_steam_hp_pcm_tes`.
* **Psychrometrics & Moist-Air Coil (`th_moist_coil`)**: moist-air properties after the ASHRAE Handbook of Fundamentals, Chapter 1 (Hyland–Wexler saturation vapor pressure over liquid water and ice, humidity ratio, relative humidity, enthalpy, specific volume, dew/frost point, thermodynamic wet-bulb temperature) serve `th_moist_coil` (condensation, frost, and defrost on a refrigerant evaporator). *Assumption*: ideal-gas mixture without the atmospheric enhancement factor ($\approx 1.0044$), so saturation humidity ratios are up to 0.45 % below handbook tables ($W_s(20\,^\circ\text{C}) = 0.014696$ vs $0.014758$) while saturation pressures agree to $10^{-4}$. Example: `ref_ashp_frost_defrost`.

---

## Thermal schematic result view

* **♨ Thermal** (`app/thermal_view.rs`, data in `omp-core/src/thermviz.rs`): overlays the heat network and coolant loops on the model map. Thermal masses, lines, and pipes are colored by temperature on one shared run scale; Coolant Flow components draw pipes (pumps show a spinning impeller) with flow-rate dots; conduction, convection, and radiation paths draw orange heat-flow arrows (width $\propto \sqrt{|Q|}$); heat sources and electrical heat pins glow with dissipation; open convection/radiation pins show ambient temperature. The lower panel plots the coolant-ring temperature profile (current frame, start, peak) and key quantities of the selected component. Opens by default for models with a coolant ring, or via `OMP_RESULTS_TAB=thermal`.

---

## Surface-to-surface enclosure radiation (`th_s2s_enclosure`, `omp-core/src/thermal/radiation.rs`)

`th_s2s_enclosure` (interfaces `s1` … `sN`, up to 16 surfaces) models gray-diffuse surface-to-surface (S2S) radiation with optional direct solar heating and shading, stamped directly into `thermal/net.rs`:

* **View factors $F_{ij}$**: computed either by BVH-accelerated cosine-weighted ray casting (`Ray casting (BVH)`, Halton low-discrepancy origins, default `40000` rays/surface, $O(\log N)$ triangle traversal) with optional symmetric Sinkhorn reciprocity/summation projection ($A_i F_{ij} = A_j F_{ji}$, $\sum_j F_{ij} = 1$), or closed forms (`Analytic (plates, box)`) using Howell catalog formulas (C-11, C-41/C-14) and Hottel's crossed strings. Supported geometries (`geometry`): `Parallel plates` (2 surfaces), `Box (6 faces)` (6 inner faces), and `Polygon list` (1–16 convex planar polygons with right-hand outward radiating normals).
* **Gray-diffuse radiosity & Oppenheim exchange areas**: with opaque emissivity $\varepsilon_i$ ($\rho_i = 1 - \varepsilon_i$), radiosity $J = (I - \rho F)^{-1}\varepsilon E_b$ yields net heat leaving surface $i$:
  $$Q_i = \sum_{j \neq i} K_{ij}\,\sigma\left(T_i^4 - T_j^4\right) + K_{i,\infty}\,\sigma\left(T_i^4 - T_{\text{env}}^4\right), \qquad K_{ij} = -C_{ij} = K_{ji} \ge 0\;[\text{m}^2],$$
  where $C = A(I - F)(I - \rho F)^{-1}\mathrm{diag}(\varepsilon)$ and any enclosure openings close against a black environment at `t_env`. `stamp_s2s_into_thermal_net` inserts each pair $(i, j)$ as a standard radiative link so the network's damped Newton / backward-Euler solver couples $\sigma T^4$ implicitly with heat capacities (`c_surf`), conduction, convection, and painted FE surfaces.
* **Solar load with BVH shading**: when `solar = true`, direct irradiance `sun_irradiance` $G_n(t)$ from azimuth `sun_azimuth` (from $+y$ toward $+x$) and elevation `sun_elevation` above the $x$–$y$ plane deposits $\alpha_s G_n \max(\hat{n}\cdot\hat{s}, 0)\,A_t\,v$ into each surface node, using `sun_samples` shadow rays per surface against the full BVH (separate solar absorptivity $\alpha_s$ and IR emissivity $\varepsilon$). *Assumption*: constant sun direction over a run; specular/diffuse solar reflections are neglected.
* **Examples**: `th_s2s_parallel_plates`, `th_s2s_cube_reradiating`, `th_s2s_solar_plate`.

---

## Compact IC packages (`th_delphi`) & AI data-center cooling (`thermal/delphi_dc.rs`, `apps/datacenter.rs`)

### JEDEC 2-Resistor & 7-port DELPHI (`th_delphi`)

`th_delphi` (`omp-core/src/thermal/delphi_dc.rs`) expands boundary-condition-independent compact thermal models directly into standard `thermal/net.rs` nodes and conductances, preserving implicit stepping and exact discrete adjoints:

* **`2-Resistor (JEDEC)` (JEDEC JESD51-14)**: ports `junction`, `case`, `board`; junction capacitance $C_j$ and internal power $P_{\text{diss}}(t)$ satisfy $C_j dT_j/dt + (T_j - T_c)/R_{jc} + (T_j - T_b)/R_{jb} = P_{\text{diss}}(t)$.
* **`DELPHI (Star + Shunt)` (JEDEC JEP126)**: 7 ports (`junction`, `top_inner`, `top_outer`, `bot_inner`, `bot_outer`, `sides`, `leads`) with six star resistances $R_{j,k}$ and five optional surface-to-surface shunts ($R_{ti,to}, R_{bi,bo}, R_{to,s}, R_{bo,l}, R_{s,l}$).

### Data-center thermal macros & liquid-cooling pod

* **Subassembly macros (`delphi_dc.rs`)**: `dc_rack_macro` (IT load $P_{\text{IT}}(t)$ split between liquid cold-plate capture $\alpha_{\text{liq}} P_{\text{IT}}$ and air rejection $(1-\alpha_{\text{liq}})P_{\text{IT}}$), `dc_crac_macro` (fan heating + chilled-water coil effectiveness $\varepsilon$ mapped to exact nodal conductance $G_{\text{coil}} = C_a \varepsilon/(1 - \varepsilon)$ + PUE telemetry), and `dc_perforated_tile_macro` (open-area ratio $\beta$ hydraulic loss $K(\beta) = \beta^{-2}[0.5(1-\beta)^{0.75}+(1-\beta)^{1.375}] + ((1-\beta)/\beta)^2$, ASHRAE TC 9.9 / Idelchik).
* **AI data-center liquid cooling pod (`apps/datacenter.rs`)**:
  * *Workload traces*: `generate_ai_training_trace` (compute plateaus, AllReduce sync dips, periodic checkpoint pauses) and `parse_workload_csv` converted to `FnSpec::Table`.
  * *Hydraulic & thermal manifold*: parallel rack cold-plate branches $\Delta p_i(Q_i) = k_{\text{lin},i} Q_i + k_{\text{quad},i} Q_i^2$ fed by $M$ parallel CDU pumps (redundant $N+1$ failover transients) with flow-dependent cold-plate conductance $UA_i(Q_i) = UA_{\text{rated},i}(Q_i/Q_{\text{rated},i})^{n_i}$ and chip junction temperature $T_{j,i} = T_{\text{cp},i} + (Q_{\text{liq},i}/N_{\text{gpu},i})(R_{jc} + R_{\text{tim}})$.
  * *Waste-heat reuse & KPIs*: optional fraction $f_{\text{reuse}}$ feeding a district-heating heat pump ($\text{COP}_{\text{hp}} = \eta_{\text{II}} T_{\text{dh}}/(T_{\text{dh}} - T_{\text{evap}})$), reporting PUE, ERE, junction margin, and district-heating exergy $\dot{E}_{x,\text{dh}} = Q_{\text{dh}}(1 - T_0/T_{\text{dh}})$.
* **Examples**: `th_delphi_datacenter_rack`, `ai_datacenter_liquid_cooling_pod`.

---

## EV battery thermal runaway propagation (`omp-core/src/apps/battery_safety.rs`)

`omp-core/src/apps/battery_safety.rs` models pack-level Li-ion thermal safety from abuse initiation through cell venting, enclosure overpressure, and cell-to-cell propagation:

* **Four-stage Arrhenius runaway kinetics** (Hatchard et al. 2001; Kim et al. 2007; Feng et al. 2015; built-in `KineticsParams::nmc_18650`): tracks (1) SEI decomposition ($c_{\text{sei}}$), (2) anode–electrolyte reaction with SEI film regeneration ($c_{\text{ne}}, t_{\text{sei}}$), (3) autocatalytic cathode–electrolyte decomposition ($\alpha$), and (4) electrolyte decomposition ($c_e$) coupled to cell sensible heat $m c_p dT/dt = \sum Q_{\text{chem}} + Q_{\text{isc}} + Q_{\text{ext}} - h A(T - T_{\text{amb}})$.
* **Burst-disc venting, ejecta & enclosure overpressure**: triggers at $T_{\text{vent}}$ or $p_{\text{burst}}$ using isentropic compressible orifice flow (choked/unchoked), ejecta convective impingement and plume radiation onto adjacent cells, pack free-volume mass/energy accumulation with pressure relief vent (PRV), and thin-wall clamped-plate lid bending stress screening $\sigma_{\max} = \beta\,\Delta p_{\max}(b / t_{\text{wall}})^2$ (Timoshenko & Woinowsky-Krieger).
* **Mechanical crush-to-internal-short trigger** (Sahraei et al. 2012; Greve & Fehrenbach 2012): power-law crush $F(\delta) = C_{\text{crush}}\delta^{n_c}$; once nominal strain $\varepsilon_c \ge \varepsilon_{\text{crit}}$, separator tearing activates internal short heating $Q_{\text{isc}} = V_{\text{oc}}^2 / (R_0 + R_{\text{isc}}(\varepsilon_c))$ until separator breakdown or electrical depletion.
* **Design-evaluation evidence pack (`ul9540a_evidence_report`)**: compiles non-initiating runaway count, hottest adjacent cell temperature, enclosure shell rupture safety margin, and peak vent-gas mass fraction into an `omp::attest::CheckReport` using **"meets criterion"** / **"outside criterion"** wording and the mandatory V&V / Professional Engineer sign-off disclaimer (never regulatory certification).
* **Examples**: `el_battery_runaway_propagation`, `cfd_battery_runaway_2d`, `ev_battery_pack_runaway_propagation`, `ev_battery_pole_impact_crush`.

---

## Additive manufacturing & induction heat treatment (`omp-core/src/am/`)

* **Moving-coil induction hardening & spray-quench CHT (`induction_quench.rs`)**:
  * Smooth $C^1$ ferromagnetic-to-paramagnetic Curie permeability transition $\mu_r(T, H)$ (Bozorth 1951) with Fröhlich–Kennelly field saturation and collapse to $\mu_0$ above $T_C$.
  * Temperature-dependent skin depth $\delta(T) = \sqrt{2 / (\omega \mu_0 \mu_r(T)\sigma(T))}$ and attenuated radial eddy power deposition normalized to surface flux $q'' = H_s^2 / (2\sigma_s \delta_s)$.
  * 1D radial (Thomas tridiagonal) and 2D axisymmetric $(r, z)$ (`DirectSolver`) implicit backward-Euler heat conduction with spray-quench convection and Stefan–Boltzmann radiation.
  * Metallurgical phase transformation: austenitization across $A_{c1}$–$A_{c3}$ on heating, Koistinen–Marburger (1959) athermal martensite $f_M = f_{\gamma,\max}[1 - \exp(-\beta(M_s - T))]$ on cooling, hardened case depth, and Blondeau et al. (1975) Rockwell C (HRC) hardness. Built-in steel presets: `steel_1045`, `steel_4140`, `steel_52100`.
* **LPBF inherent-strain thermomechanical distortion (`lpbf_inherent_strain.rs`)**:
  * Layer-by-layer element-birth FEM (2D Q4/Q8 `Lpbf2dSolver` and 3D Hex8 `Lpbf3dSolver` via `faer` sparse Cholesky/LU) applying anisotropic inherent plastic strain $\boldsymbol{\varepsilon}^*_k$ per activated build layer (Keller & Ploshikhin 2014; Liang et al. 2018).
  * Sacrificial support-release springback (negated support reactions $-\mathbf{R}_{\text{supp}}$ on the post-cut active mesh), residual Cauchy and von Mises stress recovery, and iterative fixed-point geometric pre-distortion compensation $\mathbf{x}_{\text{comp}}^{(m+1)} = \mathbf{x}_{\text{comp}}^{(m)} - \alpha(\mathbf{x}_{\text{comp}}^{(m)} + \mathbf{u}_{\text{distort}} - \mathbf{x}_{\text{nom}})$. Built-in alloy presets: `ti6al4v`, `inconel_718`, `stainless_316l`, `alsi10mg`.
* **Examples**: `moving_coil_induction_hardening`, `lpbf_inherent_strain_distortion`.

---

## Biomedical bioheat & stirred bioreactor CHT (`omp-core/src/biomed/`)

* **Pennes bioheat & CEM43 thermal dose (`bioheat.rs`)**: solves the 1D Pennes (1948) bioheat transfer equation in `Planar` ($d = 0$), `Cylindrical` ($d = 1$), or `Spherical` ($d = 2$) tissue geometries by implicit finite volumes (Crank–Nicolson or Backward Euler):
  $$\rho c \frac{\partial T}{\partial t} = \frac{1}{r^d}\frac{\partial}{\partial r}\left(k r^d \frac{\partial T}{\partial r}\right) - \omega_b \rho_b c_b (T - T_a) + Q_m + Q_{\text{ext}}(r, t),$$
  with Dirichlet, Neumann, or Robin convection boundaries, analytical steady-state benchmarks (`steady_planar_analytical`, `steady_cylindrical_analytical`, `steady_spherical_analytical`), and Sapareto–Dewey (1984) cumulative equivalent minutes at 43 °C (`compute_cem43_minutes`).
* **Stirred baffled bioreactor hydrodynamics & jacket CHT (`bioreactor.rs`)**: models `Rushton6Blade`, `PitchedBlade45`, and `MarineHydrofoil` impellers with laminar-to-turbulent power number $N_p(\mathrm{Re})$ (Rushton 1950; Nagata 1975), Michel–Miller (1962) gassed power draw $P_g$, Kolmogorov microscale $\eta_K$ and shear stress, Grenville–Nienow $\theta_{95}$ blend time, van 't Riet (1979) coalescing / non-coalescing $k_L a$ oxygen mass transfer, and coupled transient dissolved-oxygen and cooling-jacket energy balance ODEs (`simulate_bioreactor_cht`).
* **Microfluidic DEP (`dep.rs`)**: complements `bioheat.rs` with single-shell biological cell Clausius–Mossotti spectra, crossover frequencies, and dielectrophoretic sorting trajectories.
* **Examples**: `pharma_bioreactor_mixing_cht`, `microfluidic_dep_cell_sorter_bioheat`.
