# Gas Dynamics, Combustion, Engines & Rocket Propulsion

[OpenMultiPhysics](../../../README.md) · [Engine & Modeling Reference](../../README.md) · [Bibliography](../../../BIBLIOGRAPHY.md)

Components of kind `gas_*` (library folder *Gas dynamics, combustion & engines*, physics filter *Fluids & combustion*, `omp-core/src/gas/`) form a network of compressible gas volumes, quasi-1D ducts, turbomachinery, rocket nozzles, and flow elements that runs inside the **Transient** study (co-simulated with Chrono, thermal networks, electrical circuits, and liquid hydraulics) and is linearized as a plane-wave acoustic network in the **Steady State** study. Gas interfaces (cyan) carry pressure, temperature, velocity, and the full species composition of the selected Cantera mechanism.

---

## 1. Thermodynamics, chemistry, and components (`gas_*`)

* **Thermodynamics & chemistry (`gas_setup`):** Selects a Cantera YAML mechanism (`gri30.yaml` for natural gas / propane / hydrogen, `h2o2.yaml`, `nDodecane_Reitz.yaml`, `air.yaml`, or any custom YAML file). Species data (NASA-7 / NASA-9 polynomials) are read from the mechanism so ideal-gas mixture properties match Cantera; mixture polynomials on the union of temperature break points evaluate a mixture as cheaply as a single species. Per-component chemistry modes:
  * *Frozen* (advected composition only);
  * *Equilibrium* (Cantera `equilibrate("UV")`: fast chemistry, instant burning);
  * *Detailed kinetics* (adiabatic constant-volume Cantera reactor per study step, operator-split from the flow);
  * *Global one-step* Westbrook–Dryer rate, optionally **calibrated to Cantera ignition delays** (fitting activation energy $E_a$ and rate multiplier from two constant-volume ignition delays). The Chapman–Jouguet speed of reactive ducts is logged.
* **Volumes:**
  * *Volume / Plenum* (`gas_volume`): manifolds, air boxes, receivers, stirred reactors, wall heat transfer.
  * *Combustor* (`gas_combustor`): volume + fuel injector + chemistry (gas-turbine and burner combustors as perfectly stirred reactors).
  * *Ambient / Open End* (`gas_ambient`): reservoir of $p(t)$, $T(t)$, and composition; provides open-end radiation impedance in the frequency domain.
* **Pipes and ducts:**
  * *Pipe / Duct* (`gas_pipe`): quasi-1D finite volumes for the compressible Euler equations with species transport (HLLC fluxes, MUSCL / minmod reconstruction, second-order SSP Runge–Kutta), straight, tapered, conical, exponential-horn or tabulated area $A(x)$, Blasius / Darcy friction, bend losses, Dittus–Boelter wall heat transfer, and pressure probes. Unconnected pipe ends are closed; ends open into volumes (Riemann problem against gas at rest), join other pipe ends (area jumps; three or more ends form a junction volume), or connect to flow elements.
  * *Expansion Chamber Muffler* (`gas_muffler`), *Helmholtz Resonator* (`gas_helmholtz`, neck + cavity with end correction `end_corr`, $L_{\text{eff}} = L + 0.85 r + 0.61 r$), and *Quarter-Wave Resonator* (`gas_quarter_wave`) are built from pipes and volumes.
  * *Reactive Duct / Annulus* (`gas_duct`): adds chemistry, distributed injection from a feed node, distributed axial exhaust, periodic ends (annulus), and an ignition / inert region for rotating detonation engines (RDE), pulse detonation tubes (PDE), pulsejets, and supersonic-combustion ducts. With a feed, injected reactants are treated as a stratified fresh layer that reacts only once a shock compresses a cell above $2.5\times$ its refill pressure, preventing artificial instant relighting in a 1D annulus.
* **Flow elements and turbomachinery:**
  * *Orifice / Throttle* (`gas_orifice`), *Valve* (`gas_valve`: time function, cam profile over shaft crank angle, or check valve), *Injector / Mass Source* (`gas_injector`).
  * *Nozzle* (`gas_nozzle`): converging or converging–diverging nozzle, exit Mach number from area ratio, thrust $\dot{m} u_e + (p_e - p_b) A_e$ applied to a Chrono body. For contoured bell/cone nozzles and 2D/3D Euler solutions, see *Rocket Nozzle (contour)* (`gas_rocket_nozzle`) below.
  * *Turbo Compressor* (`gas_compressor`): Moore–Greitzer characteristic scaled with tip speed, duct inertia (surge), efficiency island, absorbs shaft power. Results: corrected mass flow $\dot m\sqrt{T_{01}/288.15}/(p_{01}/101325)$, corrected speed $N/\sqrt{T_{01}/288.15}$, tip speed and surge margin $(\Phi-2W)/(2W)$; curves give the compressor map (pressure ratio against corrected flow on speed lines of the characteristic at 50–110 % of the largest corrected speed reached, the surge line $\Phi=2W$ and the operating trajectory).
  * *Turbine* (`gas_turbine`): equivalent-nozzle swallowing capacity, efficiency over blade-speed ratio, drives the shaft; optional bearing/windage loss (`eta_mech`, `c_drag`: shaft torque $\eta_m\tau_{gas}-c\omega^2$); results include corrected flow and speed, blade-speed ratio $U/c_s$ and the mechanical loss.
  * *Acoustic Source* (`gas_source`, volume velocity) and *Microphone* (`gas_mic`, monopole far field of volume velocity leaving open ends of its node with retarded time; overall SPL).
* **Engine Cylinder (`gas_cylinder`):** Slider-crank volume (bore, stroke, rod, compression ratio, four- or two-stroke, crank-angle offset for firing order), intake and exhaust valves (open/close cycle angles, lift, diameter, count, $C_d$), combustion by **Wiebe** burn rate (spark ignition), **Cantera detailed kinetics** (HCCI, knock, compression ignition with direct injection), or global one-step rate; premixed charge or direct injection; Woschni / Hohenberg wall heat transfer. Cycle angle $0^\circ = \text{firing TDC}$, $-360^\circ \ldots 360^\circ$ for four-strokes (intake opens near $350^\circ$, closes near $-140^\circ$).
  * *Coupling:* The `crank` interface drives a Chrono shaft with indicated torque $(p - p_{\text{crankcase}}) A\,dx/d\theta$ while shaft angle advances the cycle; alternatively, `piston` pushes a Chrono body moving along the bore while `housing` takes the reaction (engine mounts, 3D slider-cranks); unwired, the crank turns at prescribed speed.
  * *Cycle metrics:* Net IMEP, indicated work and power, **indicated efficiency** (per fuel energy supplied, with `fuel energy supplied per cycle`) and **indicated efficiency (per energy released)**, peak pressure and its angle, CA50, plus channel `wall heat loss (step mean)`.
* **Engine control (`omp-core/src/gas/engine.rs`):** Spark-ignition engines use four dedicated components:
  * **Throttle Body (`gas_throttle`):** Butterfly valve $A = (\pi d^2/4)(1 - \cos\theta/\cos\theta_0) + A_{\text{idle}}$, positioned by a time function or ECU through a first-order drive-by-wire actuator.
  * **Fuel Injector (`gas_fuel_injector`):** Timed by the cylinder wired to `cyl` (pulse width = fuel mass / static flow ending at EOI); port injection with wall-film $x\text{--}\tau$ dynamics (transient lean/rich excursions on tip-in/tip-out) or direct injection.
  * **Spark Plug (`gas_spark_plug`):** With cylinder *Spark ignition* combustion, fires at spark advance; flame starts after ignition delay and burns by a Wiebe law whose duration lengthens for lean/rich mixtures (laminar flame speed) and mildly with speed; mixtures outside $\phi = 0.5\ldots 1.7$ misfire. Knock uses the Livengood–Wu integral of the Douaud–Eyzat auto-ignition delay (cylinder octane number), reporting knock onset angle.
  * **Engine Control Unit (`gas_ecu`):** Sampled every study step; reads speed from cylinders, manifold $p$/$T$ from `map`, exhaust $\lambda$ from `lambda`; runs drive-by-wire throttle with idle-speed PI control, speed-density fueling (VE table $\times$ manifold density $\times$ displacement) with closed-loop $\lambda$ trim, rev limiter, deceleration fuel cut-off, and speed/load spark-advance map. Channels: `engine speed`, `pedal`, `throttle command`, `MAP`, `spark advance`, `fuel per cycle`, `pulse width`, `λ`, `trim`, `fuel cut`.
* **Heat interfaces and housing reactions:** `gas_volume`, `gas_combustor`, `gas_pipe`, and `gas_cylinder` carry a `heat` interface wired to a thermal network node (liner, head, coolant jacket, Thermal Mass): the node sets wall temperature and receives wall heat flow (unwired, the fixed wall-temperature attribute applies). `gas_compressor`, `gas_turbine`, and `gas_cylinder` carry an optional `housing` interface (`housing_axis` in the wired body frame) applying shaft torque reaction onto the casing or engine block.

---

## 2. Co-simulation, frequency domain, and views

* **Co-simulation:** Every Run Setup step reads shaft angles/speeds/accelerations and piston positions from Chrono; the gas network sub-steps over the step (respecting acoustic CFL, volume throughput, and orifice stiffness limits) with kinematics extrapolated inside the step; step-mean torques, piston forces, and thrusts act on Chrono during its step. Wiring compressor and turbine `shaft` interfaces to one Chrono shaft forms a turbocharger or gas-generator spool.
* **Frequency domain (Steady State study, `omp-core/src/gas/acoustic.rs`):** Linearizes the network about its initial state into a plane-wave transfer-matrix / nodal-admittance system (pipes as chains of uniform segments with Kirchhoff viscothermal losses, volumes as compliances, flow elements as inertances, open ends with unflanged/flanged radiation impedance, pressure release, or anechoic terminations). Outputs pressures and SPL along the system, transmission loss (anechoic source $\to$ anechoic termination), input impedance, radiated power, and far-field SPL at microphones.
* **Flow view (🌀 Flow tab, `gas/viz.rs`, `app/flow.rs`):** Draws pipes as shaded tubes scaled to real diameter/area profiles (with *Shaped components* drawing contoured nozzles/ducts to true $(x,r)$ scale and a full-size detail view), colored cell-by-cell by pressure, acoustic pressure, temperature, velocity, Mach number, density, or species, with moving velocity chevrons, flame indicators in combustors, detonation fronts on annular ducts, and cutaway cylinders with moving piston/valves/stroke readout. Clicking a pipe plots its $x$-profile (with min/max envelope) and $x\text{--}t$ wave diagram.
* **Engine tab (`app/engine_view.rs`):** Displays $p\text{--}V$ diagrams (linear or log–log), crank-angle pressure/temperature/HRR/burned-fraction (CA10/CA50/CA90)/valve-lift plots, indicated torque and speed histories, cycle-to-cycle IMEP and peak pressure, and per-cylinder / total engine performance tables derived from recorded cycle states.

---

## 3. Rocket nozzle (`gas_rocket_nozzle`): quasi-1D, 2D axisymmetric, and 3D FV

The *Rocket Nozzle (contour)* component (`gas_rocket_nozzle`, `omp-core/src/gas/nozzle.rs`, `omp-core/src/gas/nozzle_fv/`) models an axisymmetric wall contour $r(x)$ from either the built-in Rao thrust-optimized parabolic (TOP) bell / conical builder (`geom_src = "Built-in bell or cone"`) or the `wall` profile of a bound 2D `GeometryAsset`. It offers three **Flow model** choices (`model`):

* **Quasi-1D (default):** Runs as a contoured pipe inside the gas network (HLLC, MUSCL/minmod, SSP-RK2, operator-split chemistry) and, at the end of the run, also evaluates a CEA-style steady quasi-1D reference solution along the same contour (Gordon & McBride 1994, NASA RP-1311, ch. 6) with frozen, shifting-equilibrium (SP), or Strang-split finite-rate post-throat expansion, Rankine–Hugoniot normal-shock placement, and ideal-rocket checks (Sutton & Biblarz 2017, eqs. 3-25, 3-30, 3-32).
* **2D axisymmetric & 3D finite-volume Euler:** Solve the compressible, multi-species, reacting **Euler equations** (inviscid, no turbulence) on a body-fitted grid generated from the wall contour, capturing throat turning, bell divergence loss, oblique/internal shocks, plumes, and (in 3D) side forces and moments. Requires a **Transient** study.

### 2D / 3D finite-volume numerics, chemistry, and coupling

* **Numerics:** HLLC fluxes switched to HLLE next to strong pressure jumps (carbuncle-free; Toro 2009, Einfeldt 1988, Quirk 1994); second-order least-squares reconstruction with Venkatakrishnan limiter; explicit SSP-RK2 at Courant limit `cfl` (default `0.45`), sub-stepping inside each study step; slip walls. One face-based solver serves both dimensions: 2D runs on a thin wedge (exact axisymmetric source term); 3D uses a single polygonal core cell on the axis with rings doubling outward up to `n_theta` (multiple of 4), eliminating axis sliver cells. Non-physical cell states fall back to first order with floor/cap counts logged.
* **Chemistry (`chem`):** *Frozen* (chamber composition), *Shifting equilibrium* (precomputed element-potential table in $(T, \rho_{\text{react}})$ from mechanism NASA polynomials applied every flow step; Gordon & McBride 1994; mixing-layer cells with differing element composition remain frozen), or *Finite-rate kinetics* (native elementary, three-body, and Lindemann/Troe kinetics integrated per cell above 600 K via an L-stable Rosenbrock solver every `n_chem` steps, verified against a Cantera constant-volume reactor at the first hot step; burns $\text{H}_2$ in entrained ambient air).
* **Grid (`n_ax`, `n_rad`, `n_theta`):** Axial cells cluster toward the throat. Start with $120 \times 30$ (2D; up to $200 \times 50$ for grid studies) or $80 \times 12 \times 24$ (3D). Time step is set by throat cell size $r_t/\text{n\_rad}$ ($\sim 10^{-7}$ s on $120\times 30$).
* **Coupling:** `in` (Combustor/Volume) supplies the inflow stagnation state (mass flow extracted at chamber enthalpy); exit flow enters `out` (Ambient/Volume) at mean total enthalpy and composition. `mount` applies the 6-DOF body-frame force and moment (wall pressure + head-end chamber force relative to ambient) onto a Chrono body, following a gimballed engine (`dir` thrust direction, `pos` throat center moment reference, `side` 3D azimuth reference).
* **Initial flow (`init`), back pressure, and external region (`domain`):** Start `At rest` (starting shock sweeps the bell) or from `Steady quasi-1D flow` for rapid steady-state convergence. `Exit plane at the back pressure` ends the grid at the exit (3D supports circumferential back-pressure asymmetry `pb_asym` $\delta$: $p_b(1 + \delta\cos\phi)$). `External region` extends the grid downstream into an ambient cylinder (`ext_len` default 10, `ext_rad` default 3 exit radii; `ext_nx` 40, `ext_nr` 12) with far-field flight/cross-flow velocity `v_amb`, resolving lip shocks, Mach disks, base pressure, and shocks entering the bell.
* **Contacts between gases (`contact`):** `Conservative` (default) conserves mass, momentum, species, and energy exactly, but sharp multi-gas contacts ($\gamma \approx 1.4$ vs. $1.2$, temperature ratio $\sim 10$) induce pressure/velocity oscillations (Karni 1994, Abgrall 1996). `Double flux` (Abgrall & Karni 2001; Ma, Lv & Ihme 2017) freezes the EOS within two cells of composition jumps, suppressing contact pressure oscillations (error $10^{-2} \to 10^{-6}$) at the cost of non-conservative mixing energy (reported as `double-flux energy re-synchronization`, $\approx 1.25\%$ on a 2 ms cold start-up) and $\sim 2.4\times$ runtime. Keep `Conservative` for full-nozzle cold-fill start-ups.
* **Side load note:** Because the Euler model has no viscous boundary-layer separation (Summerfield criterion), side loads arise only where interior nozzle flow is subsonic and asymmetric (behind an internal shock under `pb_asym` or cross-flow `v_amb`, in backflow, or at shut-down).
* **Results & visualization:** All quasi-1D channels plus `mass flow (inlet)`, `thrust (exit momentum)`, `mass in nozzle`, `side force` (magnitude, reference, normal), `side moment (throat)`, and body-frame `mount force/moment x / y / z`. Cell fields ($p, T, \rho, \mathbf{u}, M_f$, species) are stored every `field_every` frames and displayed in the **Nozzle** meridional view and 3D Animation surface of revolution.

### 2D / 3D rocket nozzle verification

H$_2$/O$_2$ at $\text{O/F} = 6$, 7 MPa chamber, 80% Rao bell ($\varepsilon = 40$, `h2o2.yaml`) vs. steady quasi-1D analysis at the final chamber state:

| Check | Result |
|---|---|
| Thrust coefficient vs. quasi-1D, vacuum, frozen (960 / 3600 / 10 000 cells) | Ratio `0.9871` / `0.9886` / `0.9882`: 1.1–1.3% bell divergence loss ($\frac{1}{2}(1+\cos\theta_e)=0.9935$; Rao bells 0.985–0.992, Sutton & Biblarz 2017) |
| At 1 atm, from rest | Ratio `0.983` (negative pressure term $(p_e - p_b)A_e$ means divergence loss acts on momentum term only) |
| 3D symmetric vs. 2D ($80 \times 12$) | $C_F$ within `0.02–0.03%`; side force `1e-11 N` |
| Mass balance (conservative) | `1e-15 … 1e-8` of inflow |
| Hardware vs. exit-plane thrust (start-up from rest) | Within `0.3–0.4%` |
| $c^*$ vs. quasi-1D | `+0.6%` (2D sonic line passes less mass, $C_d \approx 0.994$) |
| Chemistry ordering ($I_{\text{sp}}$, vacuum) | Frozen `435.8 s` < finite-rate `461.9 s` < shifting equilibrium `463.4 s` |
| Native kinetics vs. Cantera (CV reactor, 20 µs) | Final $T = 3111.9\text{ K}$ in both; mass fractions within `6e-7` |
| Supersonic conical source flow ($15^\circ$ cone) | Second-order convergence ($L_1$ error of $\rho$) |

**Limitations & cost:** Inviscid (no boundary layer, wall heat transfer, separation, turbulence, condensed phase, or real-gas effects). Cost is ~0.5–1 µs/cell-step (frozen), ~1.2 µs (equilibrium table), ~2.5 µs (finite-rate every 4 steps) across CPU cores: 2D start-ups run in ~1 min (2–4 min with external region); 3D with external region (~30 000 cells) ~4 min.

---

## 4. Positive-displacement compressors, aftertreatment & hydraulic injection coupling

* **Positive-displacement scroll & Roots compressors (`omp-core/src/turbo/pd_compressor.rs`):** Pure-Rust RK4 first-law crank-angle cycle solver (`simulate_pd_compressor_cycle`) for involute **Scroll** (`ScrollGeometry`, Chen et al. 2002) and **Roots** two-/three-lobe (`RootsLobeGeometry`) positive-displacement compressors, including built-in volume ratio $r_v$, flank and radial tip leakage via Saint-Venant / Wantzel compressible orifice flow (Yanagisawa & Shimizu 1985), and discharge port dynamics. Outputs full $p\text{--}V$ and $T(\theta)$ indicator diagrams, net mass flow, indicated work/power, volumetric efficiency $\eta_v$, adiabatic indicated efficiency, and speed/pressure-ratio maps (`CompressorEfficiencyPoint`). Ideal zero-leakage scroll compression reproduces $p V^\gamma = \text{const}$. (See also `scroll_compressor_pv_leakage_map` and `omp-core/src/cfd/pd_flutter.rs` for 2D/3D IBM lobe/scroll geometry.)
* **Liquid-hydraulic direct fuel injection (`hyd_injector` $\to$ `gas_cylinder`):** Wiring a hydraulic *Injector Nozzle* (`hyd_injector`, interface `cyl`) to an *Engine Cylinder* (`inj`) couples the high-pressure liquid fuel rail (including piezo-stack actuation and water-hammer rail waves) directly into the cylinder charge. The cylinder supplies back pressure $p_{\text{cyl}}$ while the injected fuel mass enters as vapor of the specified mechanism species (`species`) at `T_vap` minus heat of vaporization `h_fg` (evaporative charge cooling), with exact mass conservation across the staggered step and configurable coupling sub-steps `n_couple` for short pilot injections. Example: `hyd_injector_cylinder`. (See [`../hyd/README_hydraulics.md`](../hyd/README_hydraulics.md).)
* **Exhaust aftertreatment (`echem_catalyst_brick`):** Standalone 1D monolith & wall-flow particulate filter model (`omp-core/src/electrochem/aftertreatment.rs`, `comps.rs`) covering Diesel Oxidation Catalysts (DOC, Voltz et al. 1973 Langmuir–Hinshelwood CO/HC oxidation), $\text{NH}_3$-SCR de$\text{NO}_x$ bricks (standard/fast/$\text{NO}_2$-SCR with Temkin $\text{NH}_3$ surface storage; Nova & Tronconi 2014), and wall-flow DPF Darcy wall + soot-cake pressure drop (Konstandopoulos & Johnson 1989). Runs inlet-temperature light-off sweeps reporting CO/$\text{NO}_x$ conversion, $T_{50}$ light-off metrics, and DPF $\Delta p$ (example: `euro7_doc_scr_dpf_cycle`; see [`../circuit/README_electrical.md`](../circuit/README_electrical.md) for the `electrochem/` module).

---

## 5. Gravity on fluids

The gravity vector configured in **Run Setup** acts on fluid domains by default; individual components can disable it via their gravity switch:

| Fluid | What gravity does | Switch (default on) |
|---|---|---|
| CFD domain (`cfd_domain`, `sph_domain`) | Buoyancy of immersed bodies and FE parts ($-\rho V \mathbf{g}$), natural convection in correlation heat transfer, thermal (Boussinesq) buoyancy of the flow, free-surface weight. Single-phase LBM pressures are relative to hydrostatic; VOF and SPH carry full hydrostatic head. | `cfd_domain` **Gravity**, `cfd_body` **Gravity**, **Thermal buoyancy of the flow**; `sph_domain` **Apply gravity from Run Setup** |
| Refrigerant loop (`ref_*`) | Static head between components of different **Elevation** (default `0 m`), in the dynamic Transient model only | `ref_compressor` **Gravity (static head)** |
| Liquid hydraulic network (`hyd_*`) | Static head $\rho g\,\Delta z$ across pipe rises (`dz`) | `hyd_setup` **Gravity (pipe rises)** |
| Peridynamic solid / liquid (`peri_solid`) | Self weight | `peri_solid` **Gravity (self weight)** |

Gas networks (`gas_*`) and Chrono hydraulic actuators have no elevation attributes and ignore gravity.

---

## 6. Examples

* **Gas dynamics:** `gas_shock_tube`, `gas_organ_pipe`, `gas_helmholtz`, `gas_blowdown`, `gas_blowdown_setup_mechanisms_cases`, `gas_composition_forms_filling_line`, `gas_composition_forms_closed_elements`, `gas_pipe_friction_wall_heat_models`, `gas_throttle_schedule_plenum_filling_and_valve_blowdown`.
* **Combustion:** `gas_cv_ignition`, `gas_combustor_wall_heat_transfer_relaxation`, `gas_chemistry_models_closed_reactors`.
* **Exhaust acoustics:** `gas_muffler_tl`, `gas_open_end_terminations_quarter_wave_cases`, `gas_horn_profiles_cutoff_cases`, `gas_exhaust_tl`.
* **Engines:** `gas_engine_single`, `gas_engine_i4`, `gas_engine_i4_ecu`, `gas_engine_v8_ecu` (cross-plane V8, dual exhaust), `gas_spark_sweep`, `gas_engine_3d`, `gas_hcci`, `gas_direct_injector_one_step_burn_cases`, `gas_cylinder_motored_adiabatic_closed_cycle_heat_transfer_cases`, `gas_two_stroke_direct_injection_hohenberg`, `hyd_injector_cylinder`, `gas_engine_cooling` (fired single-cylinder SI at 3000 rpm coupled through `heat` to liner/head, coolant jacket, pump, and radiator: IMEP 11.0 bar, indicated efficiency 0.39, coolant $\approx 91\ ^\circ\text{C}$, radiator $\approx 7.3\text{ kW} \approx 21\%$ of fuel energy).
* **Propulsion & turbomachinery:** `gas_turbojet`, `gas_microturbine_genset` ($\approx 35\text{ kW}$ class at 128 000 rpm, pressure ratio 3.56, turbine $\approx 124\text{ kW} = \text{compressor } 89\text{ kW} + \text{generator } 36\text{ kW}$, 12% electrical efficiency), `gas_rde`, `gas_pulse_detonation`, `rocket_nozzle`, `opt_nozzle_contour_shape`, `rocket_nozzle_2d`, `rocket_nozzle_2d_double_flux_contacts_cases`, `rocket_nozzle_chemistry_models_cases`, `rocket_nozzle_conical_gas_compositions_cases`, `rocket_nozzle_gimbal_3d`.
