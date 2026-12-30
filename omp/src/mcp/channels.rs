//! Result channels of a component kind, found by assembling a minimal model that holds one
//! component of that kind (plus what it needs to exist: a circuit ground, a refrigerant loop).
//! The channel names come from the same code that fills the results of a run, so they never go
//! stale. Kinds that are expensive or need hardware to assemble (CFD, FE parts, vehicles,
//! acoustics) are not probed.

use crate::library::{self, Domain};
use crate::model::Project;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Kinds that are not assembled for a probe, with the text shown instead.
fn skipped(kind: &str) -> Option<&'static str> {
    if kind == "cfd_domain" {
        return Some(
            "channels depend on enabled features (with free_surface = true: liquid mass [kg], liquid volume [m³], interface cells [-], plus extra scalar field 'fill fraction φ'; with thermal: heat content of the fluid [J], heat into the fluid [W]; with reactions: heat release rate [W], <fuel> burned [kg/s], <fuel> conversion [-], chemistry substeps; with multiple rotors: combined rotor acoustics); see component notes",
        );
    }
    if kind == "cfd_liquid" {
        return Some(
            "initial VOF liquid fill region (φ = 1); produces no result channels of its own (liquid mass [kg], liquid volume [m³], interface cells [-], and fill fraction φ appear on the wired cfd_domain)",
        );
    }
    if kind == "cfd_particles" {
        return Some(
            "channels exist after a run: active count [-], mean x/y/z [m], mean speed [m/s], mean vx/vy/vz [m/s], max speed [m/s], kinetic energy [J]",
        );
    }
    if kind == "hyd_turbine" {
        return Some(
            "channels exist after a run: 'flow' [L/min], 'flow (m³/s)' [m³/s], 'head' [m], 'pressure drop' [Pa], 'inlet pressure' / 'outlet pressure' [Pa], 'gate opening' / 'gate command' [-], 'speed' [rpm], 'speed (per unit)' [-], 'hydraulic power' / 'mechanical power' [W], 'efficiency' [-], 'torque' [N·m], 'unit speed ratio' [-], 'unit speed n11' [rpm·m/√m] (or 'bucket-speed ratio u/c1' [-] for Pelton), 'outlet temperature' [K], 'mechanical energy' [J]; metric 'mechanical energy' [kWh]",
        );
    }
    if kind == "ref_pump" {
        return Some(
            "channels exist after a run (power cycle owner, requires Cantera pure fluid): 'speed' [rpm], 'running' [-], 'mass flow' [kg/s], 'shaft power' [W], 'electrical power' (or 'power input (shaft)') [W], 'torque' [N·m], 'inlet pressure' / 'outlet pressure' [Pa], 'pressure ratio' [-], 'inlet temperature' / 'outlet temperature' [K], 'inlet subcooling' [K], 'evaporating temperature' / 'condensing temperature' [K], 'net power' / 'heat input' / 'heat rejected' [W], 'thermal efficiency' / 'back-work ratio' / 'Carnot efficiency (source and sink inlet)' / 'Curzon-Ahlborn efficiency (source and sink inlet)' [-], 'refrigerant in heat exchangers' [kg], 'net energy' [J]",
        );
    }
    if kind == "ref_turbine" {
        return Some(
            "channels exist after a run (requires a power cycle owned by ref_pump and Cantera pure fluid): 'speed' [rpm], 'mass flow' [kg/s], 'inlet pressure' / 'outlet pressure' [Pa], 'pressure ratio' [-], 'inlet temperature' / 'outlet temperature' [K], 'outlet quality' [-], 'isentropic efficiency' [-], 'isentropic enthalpy drop' [J/kg], 'shaft power' [W], 'torque' [N·m]",
        );
    }
    if kind == "rotor_dynamics" {
        return Some(
            "post-study lateral rotordynamics analysis (no time channels): curves 'Campbell mode k (F|B|M)' [Hz], 'Excitation h×' [Hz], 'Log decrement mode k' [-], 'Unbalance response <station>' [m], 'Unbalance phase <station>' [deg], 'Bearing force <bearing>' [N], journal bearing eccentricity ratio and stiffness/damping coefficients over speed [rpm], and 'Mode k shape' over axial position [m]; metrics: rotor mass [kg], operating speed [rpm], critical speeds with whirl direction, separation margin [%], stability threshold [rpm], whirl frequency ratio [-], log decrements at operating speed, peak unbalance response [m] and amplification factor [-]",
        );
    }
    if kind == "hyd_plunger" {
        return Some(
            "channels exist after a run: cam angle [deg], lift [mm], plunger speed [m/s], chamber pressure [Pa], chamber volume [mm³], port area [mm²], port flow, delivery flow, leakage [L/min], delivery per stroke [mm³], torque [N·m], hydraulic power [W]; metric: delivery per stroke",
        );
    }
    if kind == "hyd_injector" {
        return Some(
            "channels exist after a run: needle lift [µm], injection rate [mg/ms], injected mass [mg], inlet pressure, back pressure [Pa], effective flow area [mm²], stack stroke [µm], needle force on the stack [N]; metric: injected mass",
        );
    }
    if kind == "pde_field_2d" {
        return Some(
            "channels exist after a run, named after the physics (Poisson / generic u, Heat T [K], Electrostatics V [V], Acoustics p [Pa]): '<sym> probe', '<sym> min', '<sym> max', '<sym> mean' (field value at the probe point and over the nodes), one flux channel per boundary group with a condition ('heat inflow <group>' [W], 'charge <group>' [C], 'inflow <group>'; integrated over the boundary and times the depth), and for Transient 'heat content (rel. 0 K)' [J] (Heat) or '∫ d_a u'; Static / Transient runs give a single sample / time series, Modal runs give metrics 'f <n>' [Hz] / 'lambda <n>' / 'decay rate <n>' [1/s] / 'time constant <n>' [s], Frequency runs 'peak response frequency' [Hz]; metrics also 'balance error (relative)' and 'DOFs'. The node field itself is not a channel (train_field_rom learns it from several cases)",
        );
    }
    if kind == "fvm_flow_2d" {
        return Some(
            "channels exist after a run (one sample for the steady SIMPLEC solve, a time series for PISO): 'u probe', 'v probe' [m/s], 'p probe' [Pa], 'speed max' [m/s], 'mass imbalance (max cell, relative)' [-]; with a turbulence model 'k probe' [m²/s²]; with energy 'T probe' [K], 'wall heat flow into the fluid' [W]; with DO radiation also 'wall radiative heat flow into the domain', 'total wall heat flow (conduction + radiation)', 'radiative heat flow in through inlets and outlets', 'net radiative emission of the medium', 'radiation power balance error' [W]; with inlet components 'inlet volume flow' [m³/s], 'inlet mass flow' [kg/s]; with inlets and outlets 'pressure drop inlet-outlet' [Pa]; with walls 'wall shear force x' / 'wall shear force y' [N]; transient also 'Courant number max' [-]. describe_component and the model decide which exist",
        );
    }
    if kind == "fvm_twofluid_2d" {
        return Some(
            "channels exist after a run (time series, last value also a metric): 'dispersed volume fraction mean' / 'max' / 'at the outlet' [-], 'gas hold-up (upper half)' [-], 'dispersed outflow' [m³/s], 'liquid outflow' [m³/s], 'max |α_c + α_d − 1|' [-], 'Courant number' [-]; with wall boiling also 'wall heat' [W], 'liquid enthalpy outflow' [W], 'vapour enthalpy outflow' [W], 'energy balance residual' [W], 'outlet liquid temperature' [K], 'max wall temperature' [K], 'vapour mass outflow' [kg/s]; metrics 'cells', and for a single bubble 'terminal slip (single bubble)' [m/s], 'drift-flux hold-up (analytic)' [-], 'hold-up / drift-flux hold-up'; with boiling 'single-phase heat transfer coefficient h_c' [W/(m²·K)], 'energy balance residual max (relative to the wall heat)', 'thermodynamic equilibrium quality at the outlet', 'flow quality at the outlet', 'length to saturation (energy balance)' [m], 'onset of significant void (α > 0.01)' [m]",
        );
    }
    if kind == "vibroacoustic_cavity" {
        return Some(
            "Modal study (on the wired FE shell / solid part): metrics 'coupled f <n>' [Hz], 'structural fraction <n>' [-], 'in vacuo f <n>' [Hz], 'cavity f <n> (rigid walls)' [Hz], 'interface coverage' [-]; curves 'coupled natural frequency' and 'in vacuo natural frequency' over the mode number. With a frequency response (probes / drive) spectra over frequency: 'SPL at probe <n>' [dB], 'pressure amplitude at probe <n>' [Pa], 'drive-point velocity amplitude' [m/s], 'power input (force)' / 'power lost in the structure' [W] (or 'source power' [W] with an acoustic source), 'power into the fluid (interface)' [W], 'power absorbed by the walls' [W] (with wall damping); metrics 'power balance error (relative)', 'peak SPL at probe 1' [dB], 'peak SPL frequency' [Hz]. No time channels",
        );
    }
    if kind == "solid_elastic_2d" {
        return Some(
            "Static study: channels (one sample) and metrics 'peak stress σ_xx (global)' [Pa], 'K_t (global)' [-], 'strain energy (quarter)' [J], with a submodel also '... (submodel)'; metrics 'K_t Heywood (finite width)', 'K_t deviation from Heywood (global)', curves of the stress around the hole. Modal study (ring sector, cyclic symmetry): metrics 'f k=<k> mode <m>' [Hz], 'thin-ring bending f k=<k>', 'deviation from ring theory k=<k>', curves 'frequency of mode <m> per harmonic index'. Node fields (displacement, stress, von Mises) are in the field viewer, not channels. Self-contained: needs no other component and no Chrono system",
        );
    }
    if kind == "solid_contact_2d" {
        return Some(
            "Static study, channels (one sample, also metrics): Hertz cylinder 'contact force' [N], 'peak contact pressure' [Pa], 'contact half-width (last active node)' [m]; frictional contact 'normal contact force N' [N], 'tangential contact force T' [N], 'T / N' [-], 'slipping nodes' [-]; with the thermal option 'frictional power Q' [W], 'heat out through the block top' / 'heat out through the base bottom' [W], 'max interface temperature (body 1)' / '(body 2)' [K]. Node fields (pressure, temperature) are field-viewer data. Self-contained",
        );
    }
    if kind == "solid_crack_2d" {
        return Some(
            "Static study, channels (one sample, also metrics): 'K_I (interaction integral)', 'K_II (interaction integral)', 'K from J' [Pa·√m], 'J integral' [J/m²]; metrics 'K_I domain <n>', 'J domain <n>', 'K_I Tada handbook', 'K_I deviation from Tada', 'K_J deviation from Tada', 'domain dependence of K_I (max − min) / mean'; curve 'crack opening 2v'. Self-contained",
        );
    }
    if kind == "solid_cohesive_2d" {
        return Some(
            "Static study (displacement-controlled crack growth), channels (one sample, also metrics): 'peak load' [N], 'initial compliance' [m/N], 'final crack length' [m], 'dissipated energy' [J]; metrics 'LEFM peak load (beam theory)', 'peak load deviation from LEFM', 'beam-theory compliance', 'G_c b Δa', 'snap-back depth ...', 'converged steps', 'Newton iterations'; curves 'load-displacement (<label>)', 'crack length', 'dissipated energy', 'LEFM beam theory', 'interface damage (final)'. Self-contained",
        );
    }
    if kind == "solid_rve" {
        return Some(
            "Static study, homogenization: channels (one sample, also metrics) 'E1' / 'E2' / 'E3', 'G23' / 'G13' / 'G12' [Pa], 'ν12' / 'ν13' / 'ν23' [-], 'volume fraction (voxels)' [-]; the phase mid-section is a field. Self-contained",
        );
    }
    if kind == "solid_drape" {
        return Some(
            "Static study, channels (one sample, also metrics): 'draped nodes' [-], 'covered surface fraction' [-]; node fields 'shear angle γ' [deg], 'warp angle' [deg], 'ply thickness factor' [-], 'A11 of the draped layup' [N/m] are in the field viewer. Self-contained",
        );
    }
    if kind == "solid_cure" {
        return Some(
            "Transient study (cure cycle), channels [unit]: 'degree of cure α' [-], 'cure rate dα/dt' [1/s], 'temperature' [K], 'glass transition Tg' [K], 'resin modulus (CHILE)' [Pa], 'chemical shrinkage strain' [-]; metrics 'final degree of cure', 'final Tg', 'final resin modulus', 'final shrinkage strain', 'peak cure rate', 'time of the peak cure rate', 'gel time (α = α_gel)', 'vitrification time (Tg = T)', 'adiabatic temperature rise' and checks against closed forms; curves 'Tg versus degree of cure', 'cure rate versus degree of cure'. Self-contained",
        );
    }
    if kind == "rf_waveguide_2d" {
        return Some(
            "Frequency / Static study (2D rectangular waveguide Helmholtz FEM), channels (one sample): '|S11| mid-band' [dB], '|S21| mid-band' [dB], 'passivity mid-band' [-]; curves over frequency [Hz]: '|S11| (dB)' [dB], '|S21| (dB)' [dB], '|S11|^2 + |S21|^2' [-], 'arg(S21)' [deg]; metrics: 'cutoff frequency' [Hz], 'mid-band |S11|' [dB], 'mid-band |S21|' [dB], 'mid-band passivity |S11|^2+|S21|^2' [-], 'max passivity |S11|^2+|S21|^2' [-], 'analytic |S21| error (mid-band)' [-]; 2D field 'electric field E_z' [V/m] (TE) or 'magnetic field H_z' [A/m] (TM). Self-contained",
        );
    }
    if kind == "rf_cavity_3d" {
        return Some(
            "Static / Modal / Frequency / Transient study (3D Nédélec H(curl) RF cavity & waveguide FEM with lossy IBC, Loewner-AAA adaptive frequency sweep, and Slater thermo-elastic detuning): metrics 'resonant frequency' [Hz], 'quality factor Q' [-], 'analytic resonant frequency' [Hz], 'analytic Q' [-], 'df/dT sensitivity' [Hz/K], 'final frequency shift' [Hz], 'final temperature' [K], 'AFS full-wave evals' [-], 'AFS speedup' [-]; curves '|S11| (dB)' [dB], '|S21| (dB)' [dB], 'temperature (K)' [K], 'frequency shift (Hz)' [Hz], 'Q factor' [-]. Runs standalone or imports geometry/thermal/tuner settings from wired part, port, heat, and signal interfaces",
        );
    }
    if kind == "rf_fdtd_3d" {
        return Some(
            "Transient / Wideband study (3D/1D explicit Yee FDTD with CPML, ADE dispersive media, lumped ports/elements, live circuit co-simulation, and 3D NTFF radiation patterns): curves '|S11| (dB)' [dB], '|S21| (dB)' [dB], 'E-plane directivity (dBi)' [dBi], 'H-plane directivity (dBi)' [dBi], 'port voltage (V)' [V]; metrics 'resonant frequency' [Hz], 'min |S11|' [dB], 'peak directivity' [dBi], 'radiation efficiency' [-], 'delivered energy' [J]. Runs standalone or imports port/part settings from wired interfaces",
        );
    }
    if kind == "rf_em_2d" {
        return Some(
            "Frequency / Modal / Transient study (2D Floquet periodic FEM, scattered-field RCS FEM, 2.5D vector boundary-mode eigensolver, and 2D Nodal DG-TD Maxwell solver): metrics '|R0|' [-], '|T0|' [-], 'absorption' [-], 'power balance error' [-], 'monostatic echo width' [m], 'dominant n_eff' [-], 'dominant cutoff frequency' [Hz], 'DG peak frequency' [Hz], 'DG energy drift' [-]; curves 'bistatic echo width (m)' [m], 'DG probe E_z (V/m)' [V/m], 'DG energy (J)' [J]. Runs standalone or imports part/port settings",
        );
    }
    if kind == "rf_antenna" {
        return Some(
            "Frequency study (3D thin-wire MoM dipole/monopole/phased array, 3D Physical Optics RCS, 2D CFIE BEM, and exact Mie sphere reference with Stratton-Chu far-field and Jones polarization): metrics 'Re(Z_in)' [Ohm], 'Im(Z_in)' [Ohm], '|S11|' [dB], 'matched |S11|' [dB], 'peak directivity' [dBi], 'realized gain' [dBi], 'HPBW E-plane' [deg], 'axial ratio' [dB], 'monostatic RCS' [m^2], 'monostatic RCS (dBsm)' [dBsm]; curves 'directivity E-plane (dBi)' [dBi], 'bistatic RCS (dBsm)' [dBsm]. Runs standalone or couples to wired matching circuit components",
        );
    }
    if kind == "rf_tline" {
        return Some(
            "Frequency / Transient study (2D cross-section RLGC/Z0/gamma parameter extraction, 1D frequency-domain & transient Bergeron/FDTD transmission lines, Wilkinson/branch-line/quarter-wave microwave networks, and transient Schottky-diode rectifier co-simulation with Touchstone/SPICE export): metrics 'Z0' [Ohm], 'eps_eff' [-], 'attenuation' [dB/m], 'R' [Ohm/m], 'L' [H/m], 'G' [S/m], 'C' [F/m], 'mid-band |S11|' [dB], 'mid-band |S21|' [dB], 'isolation |S23|' [dB], 'DC output voltage' [V], 'RF-to-DC efficiency' [-], 'line power loss' [W]; curves '|S11| (dB)', '|S21| (dB)', '|S23| (dB)', 'V_in (V)', 'V_load (V)'. Runs standalone or imports source/load circuit components on port1/port2",
        );
    }
    if kind == "rf_microwave_heating" {
        return Some(
            "Transient multiphysics study (two-way coupled 1D stratified or 2D TE10 waveguide RF electromagnetic heating with temperature-dependent Debye/lossy permittivity, convection/radiation cooling, and optional PID temperature control): curves 'T_max (K)' [K], 'T_mean (K)' [K], 'P_in (W)' [W], 'P_abs (W)' [W], '|S11| (dB)' [dB], 'T(x) final (K)' [K]; metrics 'final max temperature' [K], 'final mean temperature' [K], 'final absorbed power' [W], 'final |S11|' [dB], 'energy balance error' [-]. Runs standalone or imports part/heat/signal settings from wired components",
        );
    }
    if kind == "topopt_simp_2d" {
        return Some(
            "Static study (2D plane-stress SIMP topology optimization), channels (one sample): 'final compliance' [J], 'volume fraction' [-]; curves over iteration [-]: 'compliance' [J], 'max density change' [-]; metrics: 'initial compliance' [J], 'final compliance' [J], 'compliance reduction ratio' [-], 'volume fraction' [-], 'iterations' [-], 'final max change' [-]; 2D field '2D density field' [-]",
        );
    }
    if kind == "topopt_ipm_motor" {
        return Some(
            "Static study (cascaded 4-stage IPM rotor topology optimization): channels and metrics for magnet mass [kg], magnet reduction [%], WLTC efficiency [%], overspeed peak von Mises stress [Pa], hot demagnetization margin [-], Pareto front curves, and 2D rotor field",
        );
    }
    if kind == "topopt_implicit_housing" {
        return Some(
            "Static study (3D implicit ribbed housing or graded TPMS panel topology optimization): channels and metrics for mass [kg], static compliance [J], peak von Mises stress [Pa], watertightness and rebuild telemetry, convergence curves, and 2D mid-plane field",
        );
    }
    if kind == "topopt_fluid_cht" {
        return Some(
            "Static study (2D Darcy-Brinkman fluid & conjugate heat transfer topology optimization): channels and metrics for pressure drop [Pa], peak heated temperature [K], dissipation reduction ratio [-], convergence curves, and 2D density/temperature/velocity fields",
        );
    }
    if kind == "topopt_solid_adv" {
        return Some(
            "Static study (unstructured 2D continuum MMA structural/thermal/modal/AM-overhang topology optimization): channels and metrics for initial/final objective, volume/stress/eigenvalue constraints, convergence curves, and 2D physical density and physics fields",
        );
    }
    if kind == "topopt_solid_3d" {
        return Some(
            "Static study (3D continuum Hex8/Tet4/Tet10 SIMP/MMA structural, thermal, modal, buckling, and 3D AM-overhang topology optimization with SA-AMG-PCG and AP242 STEP / 3MF / VTU export): channels and metrics for initial/final compliance [J], volume fraction [-], peak von Mises stress [Pa], critical buckling load factor [-], convergence curves, and 3D density/stress fields",
        );
    }
    if kind == "topopt_wave" {
        return Some(
            "Frequency / Static study (2D complex-Helmholtz UPML RF & acoustic inverse design): channels and metrics for initial/final |S21|^2, |S11|^2, acoustic transmission loss / attenuation [dB], convergence curves, and 2D permittivity/density field",
        );
    }
    if kind == "weld_process" {
        return Some(
            "Transient / Static study (element-birth welding thermo-mechanical solver), channels [unit]: 'T_max' [K], 'T_weld' [K], 'max_distortion' [m], 'max_vm_stress' [Pa], 'active_power' [W], plus scalar metrics 'T_max_peak' [K], 'melt_length' [m], 'path_length' [m], 'unmelted_gap' [m], 't_85' [s], 'fusion_depth' [m], 'fusion_width' [m], 'max_plastic_strain' [-], 'energy_balance_rel_err' [-], and 3D FE temperature/distortion/stress fields",
        );
    }
    if kind == "am_lpbf" {
        return Some(
            "Static study (LPBF layer-by-layer inherent-strain distortion & recoater clearance), channels and metrics: 'max_displacement' [m], 'max_vm_stress' [Pa], 'recoater_max_upward' [m], 'recoater_min_clearance' [m], 'recoater_collision_risk' [-], optional pre-distortion 'compensated_max_error' / 'compensated_rms_error' [m], curves over layer/iteration, and 3D displacement/stress fields",
        );
    }
    if kind == "am_quench" {
        return Some(
            "Transient study (induction heating & martensitic quench hardening), channels [unit]: 'T_surface' [K], 'T_core' [K], 'skin_depth' [m], 'martensite_surface' [-]; scalar metrics 'delta_cold' [m], 'delta_hot' [m], 'case_depth_fM50' [m], 'case_depth_hrc50' [m], 'surface_martensite' [-], 'surface_hardness_hrc' [HRC], 'surface_hardness_hv' [HV], 'peak_surface_temp' [K], 'energy_balance_rel_err' [-]",
        );
    }
    if kind == "heat_source_moving" {
        return Some(
            "Transient / Static study (Goldak / Gaussian moving weld/laser heat source), channels [unit]: 'active_power' [W], 'torch_x' / 'torch_y' / 'torch_z' [m]; scalar metrics 'active_path_length' [m], 'rosenthal_t85' [s], 'eagar_tsai_melt_depth' [m], 'eagar_tsai_melt_width' [m]",
        );
    }
    if kind == "ctl_onnx" {
        return Some(
            "Control signal block (ONNX / inline JSON MLP policy): channels 'out1' ... 'out64' [-] (action outputs matching configured n_out, default up to 8), evaluated inside the control signal graph during Transient runs",
        );
    }
    if kind == "ctl_vision_measure" {
        return Some(
            "Calibrated camera weld & quality vision measurement block, channels [unit]: 'measured_length_mm' [mm], 'measured_width_mm' [mm], 'blob_count' [-], 'gap_count' [-], 'area_mm2' [mm²], 'pass' [-]",
        );
    }
    if kind == "ctl_lidar_localize" {
        return Some(
            "2D LiDAR scan-matching & EKF/odometry AMR localization block, channels [unit]: 'x_true' / 'y_true' [m], 'x_est' / 'y_est' [m], 'x_odom' / 'y_odom' [m], 'pos_err_m' [m], 'odom_err_m' [m], 'heading_err_deg' [deg], 'scan_match_rms_m' [m]; metrics 'rms_pos_err_m' [m], 'max_pos_err_m' [m]",
        );
    }
    if kind == "sph_domain" {
        return Some(
            "channels exist after a Transient SPH run: 'active particles' [-], 'liquid mass' [kg], 'kinetic energy' [J], 'potential energy' [J], 'mean speed' [m/s], 'max speed' [m/s], 'max pressure' [Pa], 'mean density' [kg/m³] (plus 'emitted mass' [kg] with sph_inlet, and 'thermal energy' [J] / 'mean temperature' [K] when thermal is enabled). Attach sph_liquid / sph_inlet / sph_body / sph_probe components to its domain.",
        );
    }
    if kind == "sph_liquid" {
        return Some(
            "Initial SPH liquid fill region; produces no result channels of its own (active particles, liquid mass [kg], kinetic energy [J], and fluid fields appear on the wired sph_domain)",
        );
    }
    if kind == "sph_body" {
        return Some(
            "SPH FSI & wall heat-transfer coupling object, channels [unit]: 'fluid force x/y/z' [N], 'fluid torque x/y/z' [N·m], 'heat transfer to fluid' [W], 'wetted particles' [-]; metric 'final fluid force |F|' [N]",
        );
    }
    if kind == "sph_inlet" {
        return Some(
            "Continuous SPH liquid inflow emitter; produces no result channels of its own (emitted mass and active particle count appear on the wired sph_domain)",
        );
    }
    if kind == "sph_probe" {
        return Some(
            "SPH Eulerian flow probe, channels [unit]: 'velocity x/y/z' [m/s], 'speed' [m/s], 'pressure' [Pa], 'fill fraction φ' [-], and when thermal is enabled on the domain, 'temperature' [K]",
        );
    }
    if kind == "echem_p2d_cell" {
        return Some(
            "Transient study (pseudo-2D Doyle-Fuller-Newman Li-ion cell), channels (time series): 'voltage' [V], 'SOC' [-], 'heat generation' [W/m^2], 'overpotential' [V], 'cell temperature' [K], 'current density' [A/m^2]; curves: 'voltage', 'SOC', 'heat generation', 'overpotential' vs time [s] and 'voltage vs SOC' [V]; metrics: 'initial voltage' [V], 'final voltage' [V], 'final SOC' [-], 'mean heat generation' [W/m^2], 'peak overpotential' [V], 'final temperature' [K], 'applied current density' [A/m^2], 'solid lithium balance error' [-]. Self-contained",
        );
    }
    if kind == "echem_fuel_cell" {
        return Some(
            "Static / Sweep study (PEMFC / SOFC / PEMWE stack polarization and optional 1D flow channel), channels (one sample): 'Nernst voltage' [V], 'peak power density' [W/m^2], 'rated H2 flow' [kg/s], 'rated efficiency' [-]; curves over current density [A/m^2]: 'cell voltage' [V], 'power density' [W/m^2], 'H2 flow' [kg/s], 'stack efficiency' [-], 'stack heat generation' [W], plus '1D local current density' [A/m^2] vs axial position x/L when run_1d_channel is true; metrics: 'Nernst reversible voltage' [V], 'OCV (at j_min)' [V], 'peak power density' [W/m^2], 'peak stack power' [W], 'rated H2 flow' [kg/s], 'rated stack efficiency' [-], 'rated BoP efficiency' [-], 'rated heat generation' [W], 'electrolyte conductivity' [S/m] (plus '1D equipotential cell voltage' [V] and 'specific energy' [kWh/kg] when applicable). Self-contained",
        );
    }
    if kind == "echem_catalyst_brick" {
        return Some(
            "Static / Sweep study (monolith TWC/DOC/SCR light-off and optional wall-flow DPF), channels (one sample): 'max CO conversion' [-], 'max NOx conversion' [-], 'DPF pressure drop' [Pa]; curves over inlet temperature [K]: 'CO conversion' [-], 'NOx conversion' [-], 'DPF pressure drop' [Pa], 'outlet gas temperature' [K]; metrics: 'max CO conversion' [-], 'max NOx conversion' [-], 'DPF pressure drop at T_max' [Pa], 'monolith pressure drop at T_max' [Pa], optional 'CO light-off T50' / 'NOx light-off T50' [K], and with DPF 'DPF filtration area' [m^2], 'DPF soot cake thickness' [m]. Self-contained",
        );
    }
    if kind == "echem_dac_sorbent" {
        return Some(
            "Transient study (direct air capture temperature-vacuum swing adsorption), channels (time series): 'CO2 loading' [mol/kg], 'bed temperature' [K], 'outlet CO2' [ppm]; curves: 'CO2 loading', 'bed temperature', 'outlet CO2' vs time [s] and 'adsorption isotherm (T_ads)' [mol/kg] vs CO2 partial pressure [Pa]; metrics: 'specific thermal energy' [GJ/tCO2], 'CO2 desorbed' [kg], 'CO2 captured fraction' [-], 'peak CO2 loading' [mol/kg], 'equilibrium loading at feed' [mol/kg], 'mass balance relative error' [-]. Self-contained",
        );
    }
    if kind == "mhd_blanket_duct" {
        return Some(
            "Static study (Hartmann / Shercliff liquid-metal MHD blanket duct), channels (one sample): 'Hartmann number' [-], 'pressure drop' [Pa], 'outlet bulk T' [K], 'peak wall T' [K]; curves: 'T_bulk(x)' [K] and 'T_wall(x)' [K] vs axial position x [m], 'Hartmann velocity u(y/a)' [m/s] vs y/a [-]; metrics: 'Hartmann number' [-], 'Stuart number' [-], 'magnetic Reynolds number' [-], 'pressure drop' [Pa], 'pumping power' [W], 'heat removed' [W], 'outlet bulk temperature' [K], 'peak wall temperature' [K] (with solve_2d_profile = true also '2D peak-to-mean velocity' [-], '2D pressure gradient' [Pa/m], and 2D field 'axial velocity u(z, y)' [m/s]). Self-contained",
        );
    }
    if kind == "th_point_kinetics" {
        return Some(
            "Transient study (6-group point kinetics with lumped thermal feedback and natural-circulation loop), channels (time series): 'normalized power' [-], 'thermal power' [W], 'coolant T' [K], 'fuel T' [K], 'natural circulation flow' [kg/s], 'reactivity' [$]; curves vs time [s]: 'normalized power' [-], 'coolant T' [K], 'natural circulation flow' [kg/s]; metrics: 'final normalized power' [-], 'peak normalized power' [-], 'final coolant T' [K], 'final natural circulation flow' [kg/s], 'analytical steady-state flow' [kg/s] (plus 'prompt jump ratio' [-] and 'Inhour asymptotic rate' [1/s] in reactivity-step mode). Self-contained",
        );
    }
    if kind == "soft_pneumatic_actuator" {
        return Some(
            "Transient or pressure-sweep study (pneumatic soft bending actuator with cavity gas coupling): in transient mode time-series channels 'gauge pressure' [Pa], 'curvature' [1/m], 'tip angle' [rad], 'cavity volume' [m^3], 'gas mass' [kg], 'blocked force' [N], curves vs time [s], and metrics 'final gauge pressure', 'final curvature', 'final tip angle', 'final cavity volume', 'final gas mass', 'final blocked force', 'boundary PV work' [J], 'ideal gas law residual' [-]; in pressure-sweep mode scalar channels 'final curvature' [1/m], 'final tip angle' [rad], 'final blocked force' [N], curves vs gauge pressure [Pa], and the corresponding final metrics. Self-contained",
        );
    }
    if kind == "soft_nitinol_stent" {
        return Some(
            "Static / Sweep study (superelastic NiTi stent crimping and deployment), channels (one sample): 'peak RRF' [N], 'COF mid-diameter' [N], 'peak martensite fraction' [-]; curves: 'RRF radial force (crimp)' [N], 'COF radial force (deploy)' [N], 'COF radial pressure (deploy)' [Pa], 'outer fiber martensite fraction' [-] vs diameter [m], and 'uniaxial stress-strain loop' [Pa] vs strain [-]; metrics: 'peak RRF (crimped)' [N], 'RRF at mid-diameter' [N], 'COF at mid-diameter' [N], 'hysteresis ratio COF/RRF (mid)' [-], 'peak hinge strain' [-], 'peak martensite fraction' [-], 'forward plateau stress' [Pa], 'reverse plateau stress' [Pa], 'superelastic loop dissipation' [J/m^3]. Self-contained",
        );
    }
    if kind == "rom_thermal" {
        return Some(
            "channels exist once a .omprom ROM is loaded (the count follows the ROM): 'heat flow <k>' [W] and 'temperature <k>' [K] per wired heat interface k = 1 … m, 'heat absorbed' [J], 'net heat flow' [W], 'coupling residual' [W], and one monitor channel per further ROM output (name and unit from the ROM)",
        );
    }
    if kind == "rom_shaft" {
        return Some(
            "channels exist once a .omprom ROM is loaded: 'speed' [rad/s], 'load torque' [N·m], 'power' [W], 'energy absorbed' [J], 'coupling residual' [N·m], and one monitor channel per further ROM output (name and unit from the ROM)",
        );
    }
    if matches!(kind, "fe_rbe2" | "fe_rbe3") {
        return Some(
            "channels exist after a run: 'reaction Fx' / 'Fy' / 'Fz' [N] and 'reaction Tx' / 'Ty' / 'Tz' [N·m] on the reference body, 'reaction |F|' [N], 'reaction |T|' [N·m], 'constraint violation' [m]",
        );
    }
    if kind == "fe_body_load" {
        return Some(
            "no own result channels: applies centrifugal or spatially varying volumetric body forces directly to the connected FE part (inspect displacements, stresses, and support reactions on the wired FE part and supports)",
        );
    }
    if kind == "fe_elastic_support" {
        return Some(
            "no own result channels: attaches grounded Winkler elastic foundation stiffnesses to the connected FE face or node set (inspect deflections, stresses, and modal frequencies on the wired FE part)",
        );
    }
    if kind == "fe_cyclic_tie" {
        return Some(
            "no own result channels: enforces rotated cyclic-symmetry displacement tying between the high and low sector faces of the connected FE part (inspect sector stresses and deflections on the wired FE part)",
        );
    }
    if kind == "bolt_pretension" {
        return Some("channels exist after a Transient run: 'section closure' [m], 'bolt force' [N]");
    }
    if kind == "ctl_life_battery" {
        return Some(
            "post-processing monitor, results exist after the run: channel 'capacity loss' [%] (history); metrics 'capacity loss' [%], 'cycle loss' [%], 'calendar loss' [%], 'charge throughput' [Ah], 'remaining capacity' [Ah], 'damage' [-] (loss / end-of-life loss), 'repeats to end of life' [-], 'life' [h]",
        );
    }
    if kind == "ctl_life_capacitor" {
        return Some(
            "post-processing DC-link / electrolytic capacitor lifetime monitor: history channel 'damage' [-]; metrics 'damage' [-], 'life' [h], 'life (repeats of this run)' [-], 'hotspot temperature' [K], 'ripple current rms' [A], 'voltage stress ratio' [-]",
        );
    }
    if kind == "ctl_life_power_module" {
        return Some(
            "post-processing multi-mechanism semiconductor power-module reliability monitor (bond-wire, die-attach solder, DBC/AMB substrate): history channel 'damage' [-]; metrics 'damage' [-], 'life' [h], 'life (repeats of this run)' [-], per-mechanism damage and dominant wearout mode",
        );
    }
    if kind == "ctl_life_semiconductor" {
        return Some(
            "post-processing semiconductor wearout monitor (electromigration, TDDB, HCI, NBTI): history channel 'damage' [-]; metrics 'damage' [-], 'life' [h], 'life (repeats of this run)' [-], dominant mechanism and acceleration factor",
        );
    }
    if kind == "ctl_life_creep" {
        return Some(
            "post-processing high-temperature creep rupture & creep-fatigue monitor (Larson-Miller / Norton-Bailey): history channel 'damage' [-]; metrics 'damage' [-], 'life' [h], 'life (repeats of this run)' [-], 'peak temperature' [K], 'mean stress' [Pa]",
        );
    }
    if kind == "ctl_life_crack" {
        return Some(
            "post-processing LEFM fatigue crack growth monitor (Paris / Walker / Forman): history channels 'crack length' [m], 'da/dN' [m/cycle]; metrics 'final crack length' [m], 'critical crack length' [m], 'life' [h], 'cycles to failure' [-]",
        );
    }
    if kind == "ctl_life_gear" {
        return Some(
            "post-processing gear tooth-root bending and Hertzian contact fatigue monitor: history channel 'damage' [-]; metrics 'bending damage' [-], 'pitting damage' [-], 'damage' [-], 'life' [h], 'safety factor' [-]",
        );
    }
    if kind == "ctl_life_wear" {
        return Some(
            "post-processing Archard sliding wear / cavitation erosion monitor: history channel 'wear depth' [m]; metrics 'final wear depth' [m], 'wear volume' [m³], 'damage' [-], 'life' [h]",
        );
    }
    if kind == "ctl_life_alt" {
        return Some(
            "post-processing accelerated life testing (ALT) acceleration-factor monitor (Arrhenius, Eyring, Peck, Coffin-Manson, inverse power law): history channel 'equivalent age' [h]; metrics 'acceleration factor' [-], 'equivalent field hours' [h], 'damage' [-], 'life' [h]",
        );
    }
    if kind == "ctl_life_mission" {
        return Some(
            "post-processing mission-profile fatigue/reliability aggregator: combines weighted segments across damage histories into metrics 'damage' [-], 'life' [h], 'mission repeats' [-], and dominant segment",
        );
    }
    if library::is_kind_family(kind, "life") {
        return Some(
            "post-processing monitor of other channels, results exist after the run: history channel 'damage' [-] (cumulative; ctl_life_fatigue with a spectral method has a ramp), metrics 'damage' [-], 'life' [h], 'life (repeats of this run)' [-] and per kind: fatigue 'cycles counted', 'max stress range' / 'max stress amplitude' [Pa], 'cycles to failure at the largest cycle', spectral 'stress rms' [Pa], 'zero crossing rate E[0]', 'peak rate E[P]' [Hz], 'damage (narrow band)' / '(Dirlik)' / '(Tovo-Benasciutti)'; solder 'largest temperature swing' [K], 'cycles to failure at the largest swing', 'cycle frequency' [1/day]; bondwire 'largest junction temperature swing' [K], 'mean junction temperature of it' [K]; aging 'mean aging acceleration', 'peak temperature' [K]; bearing 'equivalent load' [N], 'mean speed' [rpm], 'revolutions in the run', 'L10' / 'L10m' [Mrev], 'L10h' / 'L10mh' [h], 'a1', 'a_life'",
        );
    }
    if matches!(kind, "th_pcm" | "th_pcm_slab") {
        return Some(
            "channels exist after a run: th_pcm 'temperature' [K], 'temperature (°C)' [°C]; th_pcm_slab 'temperature (mean)' / 'temperature a-side' / 'temperature b-side' [K], 'heat flow a' / 'heat flow b' [W] into the slab; both 'liquid fraction' [-] (the molten thickness of a slab is φ·thickness), 'stored energy' [J] (sensible and latent, relative to the start), 'latent energy stored' [J]",
        );
    }
    if kind == "sens_radar" {
        return Some(
            "radar returns are not stored in the results: the sensor logs summary channels while it renders (needs Chrono::Sensor and a ray tracing backend): 'detections' [-], 'mean range' / 'nearest range' / 'farthest range' [m], 'mean relative speed' [m/s] (magnitude of target minus sensor velocity), 'mean amplitude' [-], 'scans' [-]",
        );
    }
    if matches!(kind, "sens_camera" | "sens_lidar") {
        return Some(
            "summary channels logged while rendering (needs Chrono::Sensor and a ray tracing backend; set store_raw=true to also retain raw RGBA8/depth buffers or XYZI point clouds in CaseResult::sensor_raw): camera Color 'mean red' / 'mean green' / 'mean blue' [-], 'darkest luminance' / 'brightest luminance' [-], 'frames' [-]; camera Depth 'mean depth' / 'nearest depth' / 'farthest depth' [m], 'valid pixel fraction' [-], 'frames' [-]; lidar 'returns' [-], 'mean range' / 'nearest range' / 'farthest range' [m], 'mean intensity' [-], 'scans' [-]",
        );
    }
    if kind.starts_with("duct_") {
        return Some(
            "a duct chain (duct_source ... duct_end) is a frequency-domain study (Frequency study with f_min / f_max / n_freq) with no time channels: curves on the chain's source 'transmission loss' [dB], 'insertion loss' [dB], 'noise reduction' [dB], 'input impedance' [Pa·s/m³] over frequency, and metrics 'mean transmission loss', 'peak transmission loss', 'frequency of peak transmission loss', 'mean insertion loss'",
        );
    }
    if kind == "rayl_radiator" {
        return Some(
            "results are spectra over frequency (Frequency study), not time channels: 'radiated power' [W], 'sound power level' [dB], 'radiation efficiency' [-], 'surface velocity (rms)' [m/s], 'SPL at point <n>' [dB] and 'pressure amplitude at point <n>' [Pa] for every observation point 'obs', and for the analytic piston the closed forms 'on-axis SPL (closed form) at point <n>' and 'radiation efficiency (closed form)'; with fluid loading on an FE part also metrics 'dry f <n>', 'wet f <n>' [Hz], 'added mass ratio <n>' and 'power balance error (relative)'",
        );
    }
    if kind == "th_s2s_enclosure" {
        return Some(
            "channels exist after a run: 'Name [surface]' temperature of every surface node [K] (surface names s1, s2, ... or the plate / face names), 'Name [i-j]' radiation heat flow between two surfaces and 'Name [i-env]' to the environment [W], and with solar on 'Name [surface] solar' [W]",
        );
    }
    if library::is_kind_family(kind, "cfd") {
        return Some(
            "channels are created per domain and object when the run starts (forces, torques, loads, heat flow, rotor thrust/torque/noise, inlet mass/enthalpy, probe values); see the manual",
        );
    }
    if kind == "fe_solid" {
        return Some(
            "channels exist after a run (depend on geometry/interfaces and physics): per-interface displacements [m], temperatures [K], and heat flows [W]; structural stress channels 'von Mises stress max' / 'von Mises stress mean' [Pa], 'max principal stress' / 'min principal stress' [Pa], 'Tresca stress max' [Pa], 'hydrostatic stress (peak)' [Pa], and peak location 'max von Mises x' / 'max von Mises y' / 'max von Mises z' [m]; with electrostatics '|E| max' [V/m] and 'capacitance' [F]; full 6-component elemental Cauchy stress tensors [sxx, syy, szz, txy, tyz, txz] are stored in CaseResult::stress_tensors (when store_stress_tensors is enabled)",
        );
    }
    if kind == "fe_shell" {
        return Some(
            "channels exist after a run (depend on geometry/interfaces and physics): per-interface displacements [m], temperatures [K], and heat flows [W]; structural stress channels 'von Mises stress max' / 'von Mises stress mean' [Pa], 'max principal stress' / 'min principal stress' [Pa], 'Tresca stress max' [Pa], 'hydrostatic stress (peak)' [Pa], peak location 'max von Mises x' / 'max von Mises y' / 'max von Mises z' [m]; shell section resultants 'max membrane Nxx' / 'Nyy' / 'Nxy' [N/m], 'max bending Mxx' / 'Myy' / 'Mxy' [N·m/m], and 'max transverse shear Qx' / 'Qy' [N/m]; full 6-component stress tensors and shell resultants are stored in CaseResult::stress_tensors",
        );
    }
    if matches!(kind, "fe_line" | "fe_beam") {
        return Some(
            "channels exist after a run (depend on geometry/interfaces and formulation): per-interface displacements [m]; stress channels 'von Mises stress max' / 'von Mises stress mean' [Pa], 'max principal stress' / 'min principal stress' [Pa], 'Tresca stress max' [Pa], 'hydrostatic stress (peak)' [Pa], peak location 'max von Mises x' / 'max von Mises y' / 'max von Mises z' [m]; beam/line section force and stress channels 'section axial force N (peak)' [N], 'section shear force Vy (peak)' / 'Vz (peak)' [N], 'section torque T (peak)' [N·m], 'section bending moment My (peak)' / 'Mz (peak)' [N·m], 'axial stress (peak)' [Pa] (bars), 'spring force (peak)' [N] (springs); attach a beam_stress monitor for 'max. beam stress (axial + bending)' [Pa] and 'max. beam stress x/y/z' [m]; full elemental stress tensors in CaseResult::stress_tensors",
        );
    }
    if kind == "fe_part" {
        return Some(
            "FE part channels exist after a run and depend on geometry dimension (fe_solid / fe_shell / fe_line) and physics: displacements [m], temperatures [K], 'von Mises stress max' / 'mean' [Pa], 'max/min principal stress' [Pa], 'Tresca stress max' [Pa], 'hydrostatic stress (peak)' [Pa], peak location 'max von Mises x/y/z' [m], shell resultants ('max membrane Nxx/Nyy/Nxy', 'max bending Mxx/Myy/Mxy', 'max transverse shear Qx/Qy'), beam section forces/moments ('section axial force N', 'shear Vy/Vz', 'torque T', 'bending My/Mz') and beam stress ('max. beam stress (axial + bending)'), plus 6-component Cauchy stress tensors in CaseResult::stress_tensors",
        );
    }
    if kind == "beam_stress" {
        return Some(
            "beam stress monitor channels (after a run): 'max. beam stress (axial + bending)' [Pa] and peak location 'max. beam stress x' / 'max. beam stress y' / 'max. beam stress z' [m]",
        );
    }
    if kind == "peri_solid" {
        return Some(
            "channels exist after a run (depend on geometry/interfaces): per-interface displacements [m], 'broken bonds' [-], 'max damage' [-], and per-element/node stress/damage fields in the 3D viewer and VTU/VTKHDF exports",
        );
    }
    if library::is_kind_family(kind, "vehicle") {
        return Some(
            "channels exist after a run: chassis motion (also roll / pitch rate and, with Cd > 0, the aerodynamic drag force), engine, transmission (also the torque converter: slippage, torques, output speed), driver inputs, per wheel tire forces, slip, camber angle, tire deflection and suspension values, tracked vehicles: sprocket and maximum track shoe tension; a vehicle terrain on SCM soil adds the soil sinkage under each wheel",
        );
    }
    if library::is_kind_family(kind, "wbm") {
        return Some("results are spectra (sound pressure levels), not time channels");
    }
    if kind == "chem_reactor" {
        return None;
    }
    if kind == "mag_ground" {
        return Some(
            "magnetic scalar potential reference node (U = 0 A·turns); produces no result channels of its own",
        );
    }
    if matches!(kind, "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d") {
        return Some(
            "channels (stored energy, co-energy, max |B|, total eddy loss, total core loss) exist after a run and depend on the bound geometry / regions and mesh",
        );
    }
    if library::is_kind_family(kind, "chem") {
        return Some("results are curves and metrics of the study, not time channels");
    }
    None
}

type ChannelMap = HashMap<String, Option<Vec<(String, String)>>>;

fn fixed_channels(kind: &str) -> Option<Vec<(String, String)>> {
    match kind {
        "hydro_body" => {
            Some(collapse(crate::hydro::CHANNELS.iter().map(|(n, u)| (n.to_string(), u.to_string())).collect()))
        }
        "sens_imu" | "sens_gps" | "sensor_contact" => Some(collapse(
            crate::sensors::link::channel_names(kind, false)
                .iter()
                .map(|(n, u)| (n.to_string(), u.to_string()))
                .collect(),
        )),
        "spatial_tendon" | "mimic_joint" => Some(collapse(
            crate::tendon::channel_names(kind).iter().map(|(n, u)| (n.to_string(), u.to_string())).collect(),
        )),
        "hydroelastic_contact" => Some(collapse(
            crate::hydroelastic::channel_names(kind).iter().map(|(n, u)| (n.to_string(), u.to_string())).collect(),
        )),
        "mpm_domain" => Some(collapse(
            crate::mpm::channel_names(kind).iter().map(|(n, u)| (n.to_string(), u.to_string())).collect(),
        )),
        "vbd_body" => {
            Some(collapse(crate::vbd::CHANNELS.iter().map(|(n, u)| (n.to_string(), u.to_string())).collect()))
        }
        "cfd_particles" => Some(collapse(vec![
            ("active count".into(), "-".into()),
            ("mean x".into(), "m".into()),
            ("mean y".into(), "m".into()),
            ("mean z".into(), "m".into()),
            ("mean speed".into(), "m/s".into()),
            ("mean vx".into(), "m/s".into()),
            ("mean vy".into(), "m/s".into()),
            ("mean vz".into(), "m/s".into()),
            ("max speed".into(), "m/s".into()),
            ("kinetic energy".into(), "J".into()),
        ])),
        "bearing_rolling" => Some(collapse(
            crate::bearing::rolling::CHANNELS.iter().map(|(n, u)| (n.to_string(), u.to_string())).collect(),
        )),
        "bearing_journal" => Some(collapse(
            crate::bearing::journal::CHANNELS.iter().map(|(n, u)| (n.to_string(), u.to_string())).collect(),
        )),
        _ => None,
    }
}

/// Result channels of `kind` as (name, unit), x / y / z variants collapsed, or `None` when the
/// kind cannot be probed (see [`note`]). Cached.
pub fn channels_of(kind: &str) -> Option<Vec<(String, String)>> {
    static CACHE: OnceLock<Mutex<ChannelMap>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(kind) {
        return v.clone();
    }
    let v = if let Some(ch) = fixed_channels(kind) {
        Some(ch)
    } else if skipped(kind).is_some() || library::def(kind).is_none() {
        None
    } else {
        // assembling can fail or even panic for an odd lone component: that only means "no list"
        std::panic::catch_unwind(|| probe(kind)).ok().flatten()
    };
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(kind.to_string(), v.clone());
    v
}

/// Why no channel list is available for `kind` (a hint to read channels after a run).
pub fn note(kind: &str) -> &'static str {
    skipped(kind).unwrap_or(
        "channels appear after the first run (this component needs other components around it to be assembled alone)",
    )
}

fn probe(kind: &str) -> Option<Vec<(String, String)>> {
    let mut p = Project::default();
    p.components.clear();
    p.geometries.clear();
    let id = p.add(kind, [0.0, 0.0]);
    if library::is_kind_family(kind, "circuit") && kind != "el_ground" {
        let g = p.add("el_ground", [150.0, 0.0]);
        if let Some(def) = library::def(kind) {
            let pins: Vec<&str> =
                def.interfaces.iter().filter(|x| x.domain == Domain::Electric).map(|x| x.name.as_str()).collect();
            let mut has_ref = false;
            for (idx, pin) in pins.iter().enumerate() {
                let is_ref =
                    matches!(*pin, "s" | "b" | "e" | "vss" | "vref_n" | "inm" | "n" | "n1" | "n2" | "cn" | "dcn");
                if is_ref || (!has_ref && idx + 1 == pins.len()) {
                    has_ref = true;
                    p.connect((id, *pin), (g, "p"));
                } else {
                    let r = p.add("el_resistor", [300.0, (idx as f32) * 80.0]);
                    p.set(r, "r", crate::model::Value::Num(1000.0));
                    p.connect((id, *pin), (r, "p"));
                    p.connect((r, "n"), (g, "p"));
                }
            }
        }
    }
    if library::is_kind_family(kind, "mag") && kind != "mag_ground" {
        if matches!(kind, "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe") {
            let mg = p.add("mag_ground", [150.0, 0.0]);
            p.connect((id, "a"), (mg, "m"));
            p.connect((id, "b"), (mg, "m"));
        } else if matches!(kind, "mag_winding" | "mag_magnet" | "mag_motion_link" | "mag_field_probe") {
            let dom = p.add("mag_domain_2d", [150.0, 0.0]);
            p.set(dom, "size", crate::model::Value::Num(0.1));
            if let Some(dc) = p.comp_mut(dom) {
                dc.mag_regions = Some(
                    r#"[{"name":"air","material":"Air","features":[{"op":"Union","shape":{"type":"Rect","center":[0.0,0.0],"size":[0.2,0.2],"angle":0.0}}]}]"#.to_string(),
                );
            }
            p.connect((id, "domain"), (dom, "domain"));
        }
    }
    if matches!(kind, "ref_compressor" | "ref_condenser" | "ref_evaporator" | "ref_valve") {
        let mut ids = vec![];
        for (k, x) in
            [("ref_compressor", 0.0), ("ref_condenser", 150.0), ("ref_valve", 300.0), ("ref_evaporator", 450.0)]
        {
            ids.push(if k == kind { id } else { p.add(k, [x, 0.0]) });
        }
        for w in 0..4 {
            p.connect((ids[w], "out"), (ids[(w + 1) % 4], "in"));
        }
    }
    p.study.t_end = 0.1;
    let built = crate::assemble::assemble(&p, 0).ok()?;
    let name = p.comp(id)?.name.clone();
    let mut seen = std::collections::HashSet::new();
    let own: Vec<(String, String)> = built
        .channels
        .iter()
        .filter(|c| c.comp == name)
        .map(|c| (c.name.clone(), c.unit.clone()))
        .filter(|c| seen.insert(c.clone()))
        .collect();
    if own.is_empty() {
        return None;
    }
    Some(collapse(own))
}

/// "position x", "position y", "position z" -> "position x/y/z".
fn collapse(v: Vec<(String, String)>) -> Vec<(String, String)> {
    // (name head or full name, axes collected, unit)
    let mut rows: Vec<(String, String, String)> = vec![];
    for (n, u) in v {
        if let Some((head, last)) = n.rsplit_once(' ')
            && matches!(last, "x" | "y" | "z")
            && !head.is_empty()
            && let Some(r) = rows.last_mut()
            && r.0 == head
            && r.2 == u
            && !r.1.is_empty()
        {
            r.1 += &format!("/{last}");
            continue;
        }
        match n.rsplit_once(' ') {
            Some((head, last)) if matches!(last, "x" | "y" | "z") && !head.is_empty() => {
                rows.push((head.to_string(), last.to_string(), u))
            }
            _ => rows.push((n, String::new(), u)),
        }
    }
    rows.into_iter().map(|(h, a, u)| (if a.is_empty() { h } else { format!("{h} {a}") }, u)).collect()
}
