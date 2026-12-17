//! Static coverage ratchet for every non-default dropdown (`Choice` / `DynChoice`) attribute option
//! in `omp::library::library()`.
//!
//! An option `(kind, key, option)` counts as exercised when either:
//! 1. An example model in `omp::demos::expected::expected()` (or explicitly named via `demo_id("...")`
//!    in a non-perturbation test under `omp/tests/`) sets `key` on a component of `kind` to `option`
//!    (directly via `Value::Choice` or through a `ChoiceCaseParam`), or
//! 2. A non-perturbation test source file under `omp/tests/` (excluding `perturbation/`, `common/`,
//!    `main.rs`, and this file) references `kind` (either literally or via a `demo_id("...")` model
//!    containing `kind`) together with both the attribute `key` and `option` string literals.
//!
//! Ratchet: non-default options that were not yet exercised when this check was introduced are listed
//! in `KNOWN_UNCOVERED_CHOICES` below (sorted lexicographically). The test fails if:
//! - any non-default choice option is neither exercised nor listed in `KNOWN_UNCOVERED_CHOICES`
//!   (a new dropdown option must ship with a test or an expected-value example),
//! - any entry in `KNOWN_UNCOVERED_CHOICES` is now exercised (delete it so the allow-list only shrinks),
//! - any entry in `KNOWN_UNCOVERED_CHOICES` is duplicated, unsorted, no longer in the library, or has
//!   become the attribute's default.

use omp::demos::demos;
use omp::demos::expected::expected;
use omp::library::library;
use omp::model::{Component, Project, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Non-default `(component_kind, param_key, option_label)` triples not yet exercised when this
/// ratchet was added. Entries may only be removed as tests and expected-value examples cover them.
const KNOWN_UNCOVERED_CHOICES: &[(&str, &str, &str)] = &[
    ("ac_domain", "partition", "Sectors around the obstacle (2D)"),
    ("ac_mic", "layout", "Arc array"),
    ("ac_plane_wave", "a_src", "Study output channel (Fourier transform)"),
    ("ac_plane_wave", "a_src", "Time history (Fourier transform)"),
    ("ac_source", "s_src", "Time history (Fourier transform)"),
    ("body", "axis", "X"),
    ("cfd_body", "coupling", "Detailed (element-wise immersed boundary)"),
    ("cfd_domain", "reaction", "Global one-step (calibrated to Cantera ignition delay)"),
    ("cfd_particles", "erosion_wall", "x+ face (upper x)"),
    ("cfd_particles", "erosion_wall", "x− face (lower x)"),
    ("cfd_particles", "erosion_wall", "y+ face (upper y)"),
    ("cfd_particles", "erosion_wall", "z+ face (upper z, 3D)"),
    ("cfd_particles", "erosion_wall", "z− face (lower z, 3D)"),
    ("cfd_particles", "evaporation", "Lumped droplet temperature (wet bulb)"),
    ("cfd_particles", "region", "Geometry asset"),
    ("cfd_rotor", "model", "Resolved blades (immersed boundary, element-wise loads)"),
    ("cfd_rotor", "model", "Resolved blades (re-voxelized mesh)"),
    ("cfd_rotor", "sense", "Clockwise about the thrust axis"),
    ("chem_equilibrium", "comp", "Burned fuel–air mixture (complete combustion)"),
    ("chem_equilibrium", "comp", "Mass fractions"),
    ("chem_equilibrium", "comp", "Mole fractions"),
    ("chem_equilibrium", "mech", "air.yaml (air: O2, N2, AR)"),
    ("chem_equilibrium", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)"),
    ("chem_equilibrium", "mode", "TP: fixed temperature and pressure"),
    ("chem_equilibrium", "sweep", "Temperature"),
    ("chem_flame", "comp", "Burned fuel–air mixture (complete combustion)"),
    ("chem_flame", "flame_mode", "Burner-stabilized premixed (1D profile)"),
    ("chem_flame", "mech", "air.yaml (air: O2, N2, AR)"),
    ("chem_flame", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)"),
    ("chem_flame", "sweep", "Pressure"),
    ("chem_ignition", "comp", "Air (oxidizer)"),
    ("chem_ignition", "comp", "Burned fuel–air mixture (complete combustion)"),
    ("chem_ignition", "mech", "Custom mechanism file"),
    ("chem_ignition", "mech", "air.yaml (air: O2, N2, AR)"),
    ("chem_ignition", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)"),
    ("chem_properties", "comp", "Burned fuel–air mixture (complete combustion)"),
    ("chem_properties", "comp", "Mass fractions"),
    ("chem_properties", "comp", "Mole fractions"),
    ("chem_properties", "mech", "air.yaml (air: O2, N2, AR)"),
    ("chem_properties", "mech", "h2o2.yaml (hydrogen–oxygen: 10 species)"),
    ("chem_properties", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)"),
    ("chem_reactor", "comp", "Burned fuel–air mixture (complete combustion)"),
    ("chem_reactor", "comp", "Mass fractions"),
    ("chem_reactor", "comp", "Mole fractions"),
    ("chem_reactor", "mech", "air.yaml (air: O2, N2, AR)"),
    ("chem_reactor", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)"),
    ("chem_reactor", "reactor", "Perfectly stirred reactor (steady PSR)"),
    ("chem_transport", "comp", "Burned fuel–air mixture (complete combustion)"),
    ("chem_transport", "comp", "Fuel–air mixture"),
    ("chem_transport", "comp", "Mass fractions"),
    ("chem_transport", "comp", "Mole fractions"),
    ("chem_transport", "mech", "Custom mechanism file"),
    ("chem_transport", "mech", "air.yaml (air: O2, N2, AR)"),
    ("chem_transport", "mech", "h2o2.yaml (hydrogen–oxygen: 10 species)"),
    ("chem_transport", "mech", "nDodecane_Reitz.yaml (diesel surrogate: 100 species)"),
    ("ctl_diff_ik", "preset", "3R Spatial"),
    ("ctl_diff_ik", "preset", "6R Articulated"),
    ("ctl_diff_ik", "preset", "Planar 2R"),
    ("ctl_ik", "preset", "3R Spatial"),
    ("ctl_ik", "preset", "6R Articulated"),
    ("ctl_ik", "preset", "Planar 2R"),
    ("ctl_ik", "rot_mode", "Rotation vector (SO3)"),
    ("ctl_life_aging", "insul_class", "Class A (105 °C)"),
    ("ctl_life_aging", "insul_class", "Class B (130 °C)"),
    ("ctl_life_aging", "insul_class", "Class H (180 °C)"),
    ("ctl_life_aging", "insul_class", "Class N (200 °C)"),
    ("ctl_life_aging", "model", "Elastomer O-ring (Gillen compression-set)"),
    ("ctl_life_aging", "model", "High-T oxidation (Wagner parabolic)"),
    ("ctl_life_aging", "model", "Insulation class (A/B/F/H/N + Simoni)"),
    ("ctl_life_aging", "model", "LED lumen decay (L70)"),
    ("ctl_life_aging", "model", "Transformer cellulose (Emsley-Stevens DP)"),
    ("ctl_life_aging", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_aging", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_aging", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_aging", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_aging", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_aging", "t_unit", "K"),
    ("ctl_life_aging", "window_mode", "Last steady-state period"),
    ("ctl_life_aging", "window_mode", "Startup + steady state"),
    ("ctl_life_alt", "model", "Inverse Power Law (voltage / stress)"),
    ("ctl_life_alt", "model", "Norris-Landzberg (thermal cycling)"),
    ("ctl_life_alt", "model", "Peck (temperature + humidity)"),
    ("ctl_life_alt", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_alt", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_alt", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_alt", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_alt", "t_unit", "K"),
    ("ctl_life_alt", "t_unit", "°C"),
    ("ctl_life_alt", "window_mode", "Last steady-state period"),
    ("ctl_life_alt", "window_mode", "Startup + steady state"),
    ("ctl_life_battery", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_battery", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_battery", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_battery", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_battery", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_battery", "t_unit", "K"),
    ("ctl_life_battery", "t_unit", "°C"),
    ("ctl_life_battery", "window_mode", "Last steady-state period"),
    ("ctl_life_battery", "window_mode", "Startup + steady state"),
    ("ctl_life_bearing", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_bearing", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_bearing", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_bearing", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_bearing", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_bearing", "window_mode", "Last steady-state period"),
    ("ctl_life_bearing", "window_mode", "Startup + steady state"),
    ("ctl_life_bondwire", "model", "Cu wire / Ag sinter"),
    ("ctl_life_bondwire", "model", "SiC MOSFET (Al wire)"),
    ("ctl_life_bondwire", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_bondwire", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_bondwire", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_bondwire", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_bondwire", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_bondwire", "t_unit", "K"),
    ("ctl_life_bondwire", "window_mode", "Last steady-state period"),
    ("ctl_life_bondwire", "window_mode", "Startup + steady state"),
    ("ctl_life_capacitor", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_capacitor", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_capacitor", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_capacitor", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_capacitor", "preset", "Custom"),
    ("ctl_life_capacitor", "t_unit", "K"),
    ("ctl_life_capacitor", "t_unit", "°C"),
    ("ctl_life_capacitor", "window_mode", "Startup + steady state"),
    ("ctl_life_crack", "geometry", "Center crack (CCT)"),
    ("ctl_life_crack", "geometry", "Custom constant Y"),
    ("ctl_life_crack", "geometry", "Surface semi-elliptical (Y = 1.12)"),
    ("ctl_life_crack", "input_mode", "Direct ΔK [MPa·√m]"),
    ("ctl_life_crack", "law", "Forman (near K_Ic)"),
    ("ctl_life_crack", "law", "Walker (R-ratio)"),
    ("ctl_life_crack", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_crack", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_crack", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_crack", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_crack", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_crack", "window_mode", "Startup + steady state"),
    ("ctl_life_creep", "alloy", "Custom"),
    ("ctl_life_creep", "alloy", "Inconel-class Ni Superalloy"),
    ("ctl_life_creep", "alloy", "P91 Cr-Mo Ferritic Steel"),
    ("ctl_life_creep", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_creep", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_creep", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_creep", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_creep", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_creep", "t_unit", "K"),
    ("ctl_life_creep", "t_unit", "°C"),
    ("ctl_life_creep", "window_mode", "Last steady-state period"),
    ("ctl_life_creep", "window_mode", "Startup + steady state"),
    ("ctl_life_fatigue", "lcf_mean_corr", "None"),
    ("ctl_life_fatigue", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_fatigue", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_fatigue", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_fatigue", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_fatigue", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_fatigue", "window_mode", "Last steady-state period"),
    ("ctl_life_fatigue", "window_mode", "Startup + steady state"),
    ("ctl_life_gear", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_gear", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_gear", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_gear", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_gear", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_gear", "preset", "Custom"),
    ("ctl_life_gear", "preset", "EV Helical Input Stage"),
    ("ctl_life_gear", "window_mode", "Last steady-state period"),
    ("ctl_life_gear", "window_mode", "Startup + steady state"),
    ("ctl_life_mission", "lut_law", "Arrhenius aging: T [°C] → hours/yr"),
    ("ctl_life_mission", "lut_law", "Stress S-N histogram: σ_a [Pa] → cycles/yr"),
    ("ctl_life_mission", "macro_law", "Bayerer Si IGBT (CIPS 08)"),
    ("ctl_life_mission", "macro_law", "Coffin-Manson (custom)"),
    ("ctl_life_mission", "macro_law", "LESIT (power cycling)"),
    ("ctl_life_mission", "macro_law", "Norris-Landzberg SAC305 (solder)"),
    ("ctl_life_mission", "mode", "LUT duty histogram"),
    ("ctl_life_mission", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_mission", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_mission", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_mission", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_mission", "t_unit", "K"),
    ("ctl_life_mission", "t_unit", "°C"),
    ("ctl_life_mission", "weight_mode", "Annual hours per case (h/yr)"),
    ("ctl_life_mission", "window_mode", "Last steady-state period"),
    ("ctl_life_mission", "window_mode", "Startup + steady state"),
    ("ctl_life_power_module", "bw_preset", "Cu wire / Ag sinter"),
    ("ctl_life_power_module", "bw_preset", "Custom"),
    ("ctl_life_power_module", "bw_preset", "Double-Sided Cooling (DSC, sintered Cu clip)"),
    ("ctl_life_power_module", "bw_preset", "LESIT"),
    ("ctl_life_power_module", "bw_preset", "Press-Pack (bondwire-free pressure contact)"),
    ("ctl_life_power_module", "bw_preset", "User preset (from library / JSON)"),
    ("ctl_life_power_module", "dbc_preset", "Al2O3 (DBC)"),
    ("ctl_life_power_module", "dbc_preset", "AlN (DBC)"),
    ("ctl_life_power_module", "dbc_preset", "Custom"),
    ("ctl_life_power_module", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_power_module", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_power_module", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_power_module", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_power_module", "solder_model", "Darveaux (SnPb ΔW)"),
    ("ctl_life_power_module", "solder_model", "Engelmaier (shear strain)"),
    ("ctl_life_power_module", "solder_model", "SnPb (Norris-Landzberg)"),
    ("ctl_life_power_module", "t_unit", "K"),
    ("ctl_life_power_module", "t_unit", "°C"),
    ("ctl_life_power_module", "window_mode", "Startup + steady state"),
    ("ctl_life_semiconductor", "model", "Cosmic-Ray FIT"),
    ("ctl_life_semiconductor", "model", "Electromigration (Black)"),
    ("ctl_life_semiconductor", "model", "Hot-Carrier (HCI)"),
    ("ctl_life_semiconductor", "model", "NBTI / PBTI"),
    ("ctl_life_semiconductor", "model", "TDDB (1/E-model)"),
    ("ctl_life_semiconductor", "model", "TDDB (V-model)"),
    ("ctl_life_semiconductor", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_semiconductor", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_semiconductor", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_semiconductor", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_semiconductor", "t_unit", "K"),
    ("ctl_life_semiconductor", "t_unit", "°C"),
    ("ctl_life_semiconductor", "window_mode", "Startup + steady state"),
    ("ctl_life_solder", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_solder", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_solder", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_solder", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_solder", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_solder", "preset", "Darveaux (strain energy ΔW)"),
    ("ctl_life_solder", "preset", "Engelmaier (shear strain)"),
    ("ctl_life_solder", "t_unit", "K"),
    ("ctl_life_solder", "t_unit", "°C"),
    ("ctl_life_solder", "window_mode", "Last steady-state period"),
    ("ctl_life_solder", "window_mode", "Startup + steady state"),
    ("ctl_life_wear", "operating_preset", "24/7 Continuous (8760 h/yr)"),
    ("ctl_life_wear", "operating_preset", "Aerospace / Mission (1500 h/yr)"),
    ("ctl_life_wear", "operating_preset", "Automotive EV (800 h/yr)"),
    ("ctl_life_wear", "operating_preset", "Industrial 1-Shift (2000 h/yr)"),
    ("ctl_life_wear", "operating_preset", "User preset (from library / JSON)"),
    ("ctl_life_wear", "t_unit", "K"),
    ("ctl_life_wear", "t_unit", "°C"),
    ("ctl_life_wear", "window_mode", "Last steady-state period"),
    ("ctl_life_wear", "window_mode", "Startup + steady state"),
    ("ctl_osc", "preset", "3R Spatial"),
    ("ctl_osc", "preset", "6R Articulated"),
    ("ctl_osc", "preset", "Planar 2R"),
    ("ctl_plc", "lang", "Modbus-TCP SIL (127.0.0.1)"),
    ("ctl_rom", "source", "Embedded in the model"),
    ("ctl_vision_measure", "mode", "ColorDelta"),
    ("ctl_vision_measure", "mode", "LumaThreshold"),
    ("ctl_vision_measure", "mode", "RedChannel"),
    ("duct_chamber", "losses", "Kirchhoff (wide duct)"),
    ("duct_chamber", "losses", "LNS (narrow duct, Zwikker-Kosten / Stinson)"),
    ("duct_stub", "losses", "Kirchhoff (wide duct)"),
    ("duct_stub", "losses", "LNS (narrow duct, Zwikker-Kosten / Stinson)"),
    ("echem_dac_sorbent", "isotherm", "Langmuir"),
    ("el_diode", "preset", "Generic 600 V / 15 A fast recovery"),
    ("el_half_bridge", "igbt", "Custom"),
    ("el_half_bridge", "igbt", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"),
    ("el_half_bridge", "mosfet", "Custom"),
    ("el_half_bridge", "mosfet", "Generic 100 V / 40 A Si MOSFET"),
    ("el_half_bridge", "mosfet", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
    ("el_half_bridge", "mosfet", "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"),
    ("el_half_bridge", "mosfet", "Generic 1200 V / 30 A SiC MOSFET"),
    ("el_half_bridge", "mosfet", "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"),
    ("el_hbridge", "carrier", "Sawtooth (leading edge)"),
    ("el_hbridge", "igbt", "Custom"),
    ("el_hbridge", "igbt", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"),
    ("el_hbridge", "mosfet", "Custom"),
    ("el_hbridge", "mosfet", "Generic 100 V / 40 A Si MOSFET"),
    ("el_hbridge", "mosfet", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
    ("el_hbridge", "mosfet", "Generic 1200 V / 30 A SiC MOSFET"),
    ("el_igbt", "preset", "Generic 1200 V / 150 A IGBT module (2 × 75 A)"),
    ("el_induction", "preset", "Custom"),
    ("el_inverter3", "igbt", "Custom"),
    ("el_inverter3", "igbt", "Generic 1200 V / 75 A IGBT"),
    ("el_inverter3", "mosfet", "Custom"),
    ("el_inverter3", "mosfet", "Generic 100 V / 40 A Si MOSFET"),
    ("el_inverter3", "mosfet", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
    ("el_inverter3", "mosfet", "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"),
    ("el_inverter3", "mosfet", "Generic 1200 V / 30 A SiC MOSFET"),
    ("el_mosfet", "preset", "Generic 1200 V / 120 A SiC MOSFET module (4 × 30 A)"),
    ("el_mosfet", "preset", "Generic 1200 V / 1200 A SiC MOSFET module (40 × 30 A)"),
    ("el_mosfet", "preset", "Generic 1200 V / 30 A SiC MOSFET"),
    ("el_mosfet", "preset", "Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"),
    ("el_nmos", "preset", "Generic 1 µm Analog NMOS"),
    ("el_nmos", "preset", "Generic 65 nm NMOS"),
    ("el_pmos", "preset", "Generic 1 µm Analog PMOS"),
    ("el_pmos", "preset", "Generic 65 nm PMOS"),
    ("el_pnp", "preset", "Generic Fast-Switch PNP"),
    ("el_thermostat", "action", "Closes on rising temperature (cooling / fan control)"),
    ("fe_solid", "dp_match", "Tension"),
    ("force", "mode", "Components fx(t), fy(t), fz(t)"),
    ("fvm_flow_2d", "bc_left", "Moving wall"),
    ("fvm_flow_2d", "bc_other", "Moving wall"),
    ("fvm_flow_2d", "bc_other", "Symmetry"),
    ("fvm_flow_2d", "bc_right", "Moving wall"),
    ("fvm_flow_2d", "bc_top", "Moving wall"),
    ("fvm_flow_2d", "profile", "Power law 1/7 (turbulent)"),
    ("fvm_flow_2d", "turbulence", "GEKO (generalised k-ω)"),
    ("fvm_flow_2d", "turbulence", "Reynolds stress (SSG/LRR-ω)"),
    ("fvm_twofluid_2d", "bubble", "Fixed (dispersed-phase diameter)"),
    ("fvm_twofluid_2d", "heated", "None"),
    ("gas_ambient", "comp", "Mass fractions"),
    ("gas_combustor", "chem", "Detailed kinetics (Cantera)"),
    ("gas_combustor", "chem", "Global one-step (Westbrook–Dryer)"),
    ("gas_combustor", "comp", "Burned fuel–air mixture"),
    ("gas_combustor", "comp", "Mass fractions"),
    ("gas_cylinder", "comp", "Mass fractions"),
    ("gas_cylinder", "comp", "Mole fractions"),
    ("gas_duct", "chem", "Detailed kinetics (Cantera)"),
    ("gas_duct", "chem", "Global one-step (Westbrook–Dryer)"),
    ("gas_duct", "comp", "Burned fuel–air mixture"),
    ("gas_duct", "comp", "Mass fractions"),
    ("gas_duct", "comp", "Mole fractions"),
    ("gas_duct", "friction", "Constant Darcy factor"),
    ("gas_duct", "heat", "Wall temperature (Dittus–Boelter)"),
    ("gas_pipe", "chem", "Detailed kinetics (Cantera)"),
    ("gas_pipe", "chem", "Global one-step (Westbrook–Dryer)"),
    ("gas_pipe", "chem", "Global one-step (calibrated to Cantera ignition delay)"),
    ("gas_pipe", "comp", "Mass fractions"),
    ("gas_pipe", "comp", "Mole fractions"),
    ("gas_rocket_nozzle", "chem", "Finite-rate kinetics (Cantera)"),
    ("gas_rocket_nozzle", "contact", "Double flux (pressure-preserving, energy not conserved)"),
    ("gas_rocket_nozzle", "domain", "External region (plume, ambient flow)"),
    ("gas_rocket_nozzle", "model", "3D (finite volume)"),
    ("gas_rotary_rotor", "comp", "Air (Gas Setup oxidizer)"),
    ("gas_rotary_rotor", "comp", "Burned fuel–air mixture"),
    ("gas_rotary_rotor", "comp", "Mass fractions"),
    ("gas_rotary_rotor", "comp", "Mole fractions"),
    ("gas_volume", "chem", "Equilibrium (fast chemistry)"),
    ("gas_volume", "chem", "Global one-step (Westbrook–Dryer)"),
    ("heat_source_moving", "heat_model", "Gaussian surface"),
    ("heightfield", "preset", "Bowl"),
    ("heightfield", "preset", "Ridged"),
    ("hyd_tank", "fluid", "Diesel fuel (ISO 4113 test oil)"),
    ("hyd_tank", "fluid", "Ethylene glycol 30 %"),
    ("hyd_tank", "fluid", "Ethylene glycol 50 %"),
    ("hyd_tank", "fluid", "Propylene glycol 30 %"),
    ("hyd_tank", "fluid", "Propylene glycol 50 %"),
    ("hydroelastic_contact", "shape_a", "Capsule"),
    ("hydroelastic_contact", "shape_a", "Cylinder"),
    ("hydroelastic_contact", "shape_a", "ThreadedBolt"),
    ("hydroelastic_contact", "shape_b", "Capsule"),
    ("hydroelastic_contact", "shape_b", "Cylinder"),
    ("hydroelastic_contact", "shape_b", "FromGeom"),
    ("hydroelastic_contact", "shape_b", "Sphere"),
    ("hydroelastic_contact", "shape_b", "ThreadedNut"),
    ("mag_core", "material", "1018 Steel"),
    ("pde_field_2d", "bc_other", "Dirichlet"),
    ("pde_field_2d", "bc_other", "Neumann (flux)"),
    ("pde_field_2d", "bc_other", "Robin (h, u∞)"),
    ("rom_shaft", "init", "Initial state stored in the ROM"),
    ("rom_shaft", "passivity", "Error"),
    ("rom_shaft", "passivity", "Off"),
    ("rom_shaft", "sense", "Drive (turns the shaft)"),
    ("rom_thermal", "passivity", "Error"),
    ("soft_pneumatic_actuator", "material", "Custom Neo-Hookean"),
    ("sph_body", "detail", "Coarse (0.7×)"),
    ("sph_body", "detail", "Custom (sampling factor)"),
    ("sph_body", "detail", "Custom (spacing Δx)"),
    ("sph_body", "detail", "Fine (1.5×)"),
    ("sph_body", "detail", "Ultra (2.0×)"),
    ("sph_body", "shape", "Cylinder"),
    ("sph_body", "source", "Geometry asset"),
    ("sph_domain", "detail", "Custom (particles across)"),
    ("sph_domain", "detail", "Draft (coarse, fast)"),
    ("sph_domain", "detail", "Fine (high detail)"),
    ("sph_domain", "detail", "Ultra (very fine)"),
    ("sph_domain", "dim", "3D"),
    ("sph_domain", "fluid", "Ethylene Glycol 50% (20 °C)"),
    ("sph_domain", "fluid", "Honey / Viscous"),
    ("sph_domain", "fluid", "Liquid Oxygen (90 K)"),
    ("sph_domain", "fluid", "SAE 5W-30 Oil (80 °C)"),
    ("sph_domain", "kernel", "Cubic spline"),
    ("sph_domain", "plane", "x–z (y normal)"),
    ("sph_domain", "plane", "y–z (x normal)"),
    ("sph_domain", "rheology", "Carreau-Yasuda"),
    ("sph_domain", "solver", "δ-WCSPH (weakly compressible)"),
    ("sph_domain", "wall_mode", "Geometry asset"),
    ("sph_inlet", "detail", "Custom (particles across)"),
    ("sph_inlet", "detail", "Custom (spacing Δx)"),
    ("sph_inlet", "detail", "Draft (coarse)"),
    ("sph_inlet", "detail", "Fine"),
    ("sph_inlet", "detail", "Standard"),
    ("sph_inlet", "detail", "Ultra"),
    ("sph_inlet", "opening", "Circle"),
    ("sph_inlet", "packing", "Jittered lattice (anti-aliasing)"),
    ("sph_inlet", "packing", "Staggered (HCP / triangular)"),
    ("sph_liquid", "detail", "Custom (particles across)"),
    ("sph_liquid", "detail", "Custom (spacing Δx)"),
    ("sph_liquid", "detail", "Draft (coarse)"),
    ("sph_liquid", "detail", "Fine"),
    ("sph_liquid", "detail", "Standard"),
    ("sph_liquid", "detail", "Ultra"),
    ("sph_liquid", "packing", "Jittered lattice (anti-aliasing)"),
    ("sph_liquid", "packing", "Staggered (HCP / triangular)"),
    ("sph_liquid", "source", "Cylinder"),
    ("sph_liquid", "source", "Geometry asset"),
    ("sph_liquid", "source", "Sphere / circle"),
    ("th_delphi", "mode", "DELPHI (Star + Shunt)"),
    ("th_moist_coil", "defrost", "Timed (interval)"),
    ("th_point_kinetics", "mode", "Decay-heat thermosyphon (shutdown)"),
    ("topopt_fluid_cht", "dim_mode", "3D (Volumetric)"),
    ("topopt_fluid_cht", "problem", "Manifold Splitter 3D"),
    ("topopt_implicit_housing", "assembly_kind", "Custom CAD Domain (Mode B/D)"),
    ("topopt_implicit_housing", "custom_param_mode", "Graded TPMS Infill (Mode D)"),
    ("topopt_implicit_housing", "custom_param_mode", "Parametric Capsules (Mode A)"),
    ("topopt_ipm_motor", "param_mode", "Implicit B-Spline Level-Set"),
    ("topopt_ipm_motor", "search_method", "CMA-ES"),
    ("topopt_ipm_motor", "search_method", "Hybrid BO + Polish"),
    ("topopt_ipm_motor", "search_method", "Surrogate NSGA-II"),
    ("topopt_wave", "problem", "Acoustic Sound Barrier 2D"),
    ("topopt_wave", "problem", "RF 90-deg Dielectric Bend"),
    ("veh_axle", "brake", "MAN/brake/MAN_5t_BrakeShafts.json"),
    ("veh_axle", "brake", "MAN/brake/MAN_5t_BrakeSimple.json"),
    ("veh_axle", "brake", "Nissan_Patrol/json/suv_BrakeSimple_Front.json"),
    ("veh_axle", "brake", "Nissan_Patrol/json/suv_BrakeSimple_Rear.json"),
    ("veh_axle", "brake", "Polaris/Polaris_BrakeShafts.json"),
    ("veh_axle", "brake", "Polaris/Polaris_BrakeSimple.json"),
    ("veh_axle", "brake", "VW_microbus/json/van_BrakeShafts_Front.json"),
    ("veh_axle", "brake", "VW_microbus/json/van_BrakeShafts_Rear.json"),
    ("veh_axle", "brake", "VW_microbus/json/van_BrakeSimple_Front.json"),
    ("veh_axle", "brake", "VW_microbus/json/van_BrakeSimple_Rear.json"),
    ("veh_axle", "brake", "articulated_chassis/ACV_BrakeSimple.json"),
    ("veh_axle", "brake", "audi/json/audi_BrakeShafts.json"),
    ("veh_axle", "brake", "audi/json/audi_BrakeSimple.json"),
    ("veh_axle", "brake", "citybus/brake/CityBus_BrakeShafts.json"),
    ("veh_axle", "brake", "citybus/brake/CityBus_BrakeSimple.json"),
    ("veh_axle", "brake", "duro/brakes/duro_brake_shafts.json"),
    ("veh_axle", "brake", "fmi/wheeled_vehicle/BrakeSimple_Front.json"),
    ("veh_axle", "brake", "fmi/wheeled_vehicle/BrakeSimple_Rear.json"),
    ("veh_axle", "brake", "fmi/wheeled_vehicle_ptrain/BrakeSimple_Front.json"),
    ("veh_axle", "brake", "fmi/wheeled_vehicle_ptrain/BrakeSimple_Rear.json"),
    ("veh_axle", "brake", "gator/json/Gator_BrakeShafts.json"),
    ("veh_axle", "brake", "gclass/brake/G500_BrakeShafts_Front.json"),
    ("veh_axle", "brake", "gclass/brake/G500_BrakeShafts_Rear.json"),
    ("veh_axle", "brake", "gclass/brake/G500_BrakeSimple_Front.json"),
    ("veh_axle", "brake", "gclass/brake/G500_BrakeSimple_Rear.json"),
    ("veh_axle", "brake", "generic/brake/BrakeShafts.json"),
    ("veh_axle", "brake", "generic/brake/BrakeSimple.json"),
    ("veh_axle", "brake", "hmmwv/brake/HMMWV_BrakeShafts_Front.json"),
    ("veh_axle", "brake", "hmmwv/brake/HMMWV_BrakeShafts_Rear.json"),
    ("veh_axle", "brake", "mtv/brake/FMTV_BrakeShafts.json"),
    ("veh_axle", "brake", "sedan/brake/Sedan_BrakeShafts.json"),
    ("veh_axle", "brake", "sedan/brake/Sedan_BrakeSimple.json"),
    ("veh_axle", "brake", "truck/json/truck_BrakeSimple.json"),
    ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeShafts_Front.json"),
    ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeShafts_Rear.json"),
    ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeSimple_Front.json"),
    ("veh_axle", "brake", "uaz/brake/UAZBUS_BrakeSimple_Rear.json"),
    ("veh_axle", "suspension", "MAN/suspension/MAN_10t_Front1SolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "MAN/suspension/MAN_10t_Front2SolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "MAN/suspension/MAN_5t_FrontSolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "MAN/suspension/MAN_5t_RearSolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "MAN/suspension/MAN_7t_RearSolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "Nissan_Patrol/json/suv_DoubleWishboneFront.json"),
    ("veh_axle", "suspension", "Nissan_Patrol/json/suv_DoubleWishboneRear.json"),
    ("veh_axle", "suspension", "Polaris/Polaris_Front_DoubleWishbone.json"),
    ("veh_axle", "suspension", "Polaris/Polaris_Rear_TrailingArm.json"),
    ("veh_axle", "suspension", "VW_microbus/json/van_DoubleWishboneFront.json"),
    ("veh_axle", "suspension", "VW_microbus/json/van_SemiTrailingArm.json"),
    ("veh_axle", "suspension", "articulated_chassis/ACV_RigidSuspension.json"),
    ("veh_axle", "suspension", "audi/json/audi_DoubleWishbone.json"),
    ("veh_axle", "suspension", "audi/json/audi_MultiLink.json"),
    ("veh_axle", "suspension", "citybus/suspension/CityBus_LeafspringAxle.json"),
    ("veh_axle", "suspension", "citybus/suspension/CityBus_SolidAxleFront.json"),
    ("veh_axle", "suspension", "citybus/suspension/CityBus_SolidAxleRear.json"),
    ("veh_axle", "suspension", "citybus/suspension/CityBus_ToeLeafspringAxle.json"),
    ("veh_axle", "suspension", "duro/suspension/duro_dedion_axle.json"),
    ("veh_axle", "suspension", "duro/suspension/duro_toebar_dedion.json"),
    ("veh_axle", "suspension", "fmi/wheeled_vehicle/DoubleWishboneFront.json"),
    ("veh_axle", "suspension", "fmi/wheeled_vehicle/DoubleWishboneRear.json"),
    ("veh_axle", "suspension", "fmi/wheeled_vehicle_ptrain/DoubleWishboneFront.json"),
    ("veh_axle", "suspension", "fmi/wheeled_vehicle_ptrain/DoubleWishboneRear.json"),
    ("veh_axle", "suspension", "gator/json/Gator_RigidSuspensionRear.json"),
    ("veh_axle", "suspension", "gator/json/Gator_SingleWishboneFront.json"),
    ("veh_axle", "suspension", "gclass/suspension/G500_FrontAxle.json"),
    ("veh_axle", "suspension", "gclass/suspension/G500_RearAxle.json"),
    ("veh_axle", "suspension", "generic/suspension/DeDionAxle.json"),
    ("veh_axle", "suspension", "generic/suspension/DoubleWishbone.json"),
    ("veh_axle", "suspension", "generic/suspension/DoubleWishboneCurve.json"),
    ("veh_axle", "suspension", "generic/suspension/HendricksonPRIMAXX.json"),
    ("veh_axle", "suspension", "generic/suspension/MacPhersonStrut.json"),
    ("veh_axle", "suspension", "generic/suspension/MultiLink.json"),
    ("veh_axle", "suspension", "generic/suspension/RigidPinnedAxle.json"),
    ("veh_axle", "suspension", "generic/suspension/RigidSuspension.json"),
    ("veh_axle", "suspension", "generic/suspension/SemiTrailingArm.json"),
    ("veh_axle", "suspension", "generic/suspension/SolidAxle.json"),
    ("veh_axle", "suspension", "generic/suspension/ThreeLinkIRS.json"),
    ("veh_axle", "suspension", "generic/suspension/ToeBarDeDionAxle.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneFront_bushings.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneFront_mapShock.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneFront_replica.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneRear_bushings.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneRear_mapShock.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneReducedFront.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_DoubleWishboneReducedRear.json"),
    ("veh_axle", "suspension", "hmmwv/suspension/HMMWV_ThreeLinkIRS.json"),
    ("veh_axle", "suspension", "mtv/suspension/FMTV_ToeBarLeafSpringAxle.json"),
    ("veh_axle", "suspension", "mtv/suspension/MTV_SolidThreeLinkAxleF.json"),
    ("veh_axle", "suspension", "mtv/suspension/MTV_SolidThreeLinkAxleR.json"),
    ("veh_axle", "suspension", "sedan/suspension/Sedan_DoubleWishbone.json"),
    ("veh_axle", "suspension", "sedan/suspension/Sedan_MultiLink.json"),
    ("veh_axle", "suspension", "truck/json/truck_FrontSolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "truck/json/truck_RearSolidThreeLinkAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZ469_FrontLeafspringAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontLeafspringAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontPushPipeAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontSAELeafspringAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_FrontSAELeafspringAxle_replica.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_RearLeafspringAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_RearPushPipeAxle.json"),
    ("veh_axle", "suspension", "uaz/suspension/UAZBUS_RearSAELeafspringAxle.json"),
    ("veh_axle", "suspension", "ultra_tow/UT_LeafspringAxle.json"),
    ("veh_axle", "suspension", "utv_trailer/UTV_LeafspringAxle.json"),
    ("veh_axle", "wheel", "MAN/wheel/MAN_5t_Wheel.json"),
    ("veh_axle", "wheel", "Nissan_Patrol/json/suv_Wheel.json"),
    ("veh_axle", "wheel", "Polaris/Polaris_Wheel.json"),
    ("veh_axle", "wheel", "VW_microbus/json/van_Wheel.json"),
    ("veh_axle", "wheel", "articulated_chassis/ACV_Wheel.json"),
    ("veh_axle", "wheel", "audi/json/audi_Wheel.json"),
    ("veh_axle", "wheel", "citybus/wheel/CityBus_Wheel.json"),
    ("veh_axle", "wheel", "duro/wheels/duro_wheel.json"),
    ("veh_axle", "wheel", "fmi/wheeled_vehicle/Wheel.json"),
    ("veh_axle", "wheel", "fmi/wheeled_vehicle_ptrain/Wheel.json"),
    ("veh_axle", "wheel", "gator/json/Gator_Wheel.json"),
    ("veh_axle", "wheel", "gclass/wheel/G500_Wheel.json"),
    ("veh_axle", "wheel", "generic/wheel/WheelSimple.json"),
    ("veh_axle", "wheel", "mtv/wheel/FMTV_Wheel.json"),
    ("veh_axle", "wheel", "sedan/wheel/Sedan_Wheel.json"),
    ("veh_axle", "wheel", "truck/json/truck_Wheel.json"),
    ("veh_axle", "wheel", "uaz/wheel/UAZBUS_Wheel.json"),
    ("veh_axle", "wheel", "ultra_tow/UT_Wheel.json"),
    ("veh_chassis", "file", "M113/chassis/M113_Chassis.json"),
    ("veh_chassis", "file", "M113/chassis/M113_Chassis_box.json"),
    ("veh_chassis", "file", "M113/chassis/M113_Chassis_mesh.json"),
    ("veh_chassis", "file", "M113_RS/chassis/M113_Chassis.json"),
    ("veh_chassis", "file", "MAN/chassis/MAN_10t_Chassis.json"),
    ("veh_chassis", "file", "MAN/chassis/MAN_5t_Chassis.json"),
    ("veh_chassis", "file", "MAN/chassis/MAN_7t_Chassis.json"),
    ("veh_chassis", "file", "Marder/chassis/chassis.json"),
    ("veh_chassis", "file", "Nissan_Patrol/json/suv_Chassis.json"),
    ("veh_chassis", "file", "Polaris/Polaris_Chassis.json"),
    ("veh_chassis", "file", "Polaris/Polaris_Chassis_Variant.json"),
    ("veh_chassis", "file", "VW_microbus/json/van_Chassis.json"),
    ("veh_chassis", "file", "articulated_chassis/ACV_FrontChassis.json"),
    ("veh_chassis", "file", "audi/json/audi_Chassis.json"),
    ("veh_chassis", "file", "citybus/chassis/CityBus_Chassis.json"),
    ("veh_chassis", "file", "duro/chassis/duro_chassis.json"),
    ("veh_chassis", "file", "fmi/wheeled_vehicle/Chassis.json"),
    ("veh_chassis", "file", "fmi/wheeled_vehicle_ptrain/Chassis.json"),
    ("veh_chassis", "file", "gator/json/Gator_Chassis.json"),
    ("veh_chassis", "file", "gclass/chassis/G500_Chassis.json"),
    ("veh_chassis", "file", "generic/chassis/Chassis.json"),
    ("veh_chassis", "file", "mtv/chassis/FMTV_Chassis.json"),
    ("veh_chassis", "file", "sedan/chassis/Sedan_Chassis.json"),
    ("veh_chassis", "file", "truck/json/truck_Chassis.json"),
    ("veh_chassis", "file", "uaz/chassis/UAZ469_Chassis.json"),
    ("veh_chassis", "file", "uaz/chassis/UAZBUS_Chassis.json"),
    ("veh_driveline", "file", "MAN/driveline/MAN_5t_DrivelineSimple.json"),
    ("veh_driveline", "file", "MAN/driveline/MAN_5t_DrivelineSimpleXWD.json"),
    ("veh_driveline", "file", "Nissan_Patrol/json/suv_Driveline2WD.json"),
    ("veh_driveline", "file", "Polaris/Polaris_4WD.json"),
    ("veh_driveline", "file", "Polaris/Polaris_DrivelineSimple.json"),
    ("veh_driveline", "file", "VW_microbus/json/van_Driveline2WD.json"),
    ("veh_driveline", "file", "VW_microbus/json/van_Driveline4WD.json"),
    ("veh_driveline", "file", "articulated_chassis/ACV_Driveline2WD.json"),
    ("veh_driveline", "file", "audi/json/audi_Driveline2WD.json"),
    ("veh_driveline", "file", "citybus/driveline/CityBus_Driveline2WD.json"),
    ("veh_driveline", "file", "duro/drivelines/duro_driveline_4x4.json"),
    ("veh_driveline", "file", "fmi/wheeled_vehicle/Driveline2WD.json"),
    ("veh_driveline", "file", "fmi/wheeled_vehicle_ptrain/Driveline2WD.json"),
    ("veh_driveline", "file", "gator/json/Gator_Driveline2WD.json"),
    ("veh_driveline", "file", "gclass/driveline/G500_Driveline4WD.json"),
    ("veh_driveline", "file", "generic/driveline/Driveline2WD.json"),
    ("veh_driveline", "file", "generic/driveline/Driveline4WD.json"),
    ("veh_driveline", "file", "generic/driveline/DrivelineSimple.json"),
    ("veh_driveline", "file", "hmmwv/driveline/HMMWV_Driveline4WD.json"),
    ("veh_driveline", "file", "hmmwv/driveline/HMMWV_DrivelineSimple.json"),
    ("veh_driveline", "file", "mtv/driveline/FMTV_Driveline4WD.json"),
    ("veh_driveline", "file", "sedan/driveline/Sedan_Driveline2WD.json"),
    ("veh_driveline", "file", "truck/json/truck_DrivelineSimpleXWD.json"),
    ("veh_driveline", "file", "uaz/driveline/UAZBUS_Driveline2WD.json"),
    ("veh_driveline", "file", "uaz/driveline/UAZBUS_Driveline4WD.json"),
    ("veh_engine", "file", "M113/powertrain/M113_EngineShafts.json"),
    ("veh_engine", "file", "M113/powertrain/M113_EngineSimple.json"),
    ("veh_engine", "file", "M113/powertrain/M113_EngineSimpleMap.json"),
    ("veh_engine", "file", "M113_RS/powertrain/M113_EngineShafts.json"),
    ("veh_engine", "file", "M113_RS/powertrain/M113_EngineSimple.json"),
    ("veh_engine", "file", "M113_RS/powertrain/M113_EngineSimpleMap.json"),
    ("veh_engine", "file", "MAN/powertrain/MAN_7t_EngineSimpleMap.json"),
    ("veh_engine", "file", "Marder/powertrain/Marder_EngineSimple.json"),
    ("veh_engine", "file", "Marder/powertrain/Marder_EngineSimpleMap.json"),
    ("veh_engine", "file", "Nissan_Patrol/json/suv_EngineShafts.json"),
    ("veh_engine", "file", "Nissan_Patrol/json/suv_EngineSimple.json"),
    ("veh_engine", "file", "Polaris/Polaris_EngineSimpleMap.json"),
    ("veh_engine", "file", "VW_microbus/json/van_EngineSimpleMap.json"),
    ("veh_engine", "file", "articulated_chassis/ACV_EngineSimpleMap.json"),
    ("veh_engine", "file", "audi/json/audi_EngineSimpleMap.json"),
    ("veh_engine", "file", "citybus/powertrain/CityBus_EngineSimpleMap.json"),
    ("veh_engine", "file", "duro/powertrain/duro_engine_simple_map.json"),
    ("veh_engine", "file", "fmi/powertrain/EngineShafts.json"),
    ("veh_engine", "file", "fmi/wheeled_vehicle_ptrain/EngineShafts.json"),
    ("veh_engine", "file", "gator/json/Gator_EngineSimple.json"),
    ("veh_engine", "file", "gclass/powertrain/G500_EngineSimpleMap.json"),
    ("veh_engine", "file", "generic/powertrain/EngineShafts.json"),
    ("veh_engine", "file", "generic/powertrain/EngineSimple.json"),
    ("veh_engine", "file", "hmmwv/powertrain/HMMWV_EngineSimple.json"),
    ("veh_engine", "file", "hmmwv/powertrain/HMMWV_EngineSimpleMap.json"),
    ("veh_engine", "file", "mtv/powertrain/FMTV_EngineShafts.json"),
    ("veh_engine", "file", "sedan/powertrain/Sedan_EngineShafts.json"),
    ("veh_engine", "file", "sedan/powertrain/Sedan_EngineSimpleMap.json"),
    ("veh_engine", "file", "truck/json/truck_EngineSimple.json"),
    ("veh_engine", "file", "uaz/powertrain/UAZBUS_EngineSimpleMap.json"),
    ("veh_steering", "file", "MAN/steering/MAN_10t_RotaryArm2.json"),
    ("veh_steering", "file", "MAN/steering/MAN_5t_RotaryArm.json"),
    ("veh_steering", "file", "Nissan_Patrol/json/suv_PitmanArm.json"),
    ("veh_steering", "file", "Polaris/Polaris_PitmanArm.json"),
    ("veh_steering", "file", "VW_microbus/json/van_RackPinion.json"),
    ("veh_steering", "file", "audi/json/audi_RackPinion.json"),
    ("veh_steering", "file", "citybus/steering/CityBus_RackPinion.json"),
    ("veh_steering", "file", "citybus/steering/CityBus_RotaryArm.json"),
    ("veh_steering", "file", "duro/steering/duro_steering.json"),
    ("veh_steering", "file", "fmi/wheeled_vehicle/PitmanArm.json"),
    ("veh_steering", "file", "fmi/wheeled_vehicle_ptrain/PitmanArm.json"),
    ("veh_steering", "file", "gator/json/Gator_RackPinion.json"),
    ("veh_steering", "file", "gclass/steering/G500_RotaryArm.json"),
    ("veh_steering", "file", "generic/steering/PitmanArm.json"),
    ("veh_steering", "file", "generic/steering/RackPinion.json"),
    ("veh_steering", "file", "hmmwv/steering/HMMWV_RackPinion.json"),
    ("veh_steering", "file", "mtv/steering/FMTV_RotaryArm.json"),
    ("veh_steering", "file", "sedan/steering/Sedan_RackPinion.json"),
    ("veh_steering", "file", "truck/json/truck_RotaryArm.json"),
    ("veh_steering", "file", "uaz/steering/UAZ469_RotaryArm.json"),
    ("veh_steering", "file", "uaz/steering/UAZBUS_RotaryArm.json"),
    ("veh_tire", "file", "MAN/tire/MAN_RigidMeshTire.json"),
    ("veh_tire", "file", "MAN/tire/MAN_TMeasyTire.json"),
    ("veh_tire", "file", "Nissan_Patrol/json/suv_Pac02Tire.json"),
    ("veh_tire", "file", "Nissan_Patrol/json/suv_Pac89Tire.json"),
    ("veh_tire", "file", "Nissan_Patrol/json/suv_RigidTire.json"),
    ("veh_tire", "file", "Nissan_Patrol/json/suv_TMeasyTire.json"),
    ("veh_tire", "file", "Polaris/Polaris_ANCF4Tire_Lumped.json"),
    ("veh_tire", "file", "Polaris/Polaris_ANCF8Tire_Lumped.json"),
    ("veh_tire", "file", "Polaris/Polaris_Pac02Tire.json"),
    ("veh_tire", "file", "Polaris/Polaris_RigidMeshTire.json"),
    ("veh_tire", "file", "Polaris/Polaris_RigidTire.json"),
    ("veh_tire", "file", "Polaris/Polaris_TMeasyTire.json"),
    ("veh_tire", "file", "VW_microbus/json/van_Pac02Tire.json"),
    ("veh_tire", "file", "VW_microbus/json/van_Pac02Tire_extTIR.json"),
    ("veh_tire", "file", "VW_microbus/json/van_TMeasyTire.json"),
    ("veh_tire", "file", "VW_microbus/json/van_TMeasyTireFull.json"),
    ("veh_tire", "file", "VW_microbus/json/van_TMsimpleTire.json"),
    ("veh_tire", "file", "VW_microbus/json/van_TMsimpleTireFull.json"),
    ("veh_tire", "file", "articulated_chassis/ACV_RigidTire.json"),
    ("veh_tire", "file", "audi/json/audi_Pac02Tire.json"),
    ("veh_tire", "file", "audi/json/audi_RigidTire.json"),
    ("veh_tire", "file", "audi/json/audi_TMeasyTire.json"),
    ("veh_tire", "file", "citybus/tire/CityBus_Pac02Tire.json"),
    ("veh_tire", "file", "citybus/tire/CityBus_RigidTire.json"),
    ("veh_tire", "file", "citybus/tire/CityBus_TMeasyTire.json"),
    ("veh_tire", "file", "cosim/curiosity/Curiosity_RigidTire_cyl.json"),
    ("veh_tire", "file", "cosim/curiosity/Curiosity_RigidTire_real.json"),
    ("veh_tire", "file", "cosim/tire/ReissnerTire.json"),
    ("veh_tire", "file", "cosim/tire/ReissnerTire_lugs.json"),
    ("veh_tire", "file", "cosim/tire/RigidTire_mesh_coarse.json"),
    ("veh_tire", "file", "cosim/tire/RigidTire_mesh_fine.json"),
    ("veh_tire", "file", "cosim/viper/Viper_RigidTire_cyl.json"),
    ("veh_tire", "file", "cosim/viper/Viper_RigidTire_real.json"),
    ("veh_tire", "file", "duro/tires/duro_rigid_tire.json"),
    ("veh_tire", "file", "duro/tires/duro_tmeasy_tire.json"),
    ("veh_tire", "file", "fmi/handling_tire/TMeasyTire.json"),
    ("veh_tire", "file", "gator/json/Gator_TMeasyTireFront.json"),
    ("veh_tire", "file", "gator/json/Gator_TMeasyTireRear.json"),
    ("veh_tire", "file", "gclass/tire/G500_RigidTire.json"),
    ("veh_tire", "file", "gclass/tire/G500_TMeasyTire.json"),
    ("veh_tire", "file", "generic/tire/FialaTire.json"),
    ("veh_tire", "file", "generic/tire/MagicFormula52_Parameters.json"),
    ("veh_tire", "file", "generic/tire/MagicFormula61_Parameters.json"),
    ("veh_tire", "file", "generic/tire/MagicFormula62_Parameters.json"),
    ("veh_tire", "file", "generic/tire/RigidTire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF4Tire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF4Tire_Lumped.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF8Tire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_ANCF8Tire_Lumped.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_FialaTire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_Fiala_converted.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_Pac02Tire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_Pac89Tire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_PacejkaTire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_ReissnerTire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidMeshTire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidMeshTire_Coarse.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidMeshTire_CoarseClosed.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_RigidTire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_SolidFEATire.json"),
    ("veh_tire", "file", "hmmwv/tire/HMMWV_TMsimpleTire.json"),
    ("veh_tire", "file", "mtv/tire/FMTV_TMeasyTire.json"),
    ("veh_tire", "file", "sedan/tire/Sedan_Pac02Tire.json"),
    ("veh_tire", "file", "sedan/tire/Sedan_RigidTire.json"),
    ("veh_tire", "file", "sedan/tire/Sedan_TMeasyTire.json"),
    ("veh_tire", "file", "truck/json/truck_TMeasyTire.json"),
    ("veh_tire", "file", "uaz/tire/UAZBUS_Pac02Tire.json"),
    ("veh_tire", "file", "uaz/tire/UAZBUS_TMeasyTireFront.json"),
    ("veh_tire", "file", "uaz/tire/UAZBUS_TMeasyTireRear.json"),
    ("veh_tire", "file", "ultra_tow/UT_RigidTire.json"),
    ("veh_tire", "file", "ultra_tow/UT_TMeasyTire.json"),
    ("veh_transmission", "file", "M113/powertrain/M113_AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "M113/powertrain/M113_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "M113_RS/powertrain/M113_AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "M113_RS/powertrain/M113_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "MAN/powertrain/MAN_7t_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "Marder/powertrain/Marder_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "Nissan_Patrol/json/suv_AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "Nissan_Patrol/json/suv_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "Polaris/Polaris_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "VW_microbus/json/van_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "articulated_chassis/ACV_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "audi/json/audi_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "audi/json/audi_ManualTransmissionShafts.json"),
    ("veh_transmission", "file", "citybus/powertrain/CityBus_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "duro/powertrain/duro_automatic_transmission_simple_map.json"),
    ("veh_transmission", "file", "fmi/powertrain/AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "fmi/wheeled_vehicle_ptrain/AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "gator/json/Gator_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "gclass/powertrain/G500_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "generic/powertrain/AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "generic/powertrain/AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleCVT.json"),
    ("veh_transmission", "file", "hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "mtv/powertrain/FMTV_AutomaticTransmissionShafts.json"),
    ("veh_transmission", "file", "sedan/powertrain/Sedan_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "sedan/powertrain/Sedan_ManualTransmissionShafts.json"),
    ("veh_transmission", "file", "truck/json/truck_AutomaticTransmissionSimpleMap.json"),
    ("veh_transmission", "file", "uaz/powertrain/UAZBUS_AutomaticTransmissionSimpleMap.json"),
    ("vehicle_driver", "type", "Data file (t, steering, throttle, braking)"),
    ("vehicle_terrain", "type", "Height map (BMP)"),
    ("vehicle_tracked", "brake", "Shafts"),
    ("vehicle_tracked", "shoe", "Double pin"),
    ("vehicle_tracked", "transmission", "Automatic (simple CVT)"),
    ("vehicle_tracked", "transmission", "Manual (shafts)"),
    ("vehicle_wheeled", "drive", "AWD 6x6"),
    ("vehicle_wheeled", "drive", "AWD 8x8"),
    ("vehicle_wheeled", "drive", "FWD"),
    ("vehicle_wheeled", "drive", "Simple XWD"),
    ("vehicle_wheeled", "steering", "Pitman arm (compliant column)"),
    ("vehicle_wheeled", "steering", "Rack-pinion"),
    ("vehicle_wheeled", "tire", "FEA (corotational)"),
    ("vehicle_wheeled", "tire", "Reissner shell"),
    ("vehicle_wheeled", "transmission", "Automatic (simple CVT)"),
    ("vehicle_wheeled", "transmission", "Manual (shafts)"),
    ("vibroacoustic_cavity", "excitation", "Point source in the cavity (volume velocity)"),
    ("vibroacoustic_cavity", "face", "x max"),
    ("vibroacoustic_cavity", "face", "x min"),
    ("vibroacoustic_cavity", "face", "y max"),
    ("vibroacoustic_cavity", "face", "y min"),
    ("vibroacoustic_cavity", "face", "z min (bottom)"),
    ("vibroacoustic_cavity", "spacing", "Logarithmic"),
    ("vt_cam", "profile", "Cycloidal"),
    ("vt_cam", "profile", "Harmonic"),
    ("vt_desmo", "face", "Crowned (mushroom) tappet face"),
    ("vt_desmo", "face", "Flat tappet face"),
    ("vt_rocker", "face", "Crowned (mushroom) tappet face"),
    ("vt_rocker", "face", "Flat tappet face"),
    ("vt_tappet", "face", "Crowned (mushroom) tappet face"),
    ("wbm_acoustics", "example", "2D car-like cavity"),
    ("wbm_acoustics", "example", "Bass-reflex loudspeaker"),
    ("wbm_acoustics", "example", "C-shaped scatterer"),
    ("wbm_acoustics", "example", "Cat's eye scattering"),
    ("wbm_acoustics", "example", "Cylinder + transparent level (exact reference)"),
    ("wbm_acoustics", "example", "Diffraction through a slit in a baffle"),
    ("wbm_acoustics", "example", "Engine block radiation"),
    ("wbm_acoustics", "example", "Helmholtz resonator scatterer"),
    ("wbm_acoustics", "example", "Hemisphere on a baffle (exact reference)"),
    ("wbm_acoustics", "example", "Impedance sphere (exact reference)"),
    ("wbm_acoustics", "example", "Monopole inside the FE region (exact reference)"),
    ("wbm_acoustics", "example", "Monopole next to a rigid cube"),
    ("wbm_acoustics", "example", "Noise barrier with line source"),
    ("wbm_acoustics", "example", "Non-convex 3D cavity"),
    ("wbm_acoustics", "example", "Outdoor noise barrier on rigid ground"),
    ("wbm_acoustics", "example", "Piston in a rigid baffle (exact reference)"),
    ("wbm_acoustics", "example", "Pulsating cylinder (exact reference)"),
    ("wbm_acoustics", "example", "Ribbed gearbox housing"),
    ("wbm_acoustics", "example", "Rigid cube"),
    ("wbm_acoustics", "example", "Rigid sphere (exact reference)"),
    ("wbm_acoustics", "example", "Rigid sphere via FE–WB (exact reference)"),
    ("wbm_acoustics", "example", "Rigid square cylinder"),
    ("wbm_acoustics", "example", "Sonic crystal (3×3 rod array)"),
    ("wbm_acoustics", "example", "Sonic crystal: 5×5 rigid cylinders"),
    ("wbm_acoustics", "example", "Sound-soft cylinder (exact reference)"),
    ("wbm_acoustics", "example", "Sound-soft sphere (exact reference)"),
    ("wbm_acoustics", "example", "Three rigid spheres (3D)"),
    ("wbm_acoustics", "example", "Two rigid cylinders (multiple scattering)"),
    ("wbm_acoustics", "example", "Two rooms coupled by a doorway"),
    ("wbm_acoustics", "example", "Two square cylinders, one level each"),
    ("wbm_acoustics", "mode", "WBM model file (JSON)"),
    ("wbm_acoustics", "spacing", "Logarithmic"),
    ("wbm_acoustics", "window", "Hann"),
    ("weld_process", "heat_model", "Gaussian surface"),
];

/// Extracts single-line, unescaped double-quoted string literals from Rust source text, skipping
/// `//` line comments and the `'"'` character literal.
fn extract_quoted_literals(src: &str) -> BTreeSet<&str> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'\'' && i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'\'' {
            i += 3;
            continue;
        }
        if bytes[i] == b'"' {
            let start = i + 1;
            i += 1;
            let mut escaped = false;
            let mut has_escape = false;
            let mut closed = false;
            while i < n {
                let b = bytes[i];
                if escaped {
                    escaped = false;
                    i += 1;
                    continue;
                }
                if b == b'\\' {
                    escaped = true;
                    has_escape = true;
                    i += 1;
                    continue;
                }
                if b == b'\n' {
                    break;
                }
                if b == b'"' {
                    closed = true;
                    break;
                }
                i += 1;
            }
            if closed && !has_escape {
                out.insert(&src[start..i]);
            }
            if i < n {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Extracts example identifiers passed as string literals to `demo_id("...")`, skipping `//` line
/// comments.
fn extract_demo_ids(src: &str) -> BTreeSet<&str> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let needle = b"demo_id";
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + needle.len() <= n && &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if prev_ok {
                let mut j = i + needle.len();
                while j < n && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                    j += 1;
                }
                if j < n && bytes[j] == b'(' {
                    j += 1;
                    while j < n && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                        j += 1;
                    }
                    if j < n && bytes[j] == b'"' {
                        let start = j + 1;
                        j += 1;
                        while j < n && !matches!(bytes[j], b'"' | b'\\' | b'\n') {
                            j += 1;
                        }
                        if j < n && bytes[j] == b'"' {
                            out.insert(&src[start..j]);
                            i = j + 1;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    out
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name != "main.rs" && name != "every_choice_option_is_exercised_or_listed.rs" {
                out.push(p);
            }
        }
    }
}

fn record_project_choices(
    proj: &Project,
    universe: &BTreeSet<(String, String, String)>,
    exercised: &mut BTreeSet<(String, String, String)>,
    kinds_out: &mut BTreeSet<String>,
) {
    let mut choice_params: BTreeMap<&str, &[String]> = BTreeMap::new();
    for cp in &proj.cases.choice_params {
        choice_params.insert(cp.name.as_str(), cp.values.as_slice());
    }
    let mut visit = |c: &Component| {
        kinds_out.insert(c.kind.clone());
        for (pk, pv) in &c.params {
            match pv {
                Value::Choice(opt) => {
                    let key = (c.kind.clone(), pk.clone(), opt.clone());
                    if universe.contains(&key) {
                        exercised.insert(key);
                    }
                }
                Value::Param(pname) => {
                    if let Some(vals) = choice_params.get(pname.as_str()) {
                        for opt in *vals {
                            let key = (c.kind.clone(), pk.clone(), opt.clone());
                            if universe.contains(&key) {
                                exercised.insert(key);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    };
    for c in &proj.components {
        visit(c);
    }
    for sub in &proj.subs {
        for c in &sub.components {
            visit(c);
        }
    }
}

#[test]
fn every_choice_option_is_exercised_or_listed() {
    // 1. Collect every non-default (kind, param_key, option) across the entire component library.
    let lib = library();
    let mut universe: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut universe_by_kind: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    let mut all_kinds: BTreeSet<&str> = BTreeSet::new();
    for d in lib {
        all_kinds.insert(d.kind);
        for p in &d.params {
            let Some(opts) = p.kind.choice_options() else { continue };
            let default_opt = match &p.default {
                Value::Choice(s) => s.as_str(),
                _ => opts.first().copied().unwrap_or(""),
            };
            for opt in opts {
                if opt != default_opt {
                    universe.insert((d.kind.to_string(), p.key.to_string(), opt.to_string()));
                    universe_by_kind.entry(d.kind).or_default().push((p.key, opt));
                }
            }
        }
    }

    // 2. Scan non-perturbation integration test files under omp/tests/.
    let tests_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut test_files = Vec::new();
    let mut top_entries: Vec<PathBuf> =
        fs::read_dir(&tests_root).expect("read omp/tests").flatten().map(|e| e.path()).collect();
    top_entries.sort();
    for p in top_entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name == "perturbation" || name == "common" {
            continue;
        }
        if p.is_dir() {
            collect_rs_files(&p, &mut test_files);
        } else if p.extension().is_some_and(|e| e == "rs")
            && name != "main.rs"
            && name != "every_choice_option_is_exercised_or_listed.rs"
        {
            test_files.push(p);
        }
    }

    let mut file_sources: Vec<(String, BTreeSet<String>)> = Vec::with_capacity(test_files.len());
    let mut all_demo_ids: BTreeSet<String> = expected().into_iter().map(|e| e.id.to_string()).collect();
    for path in &test_files {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let dids: BTreeSet<String> = extract_demo_ids(&src).into_iter().map(str::to_string).collect();
        for did in &dids {
            all_demo_ids.insert(did.clone());
        }
        file_sources.push((src, dids));
    }

    // 3. Build every expected-value example and every example explicitly loaded by a test via demo_id().
    let mut exercised: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut demo_kinds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for d in demos() {
        if !all_demo_ids.contains(d.id) {
            continue;
        }
        let proj = (d.build)();
        let mut kinds_set = BTreeSet::new();
        record_project_choices(&proj, &universe, &mut exercised, &mut kinds_set);
        demo_kinds.insert(d.id.to_string(), kinds_set);
    }

    // 4. Credit options set directly in non-perturbation test files.
    for (src, dids) in &file_sources {
        let lits = extract_quoted_literals(src);
        let mut kinds_in_file: BTreeSet<&str> = BTreeSet::new();
        for &k in &all_kinds {
            if lits.contains(k) {
                kinds_in_file.insert(k);
            }
        }
        for did in dids {
            if let Some(dks) = demo_kinds.get(did) {
                for dk in dks {
                    if let Some(&k_ref) = all_kinds.get(dk.as_str()) {
                        kinds_in_file.insert(k_ref);
                    }
                }
            }
        }
        for k in kinds_in_file {
            if let Some(pairs) = universe_by_kind.get(k) {
                for &(key, opt) in pairs {
                    if lits.contains(key) && lits.contains(opt) {
                        exercised.insert((k.to_string(), key.to_string(), opt.to_string()));
                    }
                }
            }
        }
    }

    // 5. Enforce the ratchet on KNOWN_UNCOVERED_CHOICES.
    let mut known: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut fails: Vec<String> = Vec::new();
    let mut prev: Option<(&str, &str, &str)> = None;
    for &(k, key, opt) in KNOWN_UNCOVERED_CHOICES {
        if let Some(p) = prev
            && (k, key, opt) <= p
        {
            fails.push(format!("KNOWN_UNCOVERED_CHOICES is not strictly sorted at ({k:?}, {key:?}, {opt:?})"));
        }
        prev = Some((k, key, opt));
        let triple = (k.to_string(), key.to_string(), opt.to_string());
        if !known.insert(triple.clone()) {
            fails.push(format!("duplicate entry in KNOWN_UNCOVERED_CHOICES: ({k:?}, {key:?}, {opt:?})"));
        } else if !universe.contains(&triple) {
            fails.push(format!(
                "stale entry not in library non-default choices (remove): ({k:?}, {key:?}, {opt:?}),"
            ));
        } else if exercised.contains(&triple) {
            fails.push(format!(
                "option is now exercised (remove from KNOWN_UNCOVERED_CHOICES to shrink ratchet): ({k:?}, {key:?}, {opt:?}),"
            ));
        }
    }

    for triple in &universe {
        if !exercised.contains(triple) && !known.contains(triple) {
            fails.push(format!(
                "new uncovered non-default choice option (add a test or expected-value example): ({:?}, {:?}, {:?}),",
                triple.0, triple.1, triple.2
            ));
        }
    }

    assert!(
        fails.is_empty(),
        "{} choice-option coverage ratchet failure(s) (universe={}, exercised={}, allowlisted={}):\n{}",
        fails.len(),
        universe.len(),
        exercised.len(),
        KNOWN_UNCOVERED_CHOICES.len(),
        fails.join("\n")
    );
}
