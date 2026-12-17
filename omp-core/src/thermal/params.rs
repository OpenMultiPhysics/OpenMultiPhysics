//! Typed parameter schemas and runtime accessors ([`crate::define_params!`]) for lumped thermal
//! network components (`th_*`), including DELPHI compact models (`th_delphi`) and S2S radiation
//! enclosures (`th_s2s_enclosure`).

use super::delphi_dc::DELPHI_MODES;
use super::net::{COND_MODES, DEFROST, MASS_MODES};
use super::radiation::{DEFAULT_POLYGONS, GEOM_MODES, VF_METHODS};
use crate::define_params;
use crate::model::FnSpec;

const AREA_HELP: &str = "Exchange area of a lumped surface. On a painted surface of a thermal FE part the area of the painted faces is used instead.";

define_params! {
    /// Typed parameter schema and runtime accessor for `th_mass`.
    pub struct ThMassParams {
        mode: choice("Definition", "Main", MASS_MODES, "Heat capacity")
            .help("Specify the lumped thermal capacitance directly as C [J/K] or from mass m times specific heat c_p."),
        c: num("Heat capacity C", "Main", "J/K", 100.0)
            .when("mode", &["Heat capacity"])
            .help("Lumped thermal heat capacity C [J/K] governing transient temperature rate C * dT/dt = sum(Q)."),
        m: num("Mass", "Main", "kg", 0.1)
            .when("mode", &["Mass × specific heat"])
            .help("Mass m [kg] of the lumped thermal body; heat capacity is C = m * c_p."),
        cp: num("Specific heat c_p", "Main", "J/(kg·K)", 900.0)
            .when("mode", &["Mass × specific heat"])
            .help("≈ 900 aluminium, 385 copper, 460 steel, 4180 water."),
        t0("T0"): num("Initial temperature", "Initial state", "K", 293.15),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_temperature`.
    pub struct ThTemperatureParams {
        t("T"): func("Temperature", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 })
            .help("Prescribed Dirichlet boundary temperature T(t) [K] imposed on the connected thermal node or painted FE surface."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_heat_source`.
    pub struct ThHeatSourceParams {
        p("P"): func("Heat flow", "Main", "t [s]", "W", FnSpec::Const { v: 10.0 })
            .help("Time-dependent thermal power P(t) [W] injected into the connected node (positive adds heat, negative extracts heat)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_reaction`.
    pub struct ThReactionParams {
        q_total: num("Total heat of reaction", "Main", "J", 2000.0)
            .help("Reactant mass × specific heat of reaction (e.g. 2 g × 1000 J/g). The heat released when the conversion goes from 0 to 1."),
        a: num("Pre-exponential factor A", "Main", "1/s", 1.0e9)
            .help("Arrhenius pre-exponential frequency factor A [1/s] in the rate constant k(T) = A * exp(-E_a / (R * T))."),
        ea: num("Activation energy E_a", "Main", "kJ/mol", 80.0)
            .help("≈ 50–120 catalytic oxidation, 135 SEI decomposition of a Li-ion anode (A = 1.67e15 1/s), 150–200 cathode and electrolyte decomposition."),
        order: num("Reaction order n", "Main", "-", 1.0)
            .help("Reaction order exponent n [-] in dX/dt = k(T) * (1 - X)^n (1.0 = first-order decay)."),
        x0: num("Initial conversion X₀", "Initial state", "-", 0.0)
            .help("Initial reacted fraction X_0 in [0, 1] at t = 0 (0 = unreacted, 1 = fully reacted)."),
        vent_gas_yield: num("Vent gas yield (total mass)", "Venting", "kg", 0.0)
            .help("Total mass of decomposition gas Y_vent [kg] vented as conversion goes from 0 to 1 (ṁ_vent = Y_vent · dX/dt). Wire the 'gas' interface to a Gas Volume to inject the vented gas; 0 disables venting."),
        vent_species: text("Vent gas composition (mole)", "Venting", "CO2:1")
            .help("Mole-fraction composition of vented gas (e.g. 'CO2:0.5, H2:0.3, CO:0.2') used when the 'gas' interface is wired to a gas network."),
        vent_temp_offset: num("Vent temperature offset", "Venting", "K", 0.0)
            .help("Optional temperature offset ΔT_vent [K] added to node temperature for vented gas enthalpy: T_vent = max(T_node + ΔT_vent, 200 K)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_conduction`.
    pub struct ThConductionParams {
        mode: choice("Definition", "Main", COND_MODES, "Thermal resistance")
            .help("How to parameterize the conductive link: direct Thermal resistance R [K/W], Thermal conductance G [W/K], or Geometry G = k * A / L."),
        r: num("Thermal resistance R", "Main", "K/W", 1.0)
            .when("mode", &["Thermal resistance"])
            .help("Lumped conductive thermal resistance R [K/W] between ports a and b; heat flow is Q = (T_a - T_b) / R."),
        g: num("Thermal conductance G", "Main", "W/K", 1.0)
            .when("mode", &["Thermal conductance"])
            .help("Lumped conductive thermal conductance G = 1 / R [W/K] between ports a and b; heat flow is Q = G * (T_a - T_b)."),
        k: num("Thermal conductivity k", "Main", "W/(m·K)", 200.0)
            .when("mode", &["Geometry (k·A / L)"])
            .help("≈ 200 aluminium, 390 copper, 50 steel, 1–5 thermal pads / grease."),
        area: num("Cross-section area A", "Main", "m²", 1e-4)
            .when("mode", &["Geometry (k·A / L)"])
            .help("Cross-sectional conduction area A [m²] perpendicular to heat flow in G = k * A / L."),
        length: num("Length L", "Main", "m", 0.01)
            .when("mode", &["Geometry (k·A / L)"])
            .help("Conduction path length L [m] along the heat-flow direction in G = k * A / L."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_convection`.
    pub struct ThConvectionParams {
        h: num("Heat transfer coefficient h", "Main", "W/(m²·K)", 10.0)
            .help("≈ 5–25 natural convection in air, 25–250 forced air, 500–10 000 liquid cooling."),
        area: num("Area A", "Main", "m²", 0.01).help(AREA_HELP),
        tf("Tf"): func("Fluid temperature (fluid interface open)", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 })
            .help("Ambient fluid temperature T_f(t) [K] used when the 'fluid' interface is left unconnected."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_radiation`.
    pub struct ThRadiationParams {
        emissivity: num("Emissivity ε", "Main", "-", 0.9)
            .help("≈ 0.05 polished aluminium, 0.8–0.9 anodized / painted, 0.95 black."),
        view: num("View factor F", "Main", "-", 1.0)
            .help("Geometric radiation view factor F in [0, 1] from the surface to the receiving node or surroundings (1.0 for a convex surface seeing a large enclosure)."),
        area: num("Area A", "Main", "m²", 0.01).help(AREA_HELP),
        tenv("Tenv"): func("Environment temperature (env interface open)", "Main", "t [s]", "K", FnSpec::Const { v: 293.15 }),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_pump`.
    pub struct ThPumpParams {
        q: num("Flow rate at the rated speed", "Main", "L/min", 10.0)
            .help("Nominal volumetric coolant flow rate Q_rated [L/min] delivered at the rated shaft speed; scales linearly with signed shaft speed by the pump affinity law (negative shaft speed reverses flow from 'out' to 'in')."),
        n_rated: num("Rated speed", "Main", "rpm", 3000.0)
            .help("Reference shaft rotational speed n_rated [rpm] at which Q_rated and P_rated are defined."),
        p_rated: num("Shaft power at the rated speed", "Main", "W", 50.0)
            .help("Hydraulic power / efficiency at the rated point: Q·Δp/η (≈ 20–100 W for automotive electric coolant pumps)."),
        heat_frac: num("Fraction of the shaft power heating the fluid", "Main", "-", 1.0)
            .help("Fraction in [0, 1] of instantaneous pump shaft power P_rated * (n / n_rated)³ dissipated as heat into the coolant stream."),
        rho: num("Density ρ", "Fluid", "kg/m³", 1070.0),
        cp: num("Specific heat c_p", "Fluid", "J/(kg·K)", 3300.0)
            .help("Coolant specific heat capacity c_p [J/(kg·K)] used in the advective enthalpy flow m_dot * c_p * T (~4180 water, ~3300 water-glycol 50%)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_heat_pipe`.
    pub struct ThHeatPipeParams {
        g: num("Effective conductance G", "Main", "W/K", 5.0)
            .help("1 / (evaporator + vapor + condenser resistances): ≈ 2–10 W/K for a 6–8 mm copper–water heat pipe, 20–100 W/K for vapor chambers."),
        q_max: num("Maximum heat flow Q_max (capillary limit)", "Main", "W", 30.0)
            .help("Maximum heat transport capacity Q_max [W] set by the wick capillary limit; heat transfer saturates smoothly at Q_max when G * (T_evap - T_cond) exceeds it."),
        t_min("T_min"): num("Lowest operating temperature", "Operating range", "K", 278.15)
            .help("Below it the working fluid is frozen / too viscous (water: ≈ 5 °C)."),
        t_max("T_max"): num("Highest operating temperature", "Operating range", "K", 523.15)
            .help("Above it the pipe dries out or over-pressurizes (water: ≈ 250 °C)."),
        g_off: num("Wall conductance G_off", "Operating range", "W/K", 0.05)
            .help("Conduction of the empty wall outside the operating range."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_pcm`.
    pub struct ThPcmParams {
        material: text("Material (id or name)", "Material", "")
            .help("Id or name of a phase-change Material (project materials first, then the built-in library, e.g. paraffin_rt42): its melting range, latent heat, specific heats and conductivities replace the attributes below. Empty: use the attributes."),
        m: num("Mass", "Main", "kg", 10.0)
            .help("Total mass m [kg] of the phase-change material; total latent heat storage capacity is m * L."),
        t_melt: num("Melting temperature T_m", "Melting", "K", 315.15)
            .help("Centre of the melting range."),
        dt_mushy: num("Melting range ΔT", "Melting", "K", 4.0)
            .help("Full width of the temperature range over which the material melts (0.5–2 K for pure paraffins and salt hydrates, a few kelvin for commercial blends, 0.1 K for ice / water). A smaller range gives a flatter plateau and a stiffer solution."),
        latent: num("Latent heat of fusion L", "Melting", "J/kg", 165000.0)
            .help("≈ 334 kJ/kg ice, 150–250 kJ/kg paraffins, 170–280 kJ/kg salt hydrates."),
        t_hyst: num("Supercooling ΔT_sc", "Melting", "K", 0.0)
            .help("Freezing begins this far below the melting range (salt hydrates 2–10 K, paraffins ≈ 0). 0: no hysteresis."),
        cp_s: num("Specific heat (solid)", "Properties", "J/(kg·K)", 2000.0)
            .help("Specific heat capacity c_p,s [J/(kg·K)] of the solid PCM phase below the melting range."),
        cp_l: num("Specific heat (liquid)", "Properties", "J/(kg·K)", 2000.0)
            .help("Specific heat capacity c_p,l [J/(kg·K)] of the liquid PCM phase above the melting range."),
        t0("T0"): num("Initial temperature", "Initial state", "K", 293.15),
        x0: num("Initial liquid fraction", "Initial state", "-", -1.0)
            .help("-1: equilibrium at the initial temperature. A value in [0, 1] sets a supercooled liquid or an overheated solid (used with supercooling ΔT_sc > 0 only)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_pcm_slab`.
    pub struct ThPcmSlabParams {
        material: text("Material (id or name)", "Material", "")
            .help("Id or name of a phase-change Material: melting range, latent heat, specific heats and conductivities (and density) replace the attributes below. Empty: use the attributes."),
        area: num("Face area A", "Geometry", "m²", 0.1)
            .help("Cross-sectional face area A [m²] of the 1D PCM slab perpendicular to heat conduction; slab mass is rho * A * thickness."),
        thickness: num("Thickness", "Geometry", "m", 0.02)
            .help("Total slab thickness [m] between faces a and b, subdivided into n equal 1D enthalpy cells."),
        n: int("Cells", "Geometry", 20)
            .help("Cells through the thickness (4–400): the melting front is resolved to one cell."),
        rho: num("Density ρ", "Properties", "kg/m³", 800.0)
            .help("Of both phases (the volume change of melting is neglected)."),
        t_melt: num("Melting temperature T_m", "Melting", "K", 315.15)
            .help("Center temperature T_m [K] of the solid-liquid melting range."),
        dt_mushy: num("Melting range ΔT", "Melting", "K", 1.0)
            .help("Full temperature width Delta T [K] over which phase change occurs (0.1-4 K); narrower ranges give a sharper melting front."),
        latent: num("Latent heat of fusion L", "Melting", "J/kg", 165000.0)
            .help("Specific latent heat of fusion L [J/kg] absorbed during melting and released on freezing (~334 kJ/kg ice, 150-250 kJ/kg paraffins)."),
        t_hyst: num("Supercooling ΔT_sc", "Melting", "K", 0.0)
            .help("Supercooling hysteresis offset Delta T_sc [K] by which freezing shifts below melting (0 disables hysteresis)."),
        cp_s: num("Specific heat (solid)", "Properties", "J/(kg·K)", 2000.0)
            .help("Specific heat capacity c_p,s [J/(kg·K)] of the solid PCM phase."),
        cp_l: num("Specific heat (liquid)", "Properties", "J/(kg·K)", 2000.0)
            .help("Specific heat capacity c_p,l [J/(kg·K)] of the liquid PCM phase."),
        k_s: num("Conductivity (solid)", "Properties", "W/(m·K)", 0.2)
            .help("Thermal conductivity k_s [W/(m·K)] of the solid PCM phase (~0.2 paraffin, ~2.2 ice)."),
        k_l: num("Conductivity (liquid)", "Properties", "W/(m·K)", 0.2)
            .help("Thermal conductivity k_l [W/(m·K)] of the liquid PCM phase; cell conductivity blends linearly with liquid fraction."),
        t0("T0"): num("Initial temperature", "Initial state", "K", 293.15),
        x0: num("Initial liquid fraction", "Initial state", "-", -1.0)
            .help("-1: equilibrium at the initial temperature (used with supercooling only otherwise)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_moist_coil`.
    pub struct ThMoistCoilParams {
        rh: func("Inlet relative humidity", "Air", "t [s]", "-", FnSpec::Const { v: 0.85 })
            .help("Relative humidity (0–1) of the air entering the coil, at the dry-bulb temperature of the heat node."),
        p_atm: num("Air pressure", "Air", "Pa", 101325.0)
            .help("Barometric moist-air pressure [Pa] used to convert relative humidity to humidity ratio W."),
        area: num("Air-side surface area", "Coil", "m²", 30.0)
            .help("Fin + tube surface that collects the frost: frost mass per area = frost mass / area."),
        gap: num("Fin gap", "Coil", "mm", 3.0)
            .help("Free passage between two fins: the frost layers of both fins close it when the thickness reaches half of it."),
        air_frac: num("Air-side share of the dry resistance", "Coil", "-", 0.85)
            .help("(air-side resistance)/(air-side + wall + refrigerant-side resistance) of the clean dry coil. The rest is between the surface and the refrigerant; the frost adds to it."),
        dp_share: num("Coil share of the fan pressure", "Coil", "-", 0.7)
            .help("Coil pressure drop at the clean design flow as a fraction of the fan's shut-off pressure (the rest is the fan curve's own slope): the air flow along the fan curve is r_Q = (a·θ⁻ᵐ + 1 − a)^(−1/2), θ = free flow area fraction, a = this share, m = blockage exponent."),
        exp_block: num("Blockage exponent m", "Coil", "-", 2.0)
            .help("Pressure drop of the coil ∝ θ⁻ᵐ (θ = free-flow area fraction): 1.5–2.5."),
        theta_min: num("Smallest free-flow fraction", "Coil", "-", 0.05)
            .help("Lower bound on the open fin-passage fraction theta in (0, 1) to prevent singular pressure drop when frost nearly closes the fin gap."),
        frost: boolean("Frost on the coil below 0 °C", "Frost", true)
            .help("Off: moisture condenses as water also below 0 °C (no frost layer, no blockage)."),
        rho_min: num("Smallest frost density", "Frost", "kg/m³", 30.0)
            .help("Limits the Hayashi density ρ = 650·exp(0.277·T_surface[°C]) from below (fluffy frost on a cold surface)."),
        rho_max: num("Largest frost density", "Frost", "kg/m³", 400.0)
            .help("Upper cap on frost layer density [kg/m³] in the Hayashi correlation as surface temperature approaches 0 °C."),
        frost0: num("Initial frost mass", "Frost", "kg/m²", 0.0)
            .help("Frost per area of surface at the start."),
        defrost: choice("Defrost", "Defrost", DEFROST, DEFROST[0])
            .help("Timed: starts every 'interval'. On air flow loss: starts when the air flow ratio falls below the limit. In both cases the electric heater melts the frost with the compressor and fan stopped; the cycle ends when all frost has melted (or at the time limit)."),
        t_interval: num("Timed defrost interval", "Defrost", "s", 3600.0)
            .when("defrost", &["Timed (interval)"])
            .help("Elapsed operating time [s] between periodic timed defrost cycles."),
        flow_min: num("Air flow ratio that starts defrost", "Defrost", "-", 0.75)
            .when("defrost", &["On air flow loss"])
            .help("Normalized air flow ratio r_Q in (0, 1) below which frost blockage triggers a demand defrost cycle."),
        p_heater: num("Defrost heater power", "Defrost", "W", 3000.0)
            .when("defrost", &["Timed (interval)", "On air flow loss"])
            .help("Electrical power [W] of the defrost heater energized during active defrost."),
        eta_heater: num("Share of the heater power melting frost", "Defrost", "-", 0.7)
            .when("defrost", &["Timed (interval)", "On air flow loss"])
            .help("The rest is lost to the surroundings (not accounted)."),
        t_max: num("Longest defrost", "Defrost", "s", 900.0)
            .when("defrost", &["Timed (interval)", "On air flow loss"])
            .help("Maximum allowed defrost duration [s] before normal refrigeration operation resumes even if frost remains."),
        stop_comp: boolean("Stop the compressor during defrost", "Defrost", true)
            .when("defrost", &["Timed (interval)", "On air flow loss"])
            .help("Shut down the coupled refrigerant compressor and evaporator fan while the defrost heater is active."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_flow`.
    pub struct ThFlowParams {
        same_as: text("Same flow as (component)", "Main", "")
            .help("Name of another Coolant Flow (the pump) whose flow rate, speed and fluid data this section uses: all sections of a series loop carry the same signed flow. Empty: use the attributes below."),
        q: num("Flow rate at full speed", "Main", "L/min", 5.0)
            .help("Nominal volumetric coolant flow rate [L/min] at speed = 1.0 (mass flow rate is rho * q / 60000 [kg/s]; negative values reverse flow from 'out' to 'in')."),
        speed: func("Pump speed (fraction of full)", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
            .help("Multiplies the flow rate: 1 full speed forward, 0 pump off, negative reverses flow from 'out' to 'in'. Used with the flow rate above."),
        p_heat: num("Heat added to the fluid", "Main", "W", 0.0)
            .help("Pump losses (motor and hydraulic) that end up in the fluid leaving this component. Zero for the hose sections."),
        rho: num("Density ρ", "Fluid", "kg/m³", 850.0)
            .help("≈ 850 mineral oil, 1000 water, 1070 water-glycol 50 %."),
        cp: num("Specific heat c_p", "Fluid", "J/(kg·K)", 1900.0)
            .help("≈ 1900 mineral oil, 4180 water, 3300 water-glycol 50 %."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_delphi`.
    pub struct ThDelphiParams {
        mode: choice("Model topology", "Main", DELPHI_MODES, DELPHI_MODES[0])
            .help("Compact thermal network topology: 2-Resistor (JEDEC JESD51-14 junction-to-case/board) or 7-port DELPHI (JEDEC JEP126 star + surface shunts)."),
        p_diss: func("Junction power dissipation P_diss", "Main", "t [s]", "W", FnSpec::Const { v: 10.0 })
            .help("Internal die power injected into the junction node (adds to any circuit heat interface wired to 'junction')."),
        c_j: num("Junction heat capacity C_j", "Main", "J/K", 0.5)
            .help("Lumped thermal capacitance of the die / active silicon volume."),
        t0("T0"): num("Initial junction temperature T0", "Initial state", "K", 298.15),
        r_jc: num("Junction-to-case resistance R_jc", "2-Resistor (JEDEC)", "K/W", 1.5)
            .when("mode", &["2-Resistor (JEDEC)"])
            .help("Thermal resistance R_jc [K/W] from the die junction to the top package case port (must be positive)."),
        r_jb: num("Junction-to-board resistance R_jb", "2-Resistor (JEDEC)", "K/W", 6.0)
            .when("mode", &["2-Resistor (JEDEC)"])
            .help("Thermal resistance R_jb [K/W] from the die junction to the printed-circuit board port (must be positive)."),
        r_j_ti: num("R_j,top_inner", "DELPHI Star", "K/W", 2.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Star thermal resistance [K/W] from junction to the inner top package surface (0 or >= 1e12 leaves the branch open)."),
        r_j_to: num("R_j,top_outer", "DELPHI Star", "K/W", 8.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Star thermal resistance [K/W] from junction to the outer top package surface (0 or >= 1e12 leaves the branch open)."),
        r_j_bi: num("R_j,bot_inner", "DELPHI Star", "K/W", 4.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Star thermal resistance [K/W] from junction to the inner bottom package surface (0 or >= 1e12 leaves the branch open)."),
        r_j_bo: num("R_j,bot_outer", "DELPHI Star", "K/W", 10.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Star thermal resistance [K/W] from junction to the outer bottom package surface (0 or >= 1e12 leaves the branch open)."),
        r_j_s: num("R_j,sides", "DELPHI Star", "K/W", 18.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Star thermal resistance [K/W] from junction to the package side walls (0 or >= 1e12 leaves the branch open)."),
        r_j_l: num("R_j,leads", "DELPHI Star", "K/W", 12.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Star thermal resistance [K/W] from junction to the package leads / solder balls (0 or >= 1e12 leaves the branch open)."),
        r_ti_to: num("Shunt R_top_inner,top_outer (0: open)", "DELPHI Shunts", "K/W", 0.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Optional surface-to-surface thermal shunt resistance [K/W] between top_inner and top_outer (0 omits the shunt)."),
        r_bi_bo: num("Shunt R_bot_inner,bot_outer (0: open)", "DELPHI Shunts", "K/W", 0.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Optional surface-to-surface thermal shunt resistance [K/W] between bot_inner and bot_outer (0 omits the shunt)."),
        r_to_s: num("Shunt R_top_outer,sides (0: open)", "DELPHI Shunts", "K/W", 0.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Optional surface-to-surface thermal shunt resistance [K/W] between top_outer and sides (0 omits the shunt)."),
        r_bo_l: num("Shunt R_bot_outer,leads (0: open)", "DELPHI Shunts", "K/W", 0.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Optional surface-to-surface thermal shunt resistance [K/W] between bot_outer and leads (0 omits the shunt)."),
        r_s_l: num("Shunt R_sides,leads (0: open)", "DELPHI Shunts", "K/W", 0.0)
            .when("mode", &["DELPHI (Star + Shunt)"])
            .help("Optional surface-to-surface thermal shunt resistance [K/W] between sides and leads (0 omits the shunt)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `th_s2s_enclosure`.
    pub struct ThS2sEnclosureParams {
        geometry: choice("Geometry", "Main", GEOM_MODES, GEOM_MODES[0])
            .help("Enclosure geometry definition: two aligned Parallel plates (s1, s2), a 6-face Box (s1..s6), or an arbitrary Polygon list (up to 16 surfaces)."),
        emissivity: num("Emissivity ε (all surfaces)", "Main", "-", 0.8)
            .help("Infrared emissivity of every surface that is not listed in 'Emissivity per surface'."),
        eps_list: text("Emissivity per surface", "Main", "")
            .help("Optional comma-separated emissivities of surface 1, 2, …; missing entries use the common emissivity."),
        absorptivity: num("Solar absorptivity α (all surfaces)", "Main", "-", 0.7)
            .help("Absorptivity for sunlight; used with 'Solar load'."),
        alpha_list: text("Solar absorptivity per surface", "Main", "")
            .help("Optional comma-separated solar absorptivities of surface 1, 2, …."),
        a: num("Plate size x", "Geometry", "m", 1.0)
            .when("geometry", &["Parallel plates"])
            .help("Side length of both aligned parallel plates along the x axis [m]."),
        b: num("Plate size y", "Geometry", "m", 1.0)
            .when("geometry", &["Parallel plates"])
            .help("Side length of both aligned parallel plates along the y axis [m]."),
        gap: num("Gap between the plates", "Geometry", "m", 0.5)
            .when("geometry", &["Parallel plates"])
            .help("Surface 1 is the plate at z = 0 (facing +z), surface 2 the plate at z = gap (facing −z)."),
        lx: num("Box size x", "Geometry", "m", 1.0)
            .when("geometry", &["Box (6 faces)"])
            .help("Interior enclosure length along the x axis [m]."),
        ly: num("Box size y", "Geometry", "m", 1.0)
            .when("geometry", &["Box (6 faces)"])
            .help("Interior enclosure width along the y axis [m]."),
        lz: num("Box size z", "Geometry", "m", 1.0)
            .when("geometry", &["Box (6 faces)"])
            .help("Surfaces 1…6 are the inner faces x = 0, x = lx, y = 0, y = ly, z = 0, z = lz."),
        polygons: text("Polygons", "Geometry", DEFAULT_POLYGONS)
            .when("geometry", &["Polygon list"])
            .help("One surface per line (at most 16): the vertices 'x y z' separated by ';' (convex, planar, counter-clockwise seen from the radiating side), coordinates in m."),
        view_method: choice("View factors", "View factors", VF_METHODS, VF_METHODS[0])
            .help("'Analytic' needs the plates or the box geometry."),
        n_rays: num("Rays per surface", "View factors", "-", 40000.0)
            .help("Cosine-weighted rays per surface (Halton sequence); the quasi-Monte-Carlo error falls roughly as 1/N."),
        smooth: boolean("Enforce reciprocity / summation", "View factors", true)
            .help("Scales the view factors symmetrically so that A_i·F_ij = A_j·F_ji and, for a closed enclosure, ΣF_ij = 1."),
        t_env: num("Environment temperature", "Environment", "K", 293.15)
            .help("Temperature of the black environment that closes the openings of the enclosure."),
        c_surf: num("Heat capacity of each surface node", "Thermal", "J/K", 100.0)
            .help("Added to the heat capacity of the node wired to each surface interface."),
        t0("T0"): num("Initial temperature", "Thermal", "K", 300.0),
        solar: boolean("Solar load", "Solar", false)
            .help("Enable directional solar heating with BVH shadow ray casting across all enclosure surfaces using their solar absorptivities."),
        sun_irradiance: func("Direct irradiance G_n", "Solar", "t [s]", "W/m²", FnSpec::Const { v: 800.0 })
            .when("solar", &["true"])
            .help("Irradiance normal to the rays."),
        sun_azimuth: num("Sun azimuth", "Solar", "deg", 135.0)
            .when("solar", &["true"])
            .help("From +y towards +x."),
        sun_elevation: num("Sun elevation", "Solar", "deg", 45.0)
            .when("solar", &["true"])
            .help("Above the x–y plane (z up); the sun shines from this direction."),
        sun_samples: num("Shadow rays per surface", "Solar", "-", 1024.0)
            .when("solar", &["true"])
            .help("Number of Halton sample rays per surface (minimum 16 per triangle) used to estimate the sunlit fraction against self- and mutual shading."),
    }
}
