//! Typed parameter schemas and runtime accessors ([`crate::define_params!`]) for computational
//! fluid dynamics components (`cfd_*`, `omp-lbm`).

use super::defs::{
    ABL_MODES, BCS, BODY_SOURCES, COMPRESSIBILITY_MODES, COUPLINGS, DEP_CM_MODES, DIMS, EROSION_MODES, EVAP_MODES,
    FACES, FLUIDS, FSI_MODES, HEAT_MODES, INLET_MODES, LIQUID_SOURCES, PARTICLE_MODES, PARTICLE_REGIONS, PRECISIONS,
    PROBE_MODES, PROBE_SAMPLING, REFINE_MODES, RHEOLOGIES, ROTOR_MODELS, SENSES, SUBGRID_MODES, WALL_MODES,
};
use super::react::REACTIONS;
use crate::define_params;
use crate::model::FnSpec;

const CUSTOM_FLUID: &[&str] = &["Custom"];
const GAS_FLUIDS: &[&str] = &["Air (20 °C, 1 atm)", "Custom"];
const COMPRESSIBILITY_SUTH_MODES: &[&str] = &[COMPRESSIBILITY_MODES[0], COMPRESSIBILITY_MODES[2]];

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_domain`.
    pub struct CfdDomainParams {
        dim: choice("Dimension", "Main", DIMS, DIMS[1])
            .help("Lattice dimension and velocity set (`omp-lbm`): 2D uses D2Q9 in the x–y plane; 3D uses D3Q19 by default, or D3Q27 (adds the 8 diagonal corner velocities for higher isotropy at higher VRAM and bandwidth cost)."),
        depth: num("Depth (2D span)", "Domain", "m", 1.0)
            .when("dim", &["2D (D2Q9, x–y plane)"])
            .help("Span in z of the 2D model (loads, displaced volumes and heat transfer areas scale with it)."),
        cells: int("Cells along the longest side", "Main", 160)
            .help("Lattice resolution: the cell size is the longest side divided by this. Memory and run time grow with its cube in 3D (about 55 bytes per cell in 3D, 50 in 2D). Resolve the smallest body with at least ~10 cells, a propeller diameter with at least ~40."),
        fluid: choice("Fluid", "Fluid", FLUIDS, FLUIDS[0])
            .help("Fluid preset providing density ρ, kinematic viscosity ν, thermal conductivity k, specific heat c_p, and thermal expansion β (choose Custom to enter values directly)."),
        compressibility: choice("Compressibility", "Fluid", COMPRESSIBILITY_MODES, COMPRESSIBILITY_MODES[0])
            .help("Low-Mach incompressible vs. compressible calorically perfect ideal-gas LBM (`comp=1`): Automatic switches to compressible ideal gas for gases at Ma ≥ 0.30 (transonic 0.3–1.2, supersonic 1.2–5.0, hypersonic ≥ 5.0) while keeping incompressible LBM unchanged below Ma = 0.30, for water, free-surface VOF, and non-Newtonian fluids."),
        gamma: num("Specific heat ratio γ", "Fluid", "-", 1.4)
            .when("free_surface", &["false"])
            .when("fluid", GAS_FLUIDS)
            .help("Ratio of specific heats γ = c_p / c_v for compressible ideal-gas flow (diatomic air ≈ 1.4, monatomic argon ≈ 1.667, CO₂ ≈ 1.29). Valid range [1.02, 1.67]; calorically perfect (constant γ) ideal-gas approximation."),
        p_amb: num("Ambient static pressure p₀", "Fluid", "Pa", 101_325.0)
            .when("free_surface", &["false"])
            .when("fluid", GAS_FLUIDS)
            .help("Reference ambient static pressure p₀ [Pa abs] of the compressible ideal gas. For the 'Air (20 °C, 1 atm)' preset, density adjusts consistently as ρ₀ = p₀ / (R·T₀)."),
        sutherland: boolean("Sutherland viscosity μ(T)", "Fluid", true)
            .when("free_surface", &["false"])
            .when("fluid", GAS_FLUIDS)
            .when("compressibility", COMPRESSIBILITY_SUTH_MODES)
            .help("Temperature-dependent dynamic viscosity μ(T) via Sutherland's law (S = 110.4 K for air) in compressible ideal-gas mode; disable for constant dynamic viscosity."),
        gravity: boolean("Gravity (of the Run Setup)", "Fluid", true)
            .help("The gravity of the Run Setup acts on this fluid: buoyancy (weight of the displaced fluid) on the immersed bodies, natural convection in their heat transfer correlations and, with heat transfer on, thermal buoyancy of the flow. The pressures are relative to the hydrostatic pressure. Off: the fluid domain is weightless."),
        rho: num("Density ρ", "Fluid", "kg/m³", 1.204)
            .when("fluid", CUSTOM_FLUID),
        nu: num("Kinematic viscosity ν", "Fluid", "m²/s", 1.516e-5)
            .when("fluid", CUSTOM_FLUID)
            .help("Kinematic viscosity ν = μ/ρ of the fluid (sets the Reynolds number and LBM relaxation time τ = 3·ν·Δt/Δx² + 1/2)."),
        k: num("Thermal conductivity k", "Fluid", "W/(m·K)", 0.0257)
            .when("fluid", CUSTOM_FLUID)
            .help("Thermal conductivity k of the fluid (sets thermal diffusivity α = k/(ρ·c_p) and convection correlations)."),
        cp: num("Specific heat c_p", "Fluid", "J/(kg·K)", 1005.0)
            .when("fluid", CUSTOM_FLUID)
            .help("Specific heat capacity at constant pressure c_p of the fluid (scales thermal diffusivity and gas-inlet / reaction enthalpy)."),
        beta: num("Thermal expansion β", "Fluid", "1/K", 3.43e-3)
            .when("fluid", CUSTOM_FLUID)
            .help("Volumetric thermal expansion coefficient β = −(1/ρ)(∂ρ/∂T)_p used in the Boussinesq buoyancy force −ρ·β·(T − T0)·g."),
        rheology: choice("Fluid rheology", "Fluid", RHEOLOGIES, RHEOLOGIES[0])
            .help("Viscosity model: Newtonian (constant ν) or Carreau–Yasuda shear-dependent non-Newtonian viscosity ν(γ̇) = ν_∞ + (ν₀ − ν_∞)·[1 + (λ·γ̇)^a]^((n−1)/a) computed locally from the LBM strain-rate tensor."),
        nu_zero: num("Zero-shear viscosity ν₀", "Fluid", "m²/s", 1e-3)
            .when("rheology", &RHEOLOGIES[1..2])
            .help("Limiting kinematic viscosity ν₀ as shear rate γ̇ → 0."),
        nu_inf: num("Infinite-shear viscosity ν_∞", "Fluid", "m²/s", 1e-5)
            .when("rheology", &RHEOLOGIES[1..2])
            .help("Limiting kinematic viscosity ν_∞ as shear rate γ̇ → ∞."),
        cy_lambda: num("Relaxation time λ", "Fluid", "s", 1.0)
            .when("rheology", &RHEOLOGIES[1..2])
            .help("Carreau–Yasuda characteristic time constant λ controlling transition shear rate γ̇ ~ 1/λ."),
        cy_n: num("Power-law index n", "Fluid", "-", 0.5)
            .when("rheology", &RHEOLOGIES[1..2])
            .help("Power-law slope (< 1 shear-thinning, 1 Newtonian, > 1 shear-thickening)."),
        cy_a: num("Yasuda transition exponent a", "Fluid", "-", 2.0)
            .when("rheology", &RHEOLOGIES[1..2])
            .help("Transition sharpness exponent a (> 0; classical Carreau model uses a = 2)."),
        u_inf: func("Free-stream speed U∞", "Flow", "t [s]", "m/s", FnSpec::Const { v: 0.0 })
            .help("Speed of the far field (wind, oncoming flow, wind tunnel) along the direction below."),
        dir: vec3("Free-stream direction", "Flow", "-", [1.0, 0.0, 0.0])
            .help("Unit direction vector (normalized automatically) of the free-stream velocity U∞ in world coordinates."),
        init_flow: boolean("Start with the free stream", "Flow", true)
            .help("Fluid cells start at U∞(0) (else at rest). With a startup ramp ('Startup ramp time') the stream reaches U∞(0) over the ramp, from rest, by a uniform acceleration of the whole fluid instead of at once."),
        bc_x: choice("x faces", "Boundaries", BCS, BCS[0])
            .help("Boundary condition on the lower and upper x faces of the domain box: Far field (free stream U∞), Periodic, No-slip walls, Parabolic inlet / pressure outlet (a channel: parabolic velocity inlet and pressure outlet along the flow axis), or Free-slip walls (symmetry planes: no flow through the face and no shear, so a wall without a boundary layer, such as the lateral faces of a tunnel or a symmetry plane of the geometry; both faces of the axis alike; the outer cell layer is a solid layer at rest, the plane lies half a cell outside the last fluid layer). Free-slip faces need an omp-lbm with `slip=1` and are not available with free surface, the compressible lattice, particle sets or several devices (the model check says so). An object may touch or cross a free-slip face: pose a symmetric body whole and centred on the plane (one cell inside the face of the domain box) or as its half; the force and torque are those on the part in the domain, half the drag of the whole body. Measured: a Re 20 cylinder in a box 16 diameters high with free-slip lateral faces has C_D 2.208 against 2.201 with far-field lateral faces (0.3 % apart)."),
        bc_y: choice("y faces", "Boundaries", BCS, BCS[0])
            .help("Boundary condition on the lower and upper y faces of the domain box: Far field (free stream U∞), Periodic, No-slip walls, Parabolic inlet / pressure outlet (a channel: parabolic velocity inlet and pressure outlet along the flow axis), or Free-slip walls (symmetry planes: no flow through the face and no shear, so a wall without a boundary layer, such as the lateral faces of a tunnel or a symmetry plane of the geometry; both faces of the axis alike; the outer cell layer is a solid layer at rest, the plane lies half a cell outside the last fluid layer). Free-slip faces need an omp-lbm with `slip=1` and are not available with free surface, the compressible lattice, particle sets or several devices (the model check says so). Free-slip walls: see the x faces."),
        bc_z: choice("z faces", "Boundaries", BCS, BCS[0])
            .when("dim", &DIMS[1..])
            .help("Boundary condition on the lower and upper z faces of the 3D domain box: Far field (free stream U∞), Periodic, No-slip walls, Parabolic inlet / pressure outlet (a channel: parabolic velocity inlet and pressure outlet along the flow axis), or Free-slip walls (symmetry planes: no flow through the face and no shear, so a wall without a boundary layer, such as the lateral faces of a tunnel or a symmetry plane of the geometry; both faces of the axis alike; the outer cell layer is a solid layer at rest, the plane lies half a cell outside the last fluid layer). Free-slip faces need an omp-lbm with `slip=1` and are not available with free surface, the compressible lattice, particle sets or several devices (the model check says so). Free-slip walls: see the x faces."),
        abl_mode: choice("Inlet velocity profile", "Boundaries", ABL_MODES, ABL_MODES[0])
            .help("Velocity profile prescribed on the x− inlet face (`ABL_INLET`): Uniform (default), neutral Atmospheric Boundary Layer Log-law u(z) = (u*/κ) ln((z + z₀)/z₀) with κ = 0.41, or Power-law u(z) = U_ref (z / z_ref)^α along the vertical axis (z in 3D, y in 2D)."),
        abl_z0: num("ABL roughness length z₀", "Boundaries", "m", 0.03)
            .when("abl_mode", &ABL_MODES[1..2])
            .help("Aerodynamic surface roughness length z₀ [m] for the log-law ABL profile (open terrain ≈ 0.03 m, suburban ≈ 0.3 m, urban ≈ 1.0 m)."),
        abl_z_ref: num("ABL reference height z_ref", "Boundaries", "m", 10.0)
            .when("abl_mode", &ABL_MODES[1..])
            .help("Reference elevation z_ref [m] above the ground surface where the ABL inlet speed equals U∞."),
        abl_alpha: num("ABL power-law exponent α", "Boundaries", "-", 0.16)
            .when("abl_mode", &ABL_MODES[2..3])
            .help("Hellmann power-law wind shear exponent α (open terrain ≈ 0.14–0.16, suburban ≈ 0.22, urban ≈ 0.30)."),
        moving_floor: boolean("Moving ground floor (at U∞)", "Boundaries", false)
            .help("Prescribes a moving no-slip ground boundary (`WALL_VEL`) at the free-stream velocity U∞ on the bottom face (z− in 3D, y− in 2D) via Ladd moving-wall bounce-back, eliminating ground boundary-layer growth for automotive aerodynamics."),
        thermal: boolean("Heat transfer and buoyancy", "Thermal", false)
            .help("Adds a temperature field (advection–diffusion, D3Q7) with Boussinesq buoyancy from the gravity of the Run Setup. Needed for resolved heat transfer of bodies and natural convection."),
        t0("T0"): num("Fluid temperature", "Thermal", "K", 293.15)
            .help("Initial and free-stream temperature of the fluid (also used without heat transfer for the convection correlations)."),
        t_span: num("Temperature scale (0: automatic)", "Thermal", "K", 0.0)
            .when("thermal", &["true"])
            .help("Temperature difference that maps to unit lattice temperature excess θ = (T − T0) / scale. Automatic: the largest difference to the fluid temperature known before the run (wall temperatures of heated bodies, thermal nodes wired to them at the start, inlet gas, the burnt ambient mixture; at least 50 K when thermal nodes or gas networks take part, 50 K when nothing is known). Thermal distribution functions are stored in 32-bit float in both 2D and 3D."),
        buoyancy: boolean("Thermal buoyancy of the flow", "Thermal", true)
            .when("thermal", &["true"])
            .help("Boussinesq buoyancy of the warm and cold fluid (needs 'Gravity' on)."),
        passive_t: boolean("Passive temperature field (no buoyancy)", "Thermal", false)
            .when("thermal", &["false"])
            .help("Carries the temperature as a passive scalar of the flow (finite volumes on the lattice velocity, bounded at any Péclet number, thermal diffusivity k/(ρ·c_p), no buoyancy, adiabatic walls). The heat that correlation-cooled bodies give the fluid and the enthalpy of hot-gas inlets enter it, so bodies downstream see the warmed fluid and the result views show the temperature. Use it for forced convection at high Reynolds numbers, where the temperature lattice of 'Heat transfer and buoyancy' needs a fine lattice; buoyancy and resolved wall heat transfer need that one."),
        frozen_flow_after: num("Freeze flow after time (0: off)", "Thermal", "s", 0.0)
            .help("Accelerates transient conjugate heat transfer, passive-scalar, and reaction runs: once simulation time t reaches this value (> 0), freezes momentum LBM (`FROZEN_FLOW 1`) and advances only thermal, scalar, and reaction transport on the steady flow field (10–50× faster). Set 0 to keep full fluid–thermal coupling."),
        species: text("Transported species", "Species", "")
            .help("Species whose mass fractions the flow carries (e.g. 'CO2, H2O, O2'; names of the Gas Setup's mechanism, at most 16; empty: none). The rest of the mixture (the species not listed, e.g. N2) is lumped. Every species costs 8 bytes per cell of device memory and about as much work per LBM step as a fifth of the lattice. Equal diffusivities ν/Sc; the composition is frozen (it mixes the gas of the inlets with the fluid of the box) unless 'Reactions in the flow' burns the fuels. The 2D and 3D CFD views show Y and X of every species and the molar mass of the mixture; probes get Y channels."),
        y_amb: text("Ambient composition (mole fractions)", "Species", "")
            .help("Composition of the fluid that fills the box at the start and enters through far-field faces, e.g. 'O2:0.21, N2:0.79'. Empty: the oxidizer of the Gas Setup (air)."),
        sc: num("Schmidt number ν/D", "Species", "-", 0.7)
            .help("Molecular diffusivity of the species D = ν/Sc (gases: 0.6–1)."),
        sc_t: num("Turbulent Schmidt number Sc_t (0: off)", "Species", "-", 0.0)
            .help("Subgrid turbulent Schmidt number Sc_t (`SC_T`): when > 0 and Smagorinsky–Lilly LES is active, adds subgrid turbulent scalar diffusivity D_t = ν_sgs / Sc_t (typical 0.7–0.9) to transported scalars. 0 disables subgrid scalar diffusion (default)."),
        age_of_air: boolean("Local mean age of fluid (LMA)", "Species", false)
            .help("Transports an additional passive scalar τ [s] with constant volumetric source 1 s/s (`SCALAR_SOURCE`), τ = 0 at inlets and zero-gradient at walls/outlets, solving ∂τ/∂t + u·∇τ = ∇·(D_eff ∇τ) + 1 for HVAC ventilation effectiveness and dead-zone diagnostics."),
        reaction: choice("Reactions in the flow", "Reactions", REACTIONS, REACTIONS[0])
            .help("Burns the transported fuels in every lattice cell: one global step per fuel, fuel + O2 → CO2 + H2O (+ N2), at the Westbrook–Dryer (1981) rate ω = A·exp(−Ea/RT)·[F]^m·[O2]^n with the concentrations of the ideal gas at the pressure of the Gas Setup and the local temperature, or with A and Ea calibrated to Cantera ignition delays. The fuels, O2, CO2 and H2O are transported automatically. The heat of reaction goes into the fluid temperature ('Passive temperature field' or 'Heat transfer and buoyancy'; without either the kinetics run at T0). The lattice keeps a constant density: valid for low heat release (dilute fuel, afterburning, ΔT_ad ≲ 0.3·T) and volumetric reaction zones; thin premixed flames are not resolved by the lattice (their speed would depend on the cell size). Domain channels: heat release rate, <fuel> burned, <fuel> conversion, chemistry substeps."),
        r_fuels: text("Fuels", "Reactions", "")
            .when("reaction", &REACTIONS[1..])
            .help("Species that burn, e.g. 'H2' or 'H2, CO' (at most 4; names of the Gas Setup's mechanism). Empty: every fuel among the transported species."),
        r_scale: num("Rate multiplier", "Reactions", "-", 1.0)
            .when("reaction", &REACTIONS[1..2])
            .help("Factor on the Westbrook–Dryer pre-exponential factor A of every fuel."),
        r_ea: num("Activation energy (0: Westbrook–Dryer)", "Reactions", "J/mol", 0.0)
            .when("reaction", &REACTIONS[1..2])
            .help("Replaces the tabulated activation energy of every fuel (H2: 146 kJ/mol, CH4: 126 kJ/mol)."),
        cal_t1("cal_T1"): num("Calibration temperature 1", "Reactions", "K", 1100.0)
            .when("reaction", &REACTIONS[2..3])
            .help("The rate multiplier and the activation energy are fitted to the constant-volume ignition delays that Cantera computes with the mechanism of the Gas Setup at these two temperatures (needs Cantera; without it the Westbrook–Dryer rates are used)."),
        cal_t2("cal_T2"): num("Calibration temperature 2", "Reactions", "K", 1400.0)
            .when("reaction", &REACTIONS[2..3])
            .help("Second (higher) temperature at which Cantera constant-volume ignition delay is computed to fit the global one-step Arrhenius rate parameters A and Ea."),
        cal_p: num("Calibration pressure", "Reactions", "Pa", 101325.0)
            .when("reaction", &REACTIONS[2..3])
            .help("Static pressure used for the Cantera constant-volume ignition-delay calibration of the global one-step reaction rate."),
        cal_phi: num("Calibration equivalence ratio", "Reactions", "-", 1.0)
            .when("reaction", &REACTIONS[2..3])
            .help("Equivalence ratio of the fuels in the oxidizer of the Gas Setup for the calibration."),
        r_dtmax: num("Temperature rise per chemistry substep", "Reactions", "K", 10.0)
            .when("reaction", &REACTIONS[1..])
            .help("The reactions of a cell are integrated in substeps in which no reaction raises the temperature by more than this (second order: the error falls with its square; a cell needs at most its adiabatic temperature rise over this value substeps per update)."),
        free_surface: boolean("Free surface (VOF)", "Free surface", false)
            .help("Single-phase free-surface Volume-of-Fluid (VOF) LBM (`omp-lbm` Protocol v3): tracks liquid fill fraction φ and capillary surface tension; wire CFD Liquid Region components to seed the initial liquid. Supports static and moving 6-DOF rigid bodies, wall contact angle, and regular / JONSWAP wave-maker inlets; mutually exclusive with thermal fields, transported species, gas-jet inlets, rotors, flexible FE parts, and immersed-boundary coupling."),
        surface_tension: num("Surface tension σ", "Free surface", "N/m", 0.0728)
            .when("free_surface", &["true"])
            .help("Liquid–gas surface tension σ (water–air at 20 °C ≈ 0.0728 N/m), applied via Laplace curvature pressure Δp = σ·κ on interface cells. Drops and bubbles start at this pressure (2σ/R for a 3D drop, σ/R in 2D, negative around a bubble), so a drop at rest does not ring at the start."),
        contact_angle: num("Wall wetting contact angle θ_w", "Free surface", "deg", 90.0)
            .when("free_surface", &["true"])
            .help("Static equilibrium wetting contact angle θ_w at solid walls (< 90° hydrophilic wetting, 90° neutral, > 90° hydrophobic non-wetting), applied to interface normals adjacent to walls prior to curvature calculation."),
        mhd_b_vec: vec3("Magnetic induction B", "MHD", "T", [0.0; 3])
            .help("Uniform external magnetic flux density B [T] for magnetohydrodynamic Lorentz J×B braking (`MHD`); set together with 'Electrical conductivity σ' > 0."),
        mhd_sigma: num("Electrical conductivity σ (0: off)", "MHD", "S/m", 0.0)
            .help("Fluid electrical conductivity σ [S/m] (e.g. GaInSn ≈ 3.4e6 S/m, 0 disables MHD). Applies semi-implicit Guo–Lorentz force σ(E + u×B)×B inside every LBM step."),
        mhd_e_vec: vec3("Applied electric field E", "MHD", "V/m", [0.0; 3])
            .help("Fixed external electric field E [V/m] added to u×B in the Lorentz force when 'Hartmann wall conductance ratio c_w' < 0."),
        mhd_wall_c: num("Hartmann wall conductance ratio c_w (−1: fixed E)", "MHD", "-", -1.0)
            .help("Relative wall conductance c_w = σ_w t_w / (σ L). Set −1 to use fixed 'Applied electric field E' (0 for short-circuit E = 0); set >= 0 (e.g. 0 for insulated Hartmann channel walls) to apply self-consistent induced electric field −(ū × B)/(1 + c_w)."),
        u_ref: num("Reference speed (0: automatic)", "Numerics", "m/s", 0.0)
            .help("Largest flow speed expected (free stream, rotor tip speeds). Automatic: from U∞, the rotors' top speeds and buoyancy. Sets the LBM time step together with the lattice velocity."),
        u_lat: num("Lattice velocity of the reference speed", "Numerics", "-", 0.1)
            .help("Reference speed in lattice units (LBM Mach number × 0.577). Smaller is more accurate and slower; keep it ≤ 0.15 (compressibility error grows with its square: the drag of a cylinder in a channel at Re = 20 is off by about 5.5 % / 1.5 % / 0.5 % at 0.12 / 0.06 / 0.03 on a fine grid). It also sets the relaxation time τ = 3·ν·Δt/Δx² + 1/2 (in the run log): the bounce-back walls are most accurate near τ ≈ 0.93 and lose accuracy above τ ≈ 1.2 (slow, viscous flows such as creeping flow need a small lattice velocity, down to 0.0001)."),
        t_ramp: num("Startup ramp time (−1: automatic, 0: off)", "Numerics", "s", -1.0)
            .help("The far field, the initial flow ('Start with the free stream'), the speeds of rotors with a prescribed speed, the fan pressure rise of porous / fan zones and the own mass flow of gas inlets (when it does not start from zero) rise smoothly from rest over this time (quintic smooth step) instead of at once; a free stream U∞(t) that starts from zero and inlets fed by a gas network are not ramped. An impulsive start sends a pressure wave of about ρ·c·U (ten times the stagnation pressure and more at lattice Mach numbers) through the box, which the far-field faces reflect for many acoustic transits; the ramp accelerates the whole fluid uniformly, like a wind tunnel that spins up, so the pressure rises without overshoot. Automatic: one acoustic transit of the longest side of the box (√3 × cells × LBM Δt), or, when an axis has the 'Parabolic inlet / pressure outlet' faces, two periods of the lowest acoustic mode of that axis, eight transits (8·√3 × cells along it × LBM Δt, the longest of the rules that apply), at most a tenth of the run; the flow after the ramp is that of the impulsive start, delayed by about half the ramp. A channel with a velocity inlet and a pressure outlet reflects sound at both ends and is a quarter-wave resonator whose lowest acoustic mode has the period 4·L/c_s (four transits): a start that is faster excites it and the flow rings for many periods, and the smooth step of one period still carries about half of the mode's amplitude, two periods a few percent, so the automatic ramp is two periods; the run log gives the rule and the value, and says so when the tenth of the run shortens it (then lengthen the run or average the outputs over a multiple of the period). 0: impulsive start (the model check warns on a channel). A ramp of your own shorter than two periods gets a run-log note on a channel. A fluid that carries its weight on the lattice (free surface, or coupled particles in a box closed along gravity) also starts in hydrostatic equilibrium."),
        revox: int("Re-voxelize moving solids every", "Numerics", 4)
            .help("LBM time steps between two placements of moving bodies and rotors inside a Run Setup step (propeller examples typically use 4). Bodies at rest (unwired, or wired to a body that holds still) are voxelized once, and the force of every body is averaged over every LBM step, so this setting does not change the force of a resting body."),
        precise_walls: boolean("Precise walls (interpolated bounce-back)", "Numerics", true)
            .help("Voxelized solids (bodies, resolved rotor blades) get walls at their true position inside the cell: the link between a fluid cell and a solid cell uses the distance to the exact surface (linear interpolated bounce-back of Bouzidi, Firdaouss and Lallemand, Phys. Fluids 13, 2001; the force on the solid is the momentum of the reflected populations), instead of a wall half-way along every link (voxel staircase, first order). Measured effect: with 20 cells across a cylinder the drag error drops from about 2.8 % to about 1.1 % (second order instead of first). Limits: not available with free surface or the compressible lattice (those keep staircase walls; the log says so), not for immersed-boundary objects (their markers are the wall), and thermal walls stay staircase for temperature. Needs a current omp-lbm helper (several GPUs only with the newest). Per object, 'Wall' of a body or rotor can switch it back to the staircase; with this off every object is a staircase and the model check warns."),
        regime_blend: boolean("Smooth speed-regime transition", "Numerics", true)
            .help("Stabilizes the changes of the flow solver with speed: a 2D lattice whose relaxation time comes close to 1/2 (τ − 1/2 < 0.005, high cell Reynolds number) switches the subgrid (Smagorinsky–Lilly) model on, as the 3D lattice always has it: a numerical stabilizer, not a turbulence model. The run log also states the speed regime (incompressible below Ma 0.30, compressible above, the reference Mach number and which object sets it) and warns when the reference Mach number is within ±0.03 of a switch (0.30 and 1.20), where a small change of the speed changes the solver. Per object, 'Sets the speed regime' can leave a fast object out of the Mach number that selects the regime. Off: the solver switches abruptly at Ma 0.30 and 2D lattices near τ = 1/2 are not stabilized (model check warning)."),
        subgrid: choice("Subgrid model", "Numerics", SUBGRID_MODES, SUBGRID_MODES[0])
            .help("Smagorinsky–Lilly subgrid viscosity of the incompressible lattice (an eddy viscosity from the local strain rate; for turbulence and as a stabilizer). Automatic: 2D as before (only the stabilizer of 'Smooth speed-regime transition' when τ − 1/2 < 0.005); 3D off when the cell Reynolds number U_ref·Δx/ν (= 3·u_lat/(τ − 1/2)) is at most 10, where the flow is resolved and the model only adds numerical viscosity (about −0.4 % in the Strouhal number and +0.5 % in the drag of a Re = 100 cylinder at 16 cells per diameter), on otherwise. Free surface, heat transfer, compressible flow and non-Newtonian fluids keep it on. On / Off force it; Off on a lattice with τ − 1/2 < 0.005 is unstable (model check warning). The run log states the choice and the cell Reynolds number."),
        refine: boolean("Grid refinement (factor-two boxes)", "Numerics", true)
            .help("Boxes of the lattice run at half the cell size and half the time step (levels of omp-lbm, coupled to the lattice around them, second order): small objects and probes that ask for it get a box, the rest of the domain keeps its cells. An object gets a box when it spans fewer cells than 'Refinement target' (or its own 'Refinement' says Refine). One box per lattice: several boxes are merged into their bounding box, and it is grown to hold any further solid it would cut. A box keeps 4 cells from a closed domain face. Objects stand inside a box with an omp-lbm that holds objects on its levels, and moving or turning solids move there too (an older omp-lbm refines around probes only and keeps moving solids out): a box that is asked for by one object alone follows it when that object moves (omp-lbm with moving levels: the box shifts by whole cells with the object, sized for the object turning only, and the run log says so; the object must be the only one in the box and within 3 cells of nothing else, the box cannot cross a periodic face or come within 4 cells of a closed one, and the following stops once, with a warning, where one of those rules breaks). Otherwise (another object in the box, a probe or a second object that asks, an older omp-lbm, or an explicit 'Refinement travel' of the object) the box stays where it is and holds the volume the object sweeps, sized by the object's 'Refinement travel'; an object that comes within 3 cells of a face of the box then switches the refinement off with a warning in the run log. The box runs through the startup ramp with the current omp-lbm; an older one refines only with 'Startup ramp time' 0 and no body force. No refinement with heat transfer, free surface, compressible flow, transported species, immersed boundaries, particles, porous / fan zones, gas jet inlets, non-Newtonian fluids, magnetohydrodynamics, frozen flow, flexible structures, or several sub-domains; the run log says why a box was not sent. Off: no box and the model check warns."),
        refine_target: num("Refinement target (cells across an object)", "Numerics", "cells", 40.0)
            .when("refine", &["true"])
            .help("An object whose smallest extent has fewer base-lattice cells than this gets a box (a rotor: its diameter). A probe never asks by itself."),
        refine_margin: num("Refinement box margin (object sizes)", "Numerics", "-", 0.5)
            .when("refine", &["true"])
            .help("Margin of a box around its object in object sizes (at least 4 base cells: the 3 cells of plain fluid the helper keeps around a box and one cell for the voxel footprint of the object); the box of a probe set to Refine is a cube with half-width margin × target / 2 cells (at least 4). Zero or more."),
        refine_budget: num("Refinement budget (fine cells / base cells)", "Numerics", "-", 2.0)
            .when("refine", &["true"])
            .help("Largest number of fine cells (2^D per refined base cell) as a multiple of the base lattice cells. When the merged box needs more, the box of the largest object is dropped first, with a log line. 0 allows no box at all (every box is dropped). Zero or more."),
        probe_sampling: choice("Probe sampling", "Numerics", PROBE_SAMPLING, PROBE_SAMPLING[0])
            .help("Interpolated: a flow probe interpolates linearly between the centres of the 4 (2D) or 8 (3D) cells around it (second order in the cell size, wall-aware; at a cell centre it returns that cell). Nearest cell: the value of the cell that contains the probe (first order; the behaviour of older omp-lbm, which are used as they are). It applies to every sample the lattice gives the model: probes, the approach flow of heat transfer correlations, actuator-disk rings, inlet back pressure and particle drag. A probe within half a cell of a free-slip face reads zero-gradient values there (its normal velocity is not mirrored to zero)."),
        precision: choice("Precision", "Numerics", PRECISIONS, PRECISIONS[0])
            .help("Distribution-function storage precision (`omp-lbm`): Automatic uses FP32 in 2D and FP16S (16-bit shifted) in 3D; FP32 avoids half-precision dynamic range limits at twice the DDF memory."),
        device: int("Compute device (−1: fastest)", "Numerics", -1)
            .help("Device id as listed in the run log (omp-cli cfd-devices). −1 picks the fastest GPU (preferring CUDA when present, else wgpu)."),
        devices: text("Devices (comma-separated ids, empty: single 'device')", "Numerics", "")
            .help("Optional comma-separated device ids for multi-GPU or intra-GPU sub-domain decomposition (`omp-lbm`, e.g. '0,1' or '0,0'); overrides 'device' when non-empty. All ids must belong to the same compute runtime."),
        device_weights: text("Device weights (comma-separated, empty: auto)", "Numerics", "")
            .help("Optional relative throughput weights for multi-GPU sub-domain splitting (`omp-lbm`): leave empty or set 'auto' to estimate weights automatically (uniform for identical GPUs), set 'uniform' for equal slabs, or give comma-separated positive numbers matching 'Devices' (e.g. '4,1' or '0.85,0.15')."),
        ibm_iters: int("Immersed boundary forcing passes", "Coupling", 2)
            .help("Forcing passes per LBM step of the detailed coupling (multi-direct forcing, 1–8): every pass corrects the marker forces with the velocity the previous pass left, so the wall velocity is met more closely (less slip through the diffuse wall) at the cost of more marker work."),
        ibm_probe: num("Pressure / wall-model probe distance", "Coupling", "cells", 2.0)
            .help("Distance from the surface at which the detailed coupling samples the surface pressure and the wall-model velocity, outside the diffuse forcing band of about one cell (0.5–8 cells)."),
        fsi_iter: int("Coupling iterations (strong coupling)", "Coupling", 1)
            .help("1: staggered coupling (one lattice call and one Chrono step per Run Setup step; unstable for structures lighter than the fluid they move, the run log warns). > 1: strong coupling, up to this many sub-iterations per step: the lattice and Chrono are saved at the start of the step and both are repeated with corrected interface velocities (Aitken relaxation for rigid bodies, IQN-ILS for FE parts) until the velocities the fluid saw and those the structure reached agree to 'Coupling tolerance'. Stable for any mass ratio; typically 2–4 sub-iterations, each the cost of a staggered step. The sub-iterations run every CFD domain of the model together: the largest value of the domains applies to all of them, and so do the limits. Needs one more copy of the lattice on the compute device; not with inlets, transported species, a passive temperature, reactions, rotors, heat transfer of bodies, a box that follows a body, the simplified coupling of bodies and FE parts (use the detailed coupling) or contacts (first version). 4–8 is a good limit."),
        fsi_tol: num("Coupling tolerance", "Coupling", "-", 1e-3)
            .help("Strong coupling: relative residual of the interface velocities at which the sub-iterations stop (‖u_structure − u_fluid‖ against the structure's speed plus 1 % of the reference speed). A step that reaches 'Coupling iterations' first is accepted with a warning."),
        fsi: choice("Fluid–structure coupling", "Coupling", FSI_MODES, FSI_MODES[0])
            .help("Switches every body and rotor of the domain at once between the simplified coupling (voxelized rigid shapes with resultant loads; rotors keep their model, immersed-boundary rotors become actuator disks) and the detailed one (immersed boundary markers on the surfaces with element-wise loads; rotors get immersed-boundary blades), or leaves the choice to each object. Use it to compare both on the same model, e.g. as a case parameter."),
        frame_px: int("Field frame resolution", "Output", 320)
            .help("Longest side of the stored full-resolution field plane in pixels (box-filtered from the lattice). 2D: the whole lattice. 3D: one plane through the box center, normal to its thinnest side; the result views choose and move planes freely from the volume output below."),
        vol_cells: int("Volume output (blocks, 0: off)", "Output", 50000)
            .when("dim", &DIMS[1..])
            .help("Number of blocks the whole box is box-filtered to for every result frame: velocity, pressure, temperature and solids of the entire volume. The CFD result view cuts its field plane (orientation and position chosen in the view) from it, and the 3D animation draws slices anywhere, isosurfaces, point clouds, streamlines, arrows and tracer particles. About 0.7 MB per frame in memory at 50 000 blocks (a plane then has about 37 blocks across in a cube); more blocks give sharper planes at a proportional memory cost; 0 stores only the full-resolution output plane."),
        record_stats: boolean("Record time-averaged flow statistics (u_mean, u_rms, ν_eff)", "Output", true)
            .help("Record running Welford time-averaged mean speed |<u>|, turbulent velocity fluctuation RMS u_rms, and effective viscosity ν_eff (molecular + Smagorinsky–Lilly SGS / Carreau–Yasuda) on stored field frames and volumes. Enabled by default so all flow field variables are available in the CFD and 3D viewers."),
        record_vorticity: boolean("Record vorticity magnitude |ω|", "Output", true)
            .help("Record vorticity magnitude |ω| = |∇ × u| [1/s] on stored 2D field planes and 3D volumes. Enabled by default so vorticity fields are available in the CFD and 3D viewers."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_body`.
    pub struct CfdBodyParams {
        source: choice("Geometry from", "Geometry", BODY_SOURCES, BODY_SOURCES[0])
            .help("Wired body: uses the Geometry Asset (or visual shape) of the rigid body wired to 'body', or the wetted surface of a wired FE part. Geometry asset: uses this component's bound Geometry Asset (2D cross-section/polygon in 2D domains, 3D surface mesh in 3D domains; moves with 'body' if wired, or fixed in the flow if unwired). Porous / fan blockage: applies Darcy–Forchheimer flow resistance and optional axial fan pressure-rise curve inside an axis-aligned volume."),
        porous_center: vec3("Box center", "Porous / fan", "m", [0.0; 3])
            .when("source", &BODY_SOURCES[2..3])
            .help("Center coordinates (x, y, z) of the axis-aligned porous / fan blockage box in world coordinates."),
        porous_size: vec3("Box size", "Porous / fan", "m", [0.2, 0.2, 0.2])
            .when("source", &BODY_SOURCES[2..3])
            .help("Full extents (Lx, Ly, Lz) of the axis-aligned porous / fan blockage box."),
        porous_k: num("Permeability K (0: off)", "Porous / fan", "m²", 1e-6)
            .when("source", &BODY_SOURCES[2..3])
            .help("Darcy permeability K [m²] (−ν/K · u acceleration drag); set 0 to disable linear Darcy drag (e.g. for a pure fan blockage)."),
        forchheimer_c2: num("Forchheimer inertial coefficient C₂", "Porous / fan", "1/m", 0.0)
            .when("source", &BODY_SOURCES[2..3])
            .help("Quadratic Forchheimer inertial drag coefficient C₂ [1/m] (−C₂ · |u|·u acceleration drag)."),
        fan_dp0: num("Fan zero-flow pressure rise Δp₀", "Porous / fan", "Pa", 0.0)
            .when("source", &BODY_SOURCES[2..3])
            .help("Axial fan zero-flow pressure rise Δp₀ [Pa] distributed over the box thickness along fan_dir (+Δp₀/(ρ·L_fan)·f̂)."),
        fan_dir: vec3("Fan thrust direction", "Porous / fan", "-", [1.0, 0.0, 0.0])
            .when("source", &BODY_SOURCES[2..3])
            .help("Direction vector of the axial fan pressure jump."),
        fan_slope: num("Fan quadratic pressure drop k_fan", "Porous / fan", "Pa·s²/m²", 0.0)
            .when("source", &BODY_SOURCES[2..3])
            .help("Fan curve quadratic loss Δp(u) = Δp₀ − k_fan·u_n·|u_n| [Pa] applied over the box thickness along fan_dir."),
        coupling: choice("Fluid–structure coupling", "Coupling", COUPLINGS, COUPLINGS[0])
            .help("Simplified: the shape is voxelized as a rigid solid moving with the body (an FE part: with the best-fit rigid motion of its nodes), the fluid force and torque come from the momentum exchange on the solid cells and act as a resultant (an FE part: spread over its nodes like on a rigid body). Detailed: immersed boundary markers on every surface element (spacing below) follow the body or the deformed FE surface with their own velocities; the fluid gets a direct-forcing force at each marker and the opposite force goes to the element's nodes, so an FE part sees the element-wise pressure and shear (bending, twist, flutter, aeroelastic deflection). Detailed also works for rigid bodies (smoother loads than the voxel staircase) and for thin shells and blades that are thinner than a cell. Accuracy of the simplified coupling on moving bodies: every re-voxelization moves the staircase by a fraction of a cell and its forces jump from step to step (only their mean is meaningful; the re-placements conserve the mass and the momentum of fluid and body); the mean drag of a cylinder moving through still fluid comes out ≈ 2 % low with 16 cells across (Re = 40, 'Re-voxelize moving solids every' 1 … 8: −1.5 … −2.4 %, about half of that with half the lattice velocity); the detailed coupling gives ≈ +3 % there. The domain's 'Fluid–structure coupling' can override this."),
        spacing: num("Marker spacing (cells)", "Coupling", "-", 0.7)
            .when("coupling", &["Detailed (element-wise immersed boundary)"])
            .help("Distance of the immersed boundary markers in lattice cells (0.5–1; the elements are subdivided to it). Smaller: more markers, a tighter wall."),
        wall_model: boolean("Log-law wall model (high Reynolds numbers)", "Coupling", false)
            .when("coupling", &["Detailed (element-wise immersed boundary)"])
            .help("Where the first cells are outside the viscous sublayer (y+ > 11 at the probe), the markers impose the log-law slip velocity instead of no-slip, so the wall shear of an under-resolved turbulent boundary layer comes out of the log law (κ = 0.41, B = 5.2). Closed surfaces only (not shells)."),
        vof_loads: boolean("VOF wall pressure → FE loads", "Coupling", false)
            .when("source", &BODY_SOURCES[..1])
            .help("FE solid wired to 'body' in a free-surface (VOF) domain with the simplified coupling: the nodal loads come from the wall pressure the lattice has at the part's surface (probes 1.5 cells off every surface face, moving least-squares plane fit to the facets, consistent −p·n·dA nodal forces, dry samples = gas at gauge zero) instead of the resultant spread over the nodes, so a sloshing or impacting liquid loads the elements where it really presses. The pressure includes the hydrostatic head: the buoyancy of the displaced fluid is not added. Shear is not included; the channels 'force' stay the lattice momentum exchange."),
        loads: boolean("Apply the fluid loads to the body", "Coupling", true)
            .help("Apply the computed fluid force and torque (plus buoyancy if Gravity is on) to the wired Chrono body or FE part; switch off for one-way fluid monitoring."),
        gravity: boolean("Gravity (buoyancy, natural convection)", "Coupling", true)
            .help("Gravity acts on the fluid around this body (needs 'Gravity' on in the domain): the buoyancy of the displaced fluid is added to the loads on the body or FE part (channels 'buoyancy x, y, z'; the force, drag and lift channels stay the flow forces), and the correlation heat transfer has its natural convection part. Switch it off for walls, ducts and other solids that are not surrounded by the fluid. The body's own weight is not affected."),
        relax: num("Load relaxation", "Coupling", "-", 1.0)
            .help("Fraction of the new fluid loads applied at each exchange (the rest: the previous loads). 1 = no relaxation (recommended). Light structures in a dense fluid (water) make the staggered coupling unstable (added-mass effect): the run log estimates the added mass and says when; use the domain's 'Coupling iterations' (strong coupling) for them. Relaxation is no cure on the lattice: it holds only below 2/(1 + k₀/m) (k₀ the added mass the lattice delivers within one exchange), lags the loads and excites the box's acoustic modes. Not used with strong coupling."),
        u_max: num("Highest surface speed expected", "Coupling", "m/s", 0.0)
            .help("Fastest speed of the body's surface relative to the box (spinning FE blades: tip speed). It raises the domain's automatic reference speed (0: not considered)."),
        sets_regime: boolean("Sets the speed regime", "Coupling", true)
            .help("The highest surface speed above enters the reference Mach number that selects the flow solver of the domain (incompressible below Ma 0.30, compressible above). Off: this body's speed does not enter that Mach number (a slow bulk flow with one fast part keeps its solver), but it still sets the lattice velocity and time step as before; the run warns when the body's own Mach number exceeds 0.30 while it is left out. Needs 'Reference speed' automatic and the domain's 'Smooth speed-regime transition' on."),
        wall: choice("Wall", "Coupling", WALL_MODES, WALL_MODES[0])
            .when("coupling", &COUPLINGS[..1])
            .when("source", &BODY_SOURCES[..2])
            .help("Wall of the voxelized shape: 'Domain setting' follows the domain's 'Precise walls' (on: interpolated bounce-back, the wall at its true position inside the cell, second order), 'Precise (interpolated)' asks for it even if the domain were set otherwise (the domain switch off wins and the run warns), 'Voxel staircase' keeps this object's wall half-way along the cell links (first order, exact mass). Not used by the detailed coupling (the immersed boundary markers are the wall)."),
        refine: choice("Refinement", "Numerics", REFINE_MODES, REFINE_MODES[0])
            .help("Grid refinement box around this body (voxelized shape): 'Domain setting' follows the domain's 'Grid refinement' (a box when the body spans fewer cells than the target), 'Refine' asks for a box, 'No refinement' never. The domain switch off wins. A body that follows a body which is not fixed in space moves and turns inside its box with the current omp-lbm: the box holds the sphere (2D: circle) it can turn in about its origin. Where it is the only object in its box and its 'Refinement travel' is automatic, the box follows it as it translates; otherwise the box also holds 'Refinement travel' in every direction. Not used by the detailed coupling or porous blockages."),
        refine_travel: num("Refinement travel (−1: automatic)", "Numerics", "m", -1.0)
            .when("refine", &REFINE_MODES[..2])
            .help("Distance this body may move from its start position inside a fixed refinement box. −1 (automatic): the box follows the body when it is the only object in it (it shifts by whole cells with the body, so it needs no room for the path), otherwise one characteristic length of the body (the diameter of the sphere about its origin that holds the shape) in a fixed box, none for a body that stands still (wired to a fixed body or to none). A value of zero or more switches the following off for this body: the box stays where it is and is sized to hold the whole path with the margin of the domain's 'Refinement box margin'. An object that comes within 3 base cells of a face of a fixed box switches the grid refinement of the whole domain off; the run log then warns at that time and names the object, so give the travel generously (a larger box costs fine cells: the domain's 'Refinement budget'). Zero or more, or −1."),
        a_ref: num("Reference area for C_d, C_l (0: frontal)", "Coupling", "m²", 0.0)
            .help("2D: reference length (per unit depth)."),
        heat: choice("Heat transfer", "Thermal", HEAT_MODES, HEAT_MODES[0])
            .help("Correlation: h from Ranz–Marshall (sphere), Churchill–Bernstein (cylinder) or the flat-plate laws with the approach speed of the flow (sampled upstream of the body along the local flow direction, one characteristic length off; points inside other objects or at the box faces are skipped), at least natural convection (Churchill–Chu, with 'Gravity' on). The heat that leaves the thermal node enters the fluid next to the body (its temperature field: 'Heat transfer and buoyancy' or 'Passive temperature field' of the domain; without either it goes to the free stream at the fluid temperature). Resolved: the fluid cells next to the body are held at the wall temperature (ramped over each Run Setup step towards the node temperature predicted for its end) and the heat flow is the energy they give the fluid in every LBM step (conduction and advection, the exact energy balance of the lattice; needs heat transfer in the domain and a fine lattice). A wired thermal node gets that energy with an implicit correction (a coupling conductance from the wall layer and the transient conduction into the fluid) and pays the difference in the next step, so the coupling stays stable for any node capacity and conserves the heat ('coupling energy pending': what is still in transit)."),
        t_wall("T_wall"): func("Wall temperature (heat interface open)", "Thermal", "t [s]", "K", FnSpec::Const { v: 330.0 })
            .when("heat", &["Forced convection correlation (local flow speed)", "Resolved (LBM temperature field)"])
            .help("Prescribed wall temperature over time used when the 'heat' interface is left unwired."),
        l_char: num("Characteristic length (0: automatic)", "Thermal", "m", 0.0)
            .when("heat", &["Forced convection correlation (local flow speed)"])
            .help("Diameter of a sphere / cylinder, length along the flow of other shapes."),
        area: num("Heat transfer area (0: surface)", "Thermal", "m²", 0.0)
            .when("heat", &["Forced convection correlation (local flow speed)"])
            .help("Wetted heat-transfer surface area used in the forced-convection correlation (0 uses the surface area of the body geometry)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_rotor`.
    pub struct CfdRotorParams {
        model: choice("Rotor model", "Geometry", ROTOR_MODELS, ROTOR_MODELS[0])
            .help("Actuator disk: the blades are not drawn into the lattice; every annulus of the disk gets the thrust and swirl force of blade element theory (NACA 00xx polar with stall, Prandtl tip loss) from the axial and swirl velocity the lattice has at the disk, and the fluid gets the opposite force. Accurate for thrust, torque and the slipstream on coarse lattices. Resolved blades: the propeller mesh (or custom bound Geometry Asset) is voxelized and moved every few LBM steps; the loads come from the momentum exchange on the staircase blades, which needs a very fine lattice to be meaningful: ≥ 100 cells across the diameter and ≥ 10 across the blade chord (with 30 across the diameter the torque of the propeller example came out 20 times the blade-element value; the model check warns below these numbers). Immersed boundary: markers on the blade surfaces turn with the rotor every LBM step and force the fluid to the blade velocity (no staircase, no thickening of thin blades); thrust and torque are the sum of the marker forces. For flexible blades build them as FE parts on a hub body and use CFD Immersed Bodies with the detailed coupling."),
        blades: int("Number of blades", "Geometry", 2)
            .help("Number of equally spaced blades on the rotor (sets blade solidity and blade-passing frequency B·n)."),
        diameter: num("Diameter", "Geometry", "m", 0.254)
            .help("Outer tip-to-tip diameter D = 2·R of the rotor disk."),
        pitch: num("Geometric pitch", "Geometry", "m", 0.114)
            .help("Advance per revolution of the blade's chord line: blade angle β(r) = atan(pitch / (2πr)). A 10×4.5 in propeller: 0.254 m × 0.114 m."),
        hub: num("Hub diameter", "Geometry", "m", 0.03)
            .help("Diameter of the central non-lifting hub region (blade elements span from hub/2 to D/2)."),
        chord_root: num("Root chord", "Geometry", "m", 0.025)
            .help("Blade chord length at the hub root (tapers linearly to the tip chord)."),
        chord_tip: num("Tip chord", "Geometry", "m", 0.012)
            .help("Blade chord length at the blade tip (tapers linearly from the root chord)."),
        tc: num("Thickness / chord", "Geometry", "-", 0.1)
            .help("Maximum airfoil thickness-to-chord ratio t/c of the symmetric NACA 00xx blade sections (sets blade volume for thickness noise and resolved-blade geometry)."),
        sense: choice("Rotation", "Geometry", SENSES, SENSES[0])
            .help("Direction of rotation (seen from behind, looking along the thrust) in which the blades produce thrust. A positive shaft speed turns the rotor this way."),
        pos: vec3("Position", "Placement", "m", [0.0; 3])
            .help("Rotor center: world position, or offset in the mount body frame."),
        axis: vec3("Thrust axis", "Placement", "-", [0.0, 0.0, 1.0])
            .help("Direction of the thrust (world, or mount body frame)."),
        rpm: func("Speed (shaft interface open)", "Drive", "t [s]", "rpm", FnSpec::Const { v: 5000.0 })
            .help("Prescribed rotor rotational speed over time when the 'shaft' interface is unwired (positive follows the configured Rotation sense)."),
        spacing: num("Marker spacing (cells)", "Geometry", "-", 0.7)
            .when("model", &["Resolved blades (immersed boundary, element-wise loads)"])
            .help("Distance of the immersed boundary markers on the blade surfaces in lattice cells."),
        wall_model: boolean("Log-law wall model (high Reynolds numbers)", "Geometry", false)
            .when("model", &["Resolved blades (immersed boundary, element-wise loads)"])
            .help("Log-law slip velocity at the blade markers where the first cells are outside the viscous sublayer (see CFD Immersed Body)."),
        rpm_max: num("Top speed expected", "Drive", "rpm", 8000.0)
            .help("Sets the LBM time step (resolved blades: the blade tip speed; actuator disk: the slipstream speed); keep it above the highest speed reached."),
        sets_regime: boolean("Sets the speed regime", "Drive", true)
            .help("The tip speed (blade tip speed with the axial inflow for resolved and immersed-boundary blades, slipstream speed for the actuator disk) enters the reference Mach number that selects the flow solver of the domain. Off: it does not (the lattice velocity and time step still follow it); the run warns when the rotor's own tip Mach number exceeds 0.30 while it is left out. Needs 'Reference speed' automatic and the domain's 'Smooth speed-regime transition' on."),
        wall: choice("Wall", "Geometry", WALL_MODES, WALL_MODES[0])
            .when("model", &ROTOR_MODELS[1..2])
            .help("Wall of the voxelized blades: 'Domain setting' follows the domain's 'Precise walls' (on: interpolated bounce-back, second order), 'Precise (interpolated)' asks for it (the domain switch off wins and the run warns), 'Voxel staircase' keeps this rotor's blades with half-way walls (first order). Actuator disks and immersed-boundary blades do not use it."),
        refine: choice("Refinement", "Numerics", REFINE_MODES, REFINE_MODES[0])
            .help("Grid refinement box around the rotor (size: the diameter): 'Domain setting' follows the domain's 'Grid refinement', 'Refine' asks for a box, 'No refinement' never. With the current omp-lbm the blades turn inside the box: the box holds the disk they turn in (the blades' reach from the shaft and their extent along it), and, where the rotor is the only object in its box on a mount that moves and its 'Refinement travel' is automatic, the box follows it as the mount translates; otherwise 'Refinement travel' in every direction. An older omp-lbm refines no turning rotor (the run log says so). A rotor that does not turn on a fixed mount is a static object."),
        refine_travel: num("Refinement travel (−1: automatic)", "Numerics", "m", -1.0)
            .when("refine", &REFINE_MODES[..2])
            .help("Distance the rotor hub may move from its start position inside a fixed refinement box. −1 (automatic): the box follows the rotor when it is the only object in it and the mount is a body that is not fixed in space (it shifts by whole cells with the mount, so it needs no room for the path), otherwise one rotor diameter in a fixed box; none for a rotor on a fixed mount or on no body, which turns about its shaft only. A value of zero or more switches the following off for this rotor: the box stays where it is and is sized to hold the whole path with the margin of the domain's 'Refinement box margin' (the sphere about the mount body's reference point that contains the rotor, plus the travel). An object that comes within 3 base cells of a face of a fixed box switches the grid refinement of the whole domain off; the run log then warns at that time and names the object, so give the travel generously (a larger box costs fine cells: the domain's 'Refinement budget'). Zero or more, or −1."),
        mic_dist: num("Microphone distance", "Noise", "m", 1.5)
            .help("Observer of the tonal rotor noise, at this distance from the hub (the rotor center, which for a rotor wired to a mount body is the body position plus the offset 'Position') in the plane of the thrust axis and the horizontal normal to it, on the side of (vertical z) × (thrust axis), e.g. +y for a thrust axis along +x: steady loading and thickness noise at the blade passing harmonics from the Ffowcs Williams–Hawkings equation with compact blade elements (actuator disk: one per annulus with its blade element loads; other models: thrust and torque at 0.8 R), near field included."),
        mic_angle: num("Microphone angle from the thrust axis", "Noise", "deg", 100.0)
            .help("0°: on the thrust axis ahead of the rotor (steady loads radiate no tones there), 90°: in the rotor plane, 180°: in the slipstream."),
        floor: boolean("Rigid floor (ground reflection)", "Noise", false)
            .help("A rigid horizontal plane: the microphone hears the rotor and its mirror image (the flow does not see it; model a floor in the CFD box with its faces or a body)."),
        floor_z: num("Floor height (world z)", "Noise", "m", -1.0)
            .when("floor", &["true"])
            .help("World z elevation of the rigid reflecting ground plane used for the mirror-image rotor noise contribution."),
        harmonics: int("Blade passing harmonics", "Noise", 4)
            .help("Number of blade-passing frequency harmonics (1·BPF … m·BPF) summed in the tonal Ffowcs Williams–Hawkings noise calculation."),
        c0: num("Speed of sound", "Noise", "m/s", 343.0)
            .help("Ambient speed of sound used for retarded-time propagation in the tonal rotor noise calculation (air at 20 °C ≈ 343 m/s)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_inlet`.
    pub struct CfdInletParams {
        mode: choice("Inlet mode", "Main", INLET_MODES, INLET_MODES[0])
            .help("Gas jet: feeds gas mass flow, enthalpy and species into source cells behind a face opening. Wave maker: prescribes time-varying VOF free-surface elevation and Airy / JONSWAP orbital velocity on a face of a free-surface domain."),
        depth: int("Source layers (cells)", "Geometry", 2)
            .when("mode", &INLET_MODES[0..1])
            .help("Cell layers behind the opening that receive the gas (1–4): the mass enters spread over them, so the density bump of the source stays small."),
        momentum: boolean("Jet momentum", "Flow", true)
            .when("mode", &INLET_MODES[0..1])
            .help("The gas enters with the momentum ṁ·u of the jet (along the inward normal of the face); off: at rest (a diffuse source)."),
        sets_regime: boolean("Sets the speed regime", "Flow", true)
            .when("mode", &INLET_MODES[0..1])
            .help("The jet speed ṁ/(ρ·A) of this inlet (only with its own mass flow, not when the gas network feeds it) enters the reference Mach number that selects the flow solver of the domain. Off: it does not (the lattice velocity and time step still follow it); the run warns when the jet's own Mach number exceeds 0.30 while it is left out. Needs 'Reference speed' automatic and the domain's 'Smooth speed-regime transition' on."),
        flow: func("Mass flow (gas interface open)", "Flow", "t [s]", "kg/s", FnSpec::Const { v: 1e-3 })
            .when("mode", &INLET_MODES[0..1])
            .help("Prescribed gas mass flow rate entering the domain over time when the 'gas' interface is unwired."),
        t("T"): func("Temperature (gas interface open)", "Flow", "t [s]", "K", FnSpec::Const { v: 600.0 })
            .when("mode", &INLET_MODES[0..1])
            .help("Prescribed gas inlet temperature over time when the 'gas' and 'liquid' interfaces are unwired."),
        p_amb: num("Ambient pressure (liquid / standalone)", "Flow", "Pa", 101_325.0)
            .when("mode", &INLET_MODES[0..1])
            .help("Reference ambient pressure [Pa abs] added to the CFD gauge pressure when feeding back-pressure to a wired 'liquid' network interface."),
        x_in: text("Composition, mole fractions (gas interface open)", "Flow", "")
            .when("mode", &INLET_MODES[0..1])
            .help("e.g. 'CO2:0.05, H2O:0.1, O2:0.1, N2:0.75'; empty: the ambient composition of the domain."),
        wave_amp: num("Wave amplitude a", "Wave maker", "m", 0.05)
            .when("mode", &INLET_MODES[1..2])
            .help("Wave amplitude H/2 [m] (regular monochromatic Airy wave) or JONSWAP characteristic amplitude."),
        wave_period: num("Wave period T", "Wave maker", "s", 1.5)
            .when("mode", &INLET_MODES[1..2])
            .help("Wave period T [s] (regular wave) or JONSWAP peak spectral period T_p [s]."),
        wave_depth: num("Water depth d (0: from initial fill)", "Wave maker", "m", 0.0)
            .when("mode", &INLET_MODES[1..2])
            .help("Still-water depth [m] used for Airy dispersion ω² = g·k·tanh(k·d); 0 infers still-water depth from the initial VOF liquid fill along the wave face."),
        jonswap_gamma: num("JONSWAP peak factor γ (0: regular)", "Wave maker", "-", 0.0)
            .when("mode", &INLET_MODES[1..2])
            .help("0 (or 1 component): monochromatic regular Airy wave. > 0 with Spectral components > 1: irregular JONSWAP sea spectrum (typical γ = 3.3)."),
        wave_components: int("Spectral components", "Wave maker", 1)
            .when("mode", &INLET_MODES[1..2])
            .help("Number of superimposed Airy wave components for JONSWAP spectra (1 = regular monochromatic wave, up to 256)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_probe`.
    pub struct CfdProbeParams {
        pos: vec3("Position", "Main", "m", [0.5, 0.0, 0.0])
            .help("World position (moves with the box when the domain follows a body)."),
        mode: choice("Probe mode", "Main", PROBE_MODES, PROBE_MODES[0])
            .help("Point probe: samples the lattice cell at 'Position'. FW-H surface: a spherical permeable Ffowcs Williams–Hawkings surface of 'Surface radius' around 'Position' records p', ρ' and u on its quadrature panels every exchange and propagates them to the observers (Farassat formulation 1A, quiescent medium; channels p' at observer i, OASPL at observer i). 3D domains only; the surface must enclose every source and no solid."),
        tau: num("Mean-pressure time constant", "Main", "s", 0.02)
            .help("The sound pressure is the pressure minus its running mean over this time (FW-H surface: the running means of p', Uₙ and L of every panel are removed, so the steady and hydrostatic loading do not radiate; choose it at least 5 periods of the lowest frequency of interest, otherwise the filter takes a part of the signal)."),
        fwh_radius: num("Surface radius", "FW-H", "m", 0.1)
            .when("mode", &PROBE_MODES[1..])
            .help("Radius of the spherical integration surface around 'Position'. It must lie inside the box (at least 3 cells from the faces), outside every body and enclose the noise sources and the nonlinear flow."),
        fwh_panels: int("Panels along the meridian", "FW-H", 8)
            .when("mode", &PROBE_MODES[1..])
            .help("Gauss–Legendre panels from pole to pole; twice as many around the axis (8 → 128 panels). More panels resolve higher frequencies on the surface (wavelength ≳ 4 panel widths)."),
        fwh_observers: text("Observers (x, y, z; ...)", "FW-H", "")
            .when("mode", &PROBE_MODES[1..])
            .help("World positions in metres of the observers, triplets separated by semicolons, e.g. '2, 0, 0; 0, 2, 0'. Every observer must lie outside the surface. At most 16."),
        fwh_c0: num("Speed of sound (0: lattice)", "FW-H", "m/s", 0.0)
            .when("mode", &PROBE_MODES[1..])
            .help("Sound speed of the propagation to the observers. 0: the lattice sound speed of the domain (Δx/Δt/√3), which is the speed the lattice waves of the near field really travel with (use it for acoustics resolved by the lattice). A physical value (343 m/s for air) is the choice for hydrodynamic (incompressible) near-field sources of a low-Mach flow, whose p' is meaningful but whose lattice acoustics is not; ρ' = p'/c₀² then."),
        refine: choice("Refinement", "Main", REFINE_MODES, REFINE_MODES[0])
            .when("mode", &PROBE_MODES[0..1])
            .help("'Domain setting' (no box) or 'Refine': a refinement box around the probe point, a cube with half-width margin × target / 2 base cells (domain 'Refinement box margin' and 'Refinement target', at least 4 cells), so the point is sampled on cells of half the size. Needs the domain's 'Grid refinement' on."),
        ref_probe: text("Reference probe (name)", "Main", "")
            .help("Name of another CFD Flow Probe of the same domain: adds the channels 'pressure difference' (this probe minus the reference, including the hydrostatic part ρ·g·Δx that the lattice leaves out, e.g. the pressure drop of a channel or a filter) and, with heat transfer on, 'temperature difference'. Empty: none."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_liquid`.
    pub struct CfdLiquidParams {
        source: choice("Region shape", "Geometry", LIQUID_SOURCES, LIQUID_SOURCES[0]),
        center: vec3("Center", "Geometry", "m", [0.0; 3])
            .when("source", &LIQUID_SOURCES[..2]),
        size: vec3("Size", "Geometry", "m", [0.5, 0.5, 0.5])
            .when("source", &LIQUID_SOURCES[..1]),
        radius: num("Radius", "Geometry", "m", 0.1)
            .when("source", &LIQUID_SOURCES[1..2]),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `cfd_particles`.
    pub struct CfdParticlesParams {
        mode: choice("Coupling mode", "Particles", PARTICLE_MODES, PARTICLE_MODES[0]),
        count: int("Particle count", "Particles", 200),
        rho_p: num("Particle density ρ_p", "Particles", "kg/m³", 2500.0),
        diameter: num("Particle diameter d", "Particles", "m", 1e-3),
        v0: vec3("Initial velocity", "Particles", "m/s", [0.0; 3]),
        restitution: num("Wall restitution e", "Particles", "-", 0.8),
        seed: int("Random seed", "Particles", 1),
        region: choice("Seed region", "Geometry", PARTICLE_REGIONS, PARTICLE_REGIONS[0]),
        center: vec3("Center", "Geometry", "m", [0.0; 3])
            .when("region", &PARTICLE_REGIONS[..2]),
        size: vec3("Size", "Geometry", "m", [0.2, 0.2, 0.2])
            .when("region", &PARTICLE_REGIONS[..1]),
        stride: int("Output decimation stride", "Output", 1),
        evaporation: choice("Evaporation", "Droplets", EVAP_MODES, EVAP_MODES[0])
            .when("mode", &PARTICLE_MODES[2..])
            .help("d²-law of Spalding mass transfer with Ranz–Marshall Sherwood / Nusselt numbers: d(d²)/dt = −K, K = 4·Sh·ρ_g·D_v·ln(1 + B_M)/ρ_l (Sh = 2 in still gas, K = 8ρ_gD_v ln(1 + B_M)/ρ_l). Isothermal: the droplet stays at 'Droplet temperature'. Lumped: it starts there and relaxes to the wet-bulb temperature. One-way: the vapor does not enter the flow (the channel 'evaporated mass' counts it)."),
        t_drop: num("Droplet temperature", "Droplets", "K", 300.0)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Initial droplet temperature (held constant in Isothermal mode, or starting temperature for Lumped wet-bulb relaxation)."),
        cp_l: num("Liquid specific heat", "Droplets", "J/(kg·K)", 4182.0)
            .when("mode", &PARTICLE_MODES[2..])
            .when("evaporation", &EVAP_MODES[2..])
            .help("Specific heat capacity of the droplet liquid phase (water ≈ 4182 J/(kg·K)), used in the lumped droplet energy balance."),
        h_lv: num("Latent heat of vaporization", "Droplets", "J/kg", 2.26e6)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Latent heat of vaporization L_v of the droplet liquid (water ≈ 2.26e6 J/kg), used in Clausius–Clapeyron saturation pressure and evaporative cooling."),
        m_vap: num("Molar mass of the vapor", "Droplets", "kg/mol", 0.018015)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Molar mass M_v of the evaporating vapor species (water ≈ 0.018015 kg/mol), used in Clausius–Clapeyron and vapor mass-fraction conversion."),
        t_boil: num("Boiling temperature at the reference pressure", "Droplets", "K", 373.15)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Clausius–Clapeyron saturation pressure p_sat = p_ref·exp(−(L_v M_v/R)(1/T − 1/T_b)), p_ref = 101325 Pa."),
        d_vap: num("Vapor diffusivity in the gas", "Droplets", "m²/s", 2.5e-5)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Binary diffusion coefficient D_v of the vapor in the surrounding gas (water vapor in air at 20 °C ≈ 2.5e-5 m²/s)."),
        y_inf: num("Vapor mass fraction of the gas", "Droplets", "-", 0.0)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Ambient vapor mass fraction Y_∞ in the far-field gas (0 for dry gas; drives the Spalding mass-transfer number B_M = (Y_s − Y_∞)/(1 − Y_s))."),
        p_gas: num("Gas pressure", "Droplets", "Pa", 101325.0)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Ambient gas static pressure used to convert saturation vapor pressure p_sat(T) to surface vapor mass fraction Y_s."),
        weight: num("Droplets per parcel", "Droplets", "-", 1.0)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Real droplets one parcel stands for (the evaporated mass and the erosion are multiplied by it)."),
        spray_two_way: boolean("Two-way coupling (mass, cooling, drag)", "Droplets", false)
            .when("mode", &PARTICLE_MODES[2..])
            .help("Feeds evaporated vapor mass, latent/convective cooling heat, and droplet drag/vapor momentum reaction back into the CFD lattice (`SOURCE` + `VFORCE`)."),
        erosion: choice("Wall erosion", "Droplets", EROSION_MODES, EROSION_MODES[0])
            .when("mode", &PARTICLE_MODES[2..])
            .help("Finnie (1960) cutting wear of ductile metal for the parcels that hit the eroding wall: V = (m v²/(p ψ K))[sin 2α − (6/K) sin²α] for tan α ≤ K/6, V = m v² cos²α/(6 p ψ) above (α: angle between velocity and wall). Solid-particle correlation: for liquid droplets it gives the angle dependence and an order of magnitude only."),
        erosion_wall: choice("Eroding wall", "Droplets", FACES, FACES[2])
            .when("mode", &PARTICLE_MODES[2..])
            .when("erosion", &EROSION_MODES[1..])
            .help("Face of the domain box that is the eroding wall (the parcels rebound with the restitution e, or stick when e = 0). The other faces reflect parcels when the domain's boundary there is a no-slip wall; through the other faces parcels leave."),
        flow_stress: num("Wall flow stress p", "Droplets", "Pa", 1.0e9)
            .when("mode", &PARTICLE_MODES[2..])
            .when("erosion", &EROSION_MODES[1..])
            .help("Target wall plastic flow stress p (≈ Vickers hardness, e.g. 1 GPa for mild steel) in Finnie's ductile erosion equation."),
        fin_psi: num("Finnie ψ (contact / cutting depth)", "Droplets", "-", 2.0)
            .when("mode", &PARTICLE_MODES[2..])
            .when("erosion", &EROSION_MODES[1..])
            .help("Finnie dimensionless ratio ψ of contact length to cutting depth (typically 2 for ductile metals)."),
        fin_k: num("Finnie K (vertical / horizontal force)", "Droplets", "-", 2.0)
            .when("mode", &PARTICLE_MODES[2..])
            .when("erosion", &EROSION_MODES[1..])
            .help("Finnie dimensionless ratio K of vertical to horizontal cutting force components (typically 2 for ductile metals; sets peak erosion angle atan(K/6))."),
        dep: boolean("Dielectrophoresis (∇|E|²)", "DEP", false)
            .help("Applies Pohl dielectrophoretic polarization force F_DEP = 2π r³ ε_m Re[f_CM] ∇|E|² to passive or two-way coupled particles (`DEP_FIELD`)."),
        dep_cm_mode: choice("Clausius–Mossotti model", "DEP", DEP_CM_MODES, DEP_CM_MODES[0])
            .when("dep", &["true"])
            .help("How the real part of the Clausius–Mossotti factor Re[f_CM] is specified: directly as a constant, or computed from medium/particle permittivities, conductivities, and AC frequency."),
        dep_cm_re: num("Re[f_CM] (−0.5 to 1.0)", "DEP", "-", 0.8)
            .when("dep", &["true"])
            .when("dep_cm_mode", &DEP_CM_MODES[0..1])
            .help("Direct real part of the Clausius–Mossotti factor Re[f_CM] in [−0.5, 1.0] (positive pulls particles toward higher |E|², negative repels them)."),
        dep_eps_r_m: num("Medium relative permittivity ε_r,m", "DEP", "-", 78.5)
            .when("dep", &["true"])
            .help("Relative dielectric permittivity ε_r,m of the suspending fluid medium (water ≈ 78.5, air ≈ 1.0); scales F_DEP = 2π r³ ε₀ ε_r,m Re[f_CM] ∇|E|²."),
        dep_sigma_m: num("Medium conductivity σ_m", "DEP", "S/m", 1.0e-3)
            .when("dep", &["true"])
            .when("dep_cm_mode", &DEP_CM_MODES[1..])
            .help("Electrical conductivity σ_m of the suspending fluid medium used in the complex permittivity ε*_m = ε_m − i·σ_m/(2πf)."),
        dep_eps_r_p: num("Particle relative permittivity ε_r,p", "DEP", "-", 2.5)
            .when("dep", &["true"])
            .when("dep_cm_mode", &DEP_CM_MODES[1..])
            .help("Relative dielectric permittivity ε_r,p of the spherical particles used in the Clausius–Mossotti factor f_CM = (ε*_p − ε*_m)/(ε*_p + 2ε*_m)."),
        dep_sigma_p: num("Particle conductivity σ_p", "DEP", "S/m", 1.0e-2)
            .when("dep", &["true"])
            .when("dep_cm_mode", &DEP_CM_MODES[1..])
            .help("Electrical conductivity σ_p of the particles used in the complex permittivity ε*_p = ε_p − i·σ_p/(2πf)."),
        dep_freq: num("AC field frequency f", "DEP", "Hz", 1.0e5)
            .when("dep", &["true"])
            .when("dep_cm_mode", &DEP_CM_MODES[1..])
            .help("AC electric field frequency f used to evaluate the frequency-dependent Clausius–Mossotti factor Re[f_CM(f)]."),
        dep_grad_e2: vec3("Electric field squared gradient ∇|E|²", "DEP", "V²/m³", [0.0; 3])
            .when("dep", &["true"])
            .help("Uniform spatial gradient of the squared RMS electric field ∇|E_rms|² [V²/m³] driving the dielectrophoretic force on every particle."),
    }
}
