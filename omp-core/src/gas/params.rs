//! Typed parameter schemas and runtime accessors ([`crate::define_params!`]) for primary gas
//! dynamics, turbomachinery, acoustics, and engine-control components (`gas_*`).

use super::defs::{ADVANCE_MODES, INJ_MODES, MECHS, THROTTLE_CTRL, VALVE_CTRL};
use crate::comp_types::{FREQ_STUDY, TIME_STUDIES};
use crate::define_params;
use crate::model::FnSpec;

const HOUSING_AXIS_HELP: &str = "Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground).";

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_setup`.
    pub struct GasSetupParams {
        mech: choice("Mechanism", "Gas model", MECHS, MECHS[0])
            .help("Cantera YAML mechanism. Species thermodynamics are read from the file; kinetics, equilibrium and flame speeds use the Cantera library (scripts/build_cantera.sh)."),
        file: file("Mechanism file", "Gas model", "Cantera mechanism", &["yaml", "yml"])
            .when("mech", &["Custom mechanism file"])
            .help("Path to a custom Cantera YAML mechanism file containing species thermodynamics, reactions, and transport data."),
        phase: text("Phase name (empty: first)", "Gas model", "")
            .when("mech", &["Custom mechanism file"])
            .help("Phase name inside the custom YAML file (leave empty to load the first phase)."),
        oxidizer: text("Oxidizer / air (mole fractions)", "Gas model", "O2:1, N2:3.76")
            .help("Oxidizer composition used whenever 'Air (Gas Setup oxidizer)' or a fuel–air mixture is selected, as species mole fractions (e.g. 'O2:1, N2:3.76')."),
        p_amb: num("Ambient pressure", "Ambient", "Pa", 101325.0)
            .help("State of gas interfaces left unconnected (they open to the ambient)."),
        t_amb("T_amb"): num("Ambient temperature", "Ambient", "K", 300.0)
            .help("Ambient static temperature of unconnected gas interfaces and default surroundings."),
        cfl: num("CFL number", "Solver", "-", 0.8)
            .help("Acoustic Courant number of the pipe cells (≤ 1); the network sub-steps inside every study step."),
        chem_tmin: num("Chemistry frozen below", "Solver", "K", 700.0)
            .help("Kinetics are skipped in gas colder than this to save time. No reactions proceed there on engine time scales. Chemistry = Equilibrium is not frozen: cold premixed fuel in an equilibrium volume or pipe burns at once."),
        rtol: num("Kinetics relative tolerance", "Solver", "-", 1e-7)
            .help("Relative error tolerance of the Cantera CVODE kinetics ODE integrator."),
        atol: num("Kinetics absolute tolerance", "Solver", "-", 1e-14)
            .help("Absolute species mass-fraction error tolerance of the Cantera CVODE kinetics ODE integrator."),
        species_out: text("Species reported (mole fractions)", "Output", "O2, CO2, H2O, CO, NO")
            .help("Comma-separated mechanism species names recorded as mole-fraction result channels across volumes, pipes, and ducts."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_orifice`.
    pub struct GasOrificeParams {
        d: num("Diameter", "Main", "m", 0.02)
            .help("Circular orifice bore diameter (geometric area A = π·d²/4)."),
        cd: num("Discharge coefficient", "Main", "-", 0.7)
            .help("Isentropic discharge coefficient C_d multiplying the open area f(t)·π·d²/4."),
        open: func("Opening fraction f(t)", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
            .help("Dimensionless opening fraction f(t) in [0, 1] scaling the effective orifice flow area over time."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_valve`.
    pub struct GasValveParams {
        d: num("Port diameter", "Main", "m", 0.03)
            .help("Valve port diameter (reference area A = π·d²/4)."),
        cd: num("Discharge coefficient", "Main", "-", 0.65)
            .help("Discharge coefficient C_d multiplying the instantaneous open port area."),
        control: choice("Opening from", "Main", VALVE_CTRL, VALVE_CTRL[0])
            .help("Opening schedule source: Time function f(t), or Cam profile over cycle crank angle from the 'crank' shaft."),
        f: func("Opening fraction f(t)", "Main", "t [s]", "-", FnSpec::Pulse { t_on: 0.01, t_off: 0.02, value: 1.0 })
            .when("control", &["Time function"])
            .help("Dimensionless valve opening fraction f(t) in [0, 1] over time."),
        cam: func(
            "Opening fraction over cycle angle",
            "Main",
            "θ [deg]",
            "-",
            FnSpec::Table { pts: vec![[-360.0, 0.0], [-60.0, 0.0], [0.0, 1.0], [60.0, 0.0], [360.0, 0.0]] }
        )
        .when("control", &["Crank angle (cycle, crank interface)"])
        .help("Dimensionless valve opening fraction in [0, 1] tabulated over cycle crank angle θ."),
        period: num("Cycle length", "Main", "deg", 720.0)
            .when("control", &["Crank angle (cycle, crank interface)"])
            .help("Crank-angle period over which the cam table repeats (720° for 4-stroke, 360° for 2-stroke)."),
        check: boolean("Check valve (one-way a → b)", "Main", false)
            .help("Block reverse flow from 'b' to 'a' so gas passes only from 'a' toward 'b'."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_nozzle`.
    pub struct GasNozzleParams {
        a_t: num("Throat area", "Main", "m²", 0.01)
            .help("Minimum throat cross-sectional area A_t controlling choked mass flow."),
        a_e: num("Exit area", "Main", "m²", 0.01)
            .help("Nozzle exit cross-sectional area A_e (must be ≥ A_t; equal to A_t for a purely converging nozzle)."),
        cd: num("Discharge coefficient", "Main", "-", 0.98)
            .help("Throat discharge coefficient C_d scaling the effective choked mass flow."),
        dir: vec3("Thrust direction (body frame)", "Main", "-", [1.0, 0.0, 0.0])
            .help("Thrust direction vector in the 'mount' body frame (normalized; opposite to the exhaust jet direction)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_compressor`.
    pub struct GasCompressorParams {
        r_tip: num("Tip radius", "Main", "m", 0.05)
            .help("Impeller or rotor outer tip radius R_tip (sets tip speed U = |ω|·R_tip scaling flow and pressure coefficients)."),
        area: num("Flow area", "Main", "m²", 0.004)
            .help("Reference through-flow annulus area A used in flow coefficient Φ = ṁ / (ρ·A·U) and duct inertia."),
        len: num("Equivalent duct length", "Main", "m", 0.3)
            .help("Equivalent compressor duct length L_c setting the Moore–Greitzer fluid inertia dṁ/dt = (A/L_c)·(Δp_c − Δp) for surge dynamics."),
        psi0: num("Shut-off pressure coefficient ψ_c0", "Characteristic", "-", 0.3)
            .help("Shut-off pressure-rise coefficient ψ_c0 at zero flow in the Moore–Greitzer cubic characteristic Ψ(Φ) = ψ_c0 + H·(1 + 1.5·s − 0.5·s³) with s = Φ/W − 1."),
        h("H"): num("Characteristic semi-height H", "Characteristic", "-", 0.25)
            .help("Semi-height H of the Moore–Greitzer cubic pressure-rise characteristic (peak-to-shutoff pressure rise is 2·H·ρ·U²)."),
        w("W"): num("Characteristic semi-width W", "Characteristic", "-", 0.25)
            .help("Semi-width W of the Moore–Greitzer cubic characteristic (peak pressure rise occurs at flow coefficient Φ = 2·W)."),
        eta_max: num("Peak isentropic efficiency", "Efficiency", "-", 0.78)
            .help("Peak isentropic compression efficiency η_max achieved at 'Flow coefficient at peak efficiency'."),
        phi_opt: num("Flow coefficient at peak efficiency", "Efficiency", "-", 0.55)
            .help("Flow coefficient Φ_opt = ṁ/(ρ·A·U) at which compressor isentropic efficiency peaks."),
        phi_w: num("Efficiency island width", "Efficiency", "-", 0.4)
            .help("Half-width Φ_w of the parabolic efficiency island η = η_max·(1 − ((Φ − Φ_opt)/Φ_w)²)."),
        rpm: num("Speed (shaft interface open)", "Main", "rpm", 60000.0)
            .help("Constant rotational speed used when the 'shaft' interface is left unwired."),
        housing_axis: vec3("Shaft axis in the housing frame", "Main", "-", [0.0, 0.0, 1.0])
            .help(HOUSING_AXIS_HELP),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_turbine`.
    pub struct GasTurbineParams {
        area: num("Equivalent nozzle area", "Main", "m²", 0.002)
            .help("Effective throat area of the equivalent isentropic nozzle determining turbine swallowing capacity."),
        cd: num("Discharge coefficient", "Main", "-", 1.0)
            .help("Discharge coefficient C_d multiplying the equivalent nozzle area."),
        r_tip: num("Rotor tip radius", "Main", "m", 0.045)
            .help("Turbine rotor tip radius R_tip used to compute blade-speed ratio U / c_s = (|ω|·R_tip) / √(2·Δh_s)."),
        eta_max: num("Peak isentropic efficiency", "Efficiency", "-", 0.8)
            .help("Peak total-to-static isentropic expansion efficiency η_max at the optimum blade-speed ratio."),
        bsr_opt: num("Blade-speed ratio at peak efficiency", "Efficiency", "-", 0.7)
            .help("Optimum blade-speed ratio (U/c_s)_opt where efficiency peaks along η = η_max·(1 − ((BSR − BSR_opt)/BSR_opt)²) (≈ 0.7 for radial turbines)."),
        eta_mech: num("Mechanical efficiency", "Efficiency", "-", 1.0)
            .help("Bearing and windage efficiency η_m: the shaft receives η_m times the gas power, the rest (1 − η_m)·P is lost as heat in the bearings. 1 means no loss."),
        c_drag: num("Speed-squared drag coefficient", "Efficiency", "N·m·s²", 0.0)
            .help("Parasitic drag torque c·ω² on the shaft (journal bearing, windage, seal friction); the loss power c·|ω|³ adds to the mechanical loss channel. 0 means no drag."),
        rpm: num("Speed (shaft interface open)", "Main", "rpm", 60000.0)
            .help("Constant rotational speed used when the 'shaft' interface is left unwired."),
        housing_axis: vec3("Shaft axis in the housing frame", "Main", "-", [0.0, 0.0, 1.0])
            .help(HOUSING_AXIS_HELP),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_injector`.
    pub struct GasInjectorParams {
        species: text("Composition (mole fractions)", "Main", "CH4")
            .help("Composition of the injected gas stream as mechanism species mole fractions, e.g. 'CH4' or 'O2:0.21, N2:0.79'."),
        flow: func("Mass flow", "Main", "t [s]", "kg/s", FnSpec::Const { v: 1e-3 })
            .help("Prescribed gas mass flow rate injected into the wired node over time (negative removes mass)."),
        t("T"): num("Temperature", "Main", "K", 300.0)
            .help("Static temperature of the injected gas stream."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_source`.
    pub struct GasSourceParams {
        q: func("Volume velocity q(t)", "Main", "t [s]", "m³/s", FnSpec::Const { v: 0.0 })
            .when("@study", TIME_STUDIES)
            .help("Prescribed acoustic volume velocity q(t) [m³/s] injected into the wired node in time-domain studies."),
        q_amp: num("Volume velocity amplitude", "Main", "m³/s", 1e-4)
            .when("@study", FREQ_STUDY)
            .help("Complex-envelope volume-velocity amplitude exciting the acoustic network in the frequency-domain (Steady State) study."),
        anechoic: boolean("Anechoic source (plane wave, transmission loss)", "Main", true)
            .when("@study", FREQ_STUDY)
            .help("Add a matched characteristic impedance Z = ρ·c/A behind the source so reflected waves are absorbed (plane-wave transmission-loss rig)."),
        area: num("Source duct area (0: connected pipe)", "Main", "m²", 0.0)
            .when("@study", FREQ_STUDY)
            .help("Reference duct cross-sectional area A for the anechoic source impedance (0 adopts the area of the connected pipe)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_helmholtz`.
    pub struct GasHelmholtzParams {
        v: num("Cavity volume", "Main", "m³", 1e-3)
            .help("Volume V of the resonator cavity (sets acoustic compliance and resonance frequency f = (c/2π)·√(A/(V·L_eff)))."),
        neck_l: num("Neck length", "Main", "m", 0.05)
            .help("Physical length L of the resonator neck connecting the cavity to the main duct node."),
        neck_d: num("Neck diameter", "Main", "m", 0.025)
            .help("Inner diameter of the circular resonator neck (cross-sectional area A = π·d²/4)."),
        end_corr: boolean("Neck end corrections", "Main", true)
            .help("Lengthens the 1D neck to L_eff = L + 0.85·r (flanged cavity end) + 0.61·r (open end at the pipe): the radiation mass of the air moving in and out of both neck ends (transient and frequency-domain studies alike). Off: L_eff = L."),
        ncells: int("Neck cells", "Discretization", 6)
            .help("Number of 1D finite-volume cells discretizing the resonator neck in transient studies."),
        t0("T0"): num("Gas temperature", "Main", "K", 300.0),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_quarter_wave`.
    pub struct GasQuarterWaveParams {
        length: num("Length", "Main", "m", 0.3)
            .help("Physical length L of the closed side-branch tube (cancels odd harmonics f = (2n − 1)·c/(4L))."),
        d: num("Diameter", "Main", "m", 0.03)
            .help("Inner diameter of the circular side-branch tube (controls attenuation bandwidth relative to main pipe area)."),
        dx: num("Cell size", "Discretization", "m", 0.01)
            .help("Target finite-volume cell size along the quarter-wave tube in transient studies."),
        t0("T0"): num("Gas temperature", "Main", "K", 300.0),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_muffler`.
    pub struct GasMufflerParams {
        length: num("Chamber length", "Main", "m", 0.3)
            .help("Axial length L of the wide expansion chamber (transmission loss peaks where k·L = (n + 1/2)·π)."),
        d: num("Chamber diameter", "Main", "m", 0.15)
            .help("Inner diameter of the expansion chamber (area ratio m = (d / d_pipe)² sets peak attenuation)."),
        dx: num("Cell size", "Discretization", "m", 0.01)
            .help("Target finite-volume cell size along the expansion chamber in transient studies."),
        t0("T0"): num("Gas temperature", "Main", "K", 300.0),
        losses: boolean("Viscothermal losses", "Acoustics", true)
            .when("@study", FREQ_STUDY)
            .help("Include viscothermal boundary-layer attenuation inside the chamber in the frequency-domain study."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_throttle`.
    pub struct GasThrottleParams {
        d: num("Bore diameter", "Main", "m", 0.05)
            .help("Throttle body bore diameter d (open flow area A = (π·d²/4)·(1 − cos θ / cos θ₀) + A_bypass)."),
        theta0: num("Closed plate angle θ₀", "Main", "deg", 7.0)
            .help("Butterfly plate angle θ₀ at 0 % (closed) throttle relative to the perpendicular plane (typically 5–10°)."),
        bypass: num("Idle bypass area", "Main", "m²", 4e-6)
            .help("Air passing a closed throttle (idle air control / leakage)."),
        cd: num("Discharge coefficient", "Main", "-", 0.85)
            .help("Discharge coefficient C_d multiplying the effective butterfly and bypass flow area."),
        control: choice("Position from", "Control", THROTTLE_CTRL, THROTTLE_CTRL[0])
            .help("Throttle position command source: prescribed Position over time, or drive-by-wire command from an ECU wired to 'cmd'."),
        pos: func("Throttle position", "Control", "t [s]", "%", FnSpec::Const { v: 100.0 })
            .when("control", &["Position over time"])
            .help("Commanded throttle opening over time (0 % closed at θ₀, 100 % wide-open throttle)."),
        tau: num("Actuator time constant", "Control", "s", 0.02)
            .help("First-order actuator lag time constant of the throttle plate following its command (0: instantaneous)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_fuel_injector`.
    pub struct GasFuelInjectorParams {
        mode: choice("Injection", "Main", INJ_MODES, INJ_MODES[0])
            .help("Injection location: Port injection sprays into the wired gas node with wall-film dynamics; Direct injection sprays directly into the wired cylinder."),
        species: text("Fuel (mole fractions)", "Main", "CH4")
            .help("Fuel composition as mechanism species mole fractions, e.g. 'CH4', 'C3H8', or a blend."),
        t("T"): num("Fuel temperature", "Main", "K", 300.0)
            .help("Static temperature of the injected fuel vapour."),
        rate: num("Static flow", "Main", "kg/s", 4e-3)
            .help("Mass flow of the open injector (sets the pulse width)."),
        mass: num("Fuel per cycle (no ECU)", "Timing", "kg", 2.4e-5)
            .help("Fuel mass injected per cycle when no ECU is wired to 'ecu'."),
        eoi: num("End of injection (no ECU)", "Timing", "deg", 300.0)
            .help("Cycle crank angle (0 = firing TDC, −360…360). End port injection on closed intake valves (≈ 300, exhaust stroke), and direct injection in the intake (−300) or compression stroke (−60)."),
        film_x: num("Wall-film fraction X", "Wall film", "-", 0.25)
            .when("mode", &["Port injection (into the node it is wired to)"])
            .help("Fraction of the injected fuel that lands on the port wall; the film evaporates with the time constant τ (transient lean / rich excursions on tip-in / tip-out)."),
        film_tau: num("Film evaporation τ", "Wall film", "s", 0.08)
            .when("mode", &["Port injection (into the node it is wired to)"])
            .help("Evaporation time constant τ of the port wall fuel film in the Aquino x–τ transport model."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_spark_plug`.
    pub struct GasSparkPlugParams {
        advance: num("Spark advance (no ECU)", "Main", "deg BTDC", 25.0)
            .help("Spark ignition timing in crank-angle degrees before firing TDC (BTDC) when no ECU is wired to 'ecu'."),
        delay: num("Ignition delay (φ = 1)", "Main", "ms", 0.5)
            .help("Flame kernel development time from the spark to the start of the main burn."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_ecu`.
    pub struct GasEcuParams {
        pedal: func("Accelerator pedal", "Driver", "t [s]", "%", FnSpec::Const { v: 0.0 })
            .help("Driver accelerator pedal command over time (0 % released / idle control active, 100 % wide-open throttle)."),
        idle_rpm: num("Idle speed target", "Throttle", "rpm", 850.0)
            .help("Target engine idle speed held by the idle PI controller when the accelerator pedal is released."),
        idle_base: num("Idle throttle (feed-forward)", "Throttle", "%", 3.0)
            .help("Throttle position held while the pedal is released (about the throttle that balances the load at idle); the idle PI control adds to it. Too low a value only costs settling time: the integrator makes up the difference."),
        idle_kp: num("Idle control gain Kp", "Throttle", "%/rpm", 0.003)
            .help("Proportional gain on the speed error plus 0.3 s of the engine acceleration (lead against the manifold lag). The defaults give a phase margin of about 40° for an engine whose speed responds to the throttle at about 600 rpm/s per % (2 L four on a 0.2 kg·m² flywheel, 5.7 L V8 on 0.35 kg·m²); scale Kp and Ki with the flywheel inertia (larger flywheel: larger gains) and inversely with the engine size."),
        idle_ki: num("Idle control gain Ki", "Throttle", "%/(rpm·s)", 0.002)
            .help("Integral gain (integral time Kp / Ki = 1.5 s). The integrator stops while the throttle sits at its limits, during a fuel cut and keeps its value while the pedal is pressed."),
        thr_min: num("Minimum throttle", "Throttle", "%", 1.5)
            .help("Lower clamp on commanded throttle opening to prevent complete closure."),
        rev_limit: num("Rev limiter (fuel cut)", "Throttle", "rpm", 6500.0)
            .help("Engine speed threshold above which fuel injection is cut (resumes 200 rpm below this limit)."),
        phi_target: num("Target equivalence ratio φ", "Fuel", "-", 1.0)
            .help("1 = stoichiometric (λ = 1); richer for power enrichment, leaner for economy. Use a Case Setup parameter [phi] to sweep it."),
        ve: func(
            "Volumetric efficiency",
            "Fuel",
            "n [rpm]",
            "-",
            FnSpec::Table { pts: vec![[800.0, 0.95], [1300.0, 0.95], [2000.0, 0.85], [4000.0, 0.92], [6500.0, 0.87]] }
        )
        .help("Full-load volumetric efficiency over speed (trapped fresh air / manifold density × displacement). The low-speed values are fitted to idle (the ve_load factor of the idle charge, MAP about 0.3 bar, is about 0.63) of the 2 L four example."),
        ve_load: num("VE load sensitivity", "Fuel", "-", 0.55)
            .help("VE × (1 − k·(1 − MAP / ambient)): part-load charges trap less fresh air (residual gas, back flow)."),
        eoi: num("End of injection", "Fuel", "deg", 300.0)
            .help("Commanded end-of-injection cycle crank angle sent to wired fuel injectors (0° = firing TDC, −360° to 360°)."),
        closed_loop: boolean("Closed-loop λ control", "Fuel", true)
            .help("Enable closed-loop integral fuel trim from the exhaust 'lambda' sensor toward Target equivalence ratio φ."),
        cl_gain: num("λ integral gain", "Fuel", "1/s", 3.0)
            .when("closed_loop", &["true"])
            .help("Integral gain [1/s] updating the closed-loop fuel trim (clamped to ±25 %) from the relative equivalence-ratio error."),
        cl_start: num("Closed loop from", "Fuel", "s", 0.15)
            .when("closed_loop", &["true"])
            .help("Simulation time before which closed-loop λ trim stays inactive (allows initial exhaust transport and sensor warm-up)."),
        dfco: boolean("Deceleration fuel cut-off", "Fuel", true)
            .help("Enable deceleration fuel cut-off: cuts fuel when the pedal is released and engine speed exceeds Idle speed target + 1200 rpm."),
        accel_enrich: num("Acceleration enrichment", "Fuel", "s", 0.06)
            .help("Extra fuel fraction per (bar/s) of rising manifold pressure (tip-in: the averaged MAP lags the filling cylinders); port injectors whose pulse is already done add an asynchronous pulse before the intake valve closes. The closed-loop λ trim is frozen while MAP changes faster than 0.5 bar/s, for 0.4 s after a fuel cut and, up to 1.6 s longer, while the sensor still reads the air flushed through the exhaust (λ above 1.1)."),
        film_comp: boolean("Wall-film compensation", "Fuel", true)
            .help("Inverts the x–τ wall-film model of each port injector: on tip-in it adds the fuel the film absorbs, on tip-out it removes what the film releases (transient fueling)."),
        adv_mode: choice("Spark advance", "Ignition", ADVANCE_MODES, ADVANCE_MODES[1])
            .help("Spark-advance schedule: Constant fixed advance, or full-load Speed table plus part-load vacuum advance."),
        advance: num("Spark advance", "Ignition", "deg BTDC", 25.0)
            .when("adv_mode", &["Constant"])
            .help("Fixed spark timing in degrees before firing TDC when 'Constant' spark advance is selected."),
        adv_table: func(
            "Advance over speed (full load)",
            "Ignition",
            "n [rpm]",
            "deg",
            FnSpec::Table { pts: vec![[800.0, 8.0], [2000.0, 20.0], [4000.0, 28.0], [6500.0, 32.0]] }
        )
        .when("adv_mode", &["Speed table + load correction"])
        .help("Full-load spark advance [deg BTDC] tabulated against engine speed [rpm] (part-load advance and offset are added to it)."),
        adv_load: num("Extra advance at zero load", "Ignition", "deg", 15.0)
            .when("adv_mode", &["Speed table + load correction"])
            .help("Added × (1 − MAP / ambient): part-load charges burn slower."),
        adv_offset: num("Advance offset", "Ignition", "deg", 0.0)
            .help("Added to the advance (timing studies: sweep it with a Case Setup parameter)."),
    }
}

define_params! {
    /// Typed parameter schema and runtime accessor for `gas_mic`.
    pub struct GasMicParams {
        r: num("Distance", "Main", "m", 0.5)
            .help("Distance r from the radiating open pipe end(s) to the far-field microphone observer."),
        half_space: boolean("Reflecting ground (half space)", "Main", false)
            .help("Place the source on an acoustically rigid reflecting ground plane, doubling the radiated sound pressure (+6 dB)."),
        t_start: num("SPL from time", "Output", "s", 0.0)
            .help("Start time from which the overall SPL (OASPL) is integrated, skipping initial start-up transients."),
    }
}
