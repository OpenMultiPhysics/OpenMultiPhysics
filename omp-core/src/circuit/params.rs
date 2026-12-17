//! Typed parameter schemas (`define_params!`) for primary electrical circuit components (`el_*`).
//!
//! Each struct is the single source of truth for both [`crate::comp_def::CompDef::params`]
//! (`param_defs()`) and case-parameter-aware assembly reads (`try_read` / `read`).

use super::defs::{HEAT_NOTE, RC_PAIRS, TEC_SPECS, TSTAT_ACTIONS, WAVES, nmc_ocv};
use super::waveform::Carrier;
use crate::comp_def::FREQ_STUDY;
use crate::model::FnSpec;

const RC_1: &[&str] = &["1 RC pair", "2 RC pairs"];
const RC_2: &[&str] = &["2 RC pairs"];
const TEC_P: &[&str] = &["Module parameters (α, R, K)"];
const TEC_D: &[&str] = &["Datasheet maxima (I_max, V_max, ΔT_max)"];

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_resistor`.
    pub struct ElResistorParams {
        r: num("Resistance", "Main", "Ω", 1e3)
            .help("Ohmic resistance R [Ω] at T_ref: v(p) − v(n) = R·i, dissipating power v²/R."),
        thermal: boolean("Self-heating model", "Thermal", false)
            .help(HEAT_NOTE),
        c_th: num("Heat capacity", "Thermal", "J/K", 2.0)
            .when("thermal", &["true"])
            .help("Heat capacity (mass × specific heat) of the heated body, winding or core."),
        r_th: num("Thermal resistance to ambient", "Thermal", "K/W", 20.0)
            .when("thermal", &["true"])
            .help("Heat transfer to the ambient by conduction / convection / radiation: the steady-state temperature rise is P·R_th."),
        alpha_r: num("Resistance temperature coefficient α", "Thermal", "1/K", 0.0039)
            .help("Relative change of the resistance per kelvin: ≈ +0.0039 copper, +0.0043 aluminium, negative for NTC elements, 0 for no feedback. Applies whenever the component's heat interface is wired (the temperature of the node or surface then drives the resistance, with or without the self-heating model; set 0 for a constant resistance) and, unwired, with the self-heating model on."),
        t_ref("T_ref"): num("Reference temperature of R", "Thermal", "°C", 25.0)
            .help("Temperature at which the resistance attribute applies. Temperatures of circuit components are in °C (ambient: Run Setup, 25 °C by default); the Heat Transfer components and their channels use kelvin. Used with the self-heating model on or the heat interface wired."),
        dt0: num("Initial temperature rise", "Thermal", "K", 0.0)
            .when("thermal", &["true"])
            .help("Starting temperature above the ambient (a pre-heated component)."),
        ntc_b: num("NTC B constant (0: linear α)", "Thermal", "K", 0.0)
            .help("Thermistor law R(T) = R_ref·exp(B·(1/T − 1/T_ref)) with absolute temperatures (B ≈ 2500–4500 K for NTC thermistors) instead of the linear coefficient α. 0 uses α. Used with the self-heating model on or the heat interface wired."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_thermostat`.
    pub struct ElThermostatParams {
        action: choice("Switching action", "Main", TSTAT_ACTIONS, TSTAT_ACTIONS[0])
            .help("Opens on rising temperature for heating control or over-temperature protection; closes on rising temperature for cooling/fan actuation."),
        t_hi("T_hi"): num("Upper switching temperature", "Main", "K", 333.15)
            .help("Opens (heating action) or closes (cooling action) when the sensed temperature reaches it."),
        t_lo("T_lo"): num("Lower switching temperature", "Main", "K", 328.15)
            .help("Closes (heating action) or opens (cooling action) when the sensed temperature falls to it. The difference to the upper temperature is the hysteresis (differential), typically 2–10 K for bimetal thermostats."),
        latch: boolean("Manual reset (latches open)", "Main", false)
            .help("Heating action only: once the contacts opened they stay open (one-shot thermal fuse / manual-reset cut-out)."),
        r_on: num("Closed resistance R_on", "Contacts", "Ω", 0.01)
            .help("Contact resistance R_on [Ω] between p and n when the thermostat contacts are closed."),
        r_off: num("Open resistance R_off", "Contacts", "Ω", 1e8)
            .help("Leakage resistance R_off [Ω] between p and n when the thermostat contacts are open."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_capacitor`.
    pub struct ElCapacitorParams {
        c: num("Capacitance", "Main", "F", 1e-6)
            .help("Linear capacitance C [F]: i = C·dv/dt from p to n, storing energy ½·C·v²."),
        ic: num("Initial voltage", "Main", "V", 0.0)
            .help("Voltage across the capacitor at t = 0 (p minus n); used when the circuit starts from zero state."),
        esr: num("Equivalent series resistance (ESR)", "Losses", "Ω", 0.0)
            .help("Optional series resistance ESR [Ω] (0: ideal lossless capacitor). When > 0, terminal voltage is v = v_C + ESR·i and I²·ESR heat is exported to a wired heat interface."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_piezo`.
    pub struct ElPiezoParams {
        v_nom: num("Nominal voltage", "Main", "V", 160.0)
            .help("Rated operating voltage V_nom [V] at which x_free and F_block are specified; sets the electromechanical transformer ratio n = F_block / V_nom [N/V]."),
        x_free: num("Free stroke at the nominal voltage", "Main", "µm", 40.0)
            .help("Unloaded (zero-force) axial extension x_free [µm] at V_nom; together with F_block it sets the stack stiffness k = F_block / x_free and coefficient d = x_free / V_nom."),
        f_block: num("Blocking force at the nominal voltage", "Main", "N", 3000.0)
            .help("Force F_block [N] developed by a rigidly clamped stack (x = 0) at V_nom; sets both n = F_block / V_nom and k = F_block / x_free."),
        c: num("Capacitance (free stack, small signal)", "Main", "µF", 6.0)
            .help("Datasheet capacitance. The clamped capacitance C₀ = C − n²/k must stay positive (n²/k = F_block·x_free/V_nom²)."),
        m_eff: num("Effective moving mass", "Dynamics", "g", 5.0)
            .help("A third of the stack mass plus the mass the stack moves."),
        zeta: num("Damping ratio", "Dynamics", "-", 0.1)
            .help("Dimensionless mechanical damping ratio ζ of the stack mode: c = 2·ζ·√(k·m_eff). Typical multilayer PZT stacks have ζ ≈ 0.02–0.15."),
        k_load: num("Load spring", "Load", "N/m", 0.0)
            .help("Spring against the extension (0: none). A very stiff spring clamps the stack: its force is the blocking force."),
        f_ext: func("External force against the extension", "Load", "t [s]", "N", FnSpec::Const { v: 0.0 })
            .help("Time-varying external load force F_ext(t) [N] opposing stack extension (positive compresses the stack). Added to any load spring and coupled actuator force."),
        hyst: boolean("Bouc–Wen hysteresis", "Hysteresis", false)
            .help("Rate-independent hysteresis of the stroke against the voltage: m·ẍ + c·ẋ + k·x = k·(d·V − h) − F_load with ḣ = α·d·V̇ − β·|V̇|·h − γ·V̇·|h| and d = x_free/V_nom (Low & Guo 1995, Bouc–Wen). Off: the linear law. The hysteresis force follows the stack voltage with a lag of one study step."),
        bw_alpha: num("Hysteresis gain α", "Hysteresis", "-", 0.3)
            .when("hyst", &["true"])
            .help("Share of the piezoelectric stroke that turns hysteretic. Soft PZT stacks (150–200 V): α ≈ 0.1–0.5. The defaults (α 0.3, β = γ = 0.01 1/V) give a loop about 11 % of the stroke wide over 0 … 160 V, typical of soft PZT (10–15 %); hard PZT has a few percent."),
        bw_beta: num("Hysteresis shape β", "Hysteresis", "1/V", 0.01)
            .when("hyst", &["true"])
            .help("Rate at which h saturates after a reversal (≈ 1/(β + γ) volts to settle); typical 0.005–0.02 1/V for 150–200 V stacks. Must be positive."),
        bw_gamma: num("Hysteresis shape γ", "Hysteresis", "1/V", 0.01)
            .when("hyst", &["true"])
            .help("Asymmetry between the loading and unloading branches (γ = β: the branch toward zero h runs straight); |γ| ≤ β keeps the loop bounded."),
        axis: vec3("Mechanical axis", "Mechanics", "-", [0.0, 0.0, 1.0])
            .help("Unit axial direction of the piezo stack when 'mech_a' or 'mech_b' is wired to 3D bodies or FE faces (positive extension pushes mech_b along +axis and mech_a along −axis)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_inductor`.
    pub struct ElInductorParams {
        l: num("Inductance", "Main", "H", 1e-3)
            .help("Self-inductance L [H]: v(p) − v(n) = L·di/dt + R·i, storing magnetic energy ½·L·i²."),
        r: num("Series resistance", "Main", "Ω", 0.0)
            .help("Winding series resistance R [Ω] at T_ref (0 for an ideal lossless inductor)."),
        ic: num("Initial current", "Main", "A", 0.0)
            .help("Current from p to n at t = 0."),
        thermal: boolean("Self-heating model", "Thermal", false)
            .help(HEAT_NOTE),
        c_th: num("Heat capacity", "Thermal", "J/K", 5.0)
            .when("thermal", &["true"])
            .help("Heat capacity (mass × specific heat) of the heated body, winding or core."),
        r_th: num("Thermal resistance to ambient", "Thermal", "K/W", 10.0)
            .when("thermal", &["true"])
            .help("Heat transfer to the ambient by conduction / convection / radiation: the steady-state temperature rise is P·R_th."),
        alpha_r: num("Resistance temperature coefficient α", "Thermal", "1/K", 0.0039)
            .help("Relative change of the resistance per kelvin: ≈ +0.0039 copper, +0.0043 aluminium, negative for NTC elements, 0 for no feedback. Applies whenever the component's heat interface is wired (the temperature of the node or surface then drives the resistance, with or without the self-heating model; set 0 for a constant resistance) and, unwired, with the self-heating model on."),
        t_ref("T_ref"): num("Reference temperature of R", "Thermal", "°C", 25.0)
            .help("Temperature at which the resistance attribute applies. Temperatures of circuit components are in °C (ambient: Run Setup, 25 °C by default); the Heat Transfer components and their channels use kelvin. Used with the self-heating model on or the heat interface wired."),
        dt0: num("Initial temperature rise", "Thermal", "K", 0.0)
            .when("thermal", &["true"])
            .help("Starting temperature above the ambient (a pre-heated component)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_coupled_inductors`.
    pub struct ElCoupledInductorsParams {
        l1: num("Inductance L1", "Main", "H", 1e-3)
            .help("Primary winding self-inductance L_1 [H] between p1 and n1."),
        l2: num("Inductance L2", "Main", "H", 1e-3)
            .help("Secondary winding self-inductance L_2 [H] between p2 and n2."),
        k: num("Coupling factor k", "Main", "-", 0.95)
            .help("Dimensionless magnetic coupling coefficient k ∈ (−1, 1) setting mutual inductance M = k·√(L_1·L_2) (dots at p1 and p2)."),
        r1: num("Resistance R1", "Main", "Ω", 0.0)
            .help("Series winding resistance R_1 [Ω] of the primary winding (p1–n1)."),
        r2: num("Resistance R2", "Main", "Ω", 0.0)
            .help("Series winding resistance R_2 [Ω] of the secondary winding (p2–n2)."),
        r_core: num("Core loss resistance R_core", "Losses", "Ω", 0.0)
            .help("Optional parallel core-loss resistance R_core [Ω] across primary terminals p1–n1 (0: lossless core). Dissipates v₁²/R_core into the wired heat interface."),
        alpha_r: num("Resistance temperature coefficient α", "Thermal", "1/K", 0.0)
            .help("Relative change of winding resistances per kelvin when the heat interface is wired: R(T) = R_ref·(1 + α·(T − T_ref)); 0 keeps resistances constant (copper ≈ +0.0039 1/K)."),
        t_ref("T_ref"): num("Reference temperature of R", "Thermal", "°C", 25.0)
            .help("Reference temperature [°C] at which R1 and R2 apply when α ≠ 0 and the heat interface is wired."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_transformer`.
    pub struct ElTransformerParams {
        l1: num("Primary inductance L1", "Main", "H", 0.1)
            .help("Open-circuit primary self-inductance L_1 [H]; secondary inductance follows as L_1 / n²."),
        ratio: num("Turns ratio N1/N2", "Main", "-", 2.0)
            .help("Primary-to-secondary turns ratio n = N_1/N_2 (v_1 ≈ n·v_2 under tight coupling)."),
        k: num("Coupling factor k", "Main", "-", 0.99)
            .help("Magnetic coupling coefficient k ∈ (0, 1) between windings; leakage inductance referred to primary is (1 − k)·L_1."),
        r1: num("Primary resistance", "Main", "Ω", 0.05)
            .help("Primary winding series resistance R_1 [Ω] between p1 and n1."),
        r2: num("Secondary resistance", "Main", "Ω", 0.01)
            .help("Secondary winding series resistance R_2 [Ω] between p2 and n2."),
        r_core: num("Core loss resistance R_core", "Losses", "Ω", 0.0)
            .help("Optional parallel core-loss resistance R_core [Ω] across primary terminals p1–n1 (0: lossless core). Dissipates v₁²/R_core into the wired heat interface."),
        alpha_r: num("Resistance temperature coefficient α", "Thermal", "1/K", 0.0)
            .help("Relative change of winding resistances per kelvin when the heat interface is wired: R(T) = R_ref·(1 + α·(T − T_ref)); 0 keeps resistances constant (copper ≈ +0.0039 1/K)."),
        t_ref("T_ref"): num("Reference temperature of R", "Thermal", "°C", 25.0)
            .help("Reference temperature [°C] at which R1 and R2 apply when α ≠ 0 and the heat interface is wired."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_ideal_transformer`.
    pub struct ElIdealTransformerParams {
        ratio: num("Turns ratio N1/N2", "Main", "-", 2.0)
            .help("Ideal primary-to-secondary turns ratio n = N_1/N_2 enforcing v_1 = n·v_2 and i_2 = −n·i_1 without magnetizing or leakage inductance."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_vsource`.
    pub struct ElVSourceParams {
        wave: choice("Waveform", "Main", WAVES, "DC")
            .help("Time-domain excitation shape: constant DC, damped/delayed Sine, periodic/single Pulse, or an arbitrary time Function."),
        dc: num("DC value", "Main", "V", 10.0)
            .when("wave", &["DC"])
            .help("Constant DC source value delivered in both DC operating-point and transient studies."),
        amp: num("Amplitude", "Main", "V", 10.0)
            .when("wave", &["Sine"])
            .help("Peak sinusoidal amplitude A in offset + A·exp(−damping·(t − delay))·sin(2π·f·(t − delay) + phase)."),
        freq: num("Frequency", "Main", "Hz", 50.0)
            .when("wave", &["Sine"])
            .help("Sinusoidal oscillation frequency f [Hz] (angular frequency ω = 2πf)."),
        phase: num("Phase", "Main", "deg", 0.0)
            .when("wave", &["Sine"])
            .help("Initial phase angle [deg] of the sine waveform at t = delay (before delay the source holds offset + amp·sin(phase))."),
        offset: num("Offset", "Main", "V", 0.0)
            .when("wave", &["Sine"])
            .help("DC bias added to the sine waveform; also used as the source value in DC operating-point studies."),
        delay: num("Delay", "Main", "s", 0.0)
            .when("wave", &["Sine", "Pulse"])
            .help("Start delay [s] before the sine oscillation or first pulse transition begins (holds initial level for t < delay)."),
        damping: num("Damping", "Main", "1/s", 0.0)
            .when("wave", &["Sine"])
            .help("Exponential decay rate [1/s] multiplying the sine amplitude as exp(−damping·(t − delay)) for t ≥ delay (0 = undamped)."),
        v1: num("Initial level", "Main", "V", 0.0)
            .when("wave", &["Pulse"])
            .help("Baseline pulse level before delay and between pulses; also used in DC operating-point studies."),
        v2: num("Pulsed level", "Main", "V", 10.0)
            .when("wave", &["Pulse"])
            .help("Target level reached during the active pulse duration after the rise transition."),
        rise: num("Rise time", "Main", "s", 0.0)
            .when("wave", &["Pulse"])
            .help("Linear ramp duration [s] from initial level v1 to pulsed level v2 (0 = instantaneous step landed on by the solver)."),
        fall: num("Fall time", "Main", "s", 0.0)
            .when("wave", &["Pulse"])
            .help("Linear ramp duration [s] from pulsed level v2 back to initial level v1 (0 = instantaneous step)."),
        width: num("Pulse width", "Main", "s", 5e-4)
            .when("wave", &["Pulse"])
            .help("Flat-top dwell duration [s] held at pulsed level v2 between the end of rise and the start of fall."),
        period: num("Period (0 = single pulse)", "Main", "s", 1e-3)
            .when("wave", &["Pulse"])
            .help("Repetition period [s] of the pulse train; set to 0 for a single non-repeating pulse."),
        fn_spec("fn"): func("Time function", "Main", "t [s]", "V", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 10.0 })
            .when("wave", &["Function"])
            .help("Arbitrary user-defined waveform evaluated as a function of time t [s] (step, ramp, piecewise table, or expression)."),
        ac_mag: num("AC magnitude", "AC analysis", "V", 1.0)
            .when("@study", FREQ_STUDY)
            .help("Small-signal excitation of the AC sweep (Steady State study); the transient waveform is not used there."),
        ac_phase: num("AC phase", "AC analysis", "deg", 0.0)
            .when("@study", FREQ_STUDY)
            .help("Phase angle [deg] of the small-signal AC phasor in Steady State frequency-sweep studies."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_isource`.
    pub struct ElISourceParams {
        wave: choice("Waveform", "Main", WAVES, "DC")
            .help("Time-domain excitation shape: constant DC, damped/delayed Sine, periodic/single Pulse, or an arbitrary time Function."),
        dc: num("DC value", "Main", "A", 1.0)
            .when("wave", &["DC"])
            .help("Constant DC source value delivered in both DC operating-point and transient studies."),
        amp: num("Amplitude", "Main", "A", 1.0)
            .when("wave", &["Sine"])
            .help("Peak sinusoidal amplitude A in offset + A·exp(−damping·(t − delay))·sin(2π·f·(t − delay) + phase)."),
        freq: num("Frequency", "Main", "Hz", 50.0)
            .when("wave", &["Sine"])
            .help("Sinusoidal oscillation frequency f [Hz] (angular frequency ω = 2πf)."),
        phase: num("Phase", "Main", "deg", 0.0)
            .when("wave", &["Sine"])
            .help("Initial phase angle [deg] of the sine waveform at t = delay (before delay the source holds offset + amp·sin(phase))."),
        offset: num("Offset", "Main", "A", 0.0)
            .when("wave", &["Sine"])
            .help("DC bias added to the sine waveform; also used as the source value in DC operating-point studies."),
        delay: num("Delay", "Main", "s", 0.0)
            .when("wave", &["Sine", "Pulse"])
            .help("Start delay [s] before the sine oscillation or first pulse transition begins (holds initial level for t < delay)."),
        damping: num("Damping", "Main", "1/s", 0.0)
            .when("wave", &["Sine"])
            .help("Exponential decay rate [1/s] multiplying the sine amplitude as exp(−damping·(t − delay)) for t ≥ delay (0 = undamped)."),
        v1: num("Initial level", "Main", "A", 0.0)
            .when("wave", &["Pulse"])
            .help("Baseline pulse level before delay and between pulses; also used in DC operating-point studies."),
        v2: num("Pulsed level", "Main", "A", 1.0)
            .when("wave", &["Pulse"])
            .help("Target level reached during the active pulse duration after the rise transition."),
        rise: num("Rise time", "Main", "s", 0.0)
            .when("wave", &["Pulse"])
            .help("Linear ramp duration [s] from initial level v1 to pulsed level v2 (0 = instantaneous step landed on by the solver)."),
        fall: num("Fall time", "Main", "s", 0.0)
            .when("wave", &["Pulse"])
            .help("Linear ramp duration [s] from pulsed level v2 back to initial level v1 (0 = instantaneous step)."),
        width: num("Pulse width", "Main", "s", 5e-4)
            .when("wave", &["Pulse"])
            .help("Flat-top dwell duration [s] held at pulsed level v2 between the end of rise and the start of fall."),
        period: num("Period (0 = single pulse)", "Main", "s", 1e-3)
            .when("wave", &["Pulse"])
            .help("Repetition period [s] of the pulse train; set to 0 for a single non-repeating pulse."),
        fn_spec("fn"): func("Time function", "Main", "t [s]", "A", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 1.0 })
            .when("wave", &["Function"])
            .help("Arbitrary user-defined waveform evaluated as a function of time t [s] (step, ramp, piecewise table, or expression)."),
        ac_mag: num("AC magnitude", "AC analysis", "A", 1.0)
            .when("@study", FREQ_STUDY)
            .help("Small-signal excitation of the AC sweep (Steady State study); the transient waveform is not used there."),
        ac_phase: num("AC phase", "AC analysis", "deg", 0.0)
            .when("@study", FREQ_STUDY)
            .help("Phase angle [deg] of the small-signal AC phasor in Steady State frequency-sweep studies."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_pwm`.
    pub struct ElPwmParams {
        lo: num("Low level", "Main", "V", 0.0)
            .help("Output voltage v(p) − v(n) [V] while the duty ratio is below the carrier (off state)."),
        hi: num("High level", "Main", "V", 10.0)
            .help("Output voltage v(p) − v(n) [V] while the duty ratio exceeds the carrier (on state)."),
        fsw: num("Switching frequency", "Main", "Hz", 20e3)
            .help("PWM carrier frequency f_sw [Hz] (switching period T_sw = 1/f_sw)."),
        duty: func("Duty ratio", "Main", "t [s]", "-", FnSpec::Const { v: 0.5 })
            .help("Duty ratio d(t) ∈ [0, 1] compared against the carrier waveform to set the fraction of each period at the high level."),
        carrier: choice("Carrier", "Main", Carrier::NAMES, "Sawtooth (trailing edge)")
            .help("Carrier ramp shape compared against duty: centre-aligned triangle or trailing/leading-edge sawtooth."),
        phase: num("Carrier phase", "Main", "-", 0.0)
            .help("Shift of the carrier as a fraction of a period."),
        ac_mag: num("AC magnitude", "AC analysis", "V", 0.0)
            .when("@study", FREQ_STUDY)
            .help("Small-signal harmonic voltage amplitude [V] used in Steady State AC frequency-sweep studies."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_vcvs`.
    pub struct ElVcvsParams {
        mu: num("Gain", "Main", "-", 1.0)
            .help("Dimensionless voltage gain μ = v(p, n) / v(cp, cn) relating output voltage to sensed control voltage."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_vccs`.
    pub struct ElVccsParams {
        gm: num("Gain", "Main", "S", 1.0)
            .help("Transconductance g_m [S = A/V] setting output current i = g_m·v(cp, cn) delivered out of pin p."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_ccvs`.
    pub struct ElCcvsParams {
        rm: num("Gain", "Main", "Ω", 1.0)
            .help("Transresistance r_m [Ω = V/A] setting output voltage v(p, n) = r_m·i(c) from the control current cp → cn."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_cccs`.
    pub struct ElCccsParams {
        beta: num("Gain", "Main", "-", 1.0)
            .help("Dimensionless current gain β = i_out / i(c) multiplying the control branch current cp → cn."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_battery`.
    pub struct ElBatteryParams {
        capacity: num("Cell capacity", "Cell", "A·h", 3.0)
            .help("Rated charge of one cell (≈ 2.5–5 A·h 18650 / 21700, 50–120 A·h prismatic / pouch automotive cells)."),
        ocv: func("Open-circuit voltage OCV(SOC)", "Cell", "SOC [0–1]", "V", nmc_ocv())
            .help("Equilibrium voltage of one cell versus the state of charge (0 empty, 1 full). Default: generic NMC / graphite cell, 3.0–4.2 V. LFP: a flat ≈ 3.3 V plateau."),
        r0: num("Series resistance R0", "Cell", "Ω", 0.02)
            .help("Ohmic resistance of one cell (instantaneous voltage drop): ≈ 15–30 mΩ 18650, 0.5–2 mΩ large automotive cells."),
        n_rc: choice("Polarization (RC pairs)", "Cell", RC_PAIRS, RC_PAIRS[2])
            .help("Diffusion and charge-transfer polarization: each pair is a resistance R_k parallel to a capacitance C_k (time constant τ_k = R_k·C_k), the drop after a current step relaxes with these time constants."),
        r1: num("R1", "Cell", "Ω", 0.015)
            .when("n_rc", RC_1)
            .help("Resistance R_1 [Ω] of the first (fast charge-transfer) RC polarization branch of one cell."),
        c1: num("C1", "Cell", "F", 2000.0)
            .when("n_rc", RC_1)
            .help("τ1 = R1·C1, typically 10–60 s (charge transfer)."),
        r2: num("R2", "Cell", "Ω", 0.01)
            .when("n_rc", RC_2)
            .help("Resistance R_2 [Ω] of the second (slow diffusion) RC polarization branch of one cell."),
        c2: num("C2", "Cell", "F", 30000.0)
            .when("n_rc", RC_2)
            .help("τ2 = R2·C2, typically 100–1000 s (diffusion)."),
        dudt: num("Entropic coefficient dU/dT", "Cell", "mV/K", 0.0)
            .help("Temperature coefficient of the open-circuit voltage of one cell (≈ −0.4 … +0.2 mV/K); gives the reversible heat −I·T·dU/dT."),
        ns: num("Cells in series", "Pack", "-", 1.0)
            .help("Number of identical cells connected in series (scales pack OCV by n_s and pack resistance by n_s/n_p)."),
        np: num("Cells in parallel", "Pack", "-", 1.0)
            .help("Pack values: OCV × ns, resistances × ns/np, capacitances × np/ns, capacity × np."),
        soc0: num("Initial state of charge", "Initial state", "%", 100.0)
            .help("Starting state of charge SOC_0 [%] at t = 0 (0 % = empty, 100 % = full)."),
        thermal: boolean("Self-heating model", "Thermal", false)
            .help(HEAT_NOTE),
        c_th: num("Heat capacity", "Thermal", "J/K", 40.0)
            .when("thermal", &["true"])
            .help("Heat capacity (mass × specific heat) of the heated body, winding or core."),
        r_th: num("Thermal resistance to ambient", "Thermal", "K/W", 8.0)
            .when("thermal", &["true"])
            .help("Heat transfer to the ambient by conduction / convection / radiation: the steady-state temperature rise is P·R_th."),
        alpha_r: num("Resistance temperature coefficient α", "Thermal", "1/K", 0.0)
            .help("Relative change of the resistance per kelvin: ≈ +0.0039 copper, +0.0043 aluminium, negative for NTC elements, 0 for no feedback. Applies whenever the component's heat interface is wired (the temperature of the node or surface then drives the resistance, with or without the self-heating model; set 0 for a constant resistance) and, unwired, with the self-heating model on."),
        t_ref("T_ref"): num("Reference temperature of R", "Thermal", "°C", 25.0)
            .help("Temperature at which the resistance attribute applies. Temperatures of circuit components are in °C (ambient: Run Setup, 25 °C by default); the Heat Transfer components and their channels use kelvin. Used with the self-heating model on or the heat interface wired."),
        dt0: num("Initial temperature rise", "Thermal", "K", 0.0)
            .when("thermal", &["true"])
            .help("Starting temperature above the ambient (a pre-heated component)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_pv`.
    pub struct ElPvParams {
        isc: num("Short-circuit current I_sc (STC)", "Datasheet", "A", 9.5)
            .help("At 1000 W/m², 25 °C (≈ 9–14 A for 60–72-cell silicon modules)."),
        voc: num("Open-circuit voltage V_oc (STC)", "Datasheet", "V", 38.0)
            .help("Module open-circuit voltage V_oc [V] at standard test conditions (1000 W/m², 25 °C; ≈ 36–48 V for 60–72-cell silicon modules)."),
        ns: num("Cells in series", "Datasheet", "-", 60.0)
            .help("Number of photovoltaic cells connected in series within the module; sets the thermal voltage scale a = n·n_s·k·T/q."),
        n_id: num("Diode ideality factor n", "Datasheet", "-", 1.2)
            .help("Single-diode ideality factor n (typically 1.0–1.5 for crystalline silicon cells); controls the knee sharpness of the I–V curve."),
        rs: num("Series resistance R_s (module)", "Datasheet", "Ω", 0.3)
            .help("Lumped module series resistance R_s [Ω] (contacts, ribbons, emitter); reduces fill factor and voltage under high current."),
        rsh: num("Shunt resistance R_sh (module)", "Datasheet", "Ω", 300.0)
            .help("Lumped module parallel shunt resistance R_sh [Ω] representing leakage paths across the junction."),
        a_isc: num("Temperature coefficient of I_sc", "Datasheet", "%/K", 0.05)
            .help("Relative temperature coefficient of short-circuit current [%/K] (typically +0.03 to +0.06 %/K for crystalline silicon)."),
        b_voc: num("Temperature coefficient of V_oc", "Datasheet", "%/K", -0.3)
            .help("Relative temperature coefficient of open-circuit voltage [%/K] (typically −0.28 to −0.35 %/K for crystalline silicon)."),
        irr: func("Irradiance G", "Operation", "t [s]", "W/m²", FnSpec::Const { v: 1000.0 })
            .help("Plane-of-array solar irradiance G(t) [W/m²]; photocurrent scales linearly with G / 1000 W/m²."),
        t_cell("T_cell"): num("Cell temperature (heat interface open)", "Operation", "°C", 25.0)
            .help("Fixed cell operating temperature [°C] used when the heat interface is unwired (overridden by the thermal node temperature when wired)."),
        area: num("Area (heat to the heat interface)", "Thermal", "m²", 0.0)
            .help("Absorbing area; 0: no heat to the heat interface (≈ 1.6 m² for a 60-cell module)."),
        absorb: num("Absorptance", "Thermal", "-", 0.9)
            .help("Solar optical absorptance α ∈ [0, 1] determining absorbed thermal power α·G·A − P_elec exported to the heat interface."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_peltier`.
    pub struct ElPeltierParams {
        spec: choice("Data", "Main", TEC_SPECS, TEC_SPECS[1])
            .help("Specify the thermoelectric module either directly by lumped (α, R, K) or from datasheet maxima (I_max, V_max, ΔT_max at T_rated)."),
        alpha: num("Seebeck coefficient α (module)", "Main", "V/K", 0.05)
            .when("spec", TEC_P)
            .help("Sum over the couples: ≈ 2·N·200 µV/K for N Bi₂Te₃ couples (127 couples: ≈ 0.05 V/K)."),
        r: num("Electrical resistance R (module)", "Main", "Ω", 2.0)
            .when("spec", TEC_P)
            .help("Total electrical series resistance R [Ω] of the thermoelectric module (generates ½·I²·R Joule heat to each side)."),
        k: num("Thermal conductance K (module)", "Main", "W/K", 0.5)
            .when("spec", TEC_P)
            .help("Internal thermal conductance K [W/K] conducting parasitic heat K·(T_h − T_c) from the hot side back to the cold side."),
        i_max: num("Maximum current I_max", "Main", "A", 6.0)
            .when("spec", TEC_D)
            .help("Datasheet of a 40 × 40 mm, 127-couple module (TEC1-12706 class): I_max ≈ 6 A, V_max ≈ 15.4 V, ΔT_max ≈ 68 K, Q_max ≈ 50–60 W at T_h = 300 K."),
        v_max: num("Maximum voltage V_max", "Main", "V", 15.4)
            .when("spec", TEC_D)
            .help("Datasheet terminal voltage V_max [V] at I_max and ΔT = ΔT_max; sets α = V_max / T_rated."),
        dt_max: num("Maximum temperature difference ΔT_max", "Main", "K", 68.0)
            .when("spec", TEC_D)
            .help("Datasheet zero-load maximum temperature difference ΔT_max [K] at I_max and hot-side temperature T_rated."),
        t_rated("T_rated"): num("Hot side temperature of the ratings", "Main", "K", 300.0)
            .when("spec", TEC_D)
            .help("Absolute hot-side temperature T_h [K] at which the datasheet ratings I_max, V_max, and ΔT_max were measured (typically 300 K = 27 °C)."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_switch`.
    pub struct ElSwitchParams {
        r_on: num("On resistance", "Main", "Ω", 1e-3)
            .help("Closed-state drain-source resistance R_on [Ω] while v(g) − v(s) > V_th."),
        g_off: num("Off conductance", "Main", "S", 1e-9)
            .help("Open-state leakage conductance G_off [S] between d and s while v(g) − v(s) ≤ V_th (default 1 nS = 1 GΩ)."),
        vth: num("Threshold voltage", "Main", "V", 2.5)
            .help("Gate-source control threshold V_th [V] above which the switch closes."),
        diode: boolean("Anti-parallel diode", "Main", false)
            .help("Include an anti-parallel free-wheeling diode conducting from s to d when the switch is off."),
        vf: num("Diode forward voltage", "Main", "V", 0.7)
            .when("diode", &["true"])
            .help("Forward threshold voltage V_f [V] of the anti-parallel diode (s minus d)."),
        rd: num("Diode slope resistance", "Main", "Ω", 1e-3)
            .when("diode", &["true"])
            .help("Differential on-state resistance r_d [Ω] of the anti-parallel diode."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_foc`.
    pub struct ElFocParams {
        mode: choice("Control mode", "Main", &["Speed", "Torque"], "Speed")
            .help("Speed: outer speed PI loop tracks ref [rpm] via torque/current commands. Torque: bypasses speed loop and tracks ref [N·m] directly."),
        ref_fn("ref"): func("Reference (speed in rpm, or torque in N·m)", "Main", "t [s]", "rpm / N·m", FnSpec::Step { t0: 0.02, y0: 0.0, t1: 0.03, y1: 1000.0 })
            .help("Time-varying setpoint tracked by the controller: rotor speed [rpm] in Speed mode or electromagnetic torque [N·m] in Torque mode."),
        enable: func("Drive enable", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
            .help("1 = running, 0 = torque off: the current loops hold zero current and the speed loop is reset (e.g. after a holding brake has engaged). Default: always on."),
        alpha_c: num("Current loop bandwidth", "Gains", "Hz", 300.0)
            .help("Bandwidth of the dq current loops (internal-model design: k_p = 2π·α_c·L, integral gain cancelling the stator pole R/L): the closed current loop is first order with the time constant 1/(2π·α_c) while the voltage is not limited. Keep it below about a tenth of the sampling frequency."),
        alpha_s: num("Speed loop bandwidth", "Gains", "Hz", 10.0)
            .help("Speed PI k_p = 2·(2π·α_s)·J_est, k_i = (2π·α_s)²·J_est: a double closed-loop pole at 2π·α_s when J_est is the true inertia. Keep it well below the current loop bandwidth."),
        j_est: num("Total inertia estimate (0 = motor inertia)", "Gains", "kg·m²", 0.0)
            .help("Inertia used for the speed controller gains: the total inertia the motor accelerates, rotor plus load (a load behind a gear counts with the square of the speed ratio). 0 takes the machine's rotor inertia attribute, which is right only for the built-in mechanics: with the machine's shaft interface wired that attribute is not part of the dynamics, and the model check warns. An estimate r times the true inertia gives ζ = √r (r > 1 slower and over-damped, r < 1 faster and oscillatory)."),
        i_max: num("Current limit (amplitude)", "Limits", "A", 10.0)
            .help("Largest amplitude of the dq current vector (peak phase current). The torque reference is limited to the torque of i_max on the MTPA curve (or at the fixed d current); the channel 'current limited' shows when the limit acts."),
        mtpa: boolean("MTPA (salient machine)", "Limits", true)
            .help("Maximum torque per ampere: the d current of a salient machine (L_d ≠ L_q) is chosen for the least current at the requested torque. Off: the fixed d-axis current reference below, with the q current set for the torque including the reluctance torque of that d current."),
        fw: boolean("Field weakening", "Limits", false)
            .help("Above base speed the d current is lowered so that the steady-state stator voltage of the requested torque stays at 95 % of the voltage limit (the rest is headroom for the current loops), with the q current recomputed so that the torque is kept. The d current is found from the machine's steady-state voltage equation at every sample (plus a slow integral trim on the commanded voltage) and is bounded by −i_max and by the maximum-torque-per-voltage (MTPV) point; beyond that the q current is reduced (MTPV operation, shown as voltage limited). The drive then follows the voltage / current-limit envelope at 0.95·v_max; the speed loop has no steady-state error wherever the reference speed can be reached. 'id field weakening' is the weakening share of the d current."),
        id_ref: num("d-axis current reference", "Limits", "A", 0.0)
            .when("mtpa", &["false"])
            .help("Fixed d-axis current command i_d* [A] when MTPA is off (0 for surface-magnet PMSM; negative values weaken air-gap flux)."),
        k_u: num("Voltage utilization", "Limits", "-", 0.95)
            .help("Voltage limit of the current controllers as a share of the linear range of the modulator: v_max = k_u·V_dc/√3 (SVPWM, DPWM) or k_u·V_dc/2 (SPWM), with the measured DC link voltage. 'modulation index' is |v|/(V_dc/√3); 'voltage demand / limit' is the largest |v_unlimited|/v_max over each output interval (≥ 1: limited), 'voltage limited' the 0/1 flag of the same interval."),
        ts: num("Sampling time (0 = PWM period)", "Timing", "s", 0.0)
            .help("Discrete controller sampling period t_s [s]; 0 synchronizes automatically to one PWM period (1/f_sw) of the connected inverter."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_vhz`.
    pub struct ElVhzParams {
        v_rated: num("Rated line-to-line voltage (RMS)", "Main", "V", 400.0)
            .help("Rated line-to-line RMS stator voltage [V] reached at f_rated; sets the nominal V/Hz slope and upper voltage clamp."),
        f_rated: num("Rated frequency", "Main", "Hz", 50.0)
            .help("Base/rated electrical frequency [Hz] at which the commanded voltage reaches v_rated (field weakens above f_rated)."),
        v_boost: num("Boost voltage at 0 Hz (peak phase)", "Main", "V", 15.0)
            .help("Low-frequency peak phase voltage boost [V] added at 0 Hz to overcome stator I·R_s drop and preserve starting torque."),
        f_ref: func("Frequency reference", "Main", "t [s]", "Hz", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.01, y1: 50.0 })
            .help("Target electrical stator frequency f_ref(t) [Hz] before applying the frequency ramp limit."),
        enable: func("Drive enable", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
            .help("1 = running, 0 = output off: zero voltage and frequency (the frequency ramp starts from zero again when the drive is enabled); there is no current loop, so a machine that is still turning is braked by its own back-EMF through the zero-voltage inverter. Default: always on."),
        ramp: num("Frequency ramp limit", "Main", "Hz/s", 50.0)
            .help("Largest rate of change of the stator frequency (0 = no limit). Channels 'modulation index' (|v|/(V_dc/√3)) 'voltage demand / limit' (|v|/linear range of the modulator, ≥ 1: overmodulated) and the 0/1 flag 'voltage limited' show whether the DC link carries the V/Hz voltage."),
        ts: num("Sampling time (0 = PWM period)", "Timing", "s", 0.0)
            .help("Controller update interval t_s [s]; 0 synchronizes to one PWM period (1/f_sw) of the connected inverter."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_dc_ctrl`.
    pub struct ElDcCtrlParams {
        ref_fn("ref"): func("Speed reference", "Main", "t [s]", "rpm", FnSpec::Step { t0: 0.05, y0: 0.0, t1: 0.06, y1: 1000.0 })
            .help("Target mechanical rotor speed [rpm] tracked by the outer speed PI controller."),
        enable: func("Drive enable", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 })
            .help("1 = running, 0 = torque off: the current loop holds zero current and the speed loop is reset. Default: always on."),
        alpha_c: num("Current loop bandwidth", "Gains", "Hz", 400.0)
            .help("Armature current loop (internal-model design, k_p = 2π·α_c·L_a, back-EMF fed forward): first order with the time constant 1/(2π·α_c) while the armature voltage is within ±V_dc."),
        alpha_s: num("Speed loop bandwidth", "Gains", "Hz", 15.0)
            .help("Speed PI k_p = 2·(2π·α_s)·J_est/k, k_i = (2π·α_s)²·J_est/k: a double closed-loop pole at 2π·α_s when J_est is the true inertia."),
        j_est: num("Total inertia estimate (0 = motor inertia)", "Gains", "kg·m²", 0.0)
            .help("Total inertia the motor accelerates, rotor plus load (a load behind a gear counts with the square of the speed ratio). 0 takes the motor's rotor inertia attribute, which is right only for the built-in mechanics: with the shaft interface wired the model check warns. An estimate r times the true inertia gives ζ = √r."),
        i_max: num("Current limit", "Limits", "A", 5.0)
            .help("Limit of the armature current reference. Channels: 'modulation index' |u|/V_dc, 'voltage demand / limit' (largest |u_unlimited|/V_dc over each output interval, ≥ 1: limited), 'current limited' and 'voltage limited' (0/1 flags)."),
        ts: num("Sampling time (0 = PWM period)", "Timing", "s", 0.0)
            .help("Discrete controller sampling period t_s [s]; 0 synchronizes automatically to one PWM period (1/f_sw) of the connected H-bridge."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_afe_ctrl`.
    pub struct ElAfeCtrlParams {
        ref_fn("ref"): func("DC link voltage reference", "Main", "t [s]", "V", FnSpec::Const { v: 800.0 })
            .help("Target DC-link bus voltage V_dc* [V] regulated by the outer voltage PI loop (must exceed the grid peak line-to-line voltage for boost control)."),
        iq_ref: num("Reactive current reference (q axis)", "Main", "A", 0.0)
            .help("Amplitude of the reactive current: 0 for unity power factor; positive values draw leading (capacitive) current from the grid: the converter then delivers reactive power to the grid (channel 'reactive power' = −1.5·e_d·i_q, negative) and negative values draw lagging (inductive) current."),
        l: num("Filter inductance L", "Plant data", "H", 1e-3)
            .help("Series inductance between grid and converter per phase (used for the current-loop gains and the decoupling)."),
        r: num("Filter resistance R", "Plant data", "Ω", 0.01)
            .help("Per-phase series resistance R [Ω] of the grid boost inductor used in the internal-model current loop design."),
        c_dc: num("DC link capacitance estimate", "Plant data", "F", 2e-3)
            .help("Used for the gains of the DC link voltage loop."),
        f_grid: num("Nominal grid frequency", "Plant data", "Hz", 60.0)
            .help("Feed-forward frequency of the PLL."),
        alpha_c: num("Current loop bandwidth", "Gains", "Hz", 400.0)
            .help("dq current loops: k_p = 2π·α_c·L, k_i = (2π·α_c)²·L/4 (closed loop: a double pole at π·α_c, −3 dB near 1.25·α_c, 13.5 % overshoot on a reference step; the reference from the DC voltage loop is smooth). The converter voltage is limited to k_u·V_dc/√3; 'voltage demand / limit' shows the largest demand per limit, 'voltage limited' the 0/1 flag."),
        alpha_v: num("DC voltage loop bandwidth", "Gains", "Hz", 25.0)
            .help("Closed-loop bandwidth α_v [Hz] of the outer DC-link voltage PI controller; keep well below α_c and the 2×f_grid ripple frequency."),
        pll_bw: num("PLL bandwidth", "Gains", "Hz", 30.0)
            .help("Closed-loop bandwidth [Hz] of the synchronous-reference-frame phase-locked loop tracking the grid voltage angle."),
        i_max: num("Current limit (amplitude)", "Limits", "A", 130.0)
            .help("Maximum peak phase current amplitude [A] limiting the dq current vector reference (sets the 'current limited' flag when active)."),
        k_u: num("Voltage utilization", "Limits", "-", 0.95)
            .help("Maximum fraction of the linear modulator range (v_max = k_u·V_dc/√3 for SVPWM) allowed for the commanded AC voltage vector."),
        ts: num("Sampling time (0 = PWM period)", "Timing", "s", 0.0)
            .help("Discrete controller sampling period t_s [s]; 0 synchronizes to one PWM period (1/f_sw) of the connected three-phase inverter."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `el_dab_ctrl`.
    pub struct ElDabCtrlParams {
        ref_fn("ref"): func("Output voltage reference", "Main", "t [s]", "V", FnSpec::Const { v: 800.0 })
            .help("Target secondary DC bus voltage V_2* [V] regulated by the output voltage PI loop."),
        lk: num("Series inductance L", "Plant data", "H", 50e-6)
            .help("Total series (leakage + added) inductance of the transformer branch, referred to the primary winding."),
        ratio: num("Turns ratio N1/N2", "Plant data", "-", 0.8)
            .help("Primary-to-secondary transformer turns ratio n = N_1/N_2 used in the power-transfer inversion I_2 = n·V_1·D·(1 − D)/(2·f·L)."),
        c_out: num("Output capacitance estimate", "Plant data", "F", 1e-3)
            .help("Used for the gains of the output voltage loop."),
        alpha_v: num("Voltage loop bandwidth", "Gains", "Hz", 100.0)
            .help("Bandwidth of the output voltage loop for an integrating plant (the output capacitor); a stiff battery load makes the closed loop slower."),
        i_max: num("Output current limit", "Limits", "A", 80.0)
            .help("Symmetric limit ±i_max [A] on the commanded secondary output current before mapping to phase shift D."),
        d_max: num("Maximum phase shift D", "Limits", "-", 0.45)
            .help("Fraction of a half period (0.5 = 90° of the fundamental, the maximum power point)."),
        ts: num("Sampling time (0 = switching period)", "Timing", "s", 0.0)
            .help("Discrete controller sampling period t_s [s]; 0 synchronizes to one switching period (1/f_sw) of the connected H-bridge."),
    }
}
