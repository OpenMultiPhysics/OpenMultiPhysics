#![allow(unused_imports)]
use super::*;
use omp_core::chem::{FLAME_BURNER, FLAME_COUNTERFLOW, MECHS, R_PSR};
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Cantera steady perfectly stirred reactor (PSR) with reaction-rate-of-progress (ROP) and
/// kinetic-sensitivity diagnostics, alongside 1D burner-stabilized premixed and axisymmetric
/// counterflow diffusion flames.
///
/// Analytic / reference checks (all at $p = 101\,325\text{ Pa}$):
/// 1. `CH4_PSR`: stoichiometric $\text{CH}_4$/air (`gri30.yaml`, $T_{\text{in}} = 300\text{ K}$,
///    $\tau_{\text{res}} = 50\text{ ms}$, $V = 1\text{ L}$, adiabatic $\dot{Q}_{\text{loss}} = 0$).
///    Steady burning branch reaches $T_{\text{out}} \approx 2150\text{–}2225\text{ K}$ with exact
///    first-law enthalpy conservation $h(T_{\text{out}}, p, Y_{\text{out}}) = h(T_{\text{in}}, p, Y_{\text{in}})$,
///    and ROP ranks the top net reaction rates ($q_i = q_{f,i} - q_{r,i}$). Switching `reactor` to
///    a closed reactor or shock tube at elevated $T_0$ activates the pre-configured CVODES kinetic
///    sensitivity ranking (`compute_sensitivity = true`, target `OH`).
/// 2. `H2_Burner`: 1D burner-stabilized stoichiometric $\text{H}_2$/air premixed flame
///    (`h2o2.yaml`, $T_{\text{burner}} = 373\text{ K}$, $\dot{m}'' = 0.40\text{ kg/(m}^2\text{·s)}$,
///    $L = 30\text{ mm}$). Sub-adiabatic burning profile with $T(0) = 373\text{ K}$,
///    $T_{\max} \in [1500, 2500]\text{ K}$, and positive volumetric heat release rate $\text{HRR}(z)$.
/// 3. `H2_Counterflow`: 1D opposed-jet diffusion flame (`h2o2.yaml`, 50/50 $\text{H}_2$/$\text{N}_2$
///    fuel at $0.15\text{ kg/(m}^2\text{·s)}$ vs air at $0.35\text{ kg/(m}^2\text{·s)}$, gap $L = 20\text{ mm}$,
///    $300\text{ K}$). Produces spatial $T(z), Y_k(z)$ and Bilger mixture-fraction flamelet profiles
///    $T(Z), Y_k(Z)$ peaking near $Z_{\text{st}} \approx 0.185$ with $T_{\max} \in [1500, 2700]\text{ K}$.
pub fn build() -> Project {
    let mut b = B::new(
        "Cantera steady PSR, kinetics diagnostics and 1D flames",
        "Showcases Cantera advanced kinetics and 1D flame solvers at 1 atm (101 325 Pa). \
(1) CH4_PSR: steady perfectly stirred reactor (Perfectly stirred reactor (steady PSR)) burning \
stoichiometric CH4/air (gri30.yaml, T_in = 300 K, tau_res = 50 ms, V = 1 L, adiabatic) with \
rate-of-progress (ROP) diagnostics and sensitivity configuration enabled. Analytic check: burning \
branch reaches T_out ~ 2150-2225 K (adiabatic flame temperature ~ 2225 K) with conserved enthalpy \
h_out = h_in and exact net ROP q_i = q_f,i - q_r,i; switch Reactor mode to Constant pressure or \
Shock tube at high T0 to inspect CVODES normalized sensitivity for T and OH. \
(2) H2_Burner: 1D burner-stabilized premixed H2/air flame (h2o2.yaml, T_burner = 373 K, \
mdot_flux = 0.40 kg/(m^2*s), L = 30 mm) resolving T(z), HRR(z) and species mass fractions \
(sub-adiabatic T_max in 1500-2500 K). \
(3) H2_Counterflow: 1D axisymmetric opposed-jet diffusion flame (h2o2.yaml, H2:0.5/N2:0.5 at \
0.15 kg/(m^2*s) vs air at 0.35 kg/(m^2*s), gap 20 mm, 300 K) producing spatial and Bilger \
mixture-fraction flamelet profiles T(Z) and Y_k(Z) peaking near Z_st ~ 0.185 (T_max in 1500-2700 K). \
Needs Cantera.",
    );

    b.add(
        "chem_reactor",
        "CH4_PSR",
        140.0,
        180.0,
        &[
            ("mech", ch(MECHS[0])),
            ("fuel", txt("CH4")),
            ("phi", n(1.0)),
            ("T0", n(300.0)),
            ("p0", n(101_325.0)),
            ("reactor", ch(R_PSR)),
            ("tau_res", n(0.05)),
            ("q_loss", n(0.0)),
            ("v", n(1e-3)),
            ("species", txt("CH4, O2, CO2, H2O, CO, OH")),
            ("compute_rop", yes()),
            ("compute_sensitivity", yes()),
            ("sens_species", txt("OH")),
        ],
    );

    b.add(
        "chem_flame",
        "H2_Burner",
        340.0,
        180.0,
        &[
            ("mech", ch(MECHS[1])),
            ("flame_mode", ch(FLAME_BURNER)),
            ("fuel", txt("H2")),
            ("phi", n(1.0)),
            ("T0", n(373.0)),
            ("p0", n(101_325.0)),
            ("mdot_flux", n(0.40)),
            ("length", n(0.03)),
            ("species", txt("H2, O2, H2O, OH")),
        ],
    );

    b.add(
        "chem_flame",
        "H2_Counterflow",
        540.0,
        180.0,
        &[
            ("mech", ch(MECHS[1])),
            ("flame_mode", ch(FLAME_COUNTERFLOW)),
            ("fuel", txt("H2:0.5, N2:0.5")),
            ("oxidizer", txt("O2:1, N2:3.76")),
            ("phi", n(1.0)),
            ("T0", n(300.0)),
            ("T_ox", n(300.0)),
            ("p0", n(101_325.0)),
            ("width", n(0.02)),
            ("mdot_fuel", n(0.15)),
            ("mdot_ox", n(0.35)),
            ("scale_a", n(1.0)),
            ("scale_b", n(1.0)),
            ("n", i(1)),
            ("species", txt("H2, O2, H2O, OH")),
        ],
    );

    b.p.study.kind = StudyKind::Static;
    b.p
}
