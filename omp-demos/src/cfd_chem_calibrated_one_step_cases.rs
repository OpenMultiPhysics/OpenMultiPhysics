#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, DIMS};
use omp_core::cfd::react::REACTIONS;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Dilute hydrogen in a hot-air plug-flow channel, burning by a global one-step reaction whose rate is calibrated to the ignition delays that
/// Cantera computes with GRI-Mech 3.0 (rate multiplier and activation energy from two constant-volume ignition delays), against the
/// first-order plug-flow reactor and the Westbrook-Dryer (1981) rate.
///
/// With the concentrations of the ideal gas at the pressure p of the Gas Setup, the rate of the one-step reaction is
/// k(T) = k(T_ref)·(T_ref/T)^0.5·exp(−(E_a/R)(1/T − 1/T_ref)) (the O2 concentration to the power 0.5 gives the T^−0.5) and the
/// conversion of a plug-flow reactor of residence time tau = L/u is X = 1 − exp(−k·tau) (Levenspiel, Chemical Reaction Engineering, ch. 5).
pub fn build() -> Project {
    let mut b = B::new(
        "Hydrogen oxidation in a hot-air channel - one-step kinetics calibrated to Cantera ignition delays (2D CFD + Cantera, cases)",
        "Hot air at T₀ (950, 1000 or 1050 K) and 1 atm carrying 0.4 % hydrogen by volume (Y_H2 = 2.81·10⁻⁴) flows at u = 1 m/s through a channel 0.2 m long and 20 mm high (periodic upper and lower faces: a plug-flow reactor; 200 × 20 cells of 1 mm, no heat of reaction: isothermal kinetics at T₀). \
The hydrogen burns in the lattice by the one-step reaction H2 + ½ O2 → H2O whose rate is not the tabulated Westbrook–Dryer rate: the domain's 'Reactions in the flow' is set to 'Global one-step (calibrated to Cantera ignition delay)', so that the rate multiplier and the activation energy are fitted to the constant-volume ignition delays of stoichiometric (φ = 1) hydrogen–air that Cantera computes with GRI-Mech 3.0 at 950 K and 1150 K and 1 atm \
(the run log reports 8.906 ms and 59.8 µs: rate × 3477, E_a = 251.9 kJ/mol). Case parameters [T] (the domain's T₀) and [rx] (the reaction model). Analytic checks: with the ideal-gas concentrations the rate of the first-order step is k(T) = k(1000 K)·(1000/T)^0.5·exp(−(E_a/R)(1/T − 1/1000)) = 1.444 / 6.932 / 28.63 1/s at 950 / 1000 / 1050 K \
(the log prints exactly these k(T₀), which also checks the activation energy: ln(k(1050)/k(1000)) = 1.4185 = 1.4429 − 0.5·ln 1.05); the residence time of the reactor between the far-field layers (L = 0.198 m) is τ = 0.198 s and the plug-flow conversion X = 1 − exp(−k·τ) = 0.2486 / 0.7466 / 0.9966, \
measured with the domain channel 'H2 conversion' (burned over what entered): 0.2482 / 0.7449 / 0.9963 (the lattice reacts after blocks of LBM steps and axial diffusion adds a small lag: −0.0004, −0.0017 and −0.0003). The mid probe (99 mm from the inflow face) reads Y_H2 = 1.404·10⁻⁴ at 1000 K against (1 − X)·Y_H2,0 = 1.416·10⁻⁴ from 1 − exp(−k·0.099) = 0.4965, the exit probe (194 mm) 7.29·10⁻⁵ against 7.33·10⁻⁵. \
The fourth case burns the same mixture at 1000 K with the Westbrook–Dryer rate (k = 644.8 1/s): it converts all hydrogen (X = 1.000), 93 times faster than the rate calibrated to the detailed mechanism at φ = 1, which is why the calibrated rate matters. \
The calibration needs Cantera and a temperature range in which the mixture ignites within 0.1 s (with 800 K as the lower calibration temperature it does not: the model then falls back to the Westbrook–Dryer rates and logs a warning). Each case runs in 3 to 7 s.",
    );
    b.add("gas_setup", "Gas Setup (GRI-Mech 3.0, 1 atm)", 120.0, 0.0, &[]);
    let dom = b.add(
        "cfd_domain",
        "Isothermal channel",
        420.0,
        260.0,
        &[
            ("dim", ch(DIMS[0])),
            ("depth", n(0.1)),
            ("cells", i(200)),
            ("fluid", ch("Custom")),
            ("rho", n(0.3524)),
            ("nu", n(1.18e-4)),
            ("k", n(0.0663)),
            ("cp", n(1142.0)),
            ("beta", n(1.0 / 1000.0)),
            ("gravity", Value::Bool(false)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[1])),
            ("T0", Value::Param("T".into())),
            ("y_amb", Value::Text("H2:0.004, O2:0.2092, N2:0.7868".into())),
            ("reaction", Value::Param("rx".into())),
            ("r_fuels", Value::Text("H2".into())),
            ("cal_T1", n(950.0)),
            ("cal_T2", n(1150.0)),
            ("cal_p", n(101325.0)),
            ("cal_phi", n(1.0)),
            ("frame_px", i(400)),
        ],
    );
    b.set_geom(dom, rect_asset("Isothermal channel", [0.0, 0.0], [0.2, 0.02], 0.0));
    let mid = b.add("cfd_probe", "Mid probe (100 mm)", 120.0, 400.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    let exit = b.add("cfd_probe", "Exit probe (195 mm)", 720.0, 400.0, &[("pos", v3(0.095, 0.0, 0.0))]);
    b.con(mid, "domain", dom, "objects");
    b.con(exit, "domain", dom, "objects");
    let cal = REACTIONS[2];
    let combos = [(cal, 950.0, "Calibrated, 950 K"), (cal, 1000.0, "Calibrated, 1000 K"), (cal, 1050.0, "Calibrated, 1050 K"), (REACTIONS[1], 1000.0, "Westbrook-Dryer, 1000 K")];
    b.p.cases.cases = combos.iter().map(|c| Case { name: c.2.into(), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "T".into(), unit: "K".into(), description: "temperature of the air in the channel".into(), values: combos.iter().map(|c| c.1).collect() }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "rx".into(),
        description: "reaction model of the lattice".into(),
        options: REACTIONS.iter().map(|s| s.to_string()).collect(),
        values: combos.iter().map(|c| c.0.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    b.p
}
