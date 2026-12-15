#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Off-grid solar system over a clear day: a 60-cell PV module directly on an 8s LFP battery (no MPP
/// tracker) feeding a household DC load.
pub fn build() -> Project {
    let mut b = B::new("Off-grid PV system - module, LFP battery and load over a day",
        "Solar home system over a clear day: a 60-cell silicon module (single-diode model fitted to I_sc = 9.5 A, V_oc = 38 V, n = 1.2, R_s = 0.3 Ω, R_sh = 300 Ω, temperature coefficients +0.05 %/K and −0.3 %/K) is wired directly, without an MPP tracker or a charge controller, to an 8s LFP battery (50 A·h, 25.6 V nominal, LFP OCV table, R0 = 3 mΩ and one RC pair per cell) that feeds a household DC load (1.5 A base, 3 A in the morning, 6 A in the evening). The irradiance follows a clear-sky day (peak 970 W/m² at noon); the module (18 kg, 1.63 m², absorptance 0.9) heats up in the sun and is cooled by the wind (h = 12 W/(m²·K) front and back), and its cell temperature lowers its voltage. Results: the battery clamps the module at 25.7–28.8 V, below its 31 V maximum power point, so the module delivers at most 231 W (instead of ≈ 270 W with MPP tracking) and harvests 1.56 kWh over the day; the cells reach 53 °C at noon. The state of charge falls from 40 % to 15 % before sunrise, reaches 100 % in the afternoon (the rising LFP voltage tapers the charge current; there is no charge controller) and ends the day at 34 %. At night about 0.1 A leaks back through the module's diode and shunt (no blocking diode). Look at Module | power, energy and cell temperature, and LFP | state of charge and terminal voltage.",);
    let h = 3600.0;
    // clear-sky irradiance on the module plane
    let sun = FnSpec::Table { pts: vec![[0.0, 0.0], [6.0 * h, 0.0], [7.0 * h, 150.0], [8.0 * h, 380.0], [9.0 * h, 600.0], [10.0 * h, 790.0], [11.0 * h, 920.0], [12.0 * h, 970.0], [13.0 * h, 920.0], [14.0 * h, 790.0], [15.0 * h, 600.0], [16.0 * h, 380.0], [17.0 * h, 150.0], [18.0 * h, 0.0], [24.0 * h, 0.0]] };
    let pv = b.add("el_pv", "Module", 0.0, 0.0, &[("irr", f(sun)), ("area", n(1.63)), ("absorb", n(0.9))]);
    let lfp = FnSpec::Table { pts: vec![[0.0, 2.8], [0.05, 3.1], [0.1, 3.2], [0.3, 3.26], [0.6, 3.3], [0.9, 3.34], [0.97, 3.4], [1.0, 3.6]] };
    let bat = b.add("el_battery", "LFP", 150.0, 0.0, &[("capacity", n(50.0)), ("ocv", f(lfp)), ("r0", n(0.003)), ("n_rc", ch("1 RC pair")), ("r1", n(0.002)), ("c1", n(20000.0)), ("ns", n(8.0)), ("soc0", n(40.0))]);
    // load: 1.5 A base (fridge, router), 6 A in the evening (lights, TV), 3 A in the morning
    let load = FnSpec::Table { pts: vec![[0.0, 1.5], [6.0 * h, 1.5], [6.1 * h, 3.0], [8.0 * h, 3.0], [8.1 * h, 1.5], [18.0 * h, 1.5], [18.1 * h, 6.0], [23.0 * h, 6.0], [23.1 * h, 1.5], [24.0 * h, 1.5]] };
    let dc = b.add("el_isource", "Load", 300.0, 0.0, &[("wave", ch("Function")), ("fn", f(load))]);
    let gnd = b.add("el_ground", "GND", 150.0, 120.0, &[]);
    b.con(pv, "p", bat, "p");
    b.con(dc, "n", bat, "p");
    b.con(pv, "n", gnd, "p");
    b.con(bat, "n", gnd, "p");
    b.con(dc, "p", gnd, "p");
    // module temperature: 18 kg of glass / aluminium, wind convection front and back
    let panel = b.add("th_mass", "ModuleMass", 0.0, 120.0, &[("mode", ch("Mass × specific heat")), ("m", n(18.0)), ("cp", n(900.0)), ("T0", n(288.15))]);
    let air = b.add("th_convection", "Wind", 0.0, 240.0, &[("h", n(12.0)), ("area", n(3.26)), ("Tf", f(FnSpec::Table { pts: vec![[0.0, 288.15], [6.0 * h, 285.15], [15.0 * h, 301.15], [24.0 * h, 289.15]] }))]);
    b.con(pv, "heat", panel, "node");
    b.con(air, "surface", panel, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 24.0 * h;
    s.dt = 30.0;
    s.out_dt = 300.0;
    s.gravity = [0.0; 3];
    b.p
}
