#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Saturable choke driven by a current ramp (0 to 10 A in 0.1 s, then held), heat interface wired to a thermal mass that is
/// connected to ambient through a thermal resistance.
pub fn build() -> Project {
    let mut b = B::new(
        "Saturable choke under a current ramp - flux-current curve and winding heating",
        "A current source ramps from 0 to 10 A in 0.1 s and holds 10 A until 0.2 s through a saturable inductor 'Choke' in the smooth L(i) model: L_diff(i) = L∞ + (L0 − L∞)/(1 + (i/I_sat)^(2n)) with L0 = 10 mH, L∞ = 1 mH, I_sat = 5 A, n = 1 (R = 0.1 Ω at 25 °C, copper coefficient 0.0039 /K). Expected: the flux linkage is ψ(i) = L∞ · i + (L0 − L∞) · I_sat · atan(i / I_sat) (1 mH · 5 A + 9 mH · 5 A · π/4 = 40.3 mWb at 5 A and 59.8 mWb at 10 A), the differential inductance falls from 10 mH at i = 0 to 1 mH + 9 mH/5 = 2.8 mH at 10 A, and the voltage across the choke is R · i + dψ/dt. The heat interface of the choke is wired to a thermal mass 'Core' (1 J/K, 298.15 K) that is connected to a 298.15 K ambient through 2 K/W. The winding resistance follows R(T) = 0.1 Ω · (1 + 0.0039 · (T − 25 °C)) at the winding temperature, and the energy balance of the node holds: C · ΔT + heat that has flowed to ambient = average heat dissipation · 0.2 s, where the average heat dissipation is the sum of the average copper loss and the average core loss.",
    );
    let ibias = b.add("el_isource", "Ibias", 80.0, 200.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.1, 10.0], [0.2, 10.0]] }))]);
    let choke = b.add(
        "el_saturable_inductor",
        "Choke",
        380.0,
        200.0,
        &[("model", ch("Smooth L(i)")), ("l0", n(10e-3)), ("l_inf", n(1e-3)), ("i_sat", n(5.0)), ("sat_n", n(1.0)), ("r", n(0.1)), ("alpha_r", n(0.0039)), ("T_ref", n(25.0))],
    );
    let core = b.add("th_mass", "Core", 380.0, 400.0, &[("c", n(1.0)), ("T0", n(298.15))]);
    let rsa = b.add("th_conduction", "Rsa", 620.0, 400.0, &[("mode", ch("Thermal resistance")), ("r", n(2.0))]);
    let amb = b.add("th_temperature", "Ambient", 840.0, 400.0, &[("T", fc(298.15))]);
    let g1 = b.add("el_ground", "GND0", 80.0, 320.0, &[]);
    let g2 = b.add("el_ground", "GND1", 380.0, 320.0, &[]);
    b.con(ibias, "p", choke, "p");
    b.con(ibias, "n", g1, "p");
    b.con(choke, "n", g2, "p");
    b.con(choke, "heat", core, "node");
    b.con(core, "node", rsa, "a");
    b.con(rsa, "b", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.2;
    s.dt = 1e-4;
    s.out_dt = 1e-3;
    b.p
}
