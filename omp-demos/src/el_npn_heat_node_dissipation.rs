#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Common-emitter NPN stage (10 V supply, 47 ohm collector resistor, 4.3 kohm base resistor from 5 V) whose heat interface feeds a
/// 2 J/K thermal mass without a path to ambient: the node energy is the time integral of the transistor dissipation.
pub fn build() -> Project {
    let mut b = B::new(
        "NPN transistor dissipation V_CE I_C + V_BE I_B heating a thermal node",
        "A generic small-signal NPN is biased in the forward-active region: a 10 V supply feeds the collector through 47 Ω and a 5 V source feeds the base through 4.3 kΩ, the emitter is grounded. The heat interface of the transistor is wired to a thermal mass 'Die' of 2 J/K at 298.15 K that has no connection to ambient, so everything the transistor dissipates stays in the node. Expected: the terminal voltages follow the resistor loops, V_CE = 10 V − 47 Ω · I_C and V_BE = 5 V − 4.3 kΩ · I_B (about 6.0 V, 0.83 V at 85 mA and 1 mA); the dissipation is P = V_CE · I_C + V_BE · I_B ≈ 0.51 W; the energy balance of the node is C · ΔT = ∫ P dt, i.e. about 51.7 J and a rise of about 26 K in 100 s. The junction temperature is the node temperature; as it rises V_BE falls and the collector current grows (thermal feedback, P increases by about 2 % over the run).",
    );
    let vcc = b.add("el_vsource", "Vcc", 80.0, 100.0, &[("dc", n(10.0))]);
    let rc = b.add("el_resistor", "Rc", 300.0, 100.0, &[("r", n(47.0))]);
    let q1 = b.add("el_npn", "Q1", 520.0, 200.0, &[("preset", ch("Generic Small-Signal NPN"))]);
    let vbb = b.add("el_vsource", "Vbb", 80.0, 300.0, &[("dc", n(5.0))]);
    let rb = b.add("el_resistor", "Rb", 300.0, 300.0, &[("r", n(4300.0))]);
    let die = b.add("th_mass", "Die", 520.0, 360.0, &[("c", n(2.0)), ("T0", n(298.15))]);
    let mut k = 0;
    let mut gnd = |b: &mut B, x: f32, y: f32, comp: u32, iface: &str| {
        let g = b.add("el_ground", &format!("GND{}", k), x, y, &[]);
        b.con(comp, iface, g, "p");
        k += 1;
    };
    b.con(vcc, "p", rc, "p");
    b.con(rc, "n", q1, "c");
    gnd(&mut b, 80.0, 40.0, vcc, "n");
    b.con(vbb, "p", rb, "p");
    b.con(rb, "n", q1, "b");
    gnd(&mut b, 80.0, 380.0, vbb, "n");
    gnd(&mut b, 600.0, 200.0, q1, "e");
    b.con(q1, "heat", die, "node");
    b.p.study.circuit.dc_init = true;
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 100.0;
    s.dt = 0.5;
    s.out_dt = 1.0;
    b.p
}
