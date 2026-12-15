#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Power cycling of an inverter IGBT module: junction temperature from a two-stage heat path, bond-wire
/// life (LESIT) and die-attach solder life (Norris-Landzberg) from the rainflow-counted temperature cycles.
pub fn build() -> Project {
    let mut b = B::new(
        "Inverter power module power cycling - bond-wire LESIT life",
        "Active power cycling of an IGBT inverter module: the chip loses P = 500 W for 2 s and 0 W for 2 s (150 cycles in 600 s). Heat path: junction (C_j = 2 J/K) -> R_jc = 0.12 K/W -> base plate (400 J/K) -> R_ch = 0.05 K/W -> coolant at 65 C. The junction follows P R_jc with the time constant tau = R_jc C_j = 0.24 s, so each cycle swings dT_j = P R_jc tanh(T/(4 tau)) = 60 K (+- 1.5 K of base plate ripple) around a mean that creeps up by P/2 R_ch = 12.5 K as the base plate warms (tau = 20 s). The two life monitors read the junction temperature: the Bond-wire monitor counts the cycles by ASTM E1049 rainflow and consumes 1/N of the life per cycle with the LESIT constants of Held et al. (1997) N = 3.025e5 dT^-5.039 exp(Ea/(kB Tjm)), Ea = 9.89e-20 J (about 4.9e4 cycles at dT = 60.5 K, Tjm = 380 K), the Solder monitor evaluates the die-attach layer with the Norris-Landzberg law for SAC solder. Checks (a 2-stage simulation of this model gives): 150 counted cycles, 60.6 K swing of the full cycles around 380 K, the first heat-up from the coolant temperature as the largest half cycle (72.8 K), bond-wire damage 3.1e-3 per 600 s run (life 53 h if the profile repeats), die-attach solder damage 1.6e-3.",
    );
    // mission loss pulses: 2 s on, 2 s off, 0.05 s edges
    let (p_on, t_per, t_edge, cycles) = (500.0, 4.0, 0.05, 150);
    let mut pts: Vec<[f64; 2]> = vec![[0.0, 0.0]];
    for k in 0..cycles {
        let t0 = k as f64 * t_per;
        pts.push([t0 + t_edge, p_on]);
        pts.push([t0 + 0.5 * t_per, p_on]);
        pts.push([t0 + 0.5 * t_per + t_edge, 0.0]);
        pts.push([t0 + t_per, 0.0]);
    }
    let loss = b.add("th_heat_source", "IGBT losses", 60.0, 140.0, &[("P", f(FnSpec::Table { pts }))]);
    let tj = b.add("th_mass", "Junction", 260.0, 140.0, &[("c", n(2.0)), ("T0", n(338.15))]);
    let rjc = b.add("th_conduction", "Rth_jc", 440.0, 140.0, &[("mode", ch("Thermal resistance")), ("r", n(0.12))]);
    let base = b.add("th_mass", "BasePlate", 620.0, 140.0, &[("c", n(400.0)), ("T0", n(338.15))]);
    let rch = b.add("th_conduction", "Rth_ch", 620.0, 300.0, &[("mode", ch("Thermal resistance")), ("r", n(0.05))]);
    let cool = b.add("th_temperature", "Coolant", 440.0, 300.0, &[("T", f(FnSpec::Const { v: 338.15 }))]);
    b.con(loss, "node", tj, "node");
    b.con(tj, "node", rjc, "a");
    b.con(rjc, "b", base, "node");
    b.con(base, "node", rch, "a");
    b.con(rch, "b", cool, "node");
    b.add(
        "ctl_life_bondwire",
        "Bond-wire life",
        260.0,
        340.0,
        &[("meas", txt("Junction | temperature")), ("model", ch("LESIT (Coffin-Manson-Arrhenius)")), ("gate", n(2.0)), ("t_skip", n(0.0))],
    );
    b.add(
        "ctl_life_solder",
        "Die-attach solder",
        60.0,
        340.0,
        &[("meas", txt("Junction | temperature")), ("preset", ch("SAC305 (Pan et al.)")), ("gate", n(2.0)), ("n_ref", n(3000.0)), ("dt_ref", n(165.0)), ("f_ref", n(24.0)), ("tmax_ref", n(398.15))],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 600.0;
    s.dt = 0.05;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
