#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Thermal runaway of an air-cooled row of Li-ion cells after an internal short: decomposition reactions
/// (Arrhenius kinetics) in the thermal network, cell-to-cell conduction, cooling by the flow of a 2D lattice.
pub fn build() -> Project {
    let mut b = B::new(
        "Thermal runaway of air-cooled Li-ion cells after an internal short (2D CFD + decomposition chemistry + heat transfer)",
        "Three 18650 cells (D = 18 mm, 65 mm long, 42 J/K) stand in a row in a 60 mm cooling-air channel (no-slip walls, 0.3 m/s at 25 °C); FluidX3D (D2Q9) computes the flow around them, and each cell is cooled with the film coefficient of its local approach flow (Churchill–Bernstein): the two downstream cells sit in the wake of the first one. Every cell dissipates 0.5 W (discharge) and carries two exothermic decomposition reactions of its electrodes (Arrhenius kinetics after Hatchard et al. 2001): the SEI layer of the anode (400 J, A = 1.67·10¹⁵ 1/s, E_a = 135 kJ/mol) and the cathode–electrolyte reaction (6 kJ, A = 6.67·10¹³ 1/s, E_a = 140 kJ/mol). Neighbouring cells exchange heat through their holder (0.15 W/K). At t = 5 s an internal short starts to dissipate 40 W in cell 1. It heats up within minutes; above ≈ 400 K the SEI decomposition, then the cathode reaction, add heat faster than the air removes it, and the cell runs away (above 500 K at ≈ 230 s) to ≈ 615 K. Its neighbours receive the heat through the holder and the runaway propagates: cell 2 runs away at ≈ 555 s (≈ 570 K), cell 3 is at ≈ 400 K at the end with its SEI layer decomposing (extend the end time to follow it). Plots: cell temperatures, conversion, reaction rates and heat release of the reactions, film coefficients; CFD view: the flow and wake of the cell row. This is a lumped model: real cells also vent and burn, which adds more heat.",
    );
    let dom = b.add(
        "cfd_domain",
        "Cooling channel",
        420.0,
        480.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("size", v3(0.16, 0.06, 0.065)),
            ("cells", i(160)),
            ("u_inf", f(FnSpec::Const { v: 0.3 })),
            ("bc_y", ch("No-slip walls")),
            ("T0", n(298.15)),
            ("frame_px", i(240)),
        ],
    );
    let mut masses = vec![];
    for k in 0..3 {
        let col = 120.0 + 300.0 * k as f32;
        let x = -0.04 + 0.022 * k as f64;
        let cell = b.add("cfd_body", &format!("Cell {}", k + 1), col, 120.0, &[("shape", ch("Sphere / circle")), ("radius", n(0.009)), ("pos", v3(x, 0.0, 0.0)), ("heat", ch("Forced convection correlation (local flow speed)"))]);
        let m = b.add("th_mass", &format!("Cell {} heat capacity", k + 1), col, 300.0, &[("c", n(42.0)), ("T0", n(298.15))]);
        let joule = b.add("th_heat_source", &format!("Cell {} discharge loss", k + 1), col - 80.0, 420.0, &[("P", f(FnSpec::Const { v: 0.5 }))]);
        let sei = b.add("th_reaction", &format!("Cell {} SEI decomposition", k + 1), col + 60.0, 420.0, &[("q_total", n(400.0)), ("a", n(1.667e15)), ("ea", n(135.08)), ("order", n(1.0))]);
        let cat = b.add("th_reaction", &format!("Cell {} cathode reaction", k + 1), col + 160.0, 300.0, &[("q_total", n(6000.0)), ("a", n(6.667e13)), ("ea", n(139.6)), ("order", n(1.0))]);
        b.con(cell, "domain", dom, "objects");
        b.con(cell, "heat", m, "node");
        for c in [joule, sei, cat] {
            b.con(c, "node", m, "node");
        }
        masses.push(m);
    }
    for k in 0..2 {
        let g = b.add("th_conduction", &format!("Holder {}–{}", k + 1, k + 2), 270.0 + 300.0 * k as f32, 220.0, &[("mode", ch("Thermal conductance")), ("g", n(0.15))]);
        b.con(g, "a", masses[k], "node");
        b.con(g, "b", masses[k + 1], "node");
    }
    let short = b.add("th_heat_source", "Internal short (cell 1)", 40.0, 300.0, &[("P", f(FnSpec::Step { t0: 5.0, y0: 0.0, t1: 6.0, y1: 40.0 }))]);
    b.con(short, "node", masses[0], "node");
    let probe = b.add("cfd_probe", "Wake probe", 700.0, 480.0, &[("pos", v3(0.04, 0.0, 0.0))]);
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 600.0;
    s.dt = 0.05;
    s.out_dt = 1.0;
    b.p
}
