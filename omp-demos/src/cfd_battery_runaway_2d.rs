#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Thermal runaway of an air-cooled row of Li-ion cells after an internal short: decomposition reactions
/// (Arrhenius kinetics) in the thermal network, cell-to-cell conduction, cooling by the flow of a 2D lattice.
pub fn build() -> Project {
    let mut b = B::new(
        "Thermal runaway of air-cooled Li-ion cells after an internal short (2D CFD + decomposition chemistry + heat transfer)",
        "Three 18650 cells (D = 18 mm, 65 mm long, 42 J/K) stand in a row in a 60 mm cooling-air channel (no-slip walls, 0.3 m/s at 25 °C); `omp-lbm` (D2Q9, 1.5 mm cells, 12 across a cell) computes the flow around them, and each cell is cooled with the film coefficient of its local approach flow (Churchill–Bernstein); the heat it gives the air is carried by the flow as a passive temperature field, so the two downstream cells sit in the wake of the first one and see its warmed air as their approach temperature. Every cell dissipates 0.5 W (discharge) and carries two exothermic decomposition reactions of its electrodes (Arrhenius kinetics after Hatchard et al. 2001): the SEI layer of the anode (400 J, A = 1.67·10¹⁵ 1/s, E_a = 135 kJ/mol) and the cathode–electrolyte reaction (6 kJ, A = 6.67·10¹³ 1/s, E_a = 140 kJ/mol). Neighbouring cells exchange heat through their holder (0.15 W/K). At t = 5 s an internal short starts to dissipate 40 W in cell 1. It heats up within minutes; above ≈ 400 K (≈ 145 s) the SEI decomposition, then the cathode reaction, add heat faster than the air removes it, and the cell runs away (above 500 K at ≈ 230 s) to ≈ 590 K. Its neighbours receive the heat through the holder and through the warm wake: cell 2 passes 400 K at ≈ 320 s with its SEI layer decomposing, and the runaway propagates along the row after the end of the run (extend the end time to 600 s or more to follow it; the run time grows in proportion). Plots: cell temperatures, conversion, reaction rates and heat release of the reactions, film coefficients; CFD view: the flow and wake of the cell row. This is a lumped model: real cells also vent and burn, which adds more heat.",
    );
    let dom = b.add(
        "cfd_domain",
        "Cooling channel",
        420.0,
        480.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.065)),
            ("cells", i(107)),
            // 1.5 mm cells at lattice velocity 0.15: τ = 0.515 as with 1 mm cells at 0.1, but 2.25 × fewer LBM steps
            ("u_lat", n(0.15)),
            ("u_inf", f(FnSpec::Const { v: 0.3 })),
            ("bc_y", ch("No-slip walls")),
            ("T0", n(298.15)),
            // the heat of the cells warms the air (passive temperature field): cells downstream see the plume of
            // those upstream
            ("passive_t", Value::Bool(true)),
            ("frame_px", i(240)),
        ],
    );
    b.set_geom(dom, rect_asset("Cooling channel", [0.0, 0.0], [0.16, 0.06], 0.0));
    let mut masses = vec![];
    for k in 0..3 {
        let col = 120.0 + 300.0 * k as f32;
        let x = -0.04 + 0.022 * k as f64;
        let cell = b.add(
            "cfd_body",
            &format!("Cell {}", k + 1),
            col,
            120.0,
            &[("source", ch("Geometry asset")), ("heat", ch("Forced convection correlation (local flow speed)"))],
        );
        b.set_geom(cell, circle_asset(&format!("Cell {}", k + 1), [x, 0.0], 0.009));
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
    s.t_end = 360.0;
    s.dt = 0.1;
    s.out_dt = 1.0;
    b.p
}
