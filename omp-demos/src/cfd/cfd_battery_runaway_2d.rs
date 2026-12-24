use crate::prelude::*;

/// Thermal runaway of an air-cooled row of Li-ion cells after an internal short: decomposition reactions
/// (Arrhenius kinetics) in the thermal network, cell-to-cell conduction, cooling by the flow of a 2D lattice.
///
/// Reaction data for an 18650 LiCoO2/graphite cell (Hatchard et al. 2001, J. Electrochem. Soc. 148, A755; heats,
/// contents and anode kinetics as tabulated in the open report DOT HS 813 230, 2022, Tables 3 and 6), cell volume
/// 16.5 cm³ with 614 kg/m³ of graphite (10 g):
/// - SEI decomposition: 257 J/g × 10 g × 0.15 ≈ 400 J, A = 1.667e15 1/s, Ea = 135.08 kJ/mol.
/// - Anode–electrolyte: 1714 J/g × 10 g × 0.75 ≈ 13 kJ, A = 2.1e13 1/s, Ea = 135.08 kJ/mol. First order: the
///   original rate also falls with the growing SEI layer, which is left out here, so heat comes earlier and faster.
/// - Cathode–electrolyte: 6 kJ, A = 6.667e13 1/s, Ea = 139.6 kJ/mol.
/// The electrolyte decomposition, venting and combustion are not modelled.
pub fn build() -> Project {
    let mut b = B::new(
        "Thermal runaway of air-cooled Li-ion cells after an internal short (2D CFD + decomposition chemistry + heat transfer)",
        "Does the runaway of one shorted cell spread along an air-cooled row, and how weak must the thermal path \
         between cells be to stop it? Three 18650 cells (D = 18 mm, 65 mm long, 42 J/K) stand in a 60 mm cooling-air \
         channel (0.3 m/s at 25 °C). From t = 5 s an internal short dissipates 40 W in cell 1. `omp-lbm` (D2Q9, \
         1.5 mm cells, 12 across a cell) computes the flow; each cell is cooled with the Churchill-Bernstein film \
         coefficient of its local approach flow, and the heat it gives the air is carried downstream as a passive \
         temperature field. Every cell dissipates 0.5 W and carries three first-order decomposition reactions (SEI \
         400 J, anode-electrolyte 13 kJ, cathode-electrolyte 6 kJ, kinetics after Hatchard et al. 2001); \
         neighbours exchange heat through their holder. Cases: holder conductance 0.15, 0.05 and 0.02 W/K. Expected: \
         cell 1 runs away when the reactions release heat faster than the air removes it; with the stiffest holder \
         its neighbours follow one after another, weaker holders delay or stop the propagation. Plots: cell \
         temperatures, conversion and heat release of the reactions, film coefficients; CFD view: flow and warm \
         wake of the row. A lumped-cell model: no temperature gradient inside a cell, no venting or combustion, and \
         without the SEI-layer brake of the published anode kinetics it releases heat earlier and faster.",
    );
    let dom = b.add(
        "cfd_domain",
        "Cooling channel",
        500.0,
        540.0,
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
        let col = 120.0 + 380.0 * k as f32;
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
        let an = b.add("th_reaction", &format!("Cell {} anode reaction", k + 1), col + 200.0, 420.0, &[("q_total", n(13000.0)), ("a", n(2.1e13)), ("ea", n(135.08)), ("order", n(1.0))]);
        let cat = b.add("th_reaction", &format!("Cell {} cathode reaction", k + 1), col + 160.0, 300.0, &[("q_total", n(6000.0)), ("a", n(6.667e13)), ("ea", n(139.6)), ("order", n(1.0))]);
        b.con(cell, "domain", dom, "objects");
        b.con(cell, "heat", m, "node");
        for c in [joule, sei, an, cat] {
            b.con(c, "node", m, "node");
        }
        masses.push(m);
    }
    for k in 0..2 {
        let g = b.add("th_conduction", &format!("Holder {}–{}", k + 1, k + 2), 310.0 + 380.0 * k as f32, 220.0, &[("mode", ch("Thermal conductance")), ("g", Value::Param("holder_g".into()))]);
        b.con(g, "a", masses[k], "node");
        b.con(g, "b", masses[k + 1], "node");
    }
    let short = b.add("th_heat_source", "Internal short (cell 1)", 40.0, 300.0, &[("P", f(FnSpec::Step { t0: 5.0, y0: 0.0, t1: 6.0, y1: 40.0 }))]);
    b.con(short, "node", masses[0], "node");
    // cell cans in their holder (drawn only; the flow sees the 2D circles of the cells)
    let holder = b.add("body", "CellHolder", -60.0, 120.0, &[("fixed", yes())]);
    import_step(&mut b, holder, "cell_row_holder");
    let probe = b.add("cfd_probe", "Wake probe", 860.0, 540.0, &[("pos", v3(0.04, 0.0, 0.0))]);
    b.con(probe, "domain", dom, "objects");
    b.p.cases.cases = vec![Case::new("Holder 0.15 W/K"), Case::new("Holder 0.05 W/K"), Case::new("Holder 0.02 W/K")];
    b.p.cases.params = vec![CaseParam {
        name: "holder_g".into(),
        unit: "W/K".into(),
        description: "thermal conductance of the holder between neighbouring cells".into(),
        values: vec![0.15, 0.05, 0.02],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 420.0;
    s.dt = 0.1;
    s.out_dt = 1.0;
    b.p
}
