#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, HEAT_MODES};
use omp_core::gas::chem::CHEM_VOL;
use omp_core::gas::defs::COMP_MODES;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Lean methane combustor (Cantera equilibrium chemistry) feeding the three passes of a finned-tube flue-gas
/// heat exchanger; the tubes sit staggered in a 3D lattice Boltzmann duct (`omp-lbm`) and are cooled by its air.
pub fn build() -> Project {
    let mut b = B::new(
        "Methane combustor with a finned-tube flue-gas heat exchanger in a duct (Cantera + 3D CFD + heat transfer)",
        "Lean premixed combustion (CH4, φ = 0.6) heats three finned tubes in series that a cross-flow of air cools, and the air carries the heat away: air (1.5 g/s, 300 K) and methane (52.6 mg/s, chemical power ṁ·LHV = 52.6 mg/s × 50.0 MJ/kg = 2.63 kW) enter a 1 L combustor that holds its gas at chemical equilibrium (Cantera, GRI-Mech 3.0 species: instant burning, constant-volume equilibrium of the content in every step, the feed mixes in continuously). The flue gas (1.55 g/s) leaves through an orifice (8 mm) into three tube passes in series (50 mL each, orifices between them, the last one open to the stack); every pass is a lumped gas volume whose wall (h·A = 100 W/(m²·K) × 0.02 m² = 2 W/K inside) is the heat node of a thin finned tube (8 J/K). Outside, the air of a 3D duct (0.28 × 0.10 × 0.075 m, no-slip walls, 3 m/s along x, 20 °C) flows across the three tubes (D = 20 mm, 60 mm long with 7.5 mm clearance to the duct walls at both ends, staggered ±15 mm, 70 mm apart): `omp-lbm` (D3Q19 with LES, 112 cells along the duct, 8 cells across a tube) computes the flow, every tube is cooled with the Churchill–Bernstein film coefficient of the approach flow it samples (speed and temperature), over an effective outer area of 0.045 m² (fins, fin efficiency 1, no radiation), and the heat a tube loses enters the air next to it: the duct carries a passive temperature field (finite volumes on the lattice flow, no buoyancy), so the tubes downstream sit in air that the tubes upstream have warmed: tube 3 (y = +15 mm) lies in line behind tube 1, 140 mm downstream, in its warm wake; tube 2 (y = −15 mm) sees air beside it. The tube walls start near their steady temperatures (765 / 585 / 615 K), so the 8 s run settles (tube time constants C/(G_in + G_out) ≈ 2 s). Expected (measured, means over the last 3 s of the 8 s run): the combustor gas at the adiabatic flame temperature of the mixture (Cantera equilibrium, φ = 0.6: 1 669 K), pass 1 ≈ 1 210 K, pass 2 ≈ 890 K, stack ≈ 750 K; tube 1 in the cold inflow: approach speed 3.1 m/s, h ≈ 42.6 W/(m²·K), wall ≈ 765 K, ≈ 900 W; tube 2: approach speed 3.8 m/s (it sits in the gap the first tube leaves), h ≈ 47 W/(m²·K), wall ≈ 585 K, ≈ 625 W; tube 3 in the wake of tube 1: that wake carries tube 1's 900 W in roughly the air of its own frontal stream tube (ρ·U·D·L ≈ 1.204 × 3 × 0.02 × 0.06 = 4.3 g/s, i.e. up to ≈ 200 K warmer, mixing out on the way), so its approach temperature is ≈ 400–600 K and swings with the wake, its heat flow is ≈ 225–260 W on average (0 … 480 W from step to step as the wake meanders; the mean depends on the meandering and differs by ≈ 15 % between runs) instead of ≈ 350 W in cold air, and its wall runs hotter (≈ 615 K, above tube 2). The tube's 'heat flow' (the correlation with the newest approach temperature) and its 'heat into the fluid' (what its thermal node actually lost in the previous step, which the air gets) have the same mean (260 / 263 W) but differ from step to step by that one-step lag. Energy balance of the duct (the check of the coupling): the tubes give the air Σ 'heat into the fluid' ≈ 900 + 625 + 260 ≈ 1.79 kW ('heat into the fluid' of 'Duct'), and 'heat flow out of the box' carries the same (1 795 W against 1 791 W, within 1 %; single frames scatter by ±60 W from the unsteady wakes at the outlet face); the air mass flow ρ·U·A = 1.204 kg/m³ × 3 m/s × 0.0075 m² = 27.1 g/s warms by 1.79 kW / (27.1 g/s × 1005 J/(kg·K)) = 66 K on the mixed mean. The 'Outlet probe' (x = 0.12 m on the axis) sits in the merged wakes of the tubes, not in the mixed mean: ≈ 450 K (440–540 K). Gas side: Σ pass wall heat flows (907 + 628 + 276 = 1 811 W) exceed the tubes' heat to the air by what the tube walls still store (8 J/K × dT/dt each, ≈ 20 W); ≈ 68 % of the fuel power goes to the air. Channels: combustor and pass temperatures, pressures (≈ 1.13 bar in the combustor), wall heat flow and heat release rate; tube wall temperatures; film coefficient, approach speed, heat flow and heat into the fluid of every tube; duct: heat into the fluid, heat flow out of the box; outlet probe temperature. CFD view: temperature in the x–y mid-plane (the warm wakes of the tubes), speed, streamlines.",
    );
    // ---------------------------------------------------------------- gas row (combustor and flue-gas passes)
    let air = b.add("gas_injector", "Air blower", 0.0, 0.0, &[("species", Value::Text("O2:1, N2:3.76".into())), ("flow", f(FnSpec::Const { v: 1.5e-3 })), ("T", n(300.0))]);
    let cmb = b.add(
        "gas_combustor",
        "Combustor",
        200.0,
        0.0,
        &[
            ("v", n(1e-3)),
            ("fuel_in", Value::Text("CH4".into())),
            ("fuel_flow", f(FnSpec::Const { v: 5.26e-5 })),
            ("fuel_T", n(300.0)),
            ("chem", ch(CHEM_VOL[1])),
            ("p0", n(1.13e5)),
            ("T0", n(1700.0)),
            ("comp", ch(COMP_MODES[2])),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(0.6)),
        ],
    );
    b.con(air, "node", cmb, "in");
    let xo = [390.0, 710.0, 1030.0, 1350.0];
    let ori: Vec<u32> = (0..4).map(|k| b.add("gas_orifice", &format!("Orifice {}", k + 1), xo[k], 0.0, &[("d", n(8e-3)), ("cd", n(0.7))])).collect();
    let (xp, p0, t0) = ([550.0, 870.0, 1190.0], [1.09e5, 1.057e5, 1.032e5], [1250.0, 920.0, 700.0]);
    let pass: Vec<u32> = (0..3)
        .map(|k| {
            b.add(
                "gas_volume",
                &format!("Pass {}", k + 1),
                xp[k],
                0.0,
                &[
                    ("v", n(5e-5)),
                    ("p0", n(p0[k])),
                    ("T0", n(t0[k])),
                    ("comp", ch(COMP_MODES[2])),
                    ("fuel", Value::Text("CH4".into())),
                    ("phi", n(0.6)),
                    ("wall", ch("Heat transfer (h·A)")),
                    ("h_wall", n(100.0)),
                    ("a_wall", n(0.02)),
                    ("T_wall", n(293.15)),
                    ("chem", ch(CHEM_VOL[0])),
                ],
            )
        })
        .collect();
    let stack = b.add("gas_ambient", "Stack", 1490.0, 0.0, &[]);
    b.add("gas_setup", "GasSetup", 200.0, -110.0, &[("species_out", Value::Text("O2, CO2, H2O, CO".into()))]);
    b.con(cmb, "out", ori[0], "a");
    for k in 0..3 {
        b.con(ori[k], "b", pass[k], "a");
        b.con(pass[k], "b", ori[k + 1], "a");
    }
    b.con(ori[3], "b", stack, "node");
    // ---------------------------------------------------------------- tube walls (heat nodes)
    // the tube walls start near their steady temperatures (the run is short)
    let tw0 = [765.0, 585.0, 615.0];
    let wall: Vec<u32> = (0..3).map(|k| b.add("th_mass", &format!("Tube {} wall", k + 1), xp[k], 190.0, &[("c", n(8.0)), ("T0", n(tw0[k]))])).collect();
    for k in 0..3 {
        b.con(pass[k], "heat", wall[k], "node");
    }
    // ---------------------------------------------------------------- 3D flow across the tubes
    let dom = b.add(
        "cfd_domain",
        "Duct",
        870.0,
        590.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(112)),
            ("u_inf", f(FnSpec::Const { v: 3.0 })),
            // the tubes narrow the duct by 20 %: the flow between them is faster than the free stream
            ("u_ref", n(5.0)),
            ("bc_y", ch(BCS[2])),
            ("bc_z", ch(BCS[2])),
            ("T0", n(293.15)),
            ("frame_px", i(200)),
            ("vol_cells", i(20000)),
            // the heat of the tubes warms the air (passive temperature: forced convection, no buoyancy)
            ("passive_t", Value::Bool(true)),
        ],
    );
    b.set_geom(dom, box_asset("Duct", [0.0; 3], [0.28, 0.10, 0.075], [0.0; 3]));
    let (tx, ty) = ([-0.07, 0.0, 0.07], [0.015, -0.015, 0.015]);
    for k in 0..3 {
        let tube = b.add(
            "cfd_body",
            &format!("Tube {}", k + 1),
            xp[k],
            380.0,
            &[("source", ch(BODY_SOURCES[1])), ("heat", ch(HEAT_MODES[1])), ("area", n(0.045))],
        );
        b.set_geom(tube, cyl_asset(&format!("Tube {}", k + 1), [tx[k], ty[k], -0.03], [tx[k], ty[k], 0.03], 0.01));
        b.con(tube, "domain", dom, "objects");
        b.con(tube, "heat", wall[k], "node");
    }
    let probe = b.add("cfd_probe", "Outlet probe", 1500.0, 590.0, &[("pos", v3(0.12, 0.0, 0.0))]);
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 8.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    b.p
}
