#![allow(unused_imports)]
use super::*;
use crate::cfd::defs::{BCS, DIMS, HEAT_MODES, SHAPES, SLICES};
use crate::gas::chem::CHEM_VOL;
use crate::gas::defs::COMP_MODES;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// Lean methane combustor (Cantera equilibrium chemistry) feeding the three passes of a finned-tube flue-gas
/// heat exchanger; the tubes sit staggered in a 3D lattice Boltzmann duct (FluidX3D) and are cooled by its air.
pub fn build() -> Project {
    let mut b = B::new(
        "Methane combustor with a finned-tube flue-gas heat exchanger in a duct (Cantera + 3D CFD + heat transfer)",
        "Lean premixed combustion (CH4, φ = 0.6) heats three finned tubes in series: air (1.5 g/s, 300 K) and methane (52.6 mg/s, chemical power ṁ·LHV = 2.63 kW) enter a 1 L combustor that holds its gas at chemical equilibrium (Cantera, GRI-Mech 3.0 species: instant burning, constant-volume equilibrium of the content in every step, the feed mixes in continuously). The flue gas (1.55 g/s) leaves through an orifice (8 mm) into three tube passes in series (50 mL each, orifices between them, last one open to the atmosphere); every pass is a lumped gas volume whose wall (h·A = 100 W/(m²·K) × 0.02 m² = 2 W/K inside) is the heat node of a thin finned tube (8 J/K). Outside, the air of a 3D duct (0.28 × 0.10 × 0.075 m, no-slip walls, 3 m/s along x, 20 °C) flows across the three tubes (D = 20 mm, 60 mm long with 7.5 mm clearance to the duct walls at both ends, staggered ±15 mm, 70 mm apart): FluidX3D (D3Q19 with LES, 112 cells along the duct, 8 cells across a tube) computes the flow, and every tube is cooled with the Churchill–Bernstein film coefficient of the approach flow it samples, over an effective outer area of 0.045 m² (fins, fin efficiency taken as 1; radiation neglected). The tubes in the wake of the first one see a slower approach flow and a lower film coefficient. Expected (steady state, mean c_p ≈ 1.03 + 0.00015·T kJ/(kg·K), approach speeds 3.6 / 2.8 / 3.0 m/s: h ≈ 46 / 40 / 42 W/(m²·K), G_out ≈ 2.1 / 1.8 / 1.9 W/K; with all three at the free-stream 3 m/s: 42 W/(m²·K), 1.9 W/K): the combustor gas is at the adiabatic flame temperature of the mixture (Cantera HP equilibrium from 300 K, φ = 0.6: ≈ 1 700 K; the c_p balance above gives 1 730 K), pass 1 ≈ 1 250 K, pass 2 ≈ 920 K, pass 3 ≈ 700 K, tube walls ≈ 760–790 K, ≈ 620 K and ≈ 500 K, heat to the tubes ≈ 950 / 600 / 400 W, together ≈ 1.95 kW (≈ 74 % of the fuel power); energy balance: Σ heat to the tubes = ṁ·(h_in − h_stack) = ṁ·c_p·(T_comb − T_stack) ≈ 1.9 kW. Tube time constants ≈ 2.6–2.9 s, so the 15 s run settles. Channels: combustor and pass temperatures, pressures (≈ 1.13 bar in the combustor), wall heat flow and heat release rate; tube wall temperatures; film coefficient, approach speed and heat flow of every tube. CFD view: speed in the x–y mid-plane (wakes behind the tubes), streamlines.",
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
    b.con(air, "port", cmb, "in");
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
                    ("t_wall", n(293.15)),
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
    b.con(ori[3], "b", stack, "port");
    // ---------------------------------------------------------------- tube walls (heat nodes)
    let wall: Vec<u32> = (0..3).map(|k| b.add("th_mass", &format!("Tube {} wall", k + 1), xp[k], 190.0, &[("c", n(8.0)), ("T0", n(293.15))])).collect();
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
            ("size", v3(0.28, 0.10, 0.075)),
            ("cells", i(112)),
            ("u_inf", f(FnSpec::Const { v: 3.0 })),
            // the tubes narrow the duct by 20 %: the flow between them is faster than the free stream
            ("u_ref", n(5.0)),
            ("bc_y", ch(BCS[2])),
            ("bc_z", ch(BCS[2])),
            ("slice", ch(SLICES[0])),
            ("T0", n(293.15)),
            ("frame_px", i(200)),
            ("vol_cells", i(20000)),
        ],
    );
    let (tx, ty) = ([-0.07, 0.0, 0.07], [0.015, -0.015, 0.015]);
    for k in 0..3 {
        let tube = b.add(
            "cfd_body",
            &format!("Tube {}", k + 1),
            xp[k],
            380.0,
            &[("shape", ch(SHAPES[3])), ("radius", n(0.01)), ("length", n(0.06)), ("pos", v3(tx[k], ty[k], 0.0)), ("heat", ch(HEAT_MODES[1])), ("area", n(0.045))],
        );
        b.con(tube, "domain", dom, "objects");
        b.con(tube, "heat", wall[k], "node");
    }
    let probe = b.add("cfd_probe", "Outlet probe", 1500.0, 590.0, &[("pos", v3(0.12, 0.0, 0.0))]);
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 15.0;
    s.dt = 0.01;
    s.out_dt = 0.1;
    b.p
}
