use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, HEAT_MODES};
use omp_core::gas::chem::CHEM_VOL;
use omp_core::gas::defs::COMP_MODES;

/// Lean methane combustor (Cantera equilibrium chemistry) feeding the three passes of a finned-tube flue-gas
/// heat exchanger; the tubes sit staggered in a 3D lattice Boltzmann duct (`omp-lbm`) and are cooled by its air.
/// Fins of the three tubes (25 discs of 38 mm per tube, 0.8 mm thick: with the bare tube 0.045 m² per tube), drawn
/// only: the lattice voxelizes the bare 20 mm cylinders.
fn fins_asset(tx: [f64; 3], ty: [f64; 3]) -> GeometryAsset {
    let mut discs: Vec<(String, GeomOp)> = Vec::new();
    for k in 0..3 {
        for j in 0..25 {
            let z = -0.030 + 0.060 * j as f64 / 24.0;
            let op = GeomOp::Cylinder { a: pv3([tx[k], ty[k], z - 0.0004]), b: pv3([tx[k], ty[k], z + 0.0004]), radius: pnum(0.019) };
            discs.push((format!("Tube {} fin {}", k + 1, j + 1), op));
        }
    }
    cad_union("TubeFins", discs.iter().map(|(name, op)| (name.as_str(), op.clone())).collect())
}

pub fn build() -> Project {
    let mut b = B::new(
        "Methane combustor with a finned-tube flue-gas heat exchanger in a duct (Cantera + 3D CFD + heat transfer)",
        "How much of the fuel power of a small methane burner can three finned tubes pass to a cross-flow of air? About \
         68 % here (1.8 of 2.63 kW), and the flue gas leaves to the stack at about 750 K. Air (1.5 g/s) and methane \
         (52.6 mg/s, φ = 0.6, both at 300 K) enter a 1 L combustor at chemical equilibrium (Cantera, GRI-Mech 3.0 \
         species; feed mixed in continuously). The flue gas passes an 8 mm orifice into three tube passes in series \
         (50 mL each, h·A = 2 W/K inside, 8 J/K wall). Outside, 3 m/s of air at 20 °C crosses the tubes (D = 20 mm, \
         60 mm long, staggered ±15 mm, 70 mm apart) in a 0.28 × 0.10 × 0.075 m duct: `omp-lbm` (D3Q19 with LES, 8 \
         cells across a tube) computes the flow, each tube is cooled with the Churchill-Bernstein coefficient of its \
         approach flow over 0.045 m² (the bare 20 mm tube plus 25 fins of 38 mm, fin efficiency 1; the lattice sees \
         the bare tube, the fins are drawn only) and the air carries the heat on in a passive temperature field, so \
         tube 3 sits in the warm wake of tube 1. The tube walls start near their steady temperatures, so the 8 s run \
         settles. Expected (measured, means over the last 3 s): combustor 1669 K (adiabatic flame temperature), pass 1 \
         1210 K, pass 2 890 K, stack 750 K; tube 1: approach 3.1 m/s, h 42.6 W/(m²·K), wall 765 K, 900 W; tube 2: \
         3.8 m/s, 47 W/(m²·K), 585 K, 625 W; tube 3 (in the wake): 615 K and 225 to 260 W on average, swinging with \
         the wake, instead of 350 W in cold air. Energy balance: the duct receives 1.79 kW from the tubes and 1.80 kW \
         leaves the box (within 1 %), 66 K on the mixed mean; the outlet probe sits in the merged wakes at about \
         450 K. CFD view: temperature in the x-y mid-plane, speed, streamlines; plots: gas, wall and air temperatures, \
         film coefficients, heat flows.",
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
    let fins = b.add("body", "Tube fins", 1360.0, 380.0, &[("fixed", yes())]);
    b.set_geom(fins, fins_asset(tx, ty));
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
