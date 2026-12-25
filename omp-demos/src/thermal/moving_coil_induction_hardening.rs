use crate::prelude::*;
use omp_core::materials::find_builtin_material;

/// Single-shot induction hardening and spray quench (`am_quench`) of an AISI 1045 shaft: heating through the Curie
/// transition, austenitization, Koistinen–Marburger martensite and Blondeau hardness.
///
/// Model and checks (Bozorth 1951; Koistinen & Marburger 1959; Blondeau et al. 1975):
/// - Shaft R = 20 mm, L = 120 mm; `μ_r,0 = 85`, `T_C = 1043.15 K`, `A_c1 = 1000.15 K`, `A_c3 = 1073.15 K`,
///   `M_s = 593.15 K`, `β = 0.011 K⁻¹`.
/// - Below `T_C` the steel saturates (`nonlinear_bh`): at 180 kA/m the flux density is about 2 T, an effective
///   relative permeability near 10 and not the initial 85. A constant `μ_r = 85` would mean `B = 19 T`, a cold skin
///   depth of 0.14 mm and a fictitious 19-fold jump at the Curie point.
/// - Run: skin depth `δ_cold → δ_hot` 0.43 → 2.60 mm at 25 kHz and 0.79 → 4.29 mm at 10 kHz (`δ ∝ f^{−1/2}` above
///   the Curie point, where `μ_r = 1`).
/// - Koistinen–Marburger at 300 K: `f_M = 1 − exp(−0.011·(593.15 − 300)) = 0.96`.
pub fn build() -> Project {
    let mut b = B::new(
        "Induction hardening & spray quench - Curie transition and Koistinen-Marburger HRC (cases)",
        "How deep does a shaft harden in single-shot induction heating, and what does a lower frequency buy? A \
         4-turn water-cooled copper coil (25 mm wide, stationary) heats an R = 20 mm, L = 120 mm AISI 1045 shaft for \
         3 s; a spray ring then quenches it for 12 s (h = 8000 W/(m²·K), 293 K). The 3D view shows the shaft between \
         centers with coil and spray ring; 'InductionQuench' plots surface and core temperature, skin depth and \
         martensite. Model: a radial (50 shells) conduction and eddy-current solution with saturating, temperature \
         dependent permeability through the Curie point at 1043 K, austenitization between 1000 and 1073 K, \
         Koistinen-Marburger martensite below 593 K and Blondeau hardness. Cases: 25 kHz at 180 kA/m and 10 kHz at \
         260 kA/m (H_s = N·I/w of the coil, 1125 A and 1625 A; am_quench takes H_s and the frequency as case \
         parameters). Run: the skin depth grows from 0.43 to 2.60 mm at 25 kHz and from 0.79 to 4.29 mm at 10 kHz as \
         the surface passes the Curie point; the depth hardened to 50 HRC is 2.44 and 3.55 mm, the surface reaches \
         1150 and 1253 K and ends at 58 HRC (martensite fraction 0.93 to 0.94, Koistinen-Marburger at 300 K: 0.96), \
         and the heat balance closes within 0.001 %.",
    );

    if let Some(cu) = find_builtin_material("cu_c11000") {
        b.p.materials.push(cu);
    }

    b.note(
        60.0,
        35.0,
        "AISI 1045 shaft (R = 20 mm, L = 120 mm, 3 s heating + 12 s spray quench): 25 kHz against 10 kHz. Fixture, ShaftDrawn and CoilDrawn are drawn only.",
    );

    // AISI 1045 steel shaft FE part (R = 20 mm, L = 120 mm along Z)
    let shaft = b.add(
        "fe_solid",
        "SteelShaft",
        140.0,
        210.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(205.0e9)),
            ("nu", n(0.29)),
            ("rho", n(7850.0)),
            ("k", n(49.8)),
            ("cp", n(486.0)),
            ("alpha", n(1.15e-5)),
            ("T0", n(293.15)),
            ("gravity", no()),
        ],
    );
    let shaft_geom = GeometryAsset {
        name: "AISI1045Shaft".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Cylinder {
            a: pv3([0.0, 0.0, 0.0]),
            b: pv3([0.0, 0.0, 0.120]),
            radius: pnum(0.020),
        })],
        interfaces: vec![all_iface("shaft")],
        ..Default::default()
    };
    b.set_geom_mesh(shaft, shaft_geom, ElemShape::Tet4, 0.008, 0.004, 1.3);

    // Copper induction heating coil surrounding shaft mid-span (z = 60 mm, width = 25 mm).
    // Surface field of the coil: H_s = N * I / coil_width, with the coil current I a case parameter
    // (coil_i) and H_s (the am_quench input h_surface) the matching case parameter values below.
    let n_turns: usize = 4;
    let coil_width = 0.025;
    let coil = b.add(
        "mag_winding",
        "InductorCoil",
        380.0,
        90.0,
        &[
            ("region", txt("coil")),
            ("turns", i(n_turns as i64)),
            ("i_src", Value::Param("coil_i".into())),
        ],
    );
    if let Some(c) = b.p.comp_mut(coil) {
        c.material = Some("cu_c11000".into());
    }
    // 4 turns of copper tube (mean diameter 54 mm) with leads, bus block and water connections
    let coil_part = import_step(&mut b, coil, "induction_coil_4turn");
    // centers that hold the shaft and the spray ring below the coil (drawn only)
    let fixture = b.add("body", "Fixture", 140.0, 90.0, &[("fixed", yes())]);
    import_step(&mut b, fixture, "hardening_fixture");
    // The 3D view shows neither the FE part of am_quench nor a winding: shaft and coil again as fixed bodies that
    // are drawn only (not wired, no contact).
    let shaft_drawn = b.add("body", "ShaftDrawn", 260.0, 90.0, &[("fixed", yes()), ("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(1.18))]);
    b.set_geom(shaft_drawn, cyl_asset("ShaftDrawn", [0.0, 0.0, 0.0], [0.0, 0.0, 0.120], 0.020));
    b.p.comp_mut(shaft_drawn).unwrap().material = Some("steel_aisi304".into());
    let coil_drawn = b.add("body", "CoilDrawn", 500.0, 90.0, &[("fixed", yes()), ("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.25))]);
    b.bind_geom(coil_drawn, coil_part);
    b.p.comp_mut(coil_drawn).unwrap().material = Some("cu_c11000".into());

    // Water spray-quench convection boundary (h = 8000 W/(m^2*K) into 293.15 K coolant)
    let quench_conv = b.add(
        "th_convection",
        "SprayQuench",
        240.0,
        340.0,
        &[
            ("h", n(8000.0)),
            ("area", n(0.0151)),
            ("Tf", f(FnSpec::Const { v: 293.15 })),
        ],
    );
    let quench_fluid = b.add(
        "th_temperature",
        "QuenchFluid",
        100.0,
        340.0,
        &[("T", f(FnSpec::Const { v: 293.15 }))],
    );

    let quench = b.add(
        "am_quench",
        "InductionQuench",
        380.0,
        210.0,
        &[
            ("steel", ch("AISI 1045")),
            ("nr", i(50)),
            ("nz", i(1)),
            ("freq_hz", Value::Param("freq_hz".into())),
            ("h_surface", Value::Param("h_surface".into())),
            ("coil_width", n(coil_width)),
            ("scan_speed", n(0.0)),
            ("nonlinear_bh", yes()),
            ("t_heat", n(3.0)),
            ("t_quench", n(12.0)),
            ("dt", n(0.01)),
            ("h_air", n(20.0)),
        ],
    );
    if let Some(c) = b.p.comp_mut(quench) {
        c.size = Some([136.0, 78.0]);
    }

    b.con(shaft, "shaft", quench, "part");
    b.con(coil, "domain", quench, "magnetic");
    b.con(quench_conv, "surface", quench, "thermal");
    b.con(quench_fluid, "node", quench_conv, "fluid");

    // 25 kHz: H_s = 4 x 1125 A / 25 mm = 1.8e5 A/m; 10 kHz: H_s = 4 x 1625 A / 25 mm = 2.6e5 A/m
    let coil_i = [1125.0, 1625.0];
    b.p.cases.cases = vec![
        Case::new("High-frequency shallow case (25 kHz, 180 kA/m)"),
        Case::new("Medium-frequency deep case (10 kHz, 260 kA/m)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "freq_hz".into(),
            unit: "Hz".into(),
            description: "induction coil excitation frequency".into(),
            values: vec![25_000.0, 10_000.0],
        },
        CaseParam {
            name: "coil_i".into(),
            unit: "A".into(),
            description: "coil current of InductorCoil (N = 4 turns): sets H_s = N I / coil_width".into(),
            values: coil_i.to_vec(),
        },
        CaseParam {
            name: "h_surface".into(),
            unit: "A/m".into(),
            description: "surface tangential magnetic field amplitude H_s = N I / coil_width of the coil current coil_i".into(),
            values: coil_i.iter().map(|cur| n_turns as f64 * cur / coil_width).collect(),
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 15.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    b.p
}
