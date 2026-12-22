use crate::prelude::*;
use omp_core::materials::find_builtin_material;

/// Coupled induction hardening and spray-quench heat treatment (`am_quench`) of an AISI 1045
/// cylindrical steel shaft across the ferromagnetic Curie transition, predicting skin-depth
/// expansion, austenitization, Koistinen–Marburger martensite fraction, and Blondeau HRC case depth.
///
/// Analytic checks (Bozorth 1951; Koistinen & Marburger 1959; Blondeau et al. 1975):
/// - AISI 1045 steel shaft (R = 20 mm, L = 120 mm, μ_{r,0} = 85, T_Curie = 1043.15 K,
///   σ_ref = 6.0×10⁶ S/m, α_r = 0.0035 K⁻¹, A_{c1} = 1000.15 K, A_{c3} = 1073.15 K,
///   M_s = 593.15 K, β_KM = 0.011 K⁻¹).
/// - Case 0 (High-frequency 25 kHz, H_s = 1.8×10⁵ A/m, shallow precision case):
///   * Cold ferromagnetic skin depth: δ_cold = √(1 / (π·f·μ_0·μ_{r,0}·σ_0)) = 0.141 mm.
///   * Hot paramagnetic skin depth above T_Curie (1250 K, μ_r = 1, σ = 1.38×10⁶ S/m):
///     δ_hot = 2.71 mm (> 19× Curie skin-depth expansion shifting eddy heating inward).
/// - Case 1 (Medium-frequency 10 kHz, H_s = 2.6×10⁵ A/m, deeper structural case):
///   * Skin depth scales as f^{−1/2}: δ_cold = 0.223 mm → δ_hot = 4.28 mm (1.58× deeper),
///     producing a thicker hardened case (`case_depth_hrc50`).
/// - Koistinen–Marburger martensite fraction at quenched surface T ≈ 300 K:
///     f_M = 1 − exp(−0.011 · (593.15 − 300)) = 0.960 (surface hardness ≈ 58–60 HRC),
///   with global thermal energy balance residual < 1%.
pub fn build() -> Project {
    let mut b = B::new(
        "Induction hardening & spray quench - Curie transition and Koistinen-Marburger HRC (cases)",
        "Model-map coupled induction heating and spray-quench metallurgical study (`am_quench`) \
         wired to an R = 20 mm, L = 120 mm AISI 1045 medium-carbon steel shaft (`SteelShaft`), \
         copper induction coil (`InductorCoil`), and water spray-quench boundary (`SprayQuench`, \
         h = 8000 W/(m²·K) into `QuenchFluid` at 293.15 K; 50 radial shells, 3.0 s induction \
         heating followed by 12.0 s water spray quench). Tracks nonlinear Curie permeability \
         collapse μ_r(T) around T_C = 1043.15 K (μ_{r,0} = 85 → 1), radial eddy-current skin-depth \
         expansion δ(T), austenitization across [A_{c1}, A_{c3}] = [1000, 1073] K, \
         Koistinen–Marburger athermal martensite transformation below M_s = 593.15 K \
         (β = 0.011 K⁻¹), and Blondeau HV/HRC hardness profile. Parametric cases compare Case 0 \
         (25 kHz high-frequency shallow case, H_s = 180 kA/m) against Case 1 (10 kHz \
         medium-frequency deeper case, H_s = 260 kA/m). The surface field is the coil field \
         H_s = N·I/w of the 4-turn InductorCoil over its 25 mm width, with the case parameter coil_i (1125 A / \
         1625 A) driving the coil and the matching h_surface (4 × 1125 / 0.025 = 1.8e5 A/m, \
         4 × 1625 / 0.025 = 2.6e5 A/m) driving am_quench, which does not derive H_s from the coil \
         itself (and the coil has no frequency attribute, so freq_hz is a case parameter); shaft radius / length and the \
         spray h and fluid temperature are read from the wired SteelShaft, SprayQuench and QuenchFluid. Analytic checks (Koistinen & Marburger \
         1959): at 25 kHz, skin depth jumps 19.2× across Curie from δ_cold = 0.141 mm to \
         δ_hot = 2.71 mm; quenching to ~300 K yields f_M = 1 − exp(−0.011·(593.15 − 300)) = 0.96 \
         and ~58–60 HRC at the surface, while lowering frequency to 10 kHz deepens `case_depth_hrc50` \
         as δ ∝ f^{−1/2} with thermal energy conservation error < 1%.",
    );

    if let Some(steel) = find_builtin_material("steel_aisi4140") {
        b.p.materials.push(steel);
    }
    if let Some(cu) = find_builtin_material("cu_c11000") {
        b.p.materials.push(cu);
    }

    b.note(
        60.0,
        35.0,
        "AISI 1045 shaft (R = 20 mm, L = 120 mm, 3.0 s heat + 12.0 s spray quench): SteelShaft + InductorCoil + SprayQuench -> InductionQuench (25 kHz vs 10 kHz).",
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
    if let Some(c) = b.p.comp_mut(shaft) {
        c.material = Some("steel_aisi4140".into());
    }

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
    // One torus per turn, evenly spread over the active coil width centered at z = 60 mm
    let coil_features: Vec<_> = (0..n_turns)
        .map(|k| {
            let z = 0.060 + (k as f64 - 0.5 * (n_turns as f64 - 1.0)) * (coil_width / n_turns as f64);
            geom_union(GeomOp::Torus {
                center: pv3([0.0, 0.0, z]),
                axis: pv3([0.0, 0.0, 1.0]),
                major: pnum(0.027),
                minor: pnum(0.0028),
            })
        })
        .collect();
    let coil_geom = GeometryAsset {
        name: "InductionCoilTurns".into(),
        dim: GeomDim::D3,
        features: coil_features,
        ..Default::default()
    };
    b.set_geom(coil, coil_geom);
    if let Some(c) = b.p.comp_mut(coil) {
        c.material = Some("cu_c11000".into());
    }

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
            ("nonlinear_bh", no()),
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
        Case { name: "High-frequency shallow case (25 kHz, 180 kA/m)".into(), active: true },
        Case { name: "Medium-frequency deep case (10 kHz, 260 kA/m)".into(), active: true },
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
