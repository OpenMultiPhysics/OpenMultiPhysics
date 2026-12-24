//! Advanced 2D solid & thermal topology optimization: L-bracket AM overhang, stress, modal, heat spreader.
use crate::prelude::*;

/// Multi-physics unstructured 2D `Tri3` continuum topology optimization (`topopt_solid_adv`) wired
/// on the model map to a thermo-elastic CSG L-bracket FE Solid Part (`L_Bracket_Part`,
/// `0.16 x 0.16 x 0.01 m` minus the upper-right `0.096 x 0.096 m` cutout, `E = 210 GPa`,
/// `nu = 0.30`, `rho = 7850 kg/m^3`, `k = 50 W/(m*K)`: structural steel) with wired mechanical (`Top_Clamp`,
/// `Tip_Pin_Load = -3000 N`) and thermal (`Heat_Sink = 300 K`, `Heat_Load = 200 kW/m^3`) boundary
/// conditions, solved on a `44 x 22` design grid ($V_f = 0.45$, filter radius $r_{\min} = 1.6$
/// elements, allowable von Mises stress $\sigma_{\mathrm{allow}} = 220\text{ MPa}$, `50` MMA
/// iterations) using exact discrete adjoints, Heaviside projection continuation, and
/// multi-constraint Svanberg MMA.
///
/// Analytic & benchmark checks (Langelaar 2016, 2017; Le et al. 2010; Bruggi 2008; Pedersen 2000;
/// Stolpe & Svanberg 2001; Wang, Lazarov & Sigmund 2011; Svanberg 1987):
/// - **Case 0 (`L-Bracket AM Overhang (45 deg)`):** True L-shaped continuum domain with clamped top
///   flange and right pin boss; differentiable layer-by-layer smooth-minimum Langelaar filter
///   enforces a $45^\circ$ self-supporting overhang angle along the vertical build direction while
///   Heaviside continuation yields crisp self-supporting branches and cuts compliance well below
///   the uniform baseline at $V_f \le 0.45$.
/// - **Case 1 (`L-Bracket Stress (qp-KS)`):** Classic re-entrant-corner L-bracket stress benchmark;
///   $qp$-relaxed Kreisselmeier–Steinhauser (KS) von Mises stress aggregation eliminates the
///   continuum stress singularity while minimizing compliance. With this load the aggregate ends near
///   200 MPa (largest element stress 133 MPa), below the 220 MPa limit, which therefore does not bind.
/// - **Case 2 (`Modal Frequency Cantilever 2D`):** RAMP stiffness vs linear mass interpolation with
///   Heaviside continuation suppresses spurious low-density localized modes and monotonically raises
///   the fundamental natural frequency $f_1$ (soft-min KS eigenvalue aggregation) above the uniform
///   baseline cantilever.
/// - **Case 3 (`Thermal Heat Spreader 2D`):** Steady conductive heat-transfer adjoint optimization
///   grows branching dendritic high-conductivity ribs from the wired `Heat_Sink` edge, reducing both
///   thermal compliance ($\mathbf{q}^T\mathbf{T}$) and peak temperature $T_{\max}$ strictly below
///   the uniform-conductivity baseline at $V_f \le 0.45$.
pub fn build() -> Project {
    let mut b = B::new(
        "Advanced solid and thermal topology optimization 2D - L-bracket AM overhang, stress, modal and heat spreader",
        "Where should the material of a steel L-bracket go, and how does the answer change with the manufacturing route, a stress limit, the vibration frequency or heat conduction? Four cases; the plots show the optimized density, stress and temperature fields.\n\n\
Model: a thermo-elastic L-shaped steel part (0.16 x 0.16 x 0.01 m minus the 0.096 x 0.096 m corner, E = 210 GPa, nu = 0.30, rho = 7850 kg/m^3, k = 50 W/(m·K)) with a clamped top flange, a 3000 N pin load, a heat sink at 300 K and 200 kW/m^3 of heat input, optimized on a 44 x 22 grid (volume fraction 0.45, filter radius 1.6 elements, 50 MMA iterations, discrete adjoints, Heaviside continuation).\n\n\
Cases: (1) 45 degree overhang filter for additive manufacturing (Langelaar 2017): no unsupported downward faces; (2) qp-relaxed KS von Mises limit of 220 MPa (Le et al. 2010); the aggregate ends near 200 MPa (largest element stress 133 MPa), so the limit does not shape this design; (3) maximum first natural frequency of a cantilever, RAMP stiffness (Stolpe and Svanberg 2001); (4) heat spreader: conductive branches grow from the sink and thermal compliance falls by 83 % from the uniform start.",
    );

    // Primary thermo-elastic CSG L-bracket part (center of map).
    let part = b.add(
        "fe_solid",
        "L_Bracket_Part",
        360.0,
        240.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(210.0e9)),
            ("nu", n(0.30)),
            ("rho", n(7850.0)),
            ("k", n(50.0)),
            ("cp", n(460.0)),
            ("alpha", n(1.2e-5)),
            ("T0", n(300.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([136.0, 78.0]);
    }
    let part_geom = GeometryAsset {
        name: "L_Bracket_Part".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box {
                center: pv3([0.08, 0.08, 0.005]),
                size: pv3([0.16, 0.16, 0.01]),
                rot_deg: pv3([0.0; 3]),
            }),
            geom_sub(GeomOp::Box {
                center: pv3([0.112, 0.112, 0.005]),
                size: pv3([0.096, 0.096, 0.02]),
                rot_deg: pv3([0.0; 3]),
            }),
        ],
        interfaces: vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            box_iface("top_flange", [-0.002, 0.155, -0.002], [0.066, 0.162, 0.012]),
            box_iface("right_pin", [0.155, 0.024, -0.002], [0.162, 0.040, 0.012]),
            box_iface("heat_sink", [-0.002, 0.056, -0.002], [0.004, 0.104, 0.012]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Tet4, 0.002, 0.002, 1.3);

    // Structural (top-left) and thermal (bottom-left) boundary conditions wired to L_Bracket_Part.
    let clamp = b.add(
        "fixed_support",
        "Top_Clamp",
        120.0,
        105.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(clamp, "to", part, "top_flange");

    let pin_load = b.add(
        "force",
        "Tip_Pin_Load",
        120.0,
        195.0,
        &[("dir", v3(0.0, -3000.0, 0.0))],
    );
    b.con(pin_load, "to", part, "right_pin");

    let heat_sink = b.add(
        "temperature_bc",
        "Heat_Sink",
        120.0,
        285.0,
        &[("T", f(FnSpec::Const { v: 300.0 }))],
    );
    b.con(heat_sink, "surface", part, "heat_sink");

    let heat_load = b.add(
        "heat_source",
        "Heat_Load",
        120.0,
        375.0,
        &[("q", f(FnSpec::Const { v: 2.0e5 }))],
    );
    b.con(heat_load, "region", part, "design_domain");

    // Multi-physics solid/thermal topology optimization study wired to L_Bracket_Part (right).
    let topopt = b.add(
        "topopt_solid_adv",
        "Solid_Adv_Bracket",
        600.0,
        240.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(44)),
            ("ny", i(22)),
            ("vol_frac", n(0.45)),
            ("r_min", n(1.6)),
            ("sigma_allow_mpa", n(220.0)),
            ("max_iter", i(50)),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([136.0, 78.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        60.0,
        30.0,
        "2D Solid/Thermal TopOpt (44x22 Tri3, Vf = 0.45, 50 MMA iters): Structural & Thermal BCs -> L_Bracket_Part -> Solid_Adv_Bracket (AM, qp-KS stress, modal, thermal).",
    );

    b.p.cases.cases = vec![
        Case::new("L-Bracket AM Overhang (45 deg, Langelaar + Heaviside)"),
        Case::new("L-Bracket Stress-Constrained (qp-KS, re-entrant corner)"),
        Case::new("Modal Frequency Cantilever (RAMP + Heaviside)"),
        Case::new("Electronics Thermal Heat Spreader (dendritic tree)"),
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "advanced solid/thermal topology optimization formulation".into(),
        options: vec![
            "L-Bracket AM Overhang (45 deg)".into(),
            "L-Bracket Stress (qp-KS)".into(),
            "Modal Frequency Cantilever 2D".into(),
            "Thermal Heat Spreader 2D".into(),
        ],
        values: vec![
            "L-Bracket AM Overhang (45 deg)".into(),
            "L-Bracket Stress (qp-KS)".into(),
            "Modal Frequency Cantilever 2D".into(),
            "Thermal Heat Spreader 2D".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
