//! 2D Darcy-Brinkman fluid flow and Conjugate Heat Transfer (CHT) cold-plate topology optimization.
use crate::prelude::*;
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;

/// 2D Darcy–Brinkman incompressible Navier–Stokes and Conjugate Heat Transfer (CHT) topology
/// optimization (`topopt_fluid_cht`) on a `36 x 22` inf-sup-stable Marker-and-Cell (MAC) staggered
/// finite-volume grid ($Re = 25$, fluid volume fraction $V_f = 0.48$, `45` MMA iterations) with
/// exact coupled discrete adjoints and Heaviside continuation.
///
/// Model-map setup:
/// - `ColdPlate_Domain` (`cfd_domain`, 2D water at $298.15\text{ K}$, $0.16 \times 0.08\text{ m}$, $10\text{ mm}$ span,
///   no-slip walls, thermal) carries the cold-plate domain.
/// - `Coolant_Inlet` (`cfd_inlet` on `"face x0"`, $2.3\text{ g/s}$, $298.15\text{ K}$), `Bolt_Bosses` (adiabatic
///   mounting bosses) and `SiC_Power_Dies` (heated die footprint) complete the picture of the problem.
/// - `SiC_Heat_Load` ($300\text{ W}$) and `SiC_Power_Dies."heat"` connect to `Die_Thermal_Node` (`th_mass`).
/// - `Fluid_CHT_TopOpt` (`topopt_fluid_cht`) reads the fluid properties and the inlet temperature from the map. It does
///   not read the inlet's mass flow: it prescribes its own parabolic inlet profile ($0.025\text{ m/s}$ peak, about
///   $2.3\text{ g/s}$), and its die fluxes of 55 / 65 / 55 kW/m^2 on the die cells of the grid add up to about 240 W.
/// - `reynolds = 25` is reached by raising the viscosity of the fluid to about 24 times that of water.
///
/// Analytic & benchmark checks (Borrvall & Petersson 2003; Alexandersen et al. 2014; Harlow & Welch
/// 1965; Patankar 1980; Svanberg 1987):
/// - **Exact discrete conservation:** MAC staggered velocity-pressure coupling guarantees cell-wise
///   divergence-free continuity $\|\nabla_h \cdot \mathbf{u}\|_\infty < 10^{-12}$ and global thermal
///   energy conservation (outlet advective enthalpy rise equals total heat input) at every iteration.
/// - **Case 0 (`Multi-Die SiC Inverter Cold Plate CHT`):** Three high-flux SiC power-module dies and
///   four perimeter solid keep-in mounting bolt bosses; jointly minimizes weighted pressure drop
///   ($w_{\Delta P} = 0.5$) and KS peak junction temperature $T_{\max}$ subject to $V_f \le 0.48$,
///   carving branching micro-channels that route coolant directly beneath all three heated dies while
///   bypassing the mounting bosses.
/// - **Case 1 (`Pipe Bend 90 deg`):** Classic Borrvall–Petersson $90^\circ$ bend benchmark at
///   $Re = 25$; forms a smooth curved inner/outer radius turning channel minimizing total viscous
///   power dissipation relative to a sharp right-angle corner at identical fluid volume fraction.
/// - **Case 2 (`Diffuser 2D`):** Laminar diffuser benchmark at $Re = 25$; shapes a smooth gradual
///   conduit connecting inlet and outlet ports to minimize hydraulic head loss.
/// - **Case 3 (`Implicit Channel CHT (MMV)`):** Mode A implicit Moving Morphable Void (capsule)
///   cold-plate channels evaluated with guaranteed smooth CAD-ready channel walls and zero grayness.
pub fn build() -> Project {
    let mut b = B::new(
        "Fluid and heat topology optimization in 2D - power-module cold plate, pipe bend and diffuser",
        "Where should the coolant channels run under three power dies? The optimizer distributes solid and fluid in a \
flat cold plate and you see the channel layout grow, the velocity, pressure and temperature fields and the objective \
history.\n\n\
Model: Darcy-Brinkman flow with conjugate heat transfer on a 36 x 22 staggered grid (a coarse demonstration grid), \
exact discrete adjoints, 45 MMA iterations with Heaviside continuation, fluid volume fraction 0.48. The cold plate is \
0.16 x 0.08 m with three die footprints and four mounting bosses that must stay solid. The fluid is a model fluid at \
Re = 25 (water density and heat capacity, about 24 times its viscosity). The optimizer uses its own inlet profile \
(about 2.3 g/s) and die fluxes (about 240 W in total). The heat source on the map is the 300 W module rating the \
optimizer scales those fluxes by; the inlet flow on the map is for illustration and does not drive it.\n\n\
Cases: (1) die cold plate, weighing pressure drop against peak temperature; (2) 90 degree pipe bend and (3) diffuser, \
the dimensionless benchmarks of Borrvall and Petersson (2003), minimizing viscous dissipation (their watts are not \
physical); (4) the cold plate with parametric capsule-shaped channels. Checks: mass and energy balance to round-off \
and the volume limit. The objective can rise again late in a run while the projection sharpens the layout.",
    );

    // 1. Primary 2D water CFD domain (0.16 x 0.08 m, 10 mm span)
    let dom = b.add(
        "cfd_domain",
        "ColdPlate_Domain",
        350.0,
        200.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.01)),
            ("fluid", ch("Water (20 °C)")),
            ("thermal", yes()),
            ("T0", n(298.15)),
            ("cells", i(80)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    let mut dom_asset = rect_asset("ColdPlate_Domain", [0.08, 0.04], [0.16, 0.08], 0.0);
    dom_asset.interfaces = rect_edge_interfaces(
        [0.08, 0.04],
        [0.16, 0.08],
        0.0,
        ["face x0", "face x1", "face y0", "face y1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);
    set_comp_size(&mut b, dom, 130.0, 74.0);

    // 2. Coolant inlet on left face (x = 0)
    let inlet = b.add(
        "cfd_inlet",
        "Coolant_Inlet",
        120.0,
        150.0,
        &[
            ("mode", ch("Gas jet")),
            ("flow", f(FnSpec::Const { v: 0.0023 })),
            ("T", f(FnSpec::Const { v: 298.15 })),
        ],
    );
    set_comp_size(&mut b, inlet, 100.0, 56.0);

    // 3. Perimeter M6 mounting bolt bosses (4 corner keep-out solids, adiabatic)
    let bosses = b.add(
        "cfd_body",
        "Bolt_Bosses",
        120.0,
        290.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Adiabatic")),
        ],
    );
    let boss_asset = GeometryAsset {
        name: "Bolt_Bosses".into(),
        dim: GeomDim::D2,
        features: vec![
            geom_union(GeomOp::Circle { center: pv2([0.012, 0.012]), radius: pnum(0.005) }),
            geom_union(GeomOp::Circle { center: pv2([0.148, 0.012]), radius: pnum(0.005) }),
            geom_union(GeomOp::Circle { center: pv2([0.012, 0.068]), radius: pnum(0.005) }),
            geom_union(GeomOp::Circle { center: pv2([0.148, 0.068]), radius: pnum(0.005) }),
        ],
        ..Default::default()
    };
    b.set_geom(bosses, boss_asset);
    set_comp_size(&mut b, bosses, 100.0, 56.0);

    // 4. Heated SiC power-die region (resolved CHT)
    let dies = b.add(
        "cfd_body",
        "SiC_Power_Dies",
        350.0,
        340.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Resolved (LBM temperature field)")),
        ],
    );
    // the three die footprints (phases U, V, W) of the multi-die case, 60 mm tall, shifted 10 mm into the 0.16 m wide plate
    let die_asset = GeometryAsset {
        name: "SiC_Power_Dies".into(),
        dim: GeomDim::D2,
        features: vec![
            geom_union(GeomOp::Rect { center: pv2([0.049, 0.04]), size: pv2([0.026, 0.06]), angle_deg: pnum(0.0) }),
            geom_union(GeomOp::Rect { center: pv2([0.080, 0.04]), size: pv2([0.024, 0.06]), angle_deg: pnum(0.0) }),
            geom_union(GeomOp::Rect { center: pv2([0.111, 0.04]), size: pv2([0.026, 0.06]), angle_deg: pnum(0.0) }),
        ],
        ..Default::default()
    };
    b.set_geom(dies, die_asset);
    set_comp_size(&mut b, dies, 110.0, 60.0);

    // 5. Lumped thermal node + SiC die heat source. 300 W is the module rating the optimizer scales its die fluxes by; at
    // this rating about 240 W lands on the die cells of the grid
    let th_node = b.add(
        "th_mass",
        "Die_Thermal_Node",
        350.0,
        460.0,
        &[("c", n(20.0)), ("T0", n(298.15))],
    );
    set_comp_size(&mut b, th_node, 110.0, 56.0);

    let heat_load = b.add(
        "th_heat_source",
        "SiC_Heat_Load",
        120.0,
        450.0,
        &[("P", f(FnSpec::Const { v: 300.0 }))],
    );
    set_comp_size(&mut b, heat_load, 100.0, 56.0);

    // 6. Topology optimization analysis block on the right
    let topopt = b.add(
        "topopt_fluid_cht",
        "Fluid_CHT_TopOpt",
        590.0,
        300.0,
        &[
            ("problem", Value::Param("problem".into())),
            ("nx", i(36)),
            ("ny", i(22)),
            ("vol_frac", n(0.48)),
            ("reynolds", n(25.0)),
            ("weight_pressure", n(0.5)),
            ("max_iter", i(45)),
        ],
    );
    set_comp_size(&mut b, topopt, 130.0, 74.0);

    // Wire fluid domain, BCs, thermal network, and TopOpt analysis
    b.con(inlet, "domain", dom, "face x0");
    b.con(bosses, "domain", dom, "objects");
    b.con(dies, "domain", dom, "objects");
    b.con(dies, "heat", th_node, "node");
    b.con(heat_load, "node", th_node, "node");
    b.con(topopt, "fluid", dom, "objects");
    b.con(topopt, "heat", th_node, "node");

    b.note(
        60.0,
        30.0,
        "2D Darcy-Brinkman Fluid/CHT TopOpt (36x22 MAC, Re = 25, Vf = 0.48, about 240 W on the SiC dies): ColdPlate_Domain + BCs/thermal network -> Fluid_CHT_TopOpt.",
    );

    b.p.cases.cases = vec![
        Case::new("Multi-Die SiC Inverter Cold Plate CHT (3 dies + 4 bolt bosses)"),
        Case::new("Borrvall-Petersson 90-deg Pipe Bend (laminar Stokes-NS)"),
        Case::new("Laminar Diffuser 2D (head-loss minimization)"),
        Case::new("Implicit Parametric Channel CHT (MMV)"),
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "problem".into(),
        description: "2D Darcy-Brinkman fluid or CHT benchmark problem".into(),
        options: vec![
            "Multi-Die SiC Inverter Cold Plate CHT".into(),
            "Pipe Bend 90 deg".into(),
            "Diffuser 2D".into(),
            "Implicit Channel CHT (MMV)".into(),
        ],
        values: vec![
            "Multi-Die SiC Inverter Cold Plate CHT".into(),
            "Pipe Bend 90 deg".into(),
            "Diffuser 2D".into(),
            "Implicit Channel CHT (MMV)".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
