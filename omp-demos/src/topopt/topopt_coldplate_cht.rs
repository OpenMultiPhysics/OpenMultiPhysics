//! 2D Darcy-Brinkman fluid flow and Conjugate Heat Transfer (CHT) cold-plate topology optimization.
use crate::prelude::*;
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;

fn set_size(b: &mut B, id: u32, w: f32, h: f32) {
    if let Some(c) = b.p.comp_mut(id) {
        c.size = Some([w, h]);
    }
}

/// 2D Darcy–Brinkman incompressible Navier–Stokes and Conjugate Heat Transfer (CHT) topology
/// optimization (`topopt_fluid_cht`) on a `36 x 22` inf-sup-stable Marker-and-Cell (MAC) staggered
/// finite-volume grid ($Re = 25$, fluid volume fraction $V_f = 0.48$, `45` MMA iterations) with
/// exact coupled discrete adjoints and Heaviside continuation.
///
/// Model-map setup:
/// - `ColdPlate_Domain` (`cfd_domain`, 2D D2Q9 water at $298.15\text{ K}$, $0.16 \times 0.08\text{ m}$,
///   $10\text{ mm}$ span, no-slip x/y walls, thermal enabled) carries the cold-plate fluid domain.
/// - `Coolant_Inlet` (`cfd_inlet`, wired to `ColdPlate_Domain."face x0"`) supplies $298.15\text{ K}$
///   coolant; `Bolt_Bosses` (`cfd_body`, adiabatic 4-corner M6 mounting bosses) and `SiC_Power_Dies`
///   (`cfd_body`, resolved CHT heated die footprint) wire to `ColdPlate_Domain."objects"`.
/// - `SiC_Heat_Load` (`th_heat_source`, $300\text{ W}$) and `SiC_Power_Dies."heat"` connect to
///   `Die_Thermal_Node` (`th_mass`, $C = 20\text{ J/K}$, $T_0 = 298.15\text{ K}$).
/// - `Fluid_CHT_TopOpt` (`topopt_fluid_cht`) connects `"fluid"` to `ColdPlate_Domain."objects"` and
///   `"heat"` to `Die_Thermal_Node."node"`, extracting water properties, inlet temperature, and the
///   $300\text{ W}$ thermal load directly from the map.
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
        "Fluid and CHT topology optimization 2D - multi-die SiC cold plate, 90 deg bend, diffuser and implicit MMV",
        "2D Darcy-Brinkman Navier-Stokes and Conjugate Heat Transfer (CHT) topology optimization on \
a 36x22 Marker-and-Cell (MAC) staggered finite-volume grid (Re = 25, fluid volume fraction \
V_f = 0.48, pressure weight = 0.5, 45 MMA iterations) driven by exact coupled fluid-thermal \
discrete adjoints with Heaviside continuation and 3D extruded cold-plate previews. Model-map \
setup: a 2D water CFD Fluid Domain (ColdPlate_Domain, 0.16 x 0.08 m, thermal enabled, T0 = 298.15 K) \
is wired to Coolant_Inlet on face x0, adiabatic perimeter Bolt_Bosses (4 M6 corner bosses), and \
resolved-CHT SiC_Power_Dies coupled to Die_Thermal_Node and a 300 W SiC_Heat_Load; Fluid_CHT_TopOpt \
connects to both ColdPlate_Domain and Die_Thermal_Node to read fluid properties, inlet temperature, \
and total heat dissipation directly from the map. The Coolant_Inlet kind is the generic opening whose only non-wave mode is called 'Gas jet': it supplies the mass flow and the temperature, the fluid is the water of the domain. SiC_Power_Dies is the footprint of the three dies (phases U, V, W) of the multi-die case. Cases compare: \
(1) Multi-Die SiC Inverter Cold Plate CHT (3 discrete power dies + 4 perimeter solid bolt bosses, \
jointly minimizing pressure drop dP and peak die temperature T_max), (2) Borrvall-Petersson 90 deg \
Pipe Bend (minimizing laminar Stokes-NS viscous power dissipation), (3) Laminar Diffuser 2D \
(minimizing hydraulic head loss), and (4) Implicit Parametric Channel CHT (Mode A smooth MMV \
capsules). Analytic checks (Borrvall & Petersson 2003; Alexandersen et al. 2014; Harlow & Welch \
1965; Patankar 1980): cell-wise discrete continuity |div(u)| < 1e-12, global energy balance \
matching total die heat input, strict fluid volume compliance V_f <= 0.48, and branching channel \
Pareto improvement below the uniform porous baseline.",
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
    set_size(&mut b, dom, 130.0, 74.0);

    // 2. Coolant inlet on left face (x = 0)
    let inlet = b.add(
        "cfd_inlet",
        "Coolant_Inlet",
        120.0,
        150.0,
        &[
            ("mode", ch("Gas jet")),
            ("flow", f(FnSpec::Const { v: 0.025 })),
            ("T", f(FnSpec::Const { v: 298.15 })),
        ],
    );
    set_size(&mut b, inlet, 100.0, 56.0);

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
    set_size(&mut b, bosses, 100.0, 56.0);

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
    set_size(&mut b, dies, 110.0, 60.0);

    // 5. Lumped thermal node + 300 W SiC die heat dissipation
    let th_node = b.add(
        "th_mass",
        "Die_Thermal_Node",
        350.0,
        460.0,
        &[("c", n(20.0)), ("T0", n(298.15))],
    );
    set_size(&mut b, th_node, 110.0, 56.0);

    let heat_load = b.add(
        "th_heat_source",
        "SiC_Heat_Load",
        120.0,
        450.0,
        &[("P", f(FnSpec::Const { v: 300.0 }))],
    );
    set_size(&mut b, heat_load, 100.0, 56.0);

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
    set_size(&mut b, topopt, 130.0, 74.0);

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
        "2D Darcy-Brinkman Fluid/CHT TopOpt (36x22 MAC, Re = 25, Vf = 0.48, 300 W SiC dies): ColdPlate_Domain + BCs/thermal network -> Fluid_CHT_TopOpt.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "Multi-Die SiC Inverter Cold Plate CHT (3 dies + 4 bolt bosses)".into(),
            active: true,
        },
        Case {
            name: "Borrvall-Petersson 90-deg Pipe Bend (laminar Stokes-NS)".into(),
            active: true,
        },
        Case {
            name: "Laminar Diffuser 2D (head-loss minimization)".into(),
            active: true,
        },
        Case {
            name: "Implicit Parametric Channel CHT (MMV)".into(),
            active: true,
        },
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
