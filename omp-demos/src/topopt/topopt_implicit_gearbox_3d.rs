//! Mass against stiffness of an implicit gearbox housing and of a graded gyroid sandwich panel.
use crate::prelude::*;
use omp_core::geom::implicit::GearboxHousingParams;
use omp_core::geom::solidcraft_bridge;
use omp_core::model::CadLink;
use omp_core::topopt::gearbox_params_to_solidcraft_host;

/// Two design studies of `topopt_implicit_housing`, each a search for the trade-off between mass and compliance:
/// case 0 a two-shaft gearbox housing, case 1 (independent of it) a graded gyroid sandwich panel.
///
/// Case 0: cast AlSi10Mg (E = 71 GPa, nu = 0.33, 2680 kg/m^3) housing built from signed distance functions, with 8
/// variables (wall, rib thickness and height, fillet and boss radius, flange thickness, two envelope lengths), pinned
/// at the bottom flange and loaded by the reactions of one helical gear mesh (6 kN radial, 1.8 kN axial, opposite on
/// the two shafts). Constraints: castability (wall thickness, fillet radius, no islands, no closed cavities),
/// von Mises stress <= 180 MPa and bearing bore deflection <= 0.15 mm.
///
/// Case 1: 80 x 40 x 24 mm framed gyroid panel (Ti-6Al-4V, E = 110 GPa) with 6 thickness grading variables, 1.2 kN
/// cantilever load, minimum printable sheet 1 mm, no trapped powder.
///
/// Search: 6 Sobol samples, then constrained Bayesian optimisation up to 60 designs, on 13.5 mm 4-node tetrahedra
/// (the panel 3.8 mm); the reported design is solved again with 10-node tetrahedra. 4-node tetrahedra are too stiff
/// in bending, so the 10-node values are the ones to quote. Gyroid surfaces: Schoen (1970); graded lattices:
/// Maskery et al. (2018); tetrahedral meshing: Bronson, Levine & Whitaker (2014).
///
/// The `EV_Gearbox_CAD` assembly linked to the design part is a simplified parametric B-rep drawing of the default
/// housing (a block with two gear pockets, about 12 kg); it is not the solid that is optimised or weighed.
pub fn build() -> Project {
    let mut b = B::new(
        "3D gearbox housing and graded gyroid panel - mass against stiffness",
        "How much lighter can a two-shaft gearbox housing be, and what does that cost in stiffness? The results show \
the Pareto front of mass against compliance and the stress on the chosen design. Case 1: cast AlSi10Mg housing, 8 \
variables, pinned bottom flange, bearing reactions of one helical gear mesh (6 kN radial, 1.8 kN axial); castability, \
180 MPa and 0.15 mm bore deflection are constraints. Result (60 designs, 4-node tetrahedra): the starting housing \
weighs 4.77 kg; the front runs from 2.33 kg (0.076 J) to 7.6 kg (0.010 J), and the reported compromise is 3.30 kg, \
31 % lighter than the start, with 0.043 J. Solved again with 10-node tetrahedra it has 0.050 J (the 4-node mesh is \
14 % too stiff), 0.024 mm largest displacement and 28 MPa peak stress: stress and bore limits are far from active, \
so stiffness governs this housing. Case 2, a separate study: graded gyroid Ti-6Al-4V sandwich panel 80 x 40 x 24 mm, \
6 variables, 1.2 kN; lightest design 0.158 kg, reported compromise 0.183 kg (10 % under the start of 0.203 kg), \
10-node check 0.081 J, 0.074 mm, 108 MPa. The CAD assembly beside the design part is only a simplified drawing of \
the default housing (12 kg), not the optimised solid. Peak stresses at the clamped edges depend on the mesh.",
    );

    // Realistic die-cast aluminum housing and machined bearing steel PBR finishes.
    b.add_pbr_color("al_6061_t6",
        "die_cast_alsi10mg",
        "Die-Cast AlSi10Mg Gearbox Housing",
        [178, 184, 192, 255],
        0.84,
        0.38,
    );
    b.add_pbr_color("steel_s355",
        "machined_bearing_steel",
        "Machined Bearing Steel (Bore / Flange)",
        [146, 152, 160, 255],
        0.94,
        0.22,
    );

    if let Ok(mut host) =
        gearbox_params_to_solidcraft_host(&GearboxHousingParams::default(), "EV_Gearbox_CAD")
    {
        let asm = solidcraft_bridge::host_to_assembly_asset(
            &mut host,
            "EV_Gearbox_CAD",
            Some("al6061_t6"),
        );
        b.p.assemblies.push(asm);
        omp_core::migrate::promote_solidcraft_assemblies(&mut b.p);
    }

    // Primary 3D housing envelope part (center of map) carrying case-parametric alloy properties and CAD twin link.
    let part = b.add(
        "fe_solid",
        "Housing_Envelope",
        360.0,
        220.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("E", Value::Param("youngs_modulus".into())),
            ("nu", Value::Param("poisson_ratio".into())),
            ("rho", Value::Param("density".into())),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([136.0, 78.0]);
        c.material = Some("die_cast_alsi10mg".into());
        c.cad_link = Some(CadLink {
            assembly_id: "EV_Gearbox_CAD".into(),
            instance_id: None,
            joint_id: None,
            sync_mesh: true,
            sync_mass: true,
            sync_frames: true,
        });
    }
    let part_geom = GeometryAsset {
        name: "Housing_Envelope".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.0, 0.0, 0.0]),
            size: pv3([0.26, 0.17, 0.13]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            plane_iface("mounting_flange", [0.0, 0.0, -0.065], [0.0, 0.0, 1.0]),
            box_iface("input_bearing", [-0.132, -0.045, -0.035], [-0.085, 0.045, 0.035]),
            box_iface("output_bearing", [0.085, -0.045, -0.035], [0.132, 0.045, 0.035]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Tet4, 0.0135, 0.010, 1.3);

    // Helical-gear bearing loads and bolted flange support (left column).
    let in_load = b.add(
        "force",
        "Input_Gear_Load",
        120.0,
        120.0,
        &[("dir", v3(0.0, 6000.0, 1800.0))],
    );
    b.con(in_load, "to", part, "input_bearing");

    let out_load = b.add(
        "force",
        "Output_Gear_Load",
        120.0,
        220.0,
        &[("dir", v3(0.0, -6000.0, -1800.0))],
    );
    b.con(out_load, "to", part, "output_bearing");

    let flange = b.add(
        "fixed_support",
        "Mounting_Flange",
        120.0,
        320.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(flange, "to", part, "mounting_flange");

    // Implicit design study wired to Housing_Envelope (right).
    let topopt = b.add(
        "topopt_implicit_housing",
        "Implicit_Housing_3D",
        600.0,
        220.0,
        &[
            ("assembly_kind", Value::Param("assembly_kind".into())),
            ("search_method", ch("Auto")),
            ("max_evals", i(60)),
            ("init_doe", i(6)),
            ("sigma_allow_mpa", n(180.0)),
            ("enable_modal", i(0)),
            ("f1_min_hz", n(350.0)),
            ("mesh_size_mm", n(13.5)),
            ("rebuild_bench_samples", i(12)),
            ("verify_tet10", yes()),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([136.0, 78.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        60.0,
        30.0,
        "Gear bearing loads and bolted flange on the housing envelope; 60 designs search mass against compliance, the chosen one is rechecked with 10-node tetrahedra.",
    );

    b.p.cases.cases = vec![
        Case::new("Ribbed gearbox housing (cast AlSi10Mg), mass vs stiffness"),
        Case::new("Graded gyroid sandwich panel (printed Ti-6Al-4V), mass vs stiffness"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "youngs_modulus".into(),
            unit: "Pa".into(),
            description: "solid alloy Young's modulus (cast AlSi10Mg vs LPBF Ti-6Al-4V)".into(),
            values: vec![71.0e9, 110.0e9],
        },
        CaseParam {
            name: "poisson_ratio".into(),
            unit: "-".into(),
            description: "solid alloy Poisson's ratio (AlSi10Mg vs Ti-6Al-4V)".into(),
            values: vec![0.33, 0.34],
        },
        CaseParam {
            name: "density".into(),
            unit: "kg/m³".into(),
            description: "solid alloy density (cast AlSi10Mg vs LPBF Ti-6Al-4V)".into(),
            values: vec![2680.0, 4430.0],
        },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "assembly_kind".into(),
        description: "3D implicit assembly or graded TPMS lattice problem".into(),
        options: vec![
            "Ribbed Gearbox Housing 3D".into(),
            "Graded TPMS Panel 3D (Gyroid)".into(),
        ],
        values: vec![
            "Ribbed Gearbox Housing 3D".into(),
            "Graded TPMS Panel 3D (Gyroid)".into(),
        ],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
