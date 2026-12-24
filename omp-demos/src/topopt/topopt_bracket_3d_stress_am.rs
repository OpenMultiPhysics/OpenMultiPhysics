//! Flagship 3D continuum structural topology optimization: Hex8 SIMP compliance, von Mises stress,
//! and 3D Langelaar 45-degree LPBF AM overhang with max-member-thickness capping.
use crate::prelude::*;

/// How stiff can a 1 kg Ti-6Al-4V cantilever bracket be made, and what does it cost in stiffness to print it without
/// supports? A `0.16 x 0.06 x 0.08 m` design space (E = 110 GPa, nu = 0.34, rho = 4430 kg/m^3) is clamped at x = 0
/// and loaded by 60 kN along -z on the lower tip edge. `topopt_solid_3d` solves it on a `24 x 9 x 12` Hex8 voxel grid
/// (6.7 mm voxels, volume fraction 0.30, cone density filter `r_min = 2.4` voxels, Heaviside projection up to
/// beta = 8, 64 iterations).
///
/// Method: SIMP with density filtering and projection (Andreassen et al. 2011; Wang, Lazarov & Sigmund 2011). Case 1
/// adds Langelaar's (2017) layer-by-layer 45 degree overhang filter along +z and a local volume cap of 0.65 (Wu et al.
/// 2018), solved with MMA (Svanberg 1987).
///
/// Checks: the uniform starting block (every voxel at density 0.30, so stiffness 0.3^3 of solid) follows the
/// Timoshenko cantilever `F L^3 / (3 E I) + F L / (kappa G A)` within 10 %; it is not a design, so the "compliance
/// reduction" of the log is no measure of success. The fair yardstick is a solid plate of the same mass,
/// `0.16 x 0.018 x 0.08 m`: a 10-node tetrahedron static solution of that plate (same clamp and load) gives a tip
/// deflection of 1.18 mm and a compliance of 71 J. The two optimised designs reach 72 J and 77 J. For this single
/// in-plane load a plate is therefore as good as the optimised part: read the example as a method demonstration with a
/// known answer to compare against, not as a weight saving.
pub fn build() -> Project {
    let mut b = B::new(
        "3D topology optimization of a cantilever bracket - stiffness, stress check and 45 deg overhang",
        "What does printing a titanium bracket without supports cost, and how far is it from yield? Printability \
costs 7 % of stiffness: the free optimum has 72 J compliance and 1.30 mm maximum deflection, the design limited to \
45 deg overhangs along +z has 77 J and 1.39 mm. Peak von Mises stress is 417 MPa and 367 MPa against about 880 MPa \
yield of Ti-6Al-4V, a margin of 2.1 and 2.4.\n\n\
The results show both optimised surfaces of the 1 kg cantilever with stress and deflection. Model: design space \
0.16 x 0.06 x 0.08 m (E = 110 GPa, nu = 0.34, 4430 kg/m^3), clamped at x = 0, 60 kN downwards on the lower tip \
edge; Hex8 SIMP on 24 x 9 x 12 voxels, volume fraction 0.30, 64 iterations; the printable case adds a local volume \
cap.\n\n\
Limits of the result: stress is checked after the optimisation, not constrained, and voxel stresses are \
approximate at the clamp and the load line. The component optimises for one load case, and for this single in-plane \
load a solid 18 mm plate of the same mass does as well (71 J, 1.18 mm, 10-node tetrahedron solution), so this is \
not a weight saving over a plate. The compliance reduction in the log refers to the uniform grey starting block, \
which is not a design.",
    );

    // Satin LPBF Ti-6Al-4V aerospace bracket PBR material finish.
    b.add_pbr_color("ti_6al_4v",
        "lpbf_ti6al4v_satin",
        "LPBF Ti-6Al-4V Satin Bead-Blasted",
        [186, 188, 194, 255],
        0.6,
        0.42,
    );

    // Primary 3D LPBF Ti-6Al-4V bracket design envelope (center of map).
    let part = b.add(
        "fe_solid",
        "Bracket_3D_Envelope",
        360.0,
        220.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(110.0e9)),
            ("nu", n(0.34)),
            ("rho", n(4430.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(part) {
        c.size = Some([138.0, 78.0]);
        c.material = Some("lpbf_ti6al4v_satin".into());
    }
    let part_geom = GeometryAsset {
        name: "Bracket_3D_Envelope".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.08, 0.03, 0.04]),
            size: pv3([0.16, 0.06, 0.08]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            geom_iface("design_domain", GeomEntityKind::Face, GeomSelector::All),
            plane_iface("root_face", [0.0, 0.03, 0.04], [1.0, 0.0, 0.0]),
            box_iface("tip_edge", [0.154, -0.002, -0.002], [0.162, 0.062, 0.012]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(part, part_geom, ElemShape::Tet4, 0.012, 0.008, 1.3);

    // Left column: structural BCs wired cleanly without crossings.
    let clamp = b.add(
        "fixed_support",
        "Root_Clamp",
        120.0,
        155.0,
        &[("cx", yes()), ("cy", yes()), ("cz", yes())],
    );
    b.con(clamp, "to", part, "root_face");

    let tip_load = b.add(
        "force",
        "Tip_Shear_Load",
        120.0,
        285.0,
        &[("dir", v3(0.0, 0.0, -60000.0))],
    );
    b.con(tip_load, "to", part, "tip_edge");

    // Right column: 3D continuum Hex8 topology optimization analysis block.
    let topopt = b.add(
        "topopt_solid_3d",
        "Bracket_3D_TopOpt",
        605.0,
        220.0,
        &[
            ("problem", ch("3D Cantilever Bracket")),
            ("nx", i(24)),
            ("ny", i(9)),
            ("nz", i(12)),
            ("vol_frac", n(0.30)),
            ("r_min", n(2.4)),
            ("filter_type", ch("Cone Density")),
            ("heaviside_beta", n(8.0)),
            ("max_iter", i(64)),
            ("am_overhang", Value::Param("am_overhang".into())),
            ("build_dir", ch("+Z")),
            ("draw_mode", ch("None")),
            (
                "max_member_vol_frac",
                Value::Param("max_member_vol_frac".into()),
            ),
            ("void_drain_factor", n(0.0)),
            ("check_buckling", no()),
            ("iso_method", ch("Marching Tetrahedra")),
        ],
    );
    if let Some(c) = b.p.comp_mut(topopt) {
        c.size = Some([138.0, 78.0]);
    }
    b.con(topopt, "part", part, "design_domain");

    b.note(
        60.0,
        30.0,
        "Clamp and 60 kN tip load on the design space; the optimiser (24 x 9 x 12 voxels, 30 % volume) runs it free \
and with a 45 deg overhang limit.",
    );

    b.p.cases.cases = vec![
        Case::new("Free design (minimum compliance)"),
        Case::new("Printable design (45 deg overhang limit, local volume cap)"),
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "am_overhang".into(),
            unit: "-".into(),
            description: "enable 3D Langelaar 45-deg AM overhang filter along +Z (0: off, 1: on)"
                .into(),
            values: vec![0.0, 1.0],
        },
        CaseParam {
            name: "max_member_vol_frac".into(),
            unit: "-".into(),
            description: "Wu-Guest local neighborhood volume cap limiting maximum member thickness (0: off)"
                .into(),
            values: vec![0.0, 0.65],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
