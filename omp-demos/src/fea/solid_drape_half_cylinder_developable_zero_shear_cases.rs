use crate::prelude::*;

/// Fishnet (Mack and Taylor, 1956) draping of a woven ply on a developable surface: a half cylinder unrolls to a plane without stretching, so a square net of inextensible yarns lies on it without shear (Van Der Weeen, Int. J. Numer. Methods Eng. 31, 1991).
pub fn build() -> Project {
    let mut b = B::new(
        "Fabric draping over a half cylinder - developable surface without shear (cases)",
        concat!(
            "A woven carbon ply (yarn cell 6.25 mm, [0/90/90/0], 0.25 mm plies) is draped by the fishnet algorithm over a half cylinder of radius 100 mm and length 300 mm (axis x, seed on the crest, 60 triangles around). The cases set the warp direction at the seed to 0, 45 and 90 degrees from the cylinder axis.
",
            "Analytic check: a cylinder is developable, so the draped net has no shear. Warp along the axis (0 degrees) and around the circumference (90 degrees) drape the whole surface (6960 of 6960 triangles for 0 degrees, 2499 nodes) with a maximum shear of 5e-13 and 3e-13 degrees, and the most sheared element keeps the flat laminate (A11 = 79.05 MN/m, A12 = 2.795 MN/m, A66 = 7.0 MN/m, thickness 1.00 mm). At 45 degrees the net is rotated symmetrically with respect to the axis and the surface is covered to 98.3 %; the maximum shear angle is 1.95 degrees (mean 1.25 degrees), a discretization effect of the triangulated surface, instead of 0. Model map: the WovenPly shell is a flat blank of the developed half cylinder (0.3 m x pi R = 0.314 m); the Fabric draping analysis builds the tool surface and the fishnet from its own attributes (surface, radius, length, cell, warp angle, plies; the seed is on the crest) and reads at most the shell material from the part, so the blank geometry does not change the result.",
        ),
    );
    let ply = b.add(
        "fe_shell",
        "WovenPly",
        280.0,
        160.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(0.001)),
            ("material", ch("Orthotropic")),
            ("Ex", n(147.0e9)),
            ("Ey", n(10.3e9)),
            ("nuxy", n(0.27)),
            ("Gxy", n(7.0e9)),
        ],
    );
    b.set_geom(
        ply,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.0, 0.0]), size: pv2([0.3, 0.314]), angle_deg: pnum(0.0) })],
            vec![all_iface("domain")],
            0.03,
        ),
    );
    let analysis = b.add(
        "solid_drape",
        "Cylinder ply",
        500.0,
        160.0,
        &[
            ("surface", ch("Half cylinder")),
            ("radius", n(0.1)),
            ("length", n(0.3)),
            ("n_lat", i(60)),
            ("cell", n(0.00625)),
            ("warp_angle", Value::Param("warp".into())),
            ("max_cells", i(30)),
            ("angles", txt("0, 90, 90, 0")),
            ("t_ply", n(0.00025)),
            ("e1", n(147000000000.0)),
            ("e2", n(10300000000.0)),
            ("g12", n(7000000000.0)),
            ("nu12", n(0.27)),
            ("thickness_corr", yes()),
        ],
    );
    b.con(analysis, "part", ply, "domain");
    b.p.cases.cases = vec![Case { name: "warp 0 deg".into(), active: true }, Case { name: "warp 45 deg".into(), active: true }, Case { name: "warp 90 deg".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "warp".into(), unit: "deg".into(), description: String::new(), values: vec![0.0, 45.0, 90.0] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Static;
s.gravity = [0.0, 0.0, 0.0];
    b.p
}
