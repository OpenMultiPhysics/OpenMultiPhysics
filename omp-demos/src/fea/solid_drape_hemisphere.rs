use crate::prelude::*;

/// Fishnet draping over a hemisphere.
///
/// Node shear vs the Chebyshev-net continuum (s f′)′ = cos f: max 0.07° over 379 nodes; max shear 48°.
pub fn build() -> Project {
    let mut b = B::new(
        "Woven ply draped over a hemisphere - fishnet shear angles and draped laminate stiffness",
        "A woven carbon ply (yarn cell 6.25 mm) is draped over a hemispherical tool of radius 100 mm from the pole, warp along x (Fabric draping, fishnet algorithm). The fabric must shear to follow the double curvature: 0 deg on the warp and weft generators, up to 48 deg near the rim on the diagonals. Analytic check: on a sphere the continuous Chebyshev net satisfies (s f')' = cos f with s = K u v; the node shear angles follow it within 0.07 deg over 379 nodes (curves 'shear on the diagonal'). In the most sheared element the [0/90/90/0] laminate turns quasi-angle-ply: A12 rises from 2.8 to 25.1 MN/m and the thickness from 1.00 to 1.50 mm (plies thicken as 1/cos(gamma)). Fields on the dome: shear angle, warp angle, thickness factor and A11. Model map: the WovenPly shell is a flat 0.2 m x 0.2 m blank around the pole; the Fabric draping analysis builds the tool surface and the fishnet from its own attributes (surface, radius, cell, warp angle, plies; the seed is at the pole) and reads at most the shell material from the part, so the blank geometry does not change the result.",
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
            vec![geom_union(GeomOp::Rect { center: pv2([0.0, 0.0]), size: pv2([0.2, 0.2]), angle_deg: pnum(0.0) })],
            vec![all_iface("domain")],
            0.025,
        ),
    );
    let analysis = b.add(
        "solid_drape",
        "Dome ply",
        500.0,
        160.0,
        &[
            ("surface", ch("Hemisphere")),
            ("radius", n(0.1)),
            ("n_lat", i(60)),
            ("cell", n(0.00625)),
            ("warp_angle", n(0.0)),
            ("max_cells", i(30)),
            ("angles", txt("0, 90, 90, 0")),
            ("t_ply", n(0.25e-3)),
            ("e1", n(147.0e9)),
            ("e2", n(10.3e9)),
            ("g12", n(7.0e9)),
            ("nu12", n(0.27)),
            ("thickness_corr", yes()),
        ],
    );
    b.con(analysis, "part", ply, "domain");
    b.note(280.0, 50.0, "Ply draped over R = 100 mm dome: shear up to 48 deg, matches the Chebyshev net within 0.07 deg.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
