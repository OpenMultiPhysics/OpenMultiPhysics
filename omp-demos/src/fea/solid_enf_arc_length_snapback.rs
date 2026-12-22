use crate::prelude::*;

/// ENF snap-back traced by the dissipation-based arc-length method.
///
/// Beam theory (Carlsson et al. 1986) propagation branch within 2.5 %; snap-back 2.82 → 2.72 mm; dissipation
/// 0.440 J vs G_IIc b Δa 0.403 J.
pub fn build() -> Project {
    let mut b = B::new(
        "End-notched flexure - mode II delamination snap-back with arc-length control (cohesive zone)",
        "Carbon/epoxy ENF specimen (span 100 mm, arms 1.5 mm, width 20 mm, initial crack 25 mm, G_IIc = 1000 J/m^2) in three-point bending with bilinear cohesive elements (Cohesive zone 2D, dissipation-based arc-length control). With a0 / (L/2) = 0.5 < 0.7 the crack grows unstably: after the peak load of 627 N the load-point displacement falls from 2.82 mm to 2.72 mm (snap-back, metric 0.034) before it rises again, which displacement control cannot follow. Analytic check (beam theory, Carlsson et al. 1986): G_II = 9 a^2 P^2 / (16 E11 b^2 h^3) = G_IIc and C = (2 (L/2)^3 + 3 a^3) / (8 E11 b h^3) give the propagation branch delta(P) (curve 'LEFM beam theory'), which the FE branch follows within 2.5 %; the initial compliance is 4.9 % above beam theory (shear deformation). Energy balance: the dissipated energy 0.440 J exceeds G_IIc b Delta-a = 0.403 J by the energy held in the mode-II process zone (about 2 mm). Model map: the FE part (a solid strip: the initial crack a0 is only modelled by the cohesive elements of the analysis) carries the material; the supports and the load (the 627 N peak midspan load) are set by the attributes of the Cohesive zone 2D analysis (length, arm_h, width, a0, material, cohesive law, arc-length control), which read only the material from the part, so there are no separate force or support components.",
    );
    // Specimen: span L, arm thickness h, width w, initial crack a0 (the analysis attributes).
    let (len, arm, w, a0) = (0.1, 1.5e-3, 0.02, 0.025);
    let part = b.add(
        "fe_solid",
        "EnfBeam",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(135.3e9)), ("nu", n(0.24))],
    );
    let beam = solid_box_asset(
        [0.0, 0.0, 0.0],
        [len, 2.0 * arm, w],
        vec![all_iface("domain")],
        0.005,
    );
    b.set_geom_mesh(part, beam, ElemShape::Tet10, 0.005, 0.005, 1.3);
    let analysis = b.add(
        "solid_cohesive_2d",
        "ENF specimen",
        500.0,
        160.0,
        &[
            ("specimen", ch("ENF (mode II)")),
            ("length", n(len)),
            ("arm_h", n(arm)),
            ("width", n(w)),
            ("a0", n(a0)),
            ("e11", n(135.3e9)),
            ("e22", n(9.0e9)),
            ("g12", n(5.2e9)),
            ("nu12", n(0.24)),
            ("k_pen", n(1.0e14)),
            ("sigma_max", n(60.0e6)),
            ("tau_max", n(60.0e6)),
            ("g_ic", n(280.0)),
            ("g_iic", n(1000.0)),
            ("eta_bk", n(2.0)),
            ("path", ch("Arc length (dissipation)")),
            ("arc_dlambda", n(20.0)),
            ("arc_dtau", n(2.0e-4)),
            ("arc_steps", i(400)),
            ("arc_iter", i(6)),
            ("a_stop", n(0.045)),
            ("nx", i(100)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "a0 = 25 mm, span 100 mm: unstable crack growth (snap-back) traced by arc length.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
