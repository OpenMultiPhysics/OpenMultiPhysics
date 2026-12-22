use crate::prelude::*;

/// Double cantilever beam (mode I delamination, `solid_cohesive_2d`, specimen 'DCB (mode I)') traced with the three path controls of the cohesive-zone
/// component: displacement control with a viscous regularization, dissipation-based arc length, and arc length with viscous regularization.
///
/// Analytic reference: corrected beam theory (Williams 1989, Compos. Sci. Technol. 35): C = 8 (a + chi h)^3 / (E11 b h^3) and, on the propagation
/// branch, P = b sqrt(E11 h^3 G_Ic / 12) / (a + chi h). With h = 1.5 mm, b = 20 mm, E11 = 135.3 GPa, G_Ic = 280 J/m^2 and a0 = 30 mm the peak load is
/// 63.03 N and the initial compliance 3.078e-5 m/N.
pub fn build() -> Project {
    let mut b = B::new(
        "Double cantilever beam - mode I delamination with displacement control, arc length and viscous regularization (cases)",
        "Carbon/epoxy DCB (length 100 mm, arms 1.5 mm, width 20 mm, initial crack 30 mm, G_Ic = 280 J/m^2) opened at the loaded end, with bilinear cohesive elements \
(Cohesive zone 2D, 100 elements along each arm). The case parameter [path] selects the path control: 'Displacement control (+ viscous eta)' steps the load-point displacement \
to 5 mm in 30 steps with eta = 1e-7 m, 'Arc length (dissipation)' constrains the energy dissipated per step and stops at a crack length of 60 mm, and 'Arc length + viscous eta' adds the \
regularization. Analytic check (corrected beam theory, Williams 1989): C = 8 (a + chi h)^3 / (E11 b h^3) and P = b sqrt(E11 h^3 G_Ic / 12) / (a + chi h) give a peak load of 63.03 N and an \
initial compliance of 3.078e-5 m/N (the FE value is 3.066e-5, -0.4 %). The peak load is 62.76 N (-0.4 %) with arc length, 62.59 N (-0.7 %) with arc length and viscosity, 63.27 N (+0.4 %) with displacement control; \
the maximum deviation of the propagation branch from beam theory is 5.9 %, 10.5 % and 13.9 % (the viscosity and the coarser displacement steps bias the softening branch upward). Energy balance: the dissipated \
energy 0.1703 J (arc length) matches G_Ic b Delta-a = 0.1689 J within 1 %. Model map: the FE part (a solid strip: the delamination a0 is only modelled by the cohesive elements of the analysis) carries the material; the clamp and the opening load (the path control steps the load-point displacement or the load up to the 63.03 N peak) are set by the attributes of the Cohesive zone 2D analysis (length, arm_h, width, a0, material, cohesive law, path control), which read only the material from the part, so there are no separate force or support components.",
    );
    // Specimen: length L, arm thickness h, width w, initial crack a0 (the analysis attributes).
    let (len, arm, w, a0) = (0.1, 1.5e-3, 0.02, 0.03);
    let part = b.add(
        "fe_solid",
        "DcbBeam",
        280.0,
        160.0,
        &[("element", ch("Tetra 10 (corotational)")), ("E", n(135.3e9)), ("nu", n(0.24))],
    );
    let beam = solid_box_asset(
        [0.0, 0.0, 0.0],
        [len, 2.0 * arm, w],
        vec![
            all_iface("domain"),
            // Opening loads on the top and bottom edge lines of the loaded end.
        ],
        0.005,
    );
    b.set_geom_mesh(part, beam, ElemShape::Tet10, 0.005, 0.005, 1.3);
    let analysis = b.add(
        "solid_cohesive_2d",
        "DCB specimen",
        500.0,
        160.0,
        &[
            ("specimen", ch("DCB (mode I)")),
            ("length", n(len)),
            ("arm_h", n(arm)),
            ("width", n(w)),
            ("a0", n(a0)),
            ("e11", n(135.3e9)),
            ("e22", n(9.0e9)),
            ("g12", n(5.2e9)),
            ("nu12", n(0.24)),
            ("k_pen", n(1.0e15)),
            ("sigma_max", n(30.0e6)),
            ("tau_max", n(30.0e6)),
            ("g_ic", n(280.0)),
            ("g_iic", n(1000.0)),
            ("eta_bk", n(2.0)),
            ("path", Value::Param("path".into())),
            ("viscosity", n(1.0e-7)),
            ("delta_max", n(5.0e-3)),
            ("n_steps", i(30)),
            ("arc_steps", i(200)),
            ("a_stop", n(0.06)),
            ("nx", i(100)),
        ],
    );
    b.con(analysis, "part", part, "domain");
    b.note(280.0, 50.0, "DCB a0 = 30 mm: peak load 63.0 N, C0 = 3.078e-5 m/N (beam theory).");
    b.p.cases.cases = ["Displacement control", "Arc length", "Arc length + viscosity"].iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "path".into(),
        description: "path control".into(),
        options: vec!["Displacement control (+ viscous η)".into(), "Arc length (dissipation)".into(), "Arc length + viscous η".into()],
        values: vec!["Displacement control (+ viscous η)".into(), "Arc length (dissipation)".into(), "Arc length + viscous η".into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
