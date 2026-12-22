use crate::prelude::*;

/// Laminar channel flow in a bound 2D rectangle (`fvm_flow_2d`, shape Geometry, triangle mesh) with a uniform inlet,
/// a pressure outlet, a wall at the bottom and, on the top side, either a 'Symmetry' plane (the rectangle is the half of
/// a channel of height 2h) or a 'Wall' (a channel of height h), Static study.
///
/// Fully developed plane Poiseuille flow between plates of gap G with mean velocity U: -dp/dx = 12 mu U / G^2 and the
/// centre-plane velocity is 1.5 U. The symmetry plane at y = h makes the gap 2h, the wall makes it h, so the developed
/// pressure gradient is 3 mu U / h^2 = 7.5 Pa/m (symmetry) against 12 mu U / h^2 = 30 Pa/m (wall), a factor of 4, and the
/// velocity on the symmetry plane approaches 1.5 U. With the uniform inlet the pressure drop over L = 0.3 m also holds the
/// inlet development, about K rho U^2 / 2 with K = 0.67 (Shah & London, Laminar Flow Forced Convection in Ducts, 1978),
/// 0.34 Pa here.
pub fn build() -> Project {
    let mut b = B::new(
        "Symmetry plane versus wall on the top side of a 2D channel (finite volume, Geometry, cases)",
        "Water-like liquid (rho = 1 kg/m^3, mu = 1e-3 Pa s) enters a 0.3 m long, 20 mm high rectangle at U = 1 m/s with a uniform profile \
(Flow 2D on a bound 2D geometry, triangle mesh of 4 mm, Static study); the bottom side is a wall and the right side a pressure outlet. The case \
parameter [top] sets the top side to 'Symmetry' (the rectangle is the lower half of a 40 mm channel, h = 20 mm) or to 'Wall' (a 20 mm channel). \
Check against plane Poiseuille flow, -dp/dx = 12 mu U / G^2 for the gap G: the wall case has G = 20 mm, 30 Pa/m, and the symmetric case G = 40 mm, \
7.5 Pa/m (4 times less), and its 'u probe' on the symmetry plane at x = 0.28 m tends to 1.5 U = 1.5 m/s (computed 1.489 m/s). \
The 'pressure drop inlet-outlet' over the 0.3 m includes the inlet development of the uniform profile (about 0.67 rho U^2 / 2 = 0.34 Pa, Shah & London 1978): \
9.34 Pa expected and about 9.50 Pa computed for the wall, 2.59 Pa expected and 2.86 Pa computed for the symmetry plane (the shear on the single wall of \
the half channel is 0.054 N per metre of depth against 0.188 N on the two walls of the narrow channel). Every cell conserves mass to 1e-12. The CFD Gas Inlet mass flow rho u H = 0.02 kg/s per metre of depth (H = 20 mm) sets the inlet speed 1 m/s and the CFD Flow Probe sets the probe point (0.28, 0.0199) m.",
    );
    let inlet = b.add("cfd_inlet", "ChannelInlet", 100.0, 120.0, &[("flow", f(FnSpec::Const { v: 0.02 }))]);
    let probe = b.add("cfd_probe", "OutletProbe", 100.0, 230.0, &[("pos", v3(0.28, 0.0199, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "ChannelDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1.0)),
            ("nu", n(1e-3)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("ChannelDomain", [0.15, 0.01], [0.3, 0.02], 0.0));
    b.con(inlet, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let flow = b.add(
        "fvm_flow_2d",
        "Half channel",
        500.0,
        160.0,
        &[
            ("shape", ch("Geometry")),
            ("mesh_h", n(0.004)),
            ("depth", n(1.0)),
            ("rho", n(1.0)),
            ("mu", n(1e-3)),
            ("turbulence", ch("Laminar")),
            ("bc_left", ch("Velocity inlet")),
            ("bc_right", ch("Pressure outlet")),
            ("bc_bottom", ch("Wall")),
            ("bc_top", Value::Param("top".into())),
            ("u_in", n(1.0)),
            ("profile", ch("Uniform")),
            ("p_out", n(0.0)),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.7)),
            ("max_iter", i(4000)),
            ("tol", n(1e-7)),
            ("probe", v3(0.28, 0.0199, 0.0)),
            ("profile_x", n(0.28)),
        ],
    );
    b.set_geom(flow, rect_asset("Channel half", [0.15, 0.01], [0.3, 0.02], 0.0));
    b.con(flow, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Top side 'Symmetry' (half of a 40 mm channel) or 'Wall' (20 mm channel): developed -dp/dx 7.5 vs 30 Pa/m.");
    b.p.cases.cases = vec![Case { name: "Symmetry".into(), active: true }, Case { name: "Wall".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "top".into(),
        description: "boundary condition of the top side of the rectangle".into(),
        options: vec!["Wall".into(), "Velocity inlet".into(), "Pressure outlet".into(), "Symmetry".into(), "Moving wall".into()],
        values: vec!["Symmetry".into(), "Wall".into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
