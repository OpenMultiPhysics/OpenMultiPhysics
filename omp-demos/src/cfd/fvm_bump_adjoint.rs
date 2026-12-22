use crate::prelude::*;

/// Laminar channel flow over a bump on the bottom wall (`fvm_flow_2d`, RBF morph of the mesh) with
/// the discrete adjoint: derivative of the pressure drop with respect to the bump height against
/// central finite differences over the three cases a = −5, 0, +5 mm.
///
/// Channel 3 m × 1 m, 30 × 10 cells, ρ = 1 kg/m³, μ = 0.02 Pa·s, parabolic inlet with mean 1 m/s
/// (Re = 50 on the height), linear-upwind convection. cos² bump centred at x₀ = 1.5 m with half-width
/// w = 0.5 m, morph support radius 1.5 m. Python prototype of the same discretisation (complex-step
/// Jacobian): J = 0.699119 Pa, dJ/da = 0.403404 Pa/m at a = 0; central differences with h = 10⁻⁴ agree
/// to 3.6·10⁻⁷ relative. With h = 5 mm the truncation error of the central difference is about 10⁻³.
pub fn build() -> Project {
    let mut b = B::new(
        "Adjoint shape sensitivity - channel bump pressure drop versus finite differences (cases)",
        "Laminar flow at Re = 50 (rho = 1 kg/m^3, mu = 0.02 Pa s, parabolic inlet with mean 1 m/s) through a channel 3 m long and 1 m \
high on 30 x 10 finite volumes (Flow 2D, Static study). A cos^2 bump of height a, centred at x0 = 1.5 m with half-width w = 0.5 m, is \
morphed into the bottom wall with radial basis functions (support radius 1.5 m); the discrete adjoint of the steady flow gives the \
derivatives of the pressure drop, the wall forces and the outlet non-uniformity with respect to a, x0 and w in one solve each \
(metrics 'adjoint ...' and 'd(adjoint ...)/d(bump_h)' and so on). Three cases set a = -5, 0 and +5 mm (Case Setup parameter [a]). \
Check: in case 'a = 0' the metric 'adjoint pressure drop inlet-outlet' is 0.69912 Pa and 'd(adjoint pressure drop \
inlet-outlet)/d(bump_h)' is 0.40340 Pa/m (prototype of the same discretisation); the central difference of the pressure drop over \
the cases, (J(+5 mm) - J(-5 mm)) / 0.01 m, agrees with it to about 1e-3 relative (the truncation error of the difference). The \
adjoint is how define_optimization / run_optimization get the gradient of this objective for the bump parameters. The CFD Gas Inlet mass flow rho u_mean H = 1 kg/s per metre of depth sets the mean inlet speed 1 m/s and the CFD Flow Probe sets the probe point (1.5, 0.5) m.",
    );
    let inlet = b.add("cfd_inlet", "ChannelInlet", 100.0, 120.0, &[("flow", f(FnSpec::Const { v: 1.0 }))]);
    let probe = b.add("cfd_probe", "MidProbe", 100.0, 230.0, &[("pos", v3(1.5, 0.5, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "ChannelDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1.0)),
            ("nu", n(0.02)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("ChannelDomain", [1.5, 0.5], [3.0, 1.0], 0.0));
    b.con(inlet, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let fvm = b.add(
        "fvm_flow_2d",
        "Channel with bump",
        500.0,
        160.0,
        &[
            ("shape", ch("Channel")),
            ("length", n(3.0)),
            ("height", n(1.0)),
            ("nx", i(30)),
            ("ny", i(10)),
            ("grading", n(1.0)),
            ("depth", n(1.0)),
            ("rho", n(1.0)),
            ("mu", n(0.02)),
            ("turbulence", ch("Laminar")),
            ("u_in", n(1.0)),
            ("profile", ch("Parabolic (laminar, fully developed)")),
            ("p_out", n(0.0)),
            ("shape_morph", ch("Bump on the bottom wall")),
            ("bump_h", Value::Param("a".into())),
            ("bump_x0", n(1.5)),
            ("bump_w", n(0.5)),
            ("morph_radius", n(1.5)),
            ("adjoint", Value::Bool(true)),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.9)),
            ("max_iter", i(3000)),
            ("tol", n(1e-8)),
            ("probe", v3(1.5, 0.5, 0.0)),
            ("profile_x", n(1.5)),
        ],
    );
    b.con(fvm, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Re = 50 channel, bump height a = [a]. Adjoint dJ/da = 0.4034 Pa/m at a = 0; compare (J(+5 mm) - J(-5 mm)) / 0.01 m.");
    let a = [-0.005, 0.0, 0.005];
    b.p.cases.cases = a.iter().map(|v| Case { name: format!("a = {} mm", v * 1e3), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "a".into(), unit: "m".into(), description: "bump height".into(), values: a.to_vec() }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
