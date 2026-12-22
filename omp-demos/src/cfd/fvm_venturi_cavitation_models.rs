use crate::prelude::*;

/// Water in a 0.2 m x 40 mm channel with a 15 mm bump on the bottom wall (a venturi-like throat; `fvm_flow_2d`, k-omega SST,
/// shape morph 'Bump on the bottom wall'), solved once and post-processed with the one-way vapour transport of the Schnerr-Sauer
/// and the Zwart-Gerber-Belamri mass-transfer models at a low ambient pressure of 4 kPa absolute.
///
/// Bernoulli estimate of the pressure minimum: the peak speed at the throat is 3.7 m/s against the inlet 2 m/s, so the
/// static pressure falls by 0.5 rho (u_max^2 - U^2) = 4.8 kPa (computed 5.3 kPa from inlet to minimum, 3.5 kPa below the outlet).
/// Cavitation sets in when the minimum absolute pressure p_ref - 3.49 kPa falls below the vapour pressure 2.339 kPa, that is for
/// p_ref below about 5.83 kPa; at 4 kPa the minimum is 0.51 kPa, the cavitation number (p_ref - p_v) / (0.5 rho U^2) = 0.83.
pub fn build() -> Project {
    let mut b = B::new(
        "Cavitation in a channel throat - Schnerr-Sauer versus Zwart-Gerber-Belamri (cases)",
        "Water (rho = 998 kg/m^3, mu = 1 mPa s) at 2 m/s flows through a 0.2 m x 40 mm channel with a 15 mm cos^2 bump on the bottom wall (Flow 2D, \
k-omega SST with wall functions, Static study, 120 x 40 cells graded towards the walls). The ambient pressure is 4 kPa absolute and the vapour pressure \
2.339 kPa. After the steady solution, a one-way mixture model transports the vapour fraction with the local absolute pressure: the case parameter \
[cavitation] selects 'None', 'Schnerr-Sauer' (bubble number density 1e13 /m^3, nucleus radius 1 um) or 'Zwart-Gerber-Belamri' (nucleation site fraction 5e-4). \
Bernoulli check of the pressure minimum: the peak speed at the throat is about 3.7 m/s, so the static pressure falls by 0.5 rho (u_max^2 - U^2) = 4.8 kPa from the \
inlet (computed 5.3 kPa, 3.49 kPa below the outlet), and cavitation sets in once the ambient pressure drops below p_v + 3.49 kPa = 5.83 kPa. At 4 kPa the \
'minimum absolute pressure' is 0.51 kPa (below the vapour pressure), the 'cavitation number sigma' is 0.83, and both models form about 7.5e-4 m^3 of vapour per metre of \
depth (Schnerr-Sauer 7.85e-4, Zwart-Gerber-Belamri 7.41e-4, about 10 % of the 8e-3 m^3 domain) with a maximum vapour fraction of 1. The flow is the same in the three cases \
(one-way coupling: the model prints a warning when the vapour fraction exceeds 0.1 and the flow would change). The CFD Gas Inlet mass flow rho u H = 79.84 kg/s per metre of depth sets the inlet speed 2 m/s and the CFD Flow Probe sets the probe point (0.08, 0.03) m.",
    );
    let inlet = b.add("cfd_inlet", "WaterInlet", 100.0, 120.0, &[("flow", f(FnSpec::Const { v: 998.0 * 2.0 * 0.04 }))]);
    let probe = b.add("cfd_probe", "ThroatProbe", 100.0, 230.0, &[("pos", v3(0.08, 0.03, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "VenturiDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(998.0)),
            ("nu", n(1e-3 / 998.0)),
            ("u_inf", f(FnSpec::Const { v: 2.0 })),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("VenturiDomain", [0.1, 0.02], [0.2, 0.04], 0.0));
    b.con(inlet, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let fvm = b.add(
        "fvm_flow_2d",
        "Venturi",
        500.0,
        160.0,
        &[
            ("shape", ch("Channel")),
            ("length", n(0.2)),
            ("height", n(0.04)),
            ("nx", i(120)),
            ("ny", i(40)),
            ("grading", n(3.0)),
            ("rho", n(998.0)),
            ("mu", n(1e-3)),
            ("turbulence", ch("k-ω SST")),
            ("wall_treat", ch("Automatic (wall functions)")),
            ("tu", n(0.02)),
            ("l_turb", n(0.002)),
            ("u_in", n(2.0)),
            ("profile", ch("Uniform")),
            ("p_out", n(0.0)),
            ("shape_morph", ch("Bump on the bottom wall")),
            ("bump_h", n(0.015)),
            ("bump_x0", n(0.08)),
            ("bump_w", n(0.04)),
            ("morph_radius", n(0.06)),
            ("adjoint", Value::Bool(false)),
            ("cavitation", Value::Param("cavitation".into())),
            ("p_ref_abs", n(4000.0)),
            ("p_vap", n(2339.0)),
            ("rho_vap", n(0.0173)),
            ("cav_nb", n(1e13)),
            ("cav_rb", n(1e-6)),
            ("cav_steps", i(400)),
            ("scheme", ch("Linear upwind (2nd order)")),
            ("alpha_u", n(0.7)),
            ("max_iter", i(6000)),
            ("tol", n(1e-7)),
            ("probe", v3(0.08, 0.03, 0.0)),
            ("profile_x", n(0.08)),
        ],
    );
    b.con(fvm, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Ambient 4 kPa abs, p_v = 2.339 kPa. Bernoulli: cavitation inception below p_ref = 5.83 kPa.");
    b.p.cases.cases = vec![
        Case { name: "No cavitation".into(), active: true },
        Case { name: "Schnerr-Sauer".into(), active: true },
        Case { name: "Zwart-Gerber-Belamri".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "cavitation".into(),
        description: "vapour mass-transfer model of the one-way cavitation post-processing".into(),
        options: vec!["None".into(), "Schnerr-Sauer".into(), "Zwart-Gerber-Belamri".into()],
        values: vec!["None".into(), "Schnerr-Sauer".into(), "Zwart-Gerber-Belamri".into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
