use crate::prelude::*;

/// Bubbly upflow of small bubbles in a narrow column with the Eulerian two-fluid model (`fvm_twofluid_2d`): the 'Stokes' drag law against Stokes' terminal velocity
/// and the drift-flux hold-up, the Schiller-Naumann law, and 'No slip (liquid), free slip (dispersed)' side walls.
///
/// In the developed flow the phase momentum balances reduce to K u_r = alpha_d alpha_c (rho_c - rho_d) g, so the slip equals the terminal velocity of a single bubble
/// (a rigid sphere in the Stokes regime, C_D = 24 / Re): u_r = (rho_c - rho_d) g d^2 / (18 mu_c) = 5.4326 mm/s for d = 0.1 mm air bubbles in water (Re = 0.54) and
/// 1.3581 mm/s for d = 50 um. Continuity of each phase gives the hold-up from j_d / alpha - j_c / (1 - alpha) = u_r (Zuber and Findlay 1965 with C0 = 1):
/// alpha = 0.04538 and 0.04704 for j_c = 0.1 m/s, j_d = 5 mm/s.
pub fn build() -> Project {
    let mut b = B::new(
        "Small bubbles in a narrow column - Stokes and Schiller-Naumann drag, no-slip walls (two-fluid model, cases)",
        "Vertical column 0.02 m wide and 1 m high (10 x 40 finite volumes) with water (rho_c = 998 kg/m3, mu_c = 1 mPa s) flowing up at j_c = 0.1 m/s and air bubbles (rho_d = 1.2 kg/m3) injected at j_d = 5 mm/s with the equilibrium inlet fraction, \
marched in time for 300 s (Eulerian two-fluid model with the drag law as case parameter [dr], the bubble diameter [d], the inlet fraction [a0] and the side walls [sd]). Analytic check: in the developed flow the slip is the terminal velocity of one bubble, which in the Stokes regime (drag C_D = 24/Re) is \
u_r = (rho_c - rho_d) g d^2 / (18 mu_c): 5.4326 mm/s for d = 100 um (Re = 0.54) and 1.3581 mm/s for d = 50 um (metric 'terminal slip (single bubble)', equal to the run), and each phase conserves its volume flow, so the hold-up solves j_d/alpha - j_c/(1 - alpha) = u_r (Zuber and Findlay 1965, C0 = 1): \
alpha = 0.04538 (100 um) and 0.04704 (50 um); the metric 'hold-up / drift-flux hold-up' is 1.000000 in both cases. With Schiller-Naumann drag, C_D = 24/Re (1 + 0.15 Re^0.687), the 100 um bubbles slip at 4.972 mm/s (Re = 0.50), 8.5 % slower than Stokes (which has no finite-Re correction), and the hold-up is 0.04556, again 1.000000 of the drift-flux value. \
The fourth case turns the side walls to 'No slip (liquid), free slip (dispersed)': the liquid sticks to the walls while the bubbles slide, so the velocity profile is no longer uniform and the closed form (which assumes uniform phases) does not apply; the developed hold-up (upper half) is 0.04468, 1.5 % below the uniform value. \
The inlet fractions of the cases are the equilibrium ones (otherwise the column needs several transit times to settle). Each case runs in about 2 s. The CFD Gas Inlet mass flow 0.1996 kg/s (rho_c j_c A with A = 0.02 m x 0.1 m) sets the liquid superficial velocity j_c = 0.1 m/s, and the CFD Flow Probe adds the channels of the gas fraction, the phase velocities and the pressure at (0.01, 0.75) m.",
    );
    let inlet = b.add("cfd_inlet", "SpargerInlet", 100.0, 120.0, &[("flow", f(FnSpec::Const { v: 0.1996 }))]);
    let probe = b.add("cfd_probe", "ColumnProbe", 100.0, 230.0, &[("pos", v3(0.01, 0.75, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "ColumnDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("fluid", ch("Water (20 °C)")),
            ("u_inf", f(FnSpec::Const { v: 0.1 })),
            ("dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    b.set_geom(dom, rect_asset("ColumnDomain", [0.01, 0.5], [0.02, 1.0], 0.0));
    b.con(inlet, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let tf = b.add(
        "fvm_twofluid_2d",
        "Bubble column",
        500.0,
        160.0,
        &[
            ("shape", ch("Bubble column")),
            ("width", n(0.02)),
            ("height", n(1.0)),
            ("nx", i(10)),
            ("ny", i(40)),
            ("depth", n(0.1)),
            ("rho_c", n(998.0)),
            ("mu_c", n(1.0e-3)),
            ("rho_d", n(1.2)),
            ("mu_d", n(1.8e-5)),
            ("d_b", Value::Param("d".into())),
            ("drag", Value::Param("dr".into())),
            ("gravity", v3(0.0, -9.81, 0.0)),
            ("j_c", n(0.1)),
            ("j_d", n(0.005)),
            ("alpha_in", Value::Param("a0".into())),
            ("side", Value::Param("sd".into())),
            ("p_out", n(0.0)),
            ("boiling", Value::Bool(false)),
        ],
    );
    b.con(tf, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Stokes slip (rho_c - rho_d) g d^2 / (18 mu) = 5.43 mm/s (100 um), 1.36 mm/s (50 um); hold-up from j_d/alpha - j_c/(1 - alpha) = u_r: 0.04538, 0.04704.");
    let ns = "No slip (liquid), free slip (dispersed)";
    b.p.cases.cases = vec![
        Case { name: "Stokes, 100 um, free slip".into(), active: true },
        Case { name: "Stokes, 50 um, free slip".into(), active: true },
        Case { name: "Schiller-Naumann, 100 um, free slip".into(), active: true },
        Case { name: "Stokes, 100 um, no-slip walls".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "dr".into(),
            description: "drag law".into(),
            options: vec!["Schiller-Naumann".into(), "Stokes".into()],
            values: vec!["Stokes".into(), "Stokes".into(), "Schiller-Naumann".into(), "Stokes".into()],
        },
        ChoiceCaseParam {
            name: "sd".into(),
            description: "side walls".into(),
            options: vec!["Free slip".into(), ns.into()],
            values: vec!["Free slip".into(), "Free slip".into(), "Free slip".into(), ns.into()],
        },
    ];
    b.p.cases.params = vec![
        CaseParam { name: "d".into(), unit: "m".into(), description: "dispersed-phase diameter".into(), values: vec![1e-4, 5e-5, 1e-4, 1e-4] },
        CaseParam { name: "a0".into(), unit: "-".into(), description: "inlet dispersed fraction (equilibrium value of the case)".into(), values: vec![0.0454, 0.0470, 0.0455, 0.0454] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 300.0;
    s.dt = 0.05;
    s.out_dt = 50.0;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
