use crate::prelude::*;

/// Laminar gas flow in a 1 m long, 20 mm high channel heated by a uniform wall heat flux of 500 W/m^2 on both walls
/// (`fvm_flow_2d`, wall condition 'Heat flux', Static study), without radiation and with the gray discrete-ordinates
/// radiation solved with the S4 and the S8 angular quadrature.
///
/// Convective check (constant-flux parallel plates, Incropera et al., Fundamentals of Heat and Mass Transfer, laminar
/// internal flow): bulk temperature T_b(x) = T_in + 2 q'' x / (rho c_p U H) = 400 K + 250 K * x / L, fully developed
/// centre-line temperature T_c = T_b - 0.139 q'' (H/2) / k (from Nu = 8.235 on the hydraulic diameter 2H and the parabolic
/// profile): at x = 0.95 m, T_c = 637.5 K - 23.2 K = 614.3 K. Prototype: 613.75 K without radiation.
pub fn build() -> Project {
    let mut b = B::new(
        "Heated channel with wall heat flux - gray radiation with S4 and S8 quadrature (cases)",
        "A hot gas (rho = 1 kg/m^3, mu = 3e-5 Pa s, c_p = 1000 J/(kg K), k = 0.03 W/(m K), Pr = 1) enters a 1 m long, 20 mm high channel at 400 K and \
0.2 m/s mean velocity (laminar, Re_Dh = 267) and is heated by 500 W/m^2 on both walls ('Heat flux' wall condition, Flow 2D, Static study, 100 x 20 \
cells). Three cases through the case parameters [radiation] and [quad]: no radiation, gray discrete-ordinates radiation (absorption coefficient 2 /m, \
optical thickness 0.04 across the gap) with the S4 quadrature (12 ordinates) and with S8 (40). Convective check, constant-flux plates: bulk \
temperature 400 K + 250 K x/L, centre-line temperature T_b - 0.139 q'' (H/2)/k, so the 'T probe' at x = 0.95 m on the centre line is 614.3 K (computed 613.75 K, \
0.1 % off); the 'wall heat flow into the fluid' is 2 q'' L = 1000 W per metre of depth. With radiation the walls re-radiate what they absorb (zero net radiative \
wall flux, 'total wall heat flow' stays 1000 W); the gas exchanges radiation with the black inlet (400 K) and outlet (650 K) openings and absorbs a net 5.0 W (S4) \
or 6.0 W (S8) ('net radiative emission of the medium' is negative), which raises the probe to 619.6 K (S4) and 620.0 K (S8). The 'radiation power balance error' \
(net emission minus the net flux into the boundaries) is below 1e-3 W in both radiating cases; the 20 % spread between S4 and S8 in the net absorption is the \
ray effect of a coarse quadrature in a thin medium. The CFD Gas Inlet mass flow rho u H = 0.004 kg/s per metre of depth sets the mean inlet speed 0.2 m/s and its temperature the inlet temperature 400 K; the Fluid Domain supplies c_p, k and T0.",
    );
    let inlet = b.add(
        "cfd_inlet",
        "GasInlet",
        100.0,
        160.0,
        &[("flow", f(FnSpec::Const { v: 1.0 * 0.2 * 0.02 })), ("T", f(FnSpec::Const { v: 400.0 }))],
    );
    let dom = b.add(
        "cfd_domain",
        "ChannelDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(1.0)),
            ("nu", n(3e-5)),
            ("k", n(0.03)),
            ("cp", n(1000.0)),
            ("T0", n(400.0)),
            ("thermal", Value::Bool(true)),
            ("u_inf", f(FnSpec::Const { v: 0.2 })),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    b.set_geom(dom, rect_asset("ChannelDomain", [0.5, 0.01], [1.0, 0.02], 0.0));
    b.con(inlet, "domain", dom, "objects");
    let heater = b.add("th_heat_source", "WallHeatFlux", 500.0, 310.0, &[("P", f(FnSpec::Const { v: 1000.0 }))]);
    let fvm = b.add(
        "fvm_flow_2d",
        "Heated channel",
        500.0,
        160.0,
        &[
            ("shape", ch("Channel")),
            ("length", n(1.0)),
            ("height", n(0.02)),
            ("nx", i(100)),
            ("ny", i(20)),
            ("rho", n(1.0)),
            ("mu", n(3e-5)),
            ("cp", n(1000.0)),
            ("k_th", n(0.03)),
            ("energy", Value::Bool(true)),
            ("radiation", Value::Param("radiation".into())),
            ("rad_quad", Value::Param("quad".into())),
            ("rad_kappa", n(2.0)),
            ("rad_sigma_s", n(0.0)),
            ("rad_eps", n(0.8)),
            ("rad_interval", i(10)),
            ("u_in", n(0.2)),
            ("profile", ch("Parabolic (laminar, fully developed)")),
            ("p_out", n(0.0)),
            ("t_in", n(400.0)),
            ("wall_thermal", ch("Heat flux")),
            ("q_wall_mode", ch("Total power (W)")),
            ("max_iter", i(3000)),
            ("tol", n(1e-6)),
            ("probe", v3(0.95, 0.01, 0.0)),
            ("profile_x", n(0.5)),
        ],
    );
    b.con(fvm, "fluid", dom, "objects");
    b.con(fvm, "thermal", heater, "node");
    b.note(280.0, 50.0, "q'' = 500 W/m2 on both walls. Centre-line T at x = 0.95 m: 614.3 K without radiation; S4 vs. S8 net absorption.");
    b.p.cases.cases = vec![
        Case { name: "No radiation".into(), active: true },
        Case { name: "Gray DO, S4".into(), active: true },
        Case { name: "Gray DO, S8".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "radiation".into(),
            description: "radiation model".into(),
            options: vec!["None".into(), "Discrete ordinates (gray)".into()],
            values: vec!["None".into(), "Discrete ordinates (gray)".into(), "Discrete ordinates (gray)".into()],
        },
        ChoiceCaseParam {
            name: "quad".into(),
            description: "angular quadrature of the discrete-ordinates radiation".into(),
            options: vec!["S4".into(), "S6".into(), "S8".into()],
            values: vec!["S6".into(), "S4".into(), "S8".into()],
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
