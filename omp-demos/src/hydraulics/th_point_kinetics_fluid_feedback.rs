use crate::prelude::*;

/// General-purpose academic 6-group point kinetics and passive thermosyphon (`th_point_kinetics`)
/// with its `fluid` interface wired to a CFD Fluid Domain (`cfd_domain`) supplying coolant
/// thermophysical properties ($\rho_0, c_p, \beta_{\text{th}}$) and reference coolant temperature $T_0$.
///
/// Closed-form check (Todreas & Kazimi 2011):
/// $\dot{m}_{\text{ss}} = (2 g \rho_0^2 \beta_{\text{th}} P_0 \Delta z A^2 / (c_p K_{\text{tot}}))^{1/3}$.
/// - Case 0 (`Water (20 °C)` preset: $\rho_0 = 998.2$, $c_p = 4182$, $\beta = 2.07\times 10^{-4}\,\text{K}^{-1}$, $T_0 = 293.15\,\text{K}$):
///   $\dot{m}_{\text{ss}} = 12.64\,\text{kg/s}$.
/// - Case 1 (`Custom` pressurized hot water: $\rho_0 = 740$, $c_p = 5200$, $\beta = 2.2\times 10^{-3}\,\text{K}^{-1}$, $T_0 = 550\,\text{K}$):
///   higher thermal expansion increases buoyancy head, giving $\dot{m}_{\text{ss}} = 21.30\,\text{kg/s}$.
pub fn build() -> Project {
    let mut b = B::new(
        "Point kinetics thermosyphon with wired fluid domain - coolant buoyancy feedback (cases)",
        "General-purpose textbook 6-group delayed-neutron point kinetics and passive single-phase \
         natural-circulation thermosyphon (`th_point_kinetics`, Keepin 1957; Duderstadt & Hamilton 1976; \
         Todreas & Kazimi 2011) with its 'fluid' interface wired to a CFD Fluid Domain (`cfd_domain`). \
         The wired fluid domain supplies the coolant density rho_0, specific heat c_p, volumetric thermal \
         expansion coefficient beta_th, and reference coolant temperature T0 to the thermosyphon loop. \
         Two cases compare the built-in 'Water (20 °C)' preset (rho_0 = 998.2 kg/m^3, c_p = 4182 J/(kg K), \
         beta = 2.07e-4 1/K, T0 = 293.15 K) against a custom pressurized hot-water coolant (rho_0 = 740 kg/m^3, \
         c_p = 5200 J/(kg K), beta = 2.2e-3 1/K, T0 = 550 K) during a +0.25$ reactivity step at P0 = 1 MWth \
         (Delta z = 6 m, L = 18 m, A = 0.05 m^2, K_tot = 12, UA = 50 kW/K). Analytic check: the steady-state \
         natural circulation flow follows m_dot_ss = (2 g rho_0^2 beta P0 Delta z A^2 / (c_p K_tot))^(1/3), \
         giving 12.64 kg/s for cold water and 21.30 kg/s for the higher-expansion hot coolant.",
    );

    b.note(
        60.0,
        35.0,
        "th_point_kinetics.fluid wired to cfd_domain: coolant (rho, c_p, beta, T0) drives thermosyphon buoyancy and feedback.",
    );

    let core_q = b.add("th_heat_source", "CorePower", 100.0, 200.0, &[("P", fc(1.0e6))]);
    let coolant = b.add(
        "cfd_domain",
        "CoolantDomain",
        380.0,
        350.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", Value::Param("coolant".into())),
            ("rho", n(740.0)),
            ("nu", n(1.3e-7)),
            ("k", n(0.58)),
            ("cp", n(5200.0)),
            ("beta", n(2.2e-3)),
            ("thermal", yes()),
            ("T0", Value::Param("t_cool".into())),
        ],
    );
    b.set_geom(coolant, rect_asset("CoolantLoopBox", [0.5, 0.5], [1.0, 1.0], 0.0));

    let pk = b.add(
        "th_point_kinetics",
        "PointKineticsLoop",
        380.0,
        180.0,
        &[
            ("mode", ch("Reactivity step (ROS2 + feedback)")),
            // the thermal power P0 comes from the wired CorePower and the sink temperature from the T0 of the wired
            // CoolantDomain (they override the attributes p0 and t_sink of this component); hx_ua has no wired source
            ("rho_step_dollars", n(0.25)),
            ("alpha_fuel", n(-2.5e-5)),
            ("alpha_coolant", n(-1.5e-4)),
            ("lambda_gen", n(5.0e-5)),
            ("loop_height", n(6.0)),
            ("loop_length", n(18.0)),
            ("flow_area", n(0.05)),
            ("k_loss", n(12.0)),
            ("hx_ua", n(5.0e4)),
            ("duration", n(30.0)),
            ("dt", n(0.1)),
        ],
    );
    if let Some(c) = b.p.comp_mut(pk) {
        c.size = Some([150.0, 82.0]);
    }

    b.con(core_q, "node", pk, "thermal");
    b.con(pk, "fluid", coolant, "objects");

    b.p.cases.cases = vec![
        Case { name: "Water (20 °C)".into(), active: true },
        Case { name: "Pressurized hot water (550 K)".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "coolant".into(),
        description: "coolant fluid preset on the wired CFD domain".into(),
        options: vec!["Water (20 °C)".into(), "Custom".into()],
        values: vec!["Water (20 °C)".into(), "Custom".into()],
    }];
    b.p.cases.params = vec![CaseParam {
        name: "t_cool".into(),
        unit: "K".into(),
        description: "reference coolant temperature on the wired CFD domain".into(),
        values: vec![293.15, 550.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 30.0;
    s.dt = 0.1;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
